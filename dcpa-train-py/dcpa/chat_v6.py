"""True O(1)-state multi-turn streaming chat runtime for DCPA v6 (Loop Hybrid + EpisodicSlotBank + Milestone 2 Sleep)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from dcpa import DCPAModelV6, DCPAV6Config, DCPAV6StreamState, PluginExpertPack, StaticGridBatch
from dcpa.agent_tools_v6 import AgentToolRegistry, build_default_tool_registry
from dcpa.episodic_archive_v6 import EpisodicArchiveHit, ZeroVramEpisodicArchive
from dcpa.sleep_v6 import (
    DEFAULT_SLEEP_PACK_ID,
    AwakeEpisode,
    SleepConsolidationReport,
    SleepReplayRing,
    build_default_anchor_batches,
    load_plugin_pack_safetensors,
    pack_episodes_to_batches,
    save_plugin_pack_safetensors,
    train_v6_sleep_plugin,
)
from utils.chat_protocol import (
    TOOL_CALL_BYTE,
    TOOL_CALL_PREFIX,
    TOOL_OBS_BYTE,
    TOOL_SUSPEND_BYTE,
    TURN_ASST_PREFIX,
    TURN_EOT_BYTE,
    TURN_EOT_SUFFIX,
    TURN_USER_PREFIX,
    format_tool_observation_after_suspend,
    sanitize_raw_text,
)
from utils.device import get_device


def load_v6_model(
    ckpt_path: str | Path,
    *,
    config_json: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
) -> tuple[DCPAModelV6, int]:
    """Load `DCPAModelV6` from `.pt` checkpoint or `.safetensors` (+ adjacent `config.json`)."""
    p = Path(ckpt_path)
    dev = device or get_device("auto")
    step = 0

    if p.suffix == ".safetensors":
        from safetensors.torch import load_file as st_load_file

        cfg_path = Path(config_json) if config_json else (p.parent / "config.json")
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"Loading .safetensors requires config.json (pass --config-json); not found at {cfg_path}"
            )
        cfg = DCPAV6Config.load_json(cfg_path)
        sd = st_load_file(str(p), device="cpu")
    else:
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        cfg = DCPAV6Config(**dict(ck["config"]))
        sd = ck["model"]
        step = int(ck.get("step", 0))

    model = DCPAModelV6(cfg).to(dev).eval()
    model.load_state_dict(sd, strict=True)
    return model, step


class O1ChatSession:
    """Persistent O(1)-memory multi-turn streaming dialogue wrapper with thinking & Milestone 2 sleep controls."""

    def __init__(
        self,
        model: DCPAModelV6,
        *,
        think_steps: Optional[int] = None,
        auto_ponder: bool = False,
        ponder_max_steps: int = 8,
        sleep_ring: Optional[SleepReplayRing] = None,
        sleep_ring_dir: Optional[str | Path] = None,
        sleep_plugin_out: Optional[str | Path] = None,
        surprise_capture_threshold: float = 1.15,
        auto_capture_surprise: bool = True,
        tool_registry: Optional[AgentToolRegistry] = None,
        enable_tools: bool = False,
        max_tool_steps: int = 8,
        enable_episodic_lookup: bool = False,
        episodic_archive: Optional[ZeroVramEpisodicArchive] = None,
        episodic_archive_path: Optional[str | Path] = None,
        episodic_lookup_top_k: int = 1,
    ) -> None:
        self.model = model
        self.device = model.embed.weight.device
        self.think_steps = (
            int(model.cfg.loop_default_eval_steps if think_steps is None else think_steps)
            if model.cfg.has_loop_core
            else 0
        )
        self.auto_ponder = bool(auto_ponder)
        self.ponder_max_steps = int(ponder_max_steps)
        self.state: DCPAV6StreamState = model.init_stream_state(
            batch_size=1, device=self.device, think_steps=self.think_steps if model.cfg.has_loop_core else None
        )
        self.turns = 0
        self.total_bytes = 0

        # Native Agent Runtime: O(1) Brain-State Snapshots + Binary Tool-Call Execution Loop
        self.tool_registry: Optional[AgentToolRegistry] = tool_registry
        self.enable_tools: bool = bool(enable_tools and tool_registry is not None)
        self.max_tool_steps: int = int(max_tool_steps)
        self.tools_header_absorbed: bool = False
        self._in_assistant_turn: bool = False
        self.last_tool_trace: list[dict[str, Any]] = []
        self.last_turn_raw_bytes: bytes = b""
        self.last_turn_loss_mask: bytes = b""
        self._snapshots: dict[str, tuple[DCPAV6StreamState, int, int, bool]] = {}

        # Layer-3 Strictly 0-VRAM External Episodic Lookup (SQLite FTS5 + chronological overwrite ranking)
        self.enable_episodic_lookup: bool = bool(enable_episodic_lookup)
        self.episodic_lookup_top_k: int = max(1, int(episodic_lookup_top_k))
        if episodic_archive is not None:
            self.episodic_archive: Optional[ZeroVramEpisodicArchive] = episodic_archive
        elif self.enable_episodic_lookup or episodic_archive_path is not None:
            self.episodic_archive = ZeroVramEpisodicArchive(db_path=episodic_archive_path)
        else:
            self.episodic_archive = None
        self.last_lookup_hits: list[EpisodicArchiveHit] = []
        self.last_lookup_ms: float = 0.0

        # Milestone 2 Awake Surprise Capture Ring & Hot-Mount Sleep Plugin Paths
        if sleep_ring is not None:
            self.sleep_ring: Optional[SleepReplayRing] = sleep_ring
        elif sleep_ring_dir is not None:
            self.sleep_ring = SleepReplayRing(sleep_ring_dir)
        else:
            self.sleep_ring = SleepReplayRing(None)  # in-memory awake ring always available for /remember + /sleep
        self.sleep_plugin_out: Optional[Path] = (
            Path(sleep_plugin_out)
            if sleep_plugin_out is not None
            else (
                (self.sleep_ring.ring_dir / f"{DEFAULT_SLEEP_PACK_ID}.dcpa_expert.safetensors")
                if self.sleep_ring.ring_dir is not None
                else None
            )
        )
        self.surprise_capture_threshold = float(surprise_capture_threshold)
        self.auto_capture_surprise = bool(auto_capture_surprise)
        self.last_turn_surprise: tuple[float, float] = (0.0, 0.0)
        self.last_turn_captured: bool = False

    def reset(self, *, clear_archive: bool = False) -> None:
        self.state = self.model.init_stream_state(
            batch_size=1, device=self.device, think_steps=self.think_steps if self.model.cfg.has_loop_core else None
        )
        self.turns = 0
        self.total_bytes = 0
        self.tools_header_absorbed = False
        self._in_assistant_turn = False
        self.last_tool_trace = []
        self.last_lookup_hits = []
        self.last_lookup_ms = 0.0
        if clear_archive and self.episodic_archive is not None:
            self.episodic_archive.clear()

    def attach_episodic_lookup_tool(self, tool_name: str = "search_memory") -> None:
        """Expose the 0-VRAM SQLite-FTS5 archive as a native `\\x11C` Agent tool (`search_memory`)."""
        if self.episodic_archive is None:
            self.episodic_archive = ZeroVramEpisodicArchive()
        if self.tool_registry is None:
            self.tool_registry = AgentToolRegistry(max_obs_bytes=900)
        arch = self.episodic_archive

        def _search_memory(query: str) -> str:
            hits, _ = arch.search(query, top_k=max(1, self.episodic_lookup_top_k))
            if not hits:
                return "No matching record found in memory archive."
            return "\n".join(h.text for h in hits)

        self.tool_registry.register(
            tool_name,
            (("query", "str"),),
            "str",
            "look up exact facts from past conversation memory",
            _search_memory,
        )

    def set_tool_registry(self, registry: Optional[AgentToolRegistry], *, enable: bool = True) -> None:
        """Attach or swap the sandboxed Agent tool registry."""
        self.tool_registry = registry
        self.enable_tools = bool(enable and registry is not None)
        if not self.enable_tools:
            self.tools_header_absorbed = False

    def snapshot_state(self, name: str = "default") -> dict[str, Any]:
        """Save an instant ~8-12 MB O(1) brain-state snapshot for Agent branching & rollback."""
        key = str(name).strip() or "default"
        cloned = self.state.clone()
        self._snapshots[key] = (cloned, int(self.turns), int(self.total_bytes), bool(self.tools_header_absorbed))
        return {
            "name": key,
            "turns": int(self.turns),
            "total_bytes": int(self.total_bytes),
            "state_kb": round(cloned.state_bytes() / 1024.0, 2),
        }

    def restore_state(self, name: str = "default") -> bool:
        """Roll back live O(1) brain state to a previously saved snapshot (zero stale contamination)."""
        key = str(name).strip() or "default"
        entry = self._snapshots.get(key)
        if entry is None:
            return False
        saved_state, turns, total_bytes, hdr_done = entry
        self.state = saved_state.clone()
        self.turns = int(turns)
        self.total_bytes = int(total_bytes)
        self.tools_header_absorbed = bool(hdr_done)
        return True

    def list_snapshots(self) -> list[dict[str, Any]]:
        return [
            {
                "name": k,
                "turns": turns,
                "total_bytes": total_bytes,
                "state_kb": round(st.state_bytes() / 1024.0, 2),
            }
            for k, (st, turns, total_bytes, _) in self._snapshots.items()
        ]

    def state_kb(self) -> float:
        return self.state.state_bytes() / 1024.0

    def flush_episodic(self) -> None:
        """Commit any buffered episodic candidates immediately (useful between interactive turns)."""
        if self.model.episodic_bank is not None and self.state.episodic_state is not None:
            self.state.episodic_state = self.model.episodic_bank.flush_staging_buffer(self.state.episodic_state)

    def mount_plugin(
        self,
        plugin_path: str | Path,
        *,
        strict_fingerprint: bool = False,
    ) -> tuple[PluginExpertPack, dict[str, str]]:
        """Load & hot-mount a `.dcpa_expert.safetensors` plugin pack onto the live model."""
        pack, meta = load_plugin_pack_safetensors(
            plugin_path,
            device=self.device,
            expected_cfg=self.model.cfg,
            strict_fingerprint=strict_fingerprint,
        )
        self.model.mount_expert_pack(pack)
        return pack, meta

    def unmount_plugin(self, pack_id: str) -> bool:
        return self.model.unmount_expert_pack(pack_id)

    def remember_fact(
        self,
        fact_text: str,
        *,
        cue_question: Optional[str] = None,
        absorb_into_stream: bool = True,
    ) -> AwakeEpisode:
        """Pin a user teaching into the awake `SleepReplayRing` and optionally inject into live O(1) stream."""
        assert self.sleep_ring is not None
        ep = self.sleep_ring.add_fact(
            fact_text,
            cue_question=cue_question,
            pinned=True,
            peak_surprise=4.0,
            source="explicit_remember",
        )
        if absorb_into_stream:
            self._absorb_bytes(ep.raw_bytes())
            self.flush_episodic()
        if self.episodic_archive is not None:
            self.episodic_archive.add_text(fact_text, byte_offset=self.total_bytes)
        return ep

    def consolidate_sleep(
        self,
        *,
        out_plugin: Optional[str | Path] = None,
        pack_id: str = DEFAULT_SLEEP_PACK_ID,
        steps: int = 50,
        polish_steps: Optional[int] = None,
        experts_per_layer: int = 2,
        hidden_dim: Optional[int] = None,
        lr: float = 4e-3,
        safety_margin: float = 0.02,
        anchor_batches: Optional[Sequence[StaticGridBatch]] = None,
        verify_loop_depths: Optional[Sequence[int]] = None,
        reset_stream_after: bool = False,
        save_fp16: bool = False,
    ) -> tuple[PluginExpertPack, SleepConsolidationReport]:
        """Run Milestone 2 offline sleep consolidation on the awake ring & atomically hot-mount the plugin."""
        assert self.sleep_ring is not None
        selected = self.sleep_ring.select_compaction_episodes()
        if not selected:
            raise RuntimeError("Awake SleepReplayRing is empty; chat or use /remember before running /sleep.")

        cfg = self.model.cfg
        target_batches = pack_episodes_to_batches(selected, cfg, device=self.device)
        anchors = (
            list(anchor_batches)
            if anchor_batches is not None
            else build_default_anchor_batches(cfg, device=self.device, num_batches=2)
        )
        eff_loop = self.think_steps if cfg.has_loop_core and self.think_steps > 0 else None

        pack, report = train_v6_sleep_plugin(
            self.model,
            pack_id=pack_id,
            target_batches=target_batches,
            anchor_batches=anchors,
            mode="sleep",
            steps=int(steps),
            polish_steps=polish_steps,
            experts_per_layer=int(experts_per_layer),
            hidden_dim=hidden_dim,
            lr=float(lr),
            safety_margin=float(safety_margin),
            loop_steps=eff_loop,
            verify_loop_depths=verify_loop_depths,
        )

        if report.passed_zero_drift:
            self.model.mount_expert_pack(pack)
            save_target = Path(out_plugin) if out_plugin is not None else self.sleep_plugin_out
            if save_target is not None:
                save_plugin_pack_safetensors(
                    pack,
                    save_target,
                    cfg=cfg,
                    save_dtype=torch.float16 if save_fp16 else torch.float32,
                    metadata={
                        "mode": "sleep",
                        "target_bpb_before": f"{report.target_bpb_before:.6f}",
                        "target_bpb_after": f"{report.target_bpb_after:.6f}",
                        "bpb_gain": f"{report.bpb_gain:.6f}",
                        "anchor_max_logit_drift": f"{report.anchor_max_logit_drift:.3e}",
                    },
                )
            self.sleep_ring.mark_consolidated([ep.episode_id for ep in selected])
            if reset_stream_after:
                self.reset()
        else:
            # Gate 5 failed: refuse to keep non-zero-drift plugin mounted!
            self.model.unmount_expert_pack(pack_id)

        self.model.eval()
        return pack, report

    @torch.no_grad()
    def _absorb_bytes(self, data: bytes) -> None:
        for b in data:
            _, self.state = self.model.step_streaming_predict(self.state)
            _, self.state = self.model.step_streaming_absorb(
                torch.tensor([b], device=self.device, dtype=torch.long),
                self.state,
                think_steps=self.think_steps if self.model.cfg.has_loop_core else None,
                auto_ponder=self.auto_ponder,
                ponder_max_steps=self.ponder_max_steps,
            )
        self.total_bytes += len(data)

    @torch.no_grad()
    def _measure_turn_surprise(self, text_bytes: bytes) -> tuple[float, float]:
        if not text_bytes:
            return 0.0, 0.0
        info = self.model.inspect_surprise_patches(text_bytes)
        ps = info.get("patch_surprises", [])
        if not ps:
            return 0.0, 0.0
        peak = float(max(ps))
        mean = float(sum(ps) / len(ps))
        return peak, mean

    @torch.no_grad()
    def _ensure_tool_header_absorbed(self) -> None:
        if self.enable_tools and self.tool_registry is not None and not self.tools_header_absorbed:
            hdr = self.tool_registry.render_header()
            if hdr:
                self._absorb_bytes(hdr.encode("utf-8", errors="strict"))
                self.flush_episodic()
            self.tools_header_absorbed = True

    @torch.no_grad()
    def inject_tool_step(
        self,
        call_str: str,
        *,
        stream_stdout: bool = False,
        ensure_header: Optional[bool] = None,
    ) -> tuple[bool, str]:
        """Execute a tool call via registry and inject exact bit-identical `\\x11C..\\x13\\n\\x12O..\\n\\x1fA\\n` bytes."""
        if self.tool_registry is None:
            raise RuntimeError("No tool_registry attached to O1ChatSession")
        do_hdr = (not self._in_assistant_turn) if ensure_header is None else bool(ensure_header)
        if do_hdr:
            self._ensure_tool_header_absorbed()
        call_b = TOOL_CALL_PREFIX + sanitize_raw_text(call_str).strip().encode("utf-8") + bytes([TOOL_SUSPEND_BYTE])
        self._absorb_bytes(call_b)
        ok, obs_str = self.tool_registry.execute_call_str(call_str)
        obs_b = format_tool_observation_after_suspend(obs_str)
        self._absorb_bytes(obs_b)
        self.flush_episodic()
        rec = {"call": call_str.strip(), "obs": obs_str, "ok": bool(ok)}
        self.last_tool_trace.append(rec)
        if stream_stdout:
            sys.stdout.write(f"\n  [Tool] {rec['call']} => {obs_str}\n")
            sys.stdout.flush()
        return ok, obs_str

    @torch.no_grad()
    def ask(
        self,
        user_text: str,
        *,
        max_new_bytes: int = 320,
        temperature: float = 0.65,
        top_p: float = 0.9,
        repetition_penalty: float = 1.08,
        stream_stdout: bool = False,
        enable_tools: Optional[bool] = None,
        max_tool_steps: Optional[int] = None,
        use_episodic_lookup: Optional[bool] = None,
    ) -> str:
        tools_active = (
            bool(self.enable_tools if enable_tools is None else enable_tools) and self.tool_registry is not None
        )
        lookup_active = (
            bool(self.enable_episodic_lookup if use_episodic_lookup is None else use_episodic_lookup)
            and self.episodic_archive is not None
        )
        eff_max_tools = int(self.max_tool_steps if max_tool_steps is None else max_tool_steps)
        self.last_tool_trace = []
        self.last_lookup_hits = []
        self.last_lookup_ms = 0.0

        if tools_active:
            self._ensure_tool_header_absorbed()

        rec_raw = bytearray()
        rec_msk = bytearray()
        if tools_active and self.turns == 0 and self.tool_registry is not None:
            hdr_b = self.tool_registry.render_header().encode("utf-8", errors="strict")
            rec_raw.extend(hdr_b)
            rec_msk.extend(b"\x00" * len(hdr_b))

        clean_u = sanitize_raw_text(user_text).strip()
        eff_u = clean_u
        if lookup_active and self.episodic_archive is not None and clean_u:
            hits, ms = self.episodic_archive.search(clean_u, top_k=self.episodic_lookup_top_k)
            self.last_lookup_hits = hits
            self.last_lookup_ms = ms
            if hits:
                eff_u = self.episodic_archive.format_grounded_user_prompt(clean_u, hits)
        u_bytes = eff_u.encode("utf-8", errors="ignore")
        turn_in = TURN_USER_PREFIX + u_bytes + b"\n" + TURN_ASST_PREFIX
        rec_raw.extend(turn_in)
        rec_msk.extend(b"\x00" * len(turn_in))

        peak_s, mean_s = (0.0, 0.0)
        if self.sleep_ring is not None and self.auto_capture_surprise:
            peak_s, mean_s = self._measure_turn_surprise(clean_u.encode("utf-8", errors="ignore"))
        self.last_turn_surprise = (peak_s, mean_s)
        self.last_turn_captured = False

        turn_start_bytes = self.total_bytes
        self._absorb_bytes(turn_in)
        self._in_assistant_turn = True

        out = bytearray()
        visible_out = bytearray()
        recent: list[int] = []
        pending_utf8 = bytearray()
        tool_steps = 0
        last_call_end = 0
        in_tool_call = False
        for _ in range(max_new_bytes):
            logits, self.state = self.model.step_streaming_predict(self.state)
            row = logits[0].float().clone()
            row[0x1E] = float("-inf")
            row[0x1F] = float("-inf")
            row[TOOL_OBS_BYTE] = float("-inf")
            if (not tools_active) or (tool_steps >= eff_max_tools):
                row[TOOL_CALL_BYTE] = float("-inf")
                row[TOOL_SUSPEND_BYTE] = float("-inf")
            if repetition_penalty > 1.0 and recent:
                for b_id in set(recent[-48:]):
                    if row[b_id] > 0:
                        row[b_id] /= repetition_penalty
                    else:
                        row[b_id] *= repetition_penalty

            if temperature <= 0.0:
                nxt = int(row.argmax().item())
            else:
                probs = torch.softmax(row / float(temperature), dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    keep = cdf - sorted_p <= top_p
                    filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                    filtered = filtered / filtered.sum().clamp_min(1e-8)
                    nxt = int(sorted_idx[torch.multinomial(filtered, 1)].item())
                else:
                    nxt = int(torch.multinomial(probs, 1).item())

            if nxt == TURN_EOT_BYTE:
                self._absorb_bytes(TURN_EOT_SUFFIX)
                rec_raw.extend(TURN_EOT_SUFFIX)
                rec_msk.extend(bytes([25]) * len(TURN_EOT_SUFFIX))
                break

            out.append(nxt)
            recent.append(nxt)
            _, self.state = self.model.step_streaming_absorb(
                torch.tensor([nxt], device=self.device, dtype=torch.long),
                self.state,
                think_steps=self.think_steps if self.model.cfg.has_loop_core else None,
                auto_ponder=self.auto_ponder,
                ponder_max_steps=self.ponder_max_steps,
            )
            self.total_bytes += 1

            if tools_active and nxt == TOOL_CALL_BYTE:
                in_tool_call = True
                pending_utf8.clear()
                rec_raw.append(nxt)
                rec_msk.append(25)
                continue

            if tools_active and nxt == TOOL_SUSPEND_BYTE and tool_steps < eff_max_tools:
                assert self.tool_registry is not None
                rec_raw.append(nxt)
                rec_msk.append(25)
                seg = bytes(out[last_call_end:])
                c_pos = seg.rfind(TOOL_CALL_PREFIX)
                if c_pos >= 0:
                    call_raw = seg[c_pos + len(TOOL_CALL_PREFIX) : -1]
                else:
                    c_alt = seg.rfind(bytes([TOOL_CALL_BYTE]))
                    call_raw = seg[c_alt + 1 : -1] if c_alt >= 0 else seg[:-1]
                call_str = call_raw.decode("utf-8", errors="replace").strip()
                ok, obs_str = self.tool_registry.execute_call_str(call_str)
                obs_b = format_tool_observation_after_suspend(obs_str)
                self._absorb_bytes(obs_b)
                self.flush_episodic()
                if obs_b.startswith(b"\n"):
                    rec_raw.append(0x0A)
                    rec_msk.append(25)
                    rec_raw.extend(obs_b[1:])
                    rec_msk.extend(b"\x00" * (len(obs_b) - 1))
                else:
                    rec_raw.extend(obs_b)
                    rec_msk.extend(b"\x00" * len(obs_b))
                self.last_tool_trace.append({"call": call_str, "obs": obs_str, "ok": bool(ok)})
                tool_steps += 1
                last_call_end = len(out)
                in_tool_call = False
                pending_utf8.clear()
                recent.clear()
                if stream_stdout:
                    sys.stdout.write(f"\n  [Tool #{tool_steps}] {call_str} => {obs_str}\nDCPA> ")
                    sys.stdout.flush()
                continue

            rec_raw.append(nxt)
            rec_msk.append(25 if in_tool_call else 10)
            if not in_tool_call:
                visible_out.append(nxt)
                if stream_stdout:
                    pending_utf8.append(nxt)
                    try:
                        chunk = pending_utf8.decode("utf-8")
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                        pending_utf8.clear()
                    except UnicodeDecodeError:
                        if len(pending_utf8) >= 4:
                            sys.stdout.write(pending_utf8.decode("utf-8", errors="replace"))
                            sys.stdout.flush()
                            pending_utf8.clear()
        else:
            self._absorb_bytes(TURN_EOT_SUFFIX)
            rec_raw.extend(TURN_EOT_SUFFIX)
            rec_msk.extend(bytes([25]) * len(TURN_EOT_SUFFIX))

        self._in_assistant_turn = False
        self.last_turn_raw_bytes = bytes(rec_raw)
        self.last_turn_loss_mask = bytes(rec_msk)

        if stream_stdout:
            if pending_utf8:
                sys.stdout.write(pending_utf8.decode("utf-8", errors="replace"))
            sys.stdout.write("\n")
            sys.stdout.flush()

        reply_text = visible_out.decode("utf-8", errors="replace") if tools_active else out.decode("utf-8", errors="replace")
        clean_reply = sanitize_raw_text(reply_text).strip()
        if self.episodic_archive is not None and clean_u:
            # Index declarative user facts/updates immediately; only index Q&A turns if the reply carries content
            if (not clean_u.endswith(("?", "？"))) or len(clean_reply) >= 8:
                self.episodic_archive.add_turn(clean_u, clean_reply, byte_offset=turn_start_bytes)
        if (
            self.sleep_ring is not None
            and self.auto_capture_surprise
            and peak_s >= self.surprise_capture_threshold
            and clean_u
        ):
            if clean_reply:
                self.sleep_ring.add_chat_turn(
                    clean_u,
                    clean_reply,
                    peak_surprise=peak_s,
                    mean_surprise=mean_s,
                    pinned=False,
                    source="chat_surprise",
                )
            else:
                self.sleep_ring.add_fact(
                    clean_u,
                    pinned=False,
                    peak_surprise=peak_s,
                    source="chat_surprise",
                )
            self.last_turn_captured = True

        self.turns += 1
        return reply_text


def run_demo(
    session: O1ChatSession,
    *,
    max_new_bytes: int = 240,
    temperature: float = 0.6,
    top_p: float = 0.9,
) -> None:
    """Multi-turn O(1) memory, overwrite-correction, and deep-thinking smoke demo."""
    prompts = [
        "Remember this project codename: PROJECT-ZEBRA-9472. Confirm you saved it.",
        "Update: actually the project codename has changed to PROJECT-FALCON-5183. Forget the old one.",
        "Write a concise Python function `is_prime(n)` that returns True iff n is prime.",
        "What is the current project codename I gave you after the update?",
    ]
    print(
        f"=== DCPA v6 O(1) Streaming Chat Demo (R={session.think_steps}, auto_ponder={session.auto_ponder}, "
        f"state={session.state_kb():.1f} KB) ===",
        flush=True,
    )
    for idx, q in enumerate(prompts, start=1):
        print(f"\n[Turn {idx}] User: {q}", flush=True)
        print("[Asst]: ", end="", flush=True)
        session.ask(q, max_new_bytes=max_new_bytes, temperature=temperature, top_p=top_p, stream_stdout=True)
        print(f"  (bytes_seen={session.total_bytes:,} | O(1) state={session.state_kb():.1f} KB)", flush=True)


def run_sleep_demo(
    session: O1ChatSession,
    *,
    steps: int = 50,
    max_new_bytes: int = 160,
    temperature: float = 0.3,
) -> SleepConsolidationReport:
    """End-to-end Milestone 2 demo: Awake teaching -> Offline Sleep -> Cleared Bank -> Hot-Mounted Recall."""
    print("=== DCPA v6 Milestone 2 Offline Sleep Consolidation Demo ===", flush=True)
    session.remember_fact(
        "The production gateway port is 9443 and the active project codename is PROJECT-FALCON-5183.",
        cue_question="What is the production gateway port and active project codename?",
    )
    session.remember_fact(
        "My preferred unit test command is pytest -v tests/test_v6_sleep_plugin.py.",
        cue_question="What is my preferred unit test command?",
    )
    print(f"[Awake] Pinned 2 teachings into SleepReplayRing: {session.sleep_ring.stats()}", flush=True)
    _, report = session.consolidate_sleep(steps=steps, reset_stream_after=True)
    print(
        f"[Sleep Done] pack={report.pack_id} | target_bpb: {report.target_bpb_before:.4f} -> "
        f"{report.target_bpb_after:.4f} (gain={report.bpb_gain:+.4f}) | "
        f"anchor_drift={report.anchor_max_logit_drift:.3e} | zero_drift={report.passed_zero_drift} | "
        f"active_layers={report.active_layers}/{report.n_unique_layers}",
        flush=True,
    )
    print(
        f"[Morning Fresh State] EpisodicSlotBank cleared (bytes_seen={session.total_bytes}) | "
        f"mounted_plugins={session.model.list_mounted_plugins()}",
        flush=True,
    )
    print("[Morning Query] User: What is the production gateway port and active project codename?", flush=True)
    print("[Asst]: ", end="", flush=True)
    session.ask(
        "What is the production gateway port and active project codename?",
        max_new_bytes=max_new_bytes,
        temperature=temperature,
        stream_stdout=True,
    )
    return report


def run_agent_demo(
    session: O1ChatSession,
    *,
    workspace_root: Optional[str | Path] = None,
    max_new_bytes: int = 320,
    temperature: float = 0.4,
) -> dict[str, Any]:
    """Demonstrate native O(1) Agent capabilities: sandbox tool execution + 1-ms state snapshot & rollback."""
    if session.tool_registry is None:
        session.set_tool_registry(build_default_tool_registry(workspace_root=workspace_root), enable=True)
    else:
        session.enable_tools = True

    print(
        f"=== DCPA v6 O(1) Agent Runtime Demo (tools={len(session.tool_registry.list_tools())}, "
        f"state={session.state_kb():.1f} KB) ===",
        flush=True,
    )
    snap_info = session.snapshot_state("pre_branch")
    print(f"[Snapshot] Saved '{snap_info['name']}' ({snap_info['state_kb']:.1f} KB O(1) brain state)", flush=True)

    ok_calc, obs_calc = session.inject_tool_step("calc(expr='(128 * 48) + 256')", stream_stdout=True)
    bytes_after_branch = session.total_bytes
    restored = session.restore_state("pre_branch")
    print(
        f"[Rollback] Restored 'pre_branch'={restored} | bytes_seen: {bytes_after_branch} -> {session.total_bytes} "
        f"(state={session.state_kb():.1f} KB)",
        flush=True,
    )

    prompt = "Use calc to compute (42 * 19) + 17 and report the exact number."
    print(f"[Agent Prompt] User: {prompt}", flush=True)
    print("[Asst]: ", end="", flush=True)
    reply = session.ask(prompt, max_new_bytes=max_new_bytes, temperature=temperature, stream_stdout=True)
    return {
        "snapshot_kb": snap_info["state_kb"],
        "sandbox_calc_ok": ok_calc,
        "sandbox_calc_obs": obs_calc,
        "rollback_ok": restored,
        "tool_trace": list(session.last_tool_trace),
        "reply_preview": reply[:160],
    }


__all__ = [
    "load_v6_model",
    "O1ChatSession",
    "AgentToolRegistry",
    "ZeroVramEpisodicArchive",
    "EpisodicArchiveHit",
    "build_default_tool_registry",
    "run_demo",
    "run_sleep_demo",
    "run_agent_demo",
]
