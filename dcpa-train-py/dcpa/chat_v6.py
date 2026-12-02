"""True O(1)-state multi-turn streaming chat runtime for DCPA v6 (Loop Hybrid + EpisodicSlotBank)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch

from dcpa import DCPAModelV6, DCPAV6Config, DCPAV6StreamState
from utils.chat_protocol import (
    TURN_ASST_PREFIX,
    TURN_EOT_BYTE,
    TURN_EOT_SUFFIX,
    TURN_USER_PREFIX,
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
    """Persistent O(1)-memory multi-turn streaming dialogue wrapper with test-time thinking controls."""

    def __init__(
        self,
        model: DCPAModelV6,
        *,
        think_steps: Optional[int] = None,
        auto_ponder: bool = False,
        ponder_max_steps: int = 8,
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

    def reset(self) -> None:
        self.state = self.model.init_stream_state(
            batch_size=1, device=self.device, think_steps=self.think_steps if self.model.cfg.has_loop_core else None
        )
        self.turns = 0
        self.total_bytes = 0

    def state_kb(self) -> float:
        return self.state.state_bytes() / 1024.0

    def flush_episodic(self) -> None:
        """Commit any buffered episodic candidates immediately (useful between interactive turns)."""
        if self.model.episodic_bank is not None and self.state.episodic_state is not None:
            self.state.episodic_state = self.model.episodic_bank.flush_staging_buffer(self.state.episodic_state)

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
    def ask(
        self,
        user_text: str,
        *,
        max_new_bytes: int = 320,
        temperature: float = 0.65,
        top_p: float = 0.9,
        repetition_penalty: float = 1.08,
        stream_stdout: bool = False,
    ) -> str:
        clean_u = sanitize_raw_text(user_text).strip()
        turn_in = TURN_USER_PREFIX + clean_u.encode("utf-8", errors="ignore") + b"\n" + TURN_ASST_PREFIX
        self._absorb_bytes(turn_in)

        out = bytearray()
        recent: list[int] = []
        pending_utf8 = bytearray()
        for _ in range(max_new_bytes):
            logits, self.state = self.model.step_streaming_predict(self.state)
            row = logits[0].float().clone()
            row[0x1E] = float("-inf")
            row[0x1F] = float("-inf")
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

        if stream_stdout:
            if pending_utf8:
                sys.stdout.write(pending_utf8.decode("utf-8", errors="replace"))
            sys.stdout.write("\n")
            sys.stdout.flush()

        self.turns += 1
        return out.decode("utf-8", errors="replace")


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


__all__ = ["load_v6_model", "O1ChatSession", "run_demo"]
