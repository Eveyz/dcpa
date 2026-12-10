#!/usr/bin/env python3
"""Interactive Local Terminal for DCPA × Qwen3.5 / Qwen4 Zero-Drift Grafting (Apple M3 Pro MPS / CUDA / CPU).

Auto-fetches ONLY the lightweight finished plugins from your Hugging Face repo (e.g. `zniverse/dcpa`)
plus the frozen base model (`Qwen/Qwen3.5-4B`, ~8.5 GB BF16, fits comfortably on Mac M3 Pro 18 GB),
and gives you live hot-mount / hot-unmount, O(1) 0-VRAM Sidecar document ingestion, and real-time
Surprise Heartbeat + Plugin Attribution telemetry.

Quickstart on Apple Silicon Mac (M3 Pro 18GB+):
    dcpa-train-py/.venv/bin/pip install -U transformers accelerate safetensors huggingface_hub
    dcpa-train-py/.venv/bin/python scripts/chat_qwen4_graft.py --hf-repo zniverse/dcpa
"""

from __future__ import annotations

import argparse
import gc
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional

if platform.system() == "Darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.qwen4_graft import (
    DCPA_Qwen4_GraftWrapper,
    GlassBoxSession,
    Qwen4PluginPack,
    Qwen4SleepReplayRing,
    consolidate_qwen4_sleep_ring,
    format_qwen4_chat_prompt,
    load_hf_qwen4_model,
    load_qwen4_plugin_safetensors,
    render_glassbox_html,
)


def _select_device_and_dtype(device_arg: str, dtype_arg: str) -> tuple[str, torch.dtype]:
    dev = str(device_arg).strip().lower()
    if dev == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"

    dt = str(dtype_arg).strip().lower()
    if dt == "bf16":
        td = torch.bfloat16
    elif dt == "fp16":
        td = torch.float16
    elif dt == "fp32":
        td = torch.float32
    else:
        # Auto dtype: BF16 on CUDA & Apple Silicon MPS (native M3 BF16!), FP32 on CPU
        td = torch.bfloat16 if dev in ("cuda", "mps") else torch.float32
    return dev, td


def _sync_artifacts_from_hf(
    hf_repo: str,
    model_slug: str,
    local_dir: Path,
    *,
    hf_token: Optional[str] = None,
    include_episodic: bool = True,
) -> tuple[list[Path], Optional[Path]]:
    """Download ONLY lightweight finished `.safetensors` plugins/episodic bank (skips heavy `.ckpt.pt`)."""
    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    token = hf_token or os.environ.get("HF_TOKEN") or None

    wanted_plugins = [
        f"plugins/{model_slug}/medical_expert.dcpa_expert.safetensors",
        f"plugins/{model_slug}/personal_sleep.dcpa_expert.safetensors",
    ]
    plugin_paths: list[Path] = []
    for rel in wanted_plugins:
        try:
            p = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=rel,
                    local_dir=str(local_dir),
                    token=token,
                )
            )
            plugin_paths.append(p)
            sz_mb = p.stat().st_size / (1024 * 1024)
            print(f"[HF Sync] Ready plugin: {p.name} ({sz_mb:.1f} MB)", flush=True)
        except Exception as e:
            print(f"[HF Sync] Skipped {rel} ({type(e).__name__}: {e})", flush=True)

    ep_path: Optional[Path] = None
    if include_episodic:
        rel_ep = f"runs/{model_slug}/episodic_bank.safetensors"
        try:
            ep_path = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=rel_ep,
                    local_dir=str(local_dir),
                    token=token,
                )
            )
            sz_mb = ep_path.stat().st_size / (1024 * 1024)
            print(f"[HF Sync] Ready episodic bank: {ep_path.name} ({sz_mb:.1f} MB)", flush=True)
        except Exception:
            ep_path = None
    return plugin_paths, ep_path


def _current_mem_summary(device: str) -> str:
    if device == "cuda" and torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024**3
        resv = torch.cuda.memory_reserved() / 1024**3
        return f"CUDA allocated={alloc:.2f} GB (reserved={resv:.2f} GB)"
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        alloc = torch.mps.current_allocated_memory() / 1024**3
        driver = torch.mps.driver_allocated_memory() / 1024**3 if hasattr(torch.mps, "driver_allocated_memory") else 0.0
        return f"MPS allocated={alloc:.2f} GB (driver={driver:.2f} GB)"
    try:
        import resource

        rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3 if platform.system() == "Darwin" else 1024**2)
        return f"CPU max_rss={rss_gb:.2f} GB"
    except Exception:
        return "n/a"


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive Local Chat for DCPA × Qwen3.5 / Qwen4 Grafting")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-4B", help="Base HF model ID or local path")
    ap.add_argument("--hf-repo", type=str, default=None, help="Optional HF repo to auto-fetch plugins from (e.g. zniverse/dcpa)")
    ap.add_argument("--hf-token", type=str, default=None, help="Optional HF token for private repos (defaults to $HF_TOKEN)")
    ap.add_argument("--artifacts-dir", type=str, default=str(_REPO_ROOT / "local_qwen4_artifacts"), help="Local cache dir for fetched plugins")
    ap.add_argument("--plugin", action="append", default=[], help="Local .dcpa_expert.safetensors path(s) to load (repeatable)")
    ap.add_argument("--episodic-ckpt", type=str, default=None, help="Optional local episodic_bank.safetensors path")
    ap.add_argument("--load-episodic", action="store_true", help="Also load neural episodic_bank.safetensors (0-VRAM Sidecar is always active)")
    ap.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    ap.add_argument("--swa-window-cap", type=int, default=2048, help="Strict O(1) QSA KV cache window cap")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3.5 <think> reasoning traces")
    ap.add_argument("--legacy-prompt", action="store_true", help="Force legacy 'User: ...\\nAssistant: ' framing")
    ap.add_argument("--html-out", type=str, default=None, help="Optional HTML file path to save the last Glass-Box card")
    ap.add_argument("--prompt", type=str, default=None, help="Run a single non-interactive prompt and exit")
    args = ap.parse_args()

    dev, td = _select_device_and_dtype(args.device, args.dtype)
    model_slug = Path(args.model_id).name if Path(args.model_id).exists() else args.model_id.split("/")[-1]
    print(f"=== DCPA × {model_slug} Local Glass-Box Terminal ===", flush=True)
    print(f"Device: {dev} | Dtype: {td} | O(1) SWA cap: {args.swa_window_cap}", flush=True)

    plugin_paths: list[Path] = [Path(p) for p in args.plugin if Path(p).is_file()]
    ep_path: Optional[Path] = Path(args.episodic_ckpt) if (args.episodic_ckpt and Path(args.episodic_ckpt).is_file()) else None

    if args.hf_repo:
        fetched_plugs, fetched_ep = _sync_artifacts_from_hf(
            args.hf_repo,
            model_slug,
            Path(args.artifacts_dir),
            hf_token=args.hf_token,
            include_episodic=bool(args.load_episodic and ep_path is None),
        )
        for fp in fetched_plugs:
            if fp not in plugin_paths:
                plugin_paths.append(fp)
        if args.load_episodic and ep_path is None and fetched_ep is not None:
            ep_path = fetched_ep

    # Load frozen base model cleanly on MPS / CUDA / CPU
    dev_map: Any = {"": "mps"} if dev == "mps" else ("auto" if dev == "cuda" else "cpu")
    print(f"[Load] Loading base model {args.model_id} onto {dev} ({td})...", flush=True)
    t0 = time.time()
    hf_model, tok = load_hf_qwen4_model(
        args.model_id,
        device_map=dev_map,
        torch_dtype=td,
        fp8_autograd_bridge=False,
        offload_ple_to_cpu="never" if dev != "cuda" else "auto",
        recompress_fp8_on_sm80="never" if dev != "cuda" else "auto",
    )
    print(f"[Load] Base model ready in {time.time() - t0:.1f}s | {_current_mem_summary(dev)}", flush=True)

    wrapper = DCPA_Qwen4_GraftWrapper(
        hf_model,
        model_id=args.model_id,
        plugin_layers="back_half",
        enable_episodic=bool(ep_path is not None and ep_path.is_file()),
        swa_window_cap=int(args.swa_window_cap) if args.swa_window_cap > 0 else None,
    )
    if ep_path is not None and ep_path.is_file():
        wrapper.load_episodic_bank(ep_path)
        print(f"[Episodic] Loaded neural EpisodicSlotBank: {ep_path.name}", flush=True)

    # Load all discovered plugins into a hot-swap registry and mount them
    available_packs: dict[str, tuple[Qwen4PluginPack, dict[str, str]]] = {}
    for pp in plugin_paths:
        pack, meta = load_qwen4_plugin_safetensors(pp, expected_info=wrapper.info)
        available_packs[pack.pack_id] = (pack, meta)
        wrapper.mount_plugin(pack)
        pfmt = meta.get("prompt_format", "legacy_user_assistant")
        print(f"[Plugin] Hot-mounted '{pack.pack_id}' ({pp.name}, prompt_format={pfmt})", flush=True)

    ring_path = Path(args.artifacts_dir) / f"sleep_replay_ring_{model_slug}.jsonl"
    sleep_ring = Qwen4SleepReplayRing(ring_path)
    session = GlassBoxSession(wrapper, tok, enable_sidecar_recall=True, sleep_ring=sleep_ring, auto_capture_sleep=True)
    _, native_fmt = format_qwen4_chat_prompt(tok, "probe", enable_thinking=args.enable_thinking)
    print(f"[Ready] Prompt template: {native_fmt} | 0-VRAM Sidecar: ON | SleepRing: {sleep_ring.stats()} | {_current_mem_summary(dev)}", flush=True)

    enable_thinking = bool(args.enable_thinking)
    force_legacy = bool(args.legacy_prompt)
    use_bf16 = bool(dev == "cuda" and td == torch.bfloat16)

    def _run_turn(user_text: str) -> None:
        t_gen = time.perf_counter()
        resp, events = session.generate_with_glassbox(
            user_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            use_bf16=use_bf16,
            apply_chat_template=True,
            enable_thinking=enable_thinking,
            force_legacy_prompt=force_legacy,
            verify_episodic_causality=False,
        )
        dt = max(time.perf_counter() - t_gen, 1e-6)
        tok_s = len(events) / dt

        print(f"\nAssistant> {resp}\n", flush=True)
        meta = session.last_generation_meta
        if events:
            max_bpm = max(e.heartbeat_bpm for e in events)
            avg_bpm = sum(e.heartbeat_bpm for e in events) / len(events)
            peak_z = max(e.surprise_z for e in events)
            plug_peaks: dict[str, float] = {}
            for e in events:
                for pid, val in e.plugin_activations.items():
                    plug_peaks[pid] = max(plug_peaks.get(pid, 0.0), float(val))
            plug_s = " | ".join(f"{k}={v:.3f}" for k, v in plug_peaks.items()) or "none"
            print(
                f"  [Glass-Box] ♥ peak={max_bpm:.0f} BPM (avg {avg_bpm:.0f}, {peak_z:+.1f}σ) | "
                f"{len(events)} tok ({tok_s:.1f} tok/s) | plugins: {plug_s}",
                flush=True,
            )
        else:
            print(f"  [Glass-Box] (empty output) meta={meta}", flush=True)

        if meta.get("sidecar_hits"):
            hits = meta["sidecar_hits"]
            print(
                f"  [0-VRAM Sidecar] {len(hits)} hits in {meta.get('sidecar_lookup_ms', 0.0):.2f} ms (0 B GPU VRAM): "
                + " | ".join(f"[{i+1}] {h['source']}(t#{h['turn_id']})" for i, h in enumerate(hits)),
                flush=True,
            )
        if meta.get("sleep_captured"):
            print(f"  [Awake Capture] 🌙 Auto-queued into SleepReplayRing ({meta['sleep_captured']})", flush=True)

        if args.html_out:
            html_doc = render_glassbox_html(
                user_text,
                resp,
                events,
                title=f"DCPA × {model_slug} Local Glass-Box",
                diagnostic=meta,
            )
            Path(args.html_out).write_text(html_doc, encoding="utf-8")

    if args.prompt:
        _run_turn(args.prompt)
        return

    print(
        "\nCommands: /plugins | /mount <id> | /unmount <id> | /ingest <text or @file> | "
        "/pin | /ring | /sleep | /reset | /mem | /think | /legacy | /quit\n"
        "Tip: Type 'Question => Answer' directly to teach a fact into SleepReplayRing.\n",
        flush=True,
    )
    while True:
        try:
            raw = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not raw:
            continue
        if raw in ("/quit", "/exit", "exit", "quit"):
            break
        if raw == "/plugins":
            mounted = set(wrapper.list_mounted_plugins())
            if not available_packs:
                print("  No plugins loaded. Pass --hf-repo zniverse/dcpa or --plugin <path>.", flush=True)
            for pid, (_, pmeta) in available_packs.items():
                st = "MOUNTED" if pid in mounted else "unmounted"
                print(f"  - {pid}: {st} (prompt_format={pmeta.get('prompt_format', 'legacy_user_assistant')})", flush=True)
            continue
        if raw.startswith("/mount "):
            pid = raw.split(" ", 1)[1].strip()
            if pid in available_packs:
                wrapper.mount_plugin(available_packs[pid][0])
                print(f"  [Hot-Mount] Mounted '{pid}' (0 ms)", flush=True)
            else:
                print(f"  Unknown plugin '{pid}'. Available: {list(available_packs.keys())}", flush=True)
            continue
        if raw.startswith("/unmount "):
            pid = raw.split(" ", 1)[1].strip()
            ok = wrapper.unmount_plugin(pid)
            print(f"  [Hot-Unmount] '{pid}': {'removed' if ok else 'not mounted'}", flush=True)
            continue
        if raw.startswith("/ingest "):
            arg = raw.split(" ", 1)[1].strip()
            if arg.startswith("@"):
                fp = Path(arg[1:]).expanduser()
                if not fp.is_file():
                    print(f"  File not found: {fp}", flush=True)
                    continue
                txt = fp.read_text(encoding="utf-8", errors="replace")
                src = fp.name
            else:
                txt = arg
                src = f"user_note_{int(time.time()) % 10000}"
            info = session.ingest_reference(txt, source_label=src)
            print(f"  [Ingest] source={src} | {info} | {_current_mem_summary(dev)}", flush=True)
            continue
        if raw == "/reset":
            session.reset_episodic_memory()
            gc.collect()
            if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            elif dev == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"  [Reset] Cleared O(1) episodic memory & Sidecar. Mounted plugins stay active! ({_current_mem_summary(dev)})", flush=True)
            continue
        if raw == "/mem":
            arch_s = session.archive.stats() if session.archive is not None else {}
            print(f"  [Mem] {_current_mem_summary(dev)} | tokens_ingested={session.total_tokens_seen:,} | sidecar={arch_s}", flush=True)
            continue
        if raw == "/think":
            enable_thinking = not enable_thinking
            print(f"  [Mode] enable_thinking={enable_thinking}", flush=True)
            continue
        if raw == "/legacy":
            force_legacy = not force_legacy
            print(f"  [Mode] force_legacy_prompt={force_legacy}", flush=True)
            continue
        if raw == "/pin":
            ep = session.pin_last_turn_to_sleep()
            print(f"  [SleepRing] Pinned: {ep.prompt[:80]} => {ep.response[:100]}" if ep else "  [SleepRing] Nothing to pin yet.", flush=True)
            continue
        if raw == "/ring":
            print(f"  [SleepRing] {sleep_ring.stats()}", flush=True)
            for idx, ep in enumerate(sleep_ring.episodes, start=1):
                st = f"night#{ep.night_id}" if ep.consolidated else "pending"
                print(f"    {idx}. [{st} | {ep.reason}] Q: {ep.prompt[:80]} => A: {ep.response[:100]}", flush=True)
            continue
        if raw == "/sleep":
            if not sleep_ring.episodes:
                print("  [Sleep] SleepReplayRing is empty. Chat/ingest or type 'Q => A' first.", flush=True)
                continue
            out_sleep = Path(args.artifacts_dir) / "plugins" / model_slug / "personal_sleep.dcpa_expert.safetensors"
            print(f"  [Sleep] Consolidating {len(sleep_ring.episodes)} episodes into {out_sleep}...", flush=True)
            new_pack, rep = consolidate_qwen4_sleep_ring(
                session,
                pack_id="personal_sleep",
                out_plugin=out_sleep,
                anchor_batches_limit=24,
                steps=45,
                polish_steps=15,
                hidden_dim=128,
                lr=1.2e-3,
                safety_margin=0.04,
                clear_short_term_memory=True,
                use_bf16=use_bf16,
            )
            if new_pack is not None and rep.get("passed_zero_drift"):
                available_packs["personal_sleep"] = (new_pack, {"prompt_format": rep.get("prompt_format", "chatml_no_think")})
                force_legacy = False
                print(
                    f"  [Sleep] ☀️ Done! Night {rep.get('nights_completed')} | "
                    f"nll={rep['train_nll_before']:.3f}->{rep['train_nll_after']:.3f} | "
                    f"drift={rep['anchor_max_logit_drift']:.1e} | short-term memory cleared!",
                    flush=True,
                )
            else:
                print(f"  [Sleep] Gate 5 rejected: {rep}", flush=True)
            continue
        if "=>" in raw:
            p_t, a_t = raw.split("=>", 1)
            ep = session.add_sleep_fact(p_t.strip(), a_t.strip(), pinned=True)
            if ep is not None:
                print(f"  [SleepRing] Taught: {ep.prompt} => {ep.response} (run /sleep to consolidate)", flush=True)
            continue

        _run_turn(raw)


if __name__ == "__main__":
    main()
