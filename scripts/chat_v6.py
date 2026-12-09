#!/usr/bin/env python3
"""True O(1)-state multi-turn streaming chat CLI for DCPA v6 (Loop Hybrid + EpisodicSlotBank + Milestone 2 Sleep).

Usage:
    python scripts/chat_v6.py --ckpt artifacts/v6_200m/ckpt_latest.pt --think-steps 4
    python scripts/chat_v6.py --ckpt artifacts/v6_200m/ckpt_latest.pt \\
        --plugin plugins/personal_sleep.dcpa_expert.safetensors \\
        --sleep-ring plugins/sleep_ring --think-steps 4 --auto-ponder
    python scripts/chat_v6.py --ckpt artifacts/v6_200m/ckpt_latest.pt --demo-sleep
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.agent_tools_v6 import build_default_tool_registry
from dcpa.chat_v6 import O1ChatSession, load_v6_model, run_agent_demo, run_demo, run_sleep_demo
from dcpa.visualize_surprise import render_surprise_ansi
from utils.device import get_device


def main() -> None:
    ap = argparse.ArgumentParser(description="O(1)-state multi-turn streaming chat + Milestone 2 Sleep for DCPA v6")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to ckpt_*.pt or weights_*_fp16.safetensors")
    ap.add_argument("--config-json", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--think-steps", type=int, default=None, help="Base loop depth R (e.g. 1=Fast, 4=Deep)")
    ap.add_argument("--auto-ponder", action="store_true", help="Enable convergence-gated read-only extra thinking loops")
    ap.add_argument("--ponder-max-steps", type=int, default=8)
    ap.add_argument("--max-new-bytes", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--plugin", action="append", default=[], help="Hot-mount .dcpa_expert.safetensors (repeatable)")
    ap.add_argument("--sleep-ring", type=str, default=None, help="Directory for persistent awake SleepReplayRing")
    ap.add_argument("--sleep-plugin-out", type=str, default=None, help="Output path for /sleep personal plugin")
    ap.add_argument(
        "--surprise-capture-threshold",
        type=float,
        default=1.15,
        help="Peak patch z-surprise threshold for auto-capturing awake turns into SleepReplayRing",
    )
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--demo-sleep", action="store_true", help="Run end-to-end Milestone 2 sleep consolidation demo")
    ap.add_argument("--demo-agent", action="store_true", help="Run O(1) Agent tool + snapshot/rollback demo")
    ap.add_argument("--tools", action="store_true", help="Enable sandboxed binary tool-calling loop (\\x11C..\\x13)")
    ap.add_argument(
        "--episodic-lookup",
        action="store_true",
        help="Enable 0-VRAM SQLite-FTS5 external episodic lookup archive for million-byte lossless recall",
    )
    ap.add_argument("--episodic-db", type=str, default=None, help="Optional persistent SQLite file for --episodic-lookup")
    ap.add_argument("--workspace-root", type=str, default=".", help="Workspace directory jail for file tools")
    ap.add_argument("--allow-writes", action="store_true", help="Allow write_patch tool inside workspace-root")
    ap.add_argument("--max-tool-steps", type=int, default=8, help="Max tool calls per user turn")
    ap.add_argument("--sleep-steps", type=int, default=50, help="Default optimization steps for /sleep & --demo-sleep")
    ap.add_argument("--show-surprise", action="store_true")
    args = ap.parse_args()

    dev = get_device(args.device)
    model, step = load_v6_model(args.ckpt, config_json=args.config_json, device=dev)
    tool_reg = build_default_tool_registry(
        workspace_root=args.workspace_root,
        allow_writes=bool(args.allow_writes),
    )
    session = O1ChatSession(
        model,
        think_steps=args.think_steps,
        auto_ponder=args.auto_ponder,
        ponder_max_steps=args.ponder_max_steps,
        sleep_ring_dir=args.sleep_ring,
        sleep_plugin_out=args.sleep_plugin_out,
        surprise_capture_threshold=args.surprise_capture_threshold,
        tool_registry=tool_reg,
        enable_tools=bool(args.tools or args.demo_agent),
        max_tool_steps=int(args.max_tool_steps),
        enable_episodic_lookup=bool(args.episodic_lookup or args.episodic_db),
        episodic_archive_path=args.episodic_db,
    )
    if session.enable_episodic_lookup:
        session.attach_episodic_lookup_tool()

    for plug_path in args.plugin:
        pack, _ = session.mount_plugin(plug_path)
        print(
            f"[Plugin Mounted] {pack.pack_id} from {plug_path} "
            f"(params={pack.num_parameters():,}, tau_min={float(pack.tau.min().item()):.3f})",
            flush=True,
        )

    p = model.count_parameters()
    print(
        f"[DCPA v6 Chat] ckpt={args.ckpt} (step={step}) | device={dev} | params={p['trainable_total']:,} | "
        f"R={session.think_steps} | auto_ponder={session.auto_ponder} | O(1) state={session.state_kb():.1f} KB | "
        f"episodic_lookup={'ON' if session.enable_episodic_lookup else 'OFF'} | plugins={model.list_mounted_plugins()}",
        flush=True,
    )

    if args.demo:
        run_demo(session, max_new_bytes=args.max_new_bytes, temperature=args.temperature, top_p=args.top_p)
        return
    if args.demo_sleep:
        run_sleep_demo(session, steps=args.sleep_steps, max_new_bytes=min(args.max_new_bytes, 160))
        return
    if args.demo_agent:
        run_agent_demo(session, workspace_root=args.workspace_root, max_new_bytes=args.max_new_bytes)
        return

    show_surp = bool(args.show_surprise)
    print(
        "Commands: /think <R> | /ponder | /tools | /snap [name] | /rollback [name] | /snaps | /flush | /reset | /state | "
        "/surprise | /remember <fact> | /teach <q> => <a> | /ring | /sleep [steps] | /plugins | /mount <path> | /unmount <id> | /quit\n"
    )
    while True:
        try:
            u = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not u:
            continue
        if u in ("/quit", "/exit"):
            break
        if u.startswith("/think "):
            try:
                new_r = max(1, int(u.split()[1]))
                session.think_steps = new_r
                print(f"[Think] Base loop depth set to R={new_r}")
            except Exception:
                print("Usage: /think <positive_int>")
            continue
        if u == "/ponder":
            session.auto_ponder = not session.auto_ponder
            print(f"[Ponder] Read-only auto-ponder={'ON' if session.auto_ponder else 'OFF'} (max={session.ponder_max_steps})")
            continue
        if u == "/tools":
            session.enable_tools = not session.enable_tools
            t_list = session.tool_registry.list_tools() if session.tool_registry is not None else []
            print(f"[Tools] Agent tool-calling={'ON' if session.enable_tools else 'OFF'} | available={t_list}")
            continue
        if u == "/snap" or u.startswith("/snap "):
            s_name = u[len("/snap") :].strip() or "default"
            info = session.snapshot_state(s_name)
            print(
                f"[Snapshot] Saved '{info['name']}' (turns={info['turns']}, bytes={info['total_bytes']:,}, "
                f"O(1) state={info['state_kb']:.1f} KB)"
            )
            continue
        if u == "/rollback" or u.startswith("/rollback "):
            s_name = u[len("/rollback") :].strip() or "default"
            if session.restore_state(s_name):
                print(
                    f"[Rollback] Restored '{s_name}' (turns={session.turns}, bytes={session.total_bytes:,}, "
                    f"O(1) state={session.state_kb():.1f} KB)"
                )
            else:
                print(f"[Rollback] Snapshot '{s_name}' not found. Available: {[s['name'] for s in session.list_snapshots()]}")
            continue
        if u == "/snaps":
            snaps = session.list_snapshots()
            print(f"[Snapshots] {snaps if snaps else 'None saved.'}")
            continue
        if u == "/flush":
            session.flush_episodic()
            print("[Episodic] Committed staging buffer to episodic slots.")
            continue
        if u == "/reset":
            session.reset()
            print(f"[Reset] O(1) state cleared ({session.state_kb():.1f} KB). Mounted plugins stay active!")
            continue
        if u == "/state":
            ring_s = session.sleep_ring.stats() if session.sleep_ring is not None else {}
            print(
                f"[State] turns={session.turns} | bytes_seen={session.total_bytes} | "
                f"R={session.think_steps} | auto_ponder={session.auto_ponder} | "
                f"O(1) state={session.state_kb():.1f} KB | plugins={model.list_mounted_plugins()} | "
                f"ring={ring_s.get('count', 0)} eps ({ring_s.get('unconsolidated', 0)} new)"
            )
            continue
        if u == "/surprise":
            show_surp = not show_surp
            print(f"[Surprise] ANSI heatmap={'ON' if show_surp else 'OFF'}")
            continue
        if u.startswith("/remember "):
            fact = u[len("/remember ") :].strip()
            if not fact:
                print("Usage: /remember <personal fact or rule>")
                continue
            ep = session.remember_fact(fact)
            print(f"[Remember] Pinned episode {ep.episode_id} ({ep.num_bytes()} B) to awake ring & O(1) EpisodicBank.")
            continue
        if u.startswith("/teach "):
            body = u[len("/teach ") :].strip()
            if "=>" not in body:
                print("Usage: /teach <question> => <answer>")
                continue
            q_txt, a_txt = body.split("=>", 1)
            if not q_txt.strip() or not a_txt.strip():
                print("Usage: /teach <question> => <answer>")
                continue
            ep = session.remember_fact(a_txt.strip(), cue_question=q_txt.strip())
            print(f"[Teach] Pinned Q&A {ep.episode_id} ({ep.num_bytes()} B) to awake ring & O(1) EpisodicBank.")
            continue
        if u == "/ring":
            assert session.sleep_ring is not None
            st = session.sleep_ring.stats()
            print(
                f"[SleepRing] episodes={st['count']} (new={st['unconsolidated']}, consolidated={st['consolidated']}, "
                f"pinned={st['pinned']}) | bytes={st['total_bytes']:,}/{st['max_bytes']:,} | "
                f"peak_surp={st['peak_surprise']:.2f} | dir={st['ring_dir']}"
            )
            for ep in session.sleep_ring.episodes[-8:]:
                tag = "PIN" if ep.pinned else f"s={ep.peak_surprise:.2f}"
                preview = ep.text.replace("\n", " / ")[:90]
                print(f"  - {ep.episode_id} [{tag}, nights={ep.consolidated_nights}] {preview}")
            continue
        if u == "/sleep" or u.startswith("/sleep "):
            parts = u.split()
            sleep_steps = int(args.sleep_steps)
            if len(parts) >= 2:
                try:
                    sleep_steps = max(5, int(parts[1]))
                except Exception:
                    print("Usage: /sleep [steps]")
                    continue
            try:
                print(f"[Sleep] Consolidating awake ring into compacted Additive Dead-Zone plugin ({sleep_steps} steps)...", flush=True)
                _, rep = session.consolidate_sleep(steps=sleep_steps, reset_stream_after=False)
                print(
                    f"[Sleep Report] pack={rep.pack_id} | target_bpb: {rep.target_bpb_before:.4f} -> "
                    f"{rep.target_bpb_after:.4f} (gain={rep.bpb_gain:+.4f}) | "
                    f"anchor_drift={rep.anchor_max_logit_drift:.3e} | zero_drift={rep.passed_zero_drift} | "
                    f"active_layers={rep.active_layers}/{rep.n_unique_layers} | "
                    f"saved={session.sleep_plugin_out}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[Sleep Error] {exc}")
            continue
        if u == "/plugins":
            summaries = model.get_mounted_plugin_summary()
            if not summaries:
                print("[Plugins] None mounted.")
            else:
                for s in summaries:
                    print(
                        f"  - {s['pack_id']}: layers={s['n_layers']} E_p={s['experts_per_layer']} H_p={s['hidden_dim']} "
                        f"params={s['params']:,} tau=[{s['tau_min']:.3f}..{s['tau_mean']:.3f}..{s['tau_max']:.3f}]"
                    )
            continue
        if u.startswith("/mount "):
            path_str = u[len("/mount ") :].strip()
            try:
                pack, _ = session.mount_plugin(path_str)
                print(f"[Mount] Hot-mounted {pack.pack_id} ({pack.num_parameters():,} params).")
            except Exception as exc:
                print(f"[Mount Error] {exc}")
            continue
        if u.startswith("/unmount "):
            pid = u[len("/unmount ") :].strip()
            ok = session.unmount_plugin(pid)
            print(f"[Unmount] {pid}: {'removed' if ok else 'not found'}")
            continue

        if show_surp:
            print(render_surprise_ansi(model, u.encode("utf-8", errors="ignore")))
        sys.stdout.write("DCPA> ")
        sys.stdout.flush()
        session.ask(
            u,
            max_new_bytes=args.max_new_bytes,
            temperature=args.temperature,
            top_p=args.top_p,
            stream_stdout=True,
        )
        if session.last_turn_captured:
            pk, mn = session.last_turn_surprise
            print(f"  [Awake Capture] high surprise (peak={pk:.2f}, mean={mn:.2f}) -> saved to SleepReplayRing", flush=True)


if __name__ == "__main__":
    main()
