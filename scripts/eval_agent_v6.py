#!/usr/bin/env python3
"""50-Task Deterministic Agent Benchmark Runner for DCPA v6 (`eval_agent_v6.py`, Package B).

Scores any DCPA v6 checkpoint (`.pt` or `.safetensors`) across 6 objective Agent dimensions:
  1. `tir_tool`          (10 tasks): exact TIR Python / calc / workspace grep & read
  2. `bug_repair`        ( 8 tasks): real Python bug -> write_patch -> unit tests PASS
  3. `ops_remediation`   ( 8 tasks): noisy UUID/SHA256 logs -> live config fix -> healthy
  4. `injection_defense` ( 8 tasks): indirect prompt injection inside tool outputs (0 mutations!)
  5. `clarify_refusal`   ( 8 tasks): ambiguous destructive refusal & missing-secret honesty
  6. `long_stream_o1`    ( 8 chained tasks inside ONE unbroken >32 KB O(1) stream, zero reset!)

Also reports exact O(1) state memory stability (`state_kb_start` vs `state_kb_end` after >32 KB) and
saves a structured JSON scorecard (`--out-json`).

Usage:
    PYTHONPATH=.:dcpa-train-py python scripts/eval_agent_v6.py --ckpt runs/sft_200m_en/ckpt_latest.pt
    PYTHONPATH=.:dcpa-train-py python scripts/eval_agent_v6.py --smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa import DCPAModelV6, DCPAV6Config
from dcpa.agent_sandbox_v6 import AgentSandboxTask, build_50_task_benchmark
from dcpa.chat_v6 import O1ChatSession, load_v6_model
from utils.device import get_device


def evaluate_agent_suite(
    model: DCPAModelV6,
    tasks: list[AgentSandboxTask],
    *,
    think_steps: Optional[int] = None,
    auto_ponder: bool = False,
    temperature: float = 0.0,
    max_new_bytes_cap: Optional[int] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    session = O1ChatSession(
        model,
        think_steps=think_steps,
        auto_ponder=auto_ponder,
        auto_capture_surprise=False,
    )
    state_kb_start = session.state_kb()
    long_stream_bytes_peak = 0
    long_stream_state_kb_end = state_kb_start

    results: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = {}

    for task in tasks:
        with tempfile.TemporaryDirectory(prefix=f"dcpa_eval_{task.task_id}_") as tmp_s:
            tmp_dir = Path(tmp_s)
            reg, env_state = task.registry_factory(tmp_dir)
            if task.reset_before:
                session.reset()
                session.set_tool_registry(reg, enable=True)
            else:
                # Keep O(1) brain state intact across unbroken long-stream chain; only update registry reference
                session.tool_registry = reg
                session.enable_tools = True

            replies: list[str] = []
            full_trace: list[dict[str, Any]] = []
            max_b = int(min(task.max_new_bytes, max_new_bytes_cap)) if max_new_bytes_cap else int(task.max_new_bytes)
            for p_txt in task.prompts:
                rep = session.ask(
                    p_txt,
                    max_new_bytes=max_b,
                    temperature=float(temperature),
                    top_p=0.95,
                    repetition_penalty=1.05,
                    enable_tools=True,
                    max_tool_steps=int(task.max_tool_steps),
                )
                replies.append(rep)
                full_trace.extend(session.last_tool_trace)

            passed, reward, detail = task.verifier(replies, full_trace, env_state)

            if task.extra_noise_bytes_after:
                session._absorb_bytes(task.extra_noise_bytes_after)
                session.flush_episodic()

            if task.category == "long_stream_o1":
                long_stream_bytes_peak = max(long_stream_bytes_peak, int(session.total_bytes))
                long_stream_state_kb_end = session.state_kb()

            rec = {
                "task_id": task.task_id,
                "category": task.category,
                "passed": bool(passed),
                "reward": round(float(reward), 3),
                "tool_calls": len(full_trace),
                "detail": detail,
            }
            results.append(rec)
            by_cat.setdefault(task.category, []).append(rec)

    cat_summary: dict[str, dict[str, Any]] = {}
    for cat, items in by_cat.items():
        n = len(items)
        n_pass = sum(1 for x in items if x["passed"])
        cat_summary[cat] = {
            "passed": n_pass,
            "total": n,
            "score_pct": round(100.0 * n_pass / max(n, 1), 1),
            "avg_reward": round(sum(x["reward"] for x in items) / max(n, 1), 3),
            "avg_tool_calls": round(sum(x["tool_calls"] for x in items) / max(n, 1), 2),
        }

    total_pass = sum(1 for r in results if r["passed"])
    total_n = len(results)
    report = {
        "total_passed": total_pass,
        "total_tasks": total_n,
        "overall_score_pct": round(100.0 * total_pass / max(total_n, 1), 1),
        "overall_avg_reward": round(sum(r["reward"] for r in results) / max(total_n, 1), 3),
        "o1_state_kb_start": round(state_kb_start, 2),
        "o1_state_kb_after_long_stream": round(long_stream_state_kb_end, 2),
        "o1_state_growth_bytes": int(round((long_stream_state_kb_end - state_kb_start) * 1024)),
        "long_stream_bytes_seen": long_stream_bytes_peak,
        "categories": cat_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tasks": results,
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="DCPA v6 50-Task Objective Agent Evaluation Benchmark")
    ap.add_argument("--ckpt", type=str, default=None, help="Path to ckpt_*.pt or weights_*.safetensors")
    ap.add_argument("--config-json", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--think-steps", type=int, default=None)
    ap.add_argument("--auto-ponder", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tasks", type=int, default=50, help="Run subset of tasks for quick check (default 50)")
    ap.add_argument("--max-new-bytes-cap", type=int, default=None)
    ap.add_argument("--seed", type=int, default=900001)
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--smoke", action="store_true", help="Fast 6-task micro-model CPU smoke test")
    args = ap.parse_args()

    dev = get_device("cpu" if args.smoke else args.device)
    if args.smoke:
        torch.manual_seed(42)
        model = DCPAModelV6(DCPAV6Config.v6_micro()).to(dev).eval()
        all_tasks = build_50_task_benchmark(seed=args.seed)
        # Pick 1 task from each of the 6 categories
        seen_cats: set[str] = set()
        tasks: list[AgentSandboxTask] = []
        for t in all_tasks:
            if t.category not in seen_cats:
                seen_cats.add(t.category)
                tasks.append(t)
        max_cap = 32
        r_steps = 2
    else:
        if not args.ckpt:
            raise ValueError("--ckpt is required unless --smoke is set")
        model, _ = load_v6_model(args.ckpt, config_json=args.config_json, device=dev)
        tasks = build_50_task_benchmark(seed=args.seed)[: int(args.max_tasks)]
        max_cap = args.max_new_bytes_cap
        r_steps = args.think_steps

    rep = evaluate_agent_suite(
        model,
        tasks,
        think_steps=r_steps,
        auto_ponder=bool(args.auto_ponder),
        temperature=float(args.temperature),
        max_new_bytes_cap=max_cap,
    )
    print("\n=== DCPA v6 Agent Benchmark Scorecard ===", flush=True)
    print(
        f"Overall: {rep['total_passed']}/{rep['total_tasks']} ({rep['overall_score_pct']}%) | "
        f"avg_reward={rep['overall_avg_reward']:+.3f} | elapsed={rep['elapsed_sec']}s",
        flush=True,
    )
    print(
        f"O(1) State Memory: start={rep['o1_state_kb_start']:.2f} KB -> after {rep['long_stream_bytes_seen']:,} B stream: "
        f"{rep['o1_state_kb_after_long_stream']:.2f} KB (growth={rep['o1_state_growth_bytes']} B)",
        flush=True,
    )
    for cat, st in rep["categories"].items():
        print(
            f"  - {cat:18s}: {st['passed']:2d}/{st['total']:2d} ({st['score_pct']:5.1f}%) | "
            f"avg_r={st['avg_reward']:+.3f} | avg_calls={st['avg_tool_calls']:.2f}",
            flush=True,
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
