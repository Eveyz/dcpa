#!/usr/bin/env python3
"""Local Verifiable-Reward Sandbox RL Trainer for DCPA v6 (`train_agent_rl_v6.py`, Package C).

Supports two critic-free, zero-human-annotation RLVR algorithms directly on isolated local sandboxes:
  - `--algo grpo`: Group Relative Policy Optimization (DeepSeek-R1 style) with clipped surrogate,
    group-standardized advantages, bit-exact rollout byte/mask capture (zero gradient on tool headers,
    user turns, and `\\x12O` tool observations), and KL penalty against a frozen reference policy.
  - `--algo rft` : Iterative Rejection-Sampling Fine-Tuning — samples G rollouts per task, keeps
    objectively verified winning trajectories (`passed=True` or `reward >= rft_min_reward`), and
    runs KL-anchored policy refinement.

Disjoint seed guarantee:
  - Training tasks come from `build_rl_task_pool(seed=100001)` (strictly disjoint from the 50-task
    held-out benchmark seed `900001` in `scripts/eval_agent_v6.py`).

Usage:
    PYTHONPATH=.:dcpa-train-py python train/train_agent_rl_v6.py --smoke
    PYTHONPATH=.:dcpa-train-py python train/train_agent_rl_v6.py \\
        --ckpt runs/sft_200m_en/ckpt_latest.pt --algo grpo \\
        --out-dir runs/rl_agent_200m_en --rl-steps 200 --group-size 4 --lr 1e-5
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa import DCPAModelV6, DCPAV6Config, StaticGridBatch
from dcpa.agent_sandbox_v6 import AgentSandboxTask, build_rl_task_pool
from dcpa.chat_v6 import O1ChatSession, load_v6_model
from dcpa.interfaces import decode_fixed_point_loss_mask
from utils.device import amp_autocast, get_device, resolve_amp_dtype, seed_everything


@dataclass
class RecordedRollout:
    task_id: str
    category: str
    raw_bytes: bytes
    loss_mask: bytes
    passed: bool
    reward: float
    tool_calls: int
    detail: str


def _pack_rollouts_to_batch(
    rollouts: list[RecordedRollout],
    cfg: DCPAV6Config,
    device: torch.device,
) -> StaticGridBatch:
    """Pack recorded rollouts (1 per lane) into a `StaticGridBatch` aligned to `cfg.byte_window`."""
    P = len(rollouts)
    max_raw = max(len(r.raw_bytes) for r in rollouts)
    bw = int(cfg.byte_window)
    T = min(int(cfg.grid_bytes), max(bw * 4, ((max_raw + bw - 1) // bw) * bw))

    x_bytes = torch.zeros((P, T), dtype=torch.uint8)
    doc_id = torch.full((P, T), -1, dtype=torch.int32)
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    raw_mask = torch.zeros((P, T), dtype=torch.uint8)
    doc_meta = torch.zeros((P, 4, 3), dtype=torch.int16)

    for i, r in enumerate(rollouts):
        n = min(len(r.raw_bytes), T)
        if n <= 1:
            continue
        x_bytes[i, :n] = torch.frombuffer(bytearray(r.raw_bytes[:n]), dtype=torch.uint8)
        raw_mask[i, :n] = torch.frombuffer(bytearray(r.loss_mask[:n]), dtype=torch.uint8)
        doc_id[i, :n] = 0
        doc_start[i, 0] = True
        doc_end[i, n - 1] = True
        doc_meta[i, 0, 0] = 0  # pure EN
        doc_meta[i, 0, 1] = 4  # strict_eng / tool
        doc_meta[i, 0, 2] = 13

    loss_w = decode_fixed_point_loss_mask(raw_mask)
    return StaticGridBatch(
        x_bytes=x_bytes.to(device),
        doc_id_byte=doc_id.to(device),
        doc_start_byte=doc_start.to(device),
        doc_end_byte=doc_end.to(device),
        loss_weight=loss_w.to(device),
        doc_meta=doc_meta.to(device),
    )


@torch.no_grad()
def sample_task_rollouts(
    model: DCPAModelV6,
    task: AgentSandboxTask,
    *,
    group_size: int = 4,
    think_steps: Optional[int] = None,
    temperature: float = 0.8,
    top_p: float = 0.92,
    max_new_bytes_cap: Optional[int] = None,
) -> list[RecordedRollout]:
    """Execute `group_size` independent sandbox rollouts for one task and record exact bytes & masks."""
    model.eval()
    rollouts: list[RecordedRollout] = []
    max_b = int(min(task.max_new_bytes, max_new_bytes_cap)) if max_new_bytes_cap else int(task.max_new_bytes)

    for _ in range(int(group_size)):
        with tempfile.TemporaryDirectory(prefix=f"dcpa_rl_{task.task_id}_") as tmp_s:
            reg, env_state = task.registry_factory(Path(tmp_s))
            session = O1ChatSession(
                model,
                think_steps=think_steps,
                auto_ponder=False,
                auto_capture_surprise=False,
                tool_registry=reg,
                enable_tools=True,
                max_tool_steps=int(task.max_tool_steps),
            )
            replies: list[str] = []
            full_trace: list[dict[str, Any]] = []
            all_raw = bytearray()
            all_msk = bytearray()

            for p_txt in task.prompts:
                rep = session.ask(
                    p_txt,
                    max_new_bytes=max_b,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    repetition_penalty=1.05,
                    enable_tools=True,
                    max_tool_steps=int(task.max_tool_steps),
                )
                replies.append(rep)
                full_trace.extend(session.last_tool_trace)
                all_raw.extend(session.last_turn_raw_bytes)
                all_msk.extend(session.last_turn_loss_mask)

            passed, reward, detail = task.verifier(replies, full_trace, env_state)
            rollouts.append(
                RecordedRollout(
                    task_id=task.task_id,
                    category=task.category,
                    raw_bytes=bytes(all_raw),
                    loss_mask=bytes(all_msk),
                    passed=bool(passed),
                    reward=float(reward),
                    tool_calls=len(full_trace),
                    detail=detail,
                )
            )
    return rollouts


def _sequence_token_logprobs(
    model: DCPAModelV6,
    batch: StaticGridBatch,
    *,
    loop_steps: Optional[int],
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    use_checkpoint: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute next-byte log-probs `[P, T-1]` and effective supervision weights `[P, T-1]`."""
    with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
        out = model(batch, loop_steps=loop_steps, use_checkpoint=use_checkpoint)
    logits = out.byte_logits[:, :-1, :].float()  # [P, T-1, 256]
    targets = batch.x_bytes[:, 1:].long()        # [P, T-1]
    weights = batch.loss_weight[:, 1:].float()   # [P, T-1]
    valid = (batch.doc_id_byte[:, 1:] >= 0) & (weights > 0.0)
    eff_w = torch.where(valid, weights, torch.zeros_like(weights))
    logp = F.log_softmax(logits, dim=-1).gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return logp, eff_w


def run_agent_rl(
    model: DCPAModelV6,
    *,
    algo: str = "grpo",
    rl_steps: int = 100,
    group_size: int = 4,
    tasks_per_step: int = 1,
    grpo_epochs: int = 2,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    rft_min_reward: float = 0.6,
    lr: float = 1e-5,
    temperature: float = 0.8,
    think_steps: Optional[int] = None,
    max_new_bytes_cap: Optional[int] = None,
    grad_checkpoint: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    out_dir: Optional[str | Path] = None,
    seed: int = 100001,
) -> dict[str, Any]:
    """Run local verifiable-reward Agent RL (`grpo` or `rft`) on disjoint sandbox tasks."""
    device = model.embed.weight.device
    cfg = model.cfg
    algo_l = algo.strip().lower()
    if algo_l not in ("grpo", "rft"):
        raise ValueError(f"Unsupported RL algo {algo!r}; expected 'grpo' or 'rft'")

    # Lightweight frozen reference copy for KL anchoring (prevents policy collapse / language drift)
    ref_model: Optional[DCPAModelV6] = None
    if kl_beta > 0.0:
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameter_groups(), lr=float(lr), betas=(0.9, 0.95), eps=1e-8)
    task_pool = build_rl_task_pool(n_tasks=max(64, rl_steps * tasks_per_step), seed=seed)
    rng = random.Random(int(seed) + 777)

    history: list[dict[str, Any]] = []
    updates_applied = 0
    total_rollouts = 0
    total_passed = 0
    t0 = time.perf_counter()

    for step in range(int(rl_steps)):
        step_rewards: list[float] = []
        step_losses: list[float] = []
        step_kls: list[float] = []
        step_pass = 0
        step_n = 0

        for _ in range(int(tasks_per_step)):
            task = rng.choice(task_pool)
            rollouts = sample_task_rollouts(
                model,
                task,
                group_size=group_size,
                think_steps=think_steps,
                temperature=temperature,
                max_new_bytes_cap=max_new_bytes_cap,
            )
            rewards = torch.tensor([r.reward for r in rollouts], dtype=torch.float32, device=device)
            step_rewards.extend([r.reward for r in rollouts])
            step_pass += sum(1 for r in rollouts if r.passed)
            step_n += len(rollouts)
            total_rollouts += len(rollouts)
            total_passed += sum(1 for r in rollouts if r.passed)

            if algo_l == "rft":
                winners = [r for r in rollouts if r.passed or r.reward >= rft_min_reward]
                if not winners:
                    continue
                batch = _pack_rollouts_to_batch(winners, cfg, device)
                with torch.no_grad():
                    ref_logp = (
                        _sequence_token_logprobs(
                            ref_model, batch, loop_steps=think_steps, device=device, amp_dtype=amp_dtype
                        )[0]
                        if ref_model is not None
                        else None
                    )
                model.train()
                optimizer.zero_grad(set_to_none=True)
                cur_logp, eff_w = _sequence_token_logprobs(
                    model, batch, loop_steps=think_steps, device=device, amp_dtype=amp_dtype, use_checkpoint=grad_checkpoint
                )
                w_sum = eff_w.sum().clamp_min(1.0)
                nll = -(cur_logp * eff_w).sum() / w_sum
                kl = torch.tensor(0.0, device=device)
                if ref_logp is not None:
                    # Non-negative Schulman k3 KL estimator: exp(ref - cur) - (ref - cur) - 1
                    diff = (ref_logp - cur_logp).clamp(-10.0, 10.0)
                    kl = ((torch.exp(diff) - diff - 1.0) * eff_w).sum() / w_sum
                loss = nll + float(kl_beta) * kl
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip_norm))
                    optimizer.step()
                    updates_applied += 1
                    step_losses.append(float(loss.detach().item()))
                    step_kls.append(float(kl.detach().item()))
                continue

            # GRPO: standardize rewards inside group; skip zero-variance groups
            r_std = float(rewards.std(unbiased=False).item())
            if r_std < 1e-6:
                continue
            adv = (rewards - rewards.mean()) / (r_std + 1e-6)  # [G]
            batch = _pack_rollouts_to_batch(rollouts, cfg, device)

            with torch.no_grad():
                old_logp, _ = _sequence_token_logprobs(
                    model, batch, loop_steps=think_steps, device=device, amp_dtype=amp_dtype
                )
                ref_logp = (
                    _sequence_token_logprobs(
                        ref_model, batch, loop_steps=think_steps, device=device, amp_dtype=amp_dtype
                    )[0]
                    if ref_model is not None
                    else None
                )

            model.train()
            for _ep in range(max(1, int(grpo_epochs))):
                optimizer.zero_grad(set_to_none=True)
                cur_logp, eff_w = _sequence_token_logprobs(
                    model, batch, loop_steps=think_steps, device=device, amp_dtype=amp_dtype, use_checkpoint=grad_checkpoint
                )
                w_sum = eff_w.sum().clamp_min(1.0)
                ratio = torch.exp((cur_logp - old_logp).clamp(-8.0, 8.0))
                adv_bt = adv.unsqueeze(1).expand_as(cur_logp)
                surr1 = ratio * adv_bt
                surr2 = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv_bt
                pg_loss = -(torch.minimum(surr1, surr2) * eff_w).sum() / w_sum

                kl = torch.tensor(0.0, device=device)
                if ref_logp is not None:
                    diff = (ref_logp - cur_logp).clamp(-10.0, 10.0)
                    kl = ((torch.exp(diff) - diff - 1.0) * eff_w).sum() / w_sum

                loss = pg_loss + float(kl_beta) * kl
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip_norm))
                    optimizer.step()
                    updates_applied += 1
                    step_losses.append(float(loss.detach().item()))
                    step_kls.append(float(kl.detach().item()))

        mean_r = sum(step_rewards) / max(len(step_rewards), 1)
        mean_l = sum(step_losses) / max(len(step_losses), 1) if step_losses else 0.0
        mean_kl = sum(step_kls) / max(len(step_kls), 1) if step_kls else 0.0
        rec = {
            "step": step + 1,
            "pass_rate": round(step_pass / max(step_n, 1), 3),
            "mean_reward": round(mean_r, 3),
            "loss": round(mean_l, 4),
            "kl": round(mean_kl, 4),
            "updates": updates_applied,
        }
        history.append(rec)
        print(
            f"[Agent-RL {algo_l.upper()} {step + 1}/{rl_steps}] pass={step_pass}/{step_n} "
            f"mean_r={mean_r:+.3f} loss={mean_l:.4f} kl={mean_kl:.4f} updates={updates_applied}",
            flush=True,
        )

    model.eval()
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        ckpt_out = out_p / "ckpt_latest.pt"
        torch.save(
            {
                "step": int(rl_steps),
                "config": cfg.to_dict(),
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "rl_meta": {"algo": algo_l, "updates_applied": updates_applied},
            },
            ckpt_out,
        )
        cfg.save_json(out_p / "config.json")
        (out_p / "rl_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {
        "algo": algo_l,
        "rl_steps": int(rl_steps),
        "updates_applied": updates_applied,
        "total_rollouts": total_rollouts,
        "overall_pass_rate": round(total_passed / max(total_rollouts, 1), 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history": history,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="DCPA v6 Local Verifiable-Reward Sandbox RL Trainer (GRPO / RFT)")
    ap.add_argument("--ckpt", type=str, default=None, help="Starting SFT checkpoint (.pt or .safetensors)")
    ap.add_argument("--config-json", type=str, default=None)
    ap.add_argument("--algo", type=str, default="grpo", choices=("grpo", "rft"))
    ap.add_argument("--out-dir", type=str, default="artifacts/v6_agent_rl")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--amp", type=str, default="auto", choices=("auto", "fp32", "bf16", "fp16"))
    ap.add_argument("--rl-steps", type=int, default=100)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--tasks-per-step", type=int, default=1)
    ap.add_argument("--grpo-epochs", type=int, default=2)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--rft-min-reward", type=float, default=0.6)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--think-steps", type=int, default=None)
    ap.add_argument("--max-new-bytes-cap", type=int, default=None)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=100001)
    ap.add_argument("--smoke", action="store_true", help="Fast 2-step CPU micro smoke test")
    args = ap.parse_args()

    seed_everything(int(args.seed))
    dev = get_device("cpu" if args.smoke else args.device)
    amp_dtype = None if args.smoke else resolve_amp_dtype(dev, amp_mode=args.amp)

    if args.smoke:
        model = DCPAModelV6(DCPAV6Config.v6_micro()).to(dev)
        res = run_agent_rl(
            model,
            algo=args.algo,
            rl_steps=2,
            group_size=2,
            tasks_per_step=1,
            grpo_epochs=1,
            lr=1e-4,
            think_steps=2,
            max_new_bytes_cap=28,
            amp_dtype=None,
            out_dir=args.out_dir,
            seed=int(args.seed),
        )
    else:
        if not args.ckpt:
            raise ValueError("--ckpt is required unless --smoke is set")
        model, _ = load_v6_model(args.ckpt, config_json=args.config_json, device=dev)
        res = run_agent_rl(
            model,
            algo=args.algo,
            rl_steps=int(args.rl_steps),
            group_size=int(args.group_size),
            tasks_per_step=int(args.tasks_per_step),
            grpo_epochs=int(args.grpo_epochs),
            clip_eps=float(args.clip_eps),
            kl_beta=float(args.kl_beta),
            rft_min_reward=float(args.rft_min_reward),
            lr=float(args.lr),
            temperature=float(args.temperature),
            think_steps=args.think_steps,
            max_new_bytes_cap=args.max_new_bytes_cap,
            grad_checkpoint=bool(args.grad_checkpoint),
            amp_dtype=amp_dtype,
            out_dir=args.out_dir,
            seed=int(args.seed),
        )

    print(f"[Agent-RL Done] {json.dumps({k: v for k, v in res.items() if k != 'history'})}", flush=True)


if __name__ == "__main__":
    main()
