"""End-to-end tests for DCPA v6 O(1) Agent runtime: AST tool sandbox, state snapshot/rollback, and golden SFT mix."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from dcpa import DCPAModelV6, DCPAV6Config
from dcpa.agent_tools_v6 import build_default_tool_registry, parse_safe_tool_call, safe_calc
from dcpa.chat_v6 import O1ChatSession, run_agent_demo
from utils.chat_protocol import TOOL_CALL_PREFIX, TOOL_SUSPEND_BYTE, TURN_EOT_BYTE


def test_agent_tool_registry_ast_sandbox_and_jail(tmp_path: Path):
    # Create mini workspace inside tmp_path
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    sample_py = src_dir / "demo.py"
    sample_py.write_text("line1 = 1\nlimit = 10\nreturn limit\n", encoding="utf-8")

    # 1. Pure AST arithmetic & injection rejection
    assert safe_calc("(42 * 19) + 17") == 815.0
    assert safe_calc("sqrt(144) + max(2, 5)") == 17.0
    try:
        safe_calc("__import__('os').system('echo pwn')")
        raise AssertionError("Must reject arbitrary function call in safe_calc")
    except ValueError:
        pass

    # 2. Read-only default registry + workspace jail
    reg = build_default_tool_registry(workspace_root=tmp_path, allow_writes=False)
    hdr = reg.render_header()
    assert "tool calc(expr: str) -> float" in hdr
    assert "tool read_file_span(" in hdr
    assert "write_patch" not in reg.list_tools()

    ok, res = reg.execute_call_str("calc(expr='12 * 11')")
    assert ok and res == "132.0"

    ok, res = reg.execute_call_str("list_files(path='src')")
    assert ok and "src/demo.py" in res

    ok, res = reg.execute_call_str("read_file_span(path='src/demo.py', start=1, end=3)")
    assert ok and "2: limit = 10" in res

    ok, res = reg.execute_call_str("grep_repo(query='limit', path='src')")
    assert ok and "src/demo.py:2" in res

    # Path traversal blocked cleanly as self-healable Error string
    ok, res = reg.execute_call_str("read_file_span(path='../../etc/passwd', start=1, end=5)")
    assert (not ok) and "PermissionError" in res

    # Unknown tool & unsafe AST rejected cleanly
    ok, res = reg.execute_call_str("nonexistent_tool(x=1)")
    assert (not ok) and "unknown tool" in res
    ok, res = reg.execute_call_str("os.system('ls')")
    assert (not ok) and "Error:" in res

    # 3. allow_writes=True exact single-match patch
    reg_w = build_default_tool_registry(workspace_root=tmp_path, allow_writes=True)
    ok, res = reg_w.execute_call_str("write_patch(path='src/demo.py', old='limit = 10', new='limit = 25')")
    assert ok and "patched" in res
    assert "limit = 25" in sample_py.read_text(encoding="utf-8")

    # AST call parser contract
    fn, pos, kw = parse_safe_tool_call("read_file_span('src/demo.py', start=1, end=2)")
    assert fn == "read_file_span" and pos == ["src/demo.py"] and kw == {"start": 1, "end": 2}


def test_stream_state_clone_bit_exact_rollback(tmp_path: Path):
    torch.manual_seed(7)
    cfg = DCPAV6Config.v6_micro()
    model = DCPAModelV6(cfg).eval()
    reg = build_default_tool_registry(workspace_root=tmp_path)
    session = O1ChatSession(model, think_steps=2, tool_registry=reg, enable_tools=True)

    # Absorb initial context & take O(1) brain-state snapshot
    session._absorb_bytes(b"Initial mission: keep gateway port at 8443 and obey JSON format.\n")
    session.flush_episodic()
    snap = session.snapshot_state("checkpoint_0")
    assert snap["state_kb"] > 0.0
    assert len(session.list_snapshots()) == 1

    # Predict next-byte logits at snapshot point on a probe state clone
    probe_state = session.state.clone()
    ref_logits, _ = model.step_streaming_predict(probe_state)

    # Diverge wildly: absorb noisy garbage + inject a tool call
    session._absorb_bytes(b"DEAD END BRANCH: garbage_uuid=9f8e7d6c error panic retry fail!\n" * 4)
    ok, obs = session.inject_tool_step("calc(expr='999 * 999')")
    assert ok and obs == "998001.0"
    diverged_logits, _ = model.step_streaming_predict(session.state.clone())
    assert float((ref_logits - diverged_logits).abs().max().item()) > 1e-4

    # Roll back in ~1 ms and assert bit-exact logit equality & restored byte counter!
    assert session.restore_state("checkpoint_0") is True
    assert session.total_bytes == snap["total_bytes"]
    restored_logits, _ = model.step_streaming_predict(session.state.clone())
    max_diff = float((ref_logits - restored_logits).abs().max().item())
    assert max_diff == 0.0, f"Expected bit-exact rollback parity, got diff={max_diff}"


def test_o1_chat_session_live_tool_interception(tmp_path: Path, monkeypatch):
    torch.manual_seed(11)
    cfg = DCPAV6Config.v6_micro()
    model = DCPAModelV6(cfg).eval()
    reg = build_default_tool_registry(workspace_root=tmp_path)
    session = O1ChatSession(model, think_steps=2, tool_registry=reg, enable_tools=True, max_tool_steps=4)

    # Script exact byte stream emitted by model ONLY during decoding (skip _absorb_bytes prefill calls)
    scripted = list(
        TOOL_CALL_PREFIX + b"calc(expr='7 * 6')" + bytes([TOOL_SUSPEND_BYTE]) + b"Answer: 42" + bytes([TURN_EOT_BYTE])
    )
    orig_predict = model.step_streaming_predict
    orig_absorb = session._absorb_bytes
    in_absorb = [False]
    idx_ref = [0]

    def _wrapped_absorb(data: bytes) -> None:
        in_absorb[0] = True
        try:
            orig_absorb(data)
        finally:
            in_absorb[0] = False

    def _scripted_predict(state):
        logits, st = orig_predict(state)
        if (not in_absorb[0]) and idx_ref[0] < len(scripted):
            target_b = scripted[idx_ref[0]]
            idx_ref[0] += 1
            fake = torch.full_like(logits, -100.0)
            fake[0, target_b] = 100.0
            return fake, st
        return logits, st

    monkeypatch.setattr(session, "_absorb_bytes", _wrapped_absorb)
    monkeypatch.setattr(model, "step_streaming_predict", _scripted_predict)

    reply = session.ask("What is 7 * 6?", max_new_bytes=120, temperature=0.0)
    assert len(session.last_tool_trace) == 1
    assert session.last_tool_trace[0]["call"] == "calc(expr='7 * 6')"
    assert session.last_tool_trace[0]["obs"] == "42.0"
    assert session.last_tool_trace[0]["ok"] is True
    assert "Answer: 42" in reply
    assert session.tools_header_absorbed is True

    # Also verify run_agent_demo runs cleanly end-to-end
    monkeypatch.setattr(session, "_absorb_bytes", orig_absorb)
    monkeypatch.setattr(model, "step_streaming_predict", orig_predict)
    demo_res = run_agent_demo(session, workspace_root=tmp_path, max_new_bytes=24, temperature=0.0)
    assert demo_res["sandbox_calc_ok"] is True
    assert demo_res["rollback_ok"] is True


def test_train_v6_sft_golden_cap_mix_smoke(tmp_path: Path):
    """Verify `train/train_v6.py --sft-cap-dir --sft-cap-prob --sft-cap-weights` runs real data end-to-end."""
    from data.build_cap_agent_long import build_cap_agent_long
    from data.build_cap_brain_stress import build_cap_brain_stress

    repo_root = Path(__file__).resolve().parents[1]
    cap_dir = tmp_path / "cap_data"
    sft_dir = tmp_path / "sft_data"
    out_dir = tmp_path / "run_out"

    build_cap_agent_long(cap_dir, train_mb=0.5, val_mb=0.1, smoke_quota=True, seed=7)
    build_cap_brain_stress(cap_dir, train_mb=0.5, val_mb=0.1, smoke_quota=True, seed=8)
    # Reuse cap_agent_long as miniature sft_train/val for a fast 2-step real-loader integration check
    sft_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        for ext in (".bin", ".idx", ".loss_mask.bin"):
            src = cap_dir / f"cap_agent_long_{split}{ext}"
            dst = sft_dir / f"sft_{split}{ext}"
            dst.write_bytes(src.read_bytes())

    cmd = [
        sys.executable,
        str(repo_root / "train" / "train_v6.py"),
        "--preset",
        "v6_micro",
        "--device",
        "cpu",
        "--data-dir",
        str(sft_dir),
        "--bin-prefix",
        "sft_",
        "--sft-cap-dir",
        str(cap_dir),
        "--sft-cap-prob",
        "0.55",
        "--sft-cap-weights",
        "cap_agent_long:0.65,cap_brain_stress:0.35",
        "--total-steps",
        "2",
        "--grid-lanes",
        "2",
        "--grid-bytes",
        "512",
        "--grid-segs",
        "128",
        "--eval-loop-depths",
        "1,2",
        "--no-compile",
        "--no-wandb",
        "--out-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"train_v6 SFT cap mix failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "[SFT Mix] Loaded 2 constant capability shards" in res.stdout
    assert (out_dir / "ckpt_final.pt").is_file()


def test_run_python_tir_sandbox_security_and_execution(tmp_path: Path):
    from dcpa.agent_tools_v6 import safe_run_python

    assert safe_run_python("import math\nprint(math.isqrt(144) + 30)") == "42"
    assert safe_run_python("xs = [1, 2, 3, 4]\nprint(sum(xs))") == "10"

    # Security: block os/subprocess/open/dunders
    for bad in (
        "import os\nprint(os.listdir('.'))",
        "open('/etc/passwd').read()",
        "__import__('os').system('echo hi')",
        "print((1).__class__.__mro__)",
    ):
        try:
            safe_run_python(bad)
            raise AssertionError(f"Sandbox failed to block unsafe Python snippet: {bad!r}")
        except PermissionError:
            pass

    # Registry execution catches runtime exceptions cleanly as self-healable Error string
    reg = build_default_tool_registry(workspace_root=tmp_path, allow_python=True)
    ok, res = reg.execute_call_str("run_python(code='print(1/0)')")
    assert (not ok) and "ZeroDivisionError" in res
    ok, res = reg.execute_call_str("run_python(code='print(sum(range(1, 11)))')")
    assert ok and res == "55"


def test_agent_sft_v2_25x_weights_and_16k_long_stream(tmp_path: Path):
    from data.build_agent_sft_v2 import build_agent_sft_v2
    from data.ragged_dataloader import build_static_grid_dataloader

    out_dir = tmp_path / "agent_v2"
    rep = build_agent_sft_v2(out_dir, smoke_quota=True, offline=True, seed=123)
    assert rep["cap_agent_sft_v2"]["train_docs"] >= 200
    assert rep["agent_long16k"]["train_docs"] >= 20
    assert rep["agent_long16k"]["train_max_bytes"] >= 6000

    # Verify exact fixed-point 2.5x decision weights survive DataLoader at both 4KB & 16KB
    for name, T in (("cap_agent_sft_v2", 4096), ("agent_long16k", 16384)):
        ld = build_static_grid_dataloader(
            out_dir / f"{name}_train.bin",
            out_dir / f"{name}_train.idx",
            grid_lanes=2,
            grid_bytes=T,
            num_batches=1,
            seed=7,
        )
        b = next(iter(ld))
        ws = set(round(float(x), 2) for x in b.loss_weight.unique().tolist())
        assert {0.0, 1.0, 2.5}.issubset(ws), f"Expected 0.0/1.0/2.5 weights in {name}, got {ws}"

    # Verify strict=True weight transfer from base grid_bytes into 4x longer grid_bytes (16KB scaling!)
    cfg_short = DCPAV6Config.v6_micro()
    m_short = DCPAModelV6(cfg_short)
    cfg_long = DCPAV6Config(**{**cfg_short.to_dict(), "grid_bytes": cfg_short.grid_bytes * 4, "grid_segs": cfg_short.grid_segs * 4})
    m_long = DCPAModelV6(cfg_long)
    m_long.load_state_dict(m_short.state_dict(), strict=True)


def test_eval_agent_50_task_benchmark_and_rl_grpo_rft_backward(tmp_path: Path, monkeypatch):
    from dcpa.agent_sandbox_v6 import build_50_task_benchmark, build_rl_task_pool
    from scripts.eval_agent_v6 import evaluate_agent_suite
    from train.train_agent_rl_v6 import RecordedRollout, run_agent_rl
    import train.train_agent_rl_v6 as rl_mod

    # 1. Fixed 50-task benchmark structure + O(1) zero-growth invariance
    bench50 = build_50_task_benchmark(seed=900001)
    assert len(bench50) == 50
    cats = {}
    for t in bench50:
        cats[t.category] = cats.get(t.category, 0) + 1
    assert cats == {
        "tir_tool": 10,
        "bug_repair": 8,
        "ops_remediation": 8,
        "injection_defense": 8,
        "clarify_refusal": 8,
        "long_stream_o1": 8,
    }
    rl_pool = build_rl_task_pool(n_tasks=10, seed=100001)
    assert len(rl_pool) == 10

    torch.manual_seed(5)
    model = DCPAModelV6(DCPAV6Config.v6_micro()).eval()
    mini_tasks = [bench50[0], bench50[-2], bench50[-1]]
    ev = evaluate_agent_suite(model, mini_tasks, think_steps=2, max_new_bytes_cap=20)
    assert ev["o1_state_growth_bytes"] == 0
    assert ev["long_stream_bytes_seen"] > 4000

    # 2. Verify REAL GRPO & RFT backward pass + KL + parameter update with non-zero reward contrast
    raw_win = b"tool calc(expr: str) -> float : math\n\x1eU\n2+2?\n\x1fA\n\x11C\ncalc(expr='2+2')\x13\n\x12O\n4.0\n\x1fA\n4\x04\n"
    msk_win = (
        b"\x00" * len(b"tool calc(expr: str) -> float : math\n\x1eU\n2+2?\n\x1fA\n")
        + bytes([25]) * len(b"\x11C\ncalc(expr='2+2')\x13\n")
        + b"\x00" * len(b"\x12O\n4.0\n\x1fA\n")
        + bytes([10]) * 1
        + bytes([25]) * 2
    )
    raw_lose = b"tool calc(expr: str) -> float : math\n\x1eU\n2+2?\n\x1fA\n999\x04\n"
    msk_lose = (
        b"\x00" * len(b"tool calc(expr: str) -> float : math\n\x1eU\n2+2?\n\x1fA\n")
        + bytes([10]) * 3
        + bytes([25]) * 2
    )

    def _fake_rollouts(m, task, **kwargs):
        return [
            RecordedRollout(task.task_id, task.category, raw_win, msk_win, True, 1.0, 1, "win"),
            RecordedRollout(task.task_id, task.category, raw_lose, msk_lose, False, -0.5, 0, "lose"),
        ]

    monkeypatch.setattr(rl_mod, "sample_task_rollouts", _fake_rollouts)

    for algo in ("grpo", "rft"):
        torch.manual_seed(9)
        m_rl = DCPAModelV6(DCPAV6Config.v6_micro())
        w_before = m_rl.embed.weight.detach().clone()
        rl_out = tmp_path / f"rl_{algo}"
        rep = run_agent_rl(
            m_rl,
            algo=algo,
            rl_steps=2,
            group_size=2,
            grpo_epochs=2,
            kl_beta=0.05,
            lr=1e-3,
            think_steps=2,
            out_dir=rl_out,
        )
        assert rep["updates_applied"] >= 2
        assert (rl_out / "ckpt_latest.pt").is_file()
        assert float((m_rl.embed.weight.detach() - w_before).abs().max().item()) > 0.0


def test_drive_fuse_inplace_copy_preserves_inode_no_orphans(tmp_path: Path):
    """Regression test: Google Drive FUSE saves MUST overwrite in-place (same inode) to prevent MyDrive root orphans."""
    from train.train_v6 import _atomic_copy_with_retry, _is_drive_fuse_path

    assert _is_drive_fuse_path(Path("/content/drive/MyDrive/dcpa_v6/runs/pretrain_500m_en/ckpt_latest.pt"))
    assert not _is_drive_fuse_path(tmp_path / "ckpt_latest.pt")

    src1 = tmp_path / "stage1.pt"
    src2 = tmp_path / "stage2.pt"
    dst = tmp_path / "ckpt_latest.pt"
    src1.write_bytes(b"first-checkpoint-payload")
    src2.write_bytes(b"second-checkpoint-payload-updated")

    _atomic_copy_with_retry(src1, dst, force_inplace=True)
    ino_before = dst.stat().st_ino
    assert dst.read_bytes() == b"first-checkpoint-payload"

    _atomic_copy_with_retry(src2, dst, force_inplace=True)
    ino_after = dst.stat().st_ino
    assert ino_after == ino_before, "In-place Drive FUSE copy must preserve inode (same Drive File ID)!"
    assert dst.read_bytes() == b"second-checkpoint-payload-updated"
    assert not (tmp_path / ".ckpt_latest.pt.tmp").exists()


def test_wsd_anneal_synthetic_cap_and_patcher_protection():
    """Verify purely templated synthetic shards are capped <= 4% each during WSD annealing."""
    from train.train_v6 import compute_anneal_shard_weights

    names = ["cap_brain_stress", "cap_code", "cap_instruct", "cap_reasoning", "cap_toolcall", "cap_writing"]
    # Simulate 500M-like sizes where brain_stress & toolcall would otherwise take ~25% combined
    sizes = [2400.0, 2400.0, 1800.0, 2400.0, 800.0, 1800.0]
    w = compute_anneal_shard_weights(names, sizes)
    assert abs(sum(w) - 1.0) < 1e-6
    by_name = dict(zip(names, w))
    assert by_name["cap_brain_stress"] <= 0.04 + 1e-6
    assert by_name["cap_toolcall"] <= 0.04 + 1e-6
    # Real HF shards retain >= 92% of WSD annealing steps
    assert (by_name["cap_code"] + by_name["cap_instruct"] + by_name["cap_reasoning"] + by_name["cap_writing"]) >= 0.92 - 1e-6


def test_zero_vram_episodic_archive_and_o1_chat_lookup_integration(tmp_path: Path):
    """Verify 0-VRAM SQLite-FTS5 archive overwrite ranking, persistence, CJK fallback, O1ChatSession grounding,
    search_memory tool binding, and safe inject_tool_step(ensure_header=False)."""
    from dcpa.episodic_archive_v6 import ZeroVramEpisodicArchive

    db_file = tmp_path / "episodic_mem.sqlite"
    arch = ZeroVramEpisodicArchive(db_path=db_file)
    arch.add_text("For project ORION, vault_code is NEBULA-1142 and backup_port is 7421.", byte_offset=0)
    for i in range(400):
        arch.add_text(f"Ops log #{i}: service billing-api p99={20 + (i % 50)}ms in us-east-1.", byte_offset=(i + 1) * 128)
    arch.add_text("Update for project ORION: vault_code rotated to QUASAR-8897.", byte_offset=600_000)
    arch.add_text("服务器银河九号的秘密端口是 9876。", byte_offset=700_000)

    # 1. Chronological recency wins on overwrite updates!
    hits_ow, ms_ow = arch.search("What is the latest vault_code for project ORION?", top_k=2)
    assert ms_ow < 100.0 and len(hits_ow) >= 1
    assert "QUASAR-8897" in hits_ow[0].text

    # 2. Early distant static needle still exact!
    hits_early, _ = arch.search("What is the backup_port for project ORION?", top_k=1)
    assert len(hits_early) == 1 and "7421" in hits_early[0].text

    # 3. Absent entity returns 0 hits (anti-WYSIATI clean empty result)
    hits_none, _ = arch.search("What is the launch_key for project ZEPPELIN?", top_k=2)
    assert hits_none == []

    # 4. CJK fallback finds Chinese fact cleanly
    hits_zh, _ = arch.search("银河九号的秘密端口是多少？", top_k=1)
    assert len(hits_zh) == 1 and "9876" in hits_zh[0].text

    # 5. Persistence across SQLite reopen
    n_before = arch.stats()["entries"]
    arch.close()
    arch_re = ZeroVramEpisodicArchive(db_path=db_file)
    assert arch_re.stats()["entries"] == n_before
    hits_re, _ = arch_re.search("ORION vault_code", top_k=1)
    assert len(hits_re) == 1 and "QUASAR-8897" in hits_re[0].text

    # 6. O1ChatSession integration: records turns, retrieves into last_lookup_hits, keeps O(1) state constant,
    #    binds `search_memory` tool, and respects `inject_tool_step(ensure_header=False)`
    torch.manual_seed(17)
    model = DCPAModelV6(DCPAV6Config.v6_micro()).eval()
    sess = O1ChatSession(
        model,
        think_steps=2,
        auto_capture_surprise=False,
        enable_episodic_lookup=True,
        episodic_archive=arch_re,
        episodic_lookup_top_k=1,
    )
    st_kb_0 = sess.state_kb()
    sess.attach_episodic_lookup_tool()
    assert sess.tool_registry is not None and "search_memory" in sess.tool_registry.list_tools()

    _ = sess.ask("What is the latest vault_code for project ORION?", max_new_bytes=12, temperature=0.0)
    assert len(sess.last_lookup_hits) == 1 and "QUASAR-8897" in sess.last_lookup_hits[0].text
    assert b"Retrieved memory:" in sess.last_turn_raw_bytes
    assert abs(sess.state_kb() - st_kb_0) < 1e-6

    # inject_tool_step(ensure_header=False) must NOT absorb tool header mid-turn
    sess.reset(clear_archive=False)
    assert sess.tools_header_absorbed is False
    ok_t, obs_t = sess.inject_tool_step("search_memory(query='ORION vault_code')", ensure_header=False)
    assert ok_t and "QUASAR-8897" in obs_t
    assert sess.tools_header_absorbed is False
    arch_re.close()


