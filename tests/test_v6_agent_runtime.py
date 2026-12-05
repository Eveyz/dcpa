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
