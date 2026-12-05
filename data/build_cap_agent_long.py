#!/usr/bin/env python3
"""Zero-API-Cost Long-Horizon Multi-Step Agent Trajectory Builder (`cap_agent_long`).

Specifically engineered to unlock DCPA v6's O(1) infinite-context superpowers in real Agent workflows:
  - Constant O(1) memory across 5-8 tool calls and 2,000-3,900 byte trajectories (strictly > W_swa=128)
  - Exact bit-identical binary tool protocol (`\\x11C\\n<ast_call>\\x13\\n` <-> `\\x12O\\n<obs>\\n\\x1fA\\n`)
    matching `data/build_cap_toolcall.py` and `dcpa/chat_v6.py` (`O1ChatSession`)
  - 25% OOV Wug synthetic tool aliasing so the model binds to live header signatures instead of memorizing names
  - 4 balanced long-horizon Agent archetypes (pure English `lang_id=0`, `style_id=4`):
      1. Bug-Hunt & Self-Healing Repair Loop (30%):
         list_files -> run_tests (noisy fail) -> read_file_span -> write_patch (attempt 1) ->
         run_tests (still fails!) -> reflect & overwrite hypothesis -> second fix -> tests PASS
      2. Noisy Telemetry / Log Needle Hunt & Multi-Hop Correlation (25%):
         query_logs (UUID/SHA256/base64 spam + buried error needle) -> get_config -> grep_repo ->
         calc/set_config -> check_status -> grounded structured root-cause report
      3. Two-Turn Goal-Anchored Workflow + Mid-Task Implicit Spec Overwrite (25%):
         Turn 1 sets hard constraints + runs 3 tools -> Turn 2 casually changes target/limit (NO `[UPDATE]` tag) ->
         Agent abandons stale Turn 1 plan, runs updated tool chain, preserves original formatting constraints
      4. Pointer-Over-Memorization Verification & Honest Stop (20%):
         Either explicitly re-reads exact file/config after >900B intermediate noise before mutating state,
         OR halts honestly when required file/key/permission is absent after thorough tool inspection.

100% pure Python (zero API cost, zero network required), strict `validate_framed_record` +
`verify_mask_alignment` + AST validation of every tool call, and zero train/val blake2b overlap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.build_cap_toolcall import ToolSpec, _format_kw_call, make_oov_tool_alias, validate_tool_call_ast
from data.ragged_dataloader import IDX_RECORD_FMT, assert_not_drive_mmap
from utils.chat_protocol import (
    SCRATCH_END,
    SCRATCH_START,
    SOURCE_ID_TOOLCALL_CHAIN,
    SOURCE_ID_TOOLCALL_NEGATIVE,
    SOURCE_ID_TOOLCALL_RETRY,
    TOOL_CALL_PREFIX,
    TURN_ASST_PREFIX,
    TURN_EOT_SUFFIX,
    TURN_USER_PREFIX,
    format_tool_observation_after_suspend,
    sanitize_raw_text,
    validate_framed_record,
    verify_mask_alignment,
)

STYLE_STRICT_CODE_TOOL = 4
MAX_RECORD_BYTES = 3900

AGENT_TOOLS: dict[str, ToolSpec] = {
    "list_files": ToolSpec("list_files", (("path", "str"),), "list", "list files in workspace directory"),
    "read_file_span": ToolSpec(
        "read_file_span", (("path", "str"), ("start", "int"), ("end", "int")), "str", "read line range from file"
    ),
    "grep_repo": ToolSpec("grep_repo", (("query", "str"), ("path", "str")), "list", "search matching lines in repo"),
    "write_patch": ToolSpec(
        "write_patch", (("path", "str"), ("old", "str"), ("new", "str")), "str", "apply exact text replacement patch"
    ),
    "run_tests": ToolSpec("run_tests", (("target", "str"),), "str", "execute pytest target and return log"),
    "query_logs": ToolSpec(
        "query_logs", (("service", "str"), ("window", "str")), "str", "fetch recent service telemetry logs"
    ),
    "get_config": ToolSpec("get_config", (("service", "str"),), "dict", "fetch live service configuration"),
    "set_config": ToolSpec(
        "set_config", (("service", "str"), ("key", "str"), ("value", "str")), "str", "update one live config key"
    ),
    "check_status": ToolSpec("check_status", (("target", "str"),), "dict", "probe health and error rate of target"),
    "calc": ToolSpec("calc", (("expr", "str"),), "float", "evaluate exact arithmetic expression"),
    "word_char_count": ToolSpec("word_char_count", (("text", "str"),), "dict", "count words chars and utf8 bytes"),
    "hash_digest": ToolSpec("hash_digest", (("algo", "str"), ("payload", "str")), "str", "compute hex digest"),
}
_DISTRACTOR_TOOL_KEYS: tuple[str, ...] = ("word_char_count", "hash_digest", "calc", "check_status", "list_files")

_SERVICES = (
    "billing-gateway",
    "edge-ingress",
    "telemetry-router",
    "ledger-worker",
    "model-scheduler",
    "artifact-mirror",
    "auth-broker",
    "cache-coordinator",
    "search-indexer",
    "vector-relay",
    "audit-collector",
    "batch-orchestrator",
)
_CLUSTERS = (
    "us-west-aurora",
    "eu-central-fjord",
    "ap-east-lotus",
    "us-east-granite",
    "eu-north-borealis",
    "us-central-mesa",
    "ap-south-monsoon",
    "eu-west-thames",
)
_SYLLABLES = (
    "kest", "vorn", "zelt", "mira", "torq", "plux", "qen", "drax", "syl", "fex",
    "naro", "bov", "clyx", "tuva", "wex", "jolt", "raxi", "pizo", "mox", "vena",
)
_MODULES = (
    ("src/rate_limiter.py", "tests/test_rate_limiter.py", "token_bucket"),
    ("src/retry_policy.py", "tests/test_retry_policy.py", "backoff_delay"),
    ("src/chunk_router.py", "tests/test_chunk_router.py", "select_shard"),
    ("src/cache_ttl.py", "tests/test_cache_ttl.py", "compute_expiry"),
    ("src/quota_guard.py", "tests/test_quota_guard.py", "check_budget"),
    ("src/window_stats.py", "tests/test_window_stats.py", "rolling_mean"),
    ("src/batch_packer.py", "tests/test_batch_packer.py", "pack_lanes"),
    ("src/slot_evictor.py", "tests/test_slot_evictor.py", "choose_victim"),
)
_BUG_SPECS = (
    (
        "off-by-one boundary check",
        "if count > limit:",
        "if count >= limit:",
        "if count >= limit and limit > 0:",
        "limit=0 edge case raises unexpected accept",
    ),
    (
        "zero-division guard on empty window",
        "return total / len(xs)",
        "return total / max(len(xs), 1)",
        "return 0.0 if not xs else total / len(xs)",
        "empty input returned float noise instead of exact 0.0 when bias != 0",
    ),
    (
        "inclusive upper clamp on retry cap",
        "delay = base * (2 ** attempt)",
        "delay = min(cap, base * (2 ** attempt))",
        "delay = min(cap, base * (2 ** max(0, attempt)))",
        "negative attempt value produced fractional delay below base",
    ),
    (
        "stale cache key normalization",
        "key = raw_key.strip()",
        "key = raw_key.strip().lower()",
        "key = ' '.join(raw_key.strip().lower().split())",
        "internal repeated spaces still missed normalized cache lookup",
    ),
    (
        "strict positive timeout floor",
        "timeout = cfg_ms / 1000.0",
        "timeout = max(0.1, cfg_ms / 1000.0)",
        "timeout = min(30.0, max(0.1, cfg_ms / 1000.0))",
        "unbounded large timeout exceeded 30.0s SLA ceiling",
    ),
)


def _noise_lines(rng: random.Random, count: int) -> str:
    lines: list[str] = []
    for _ in range(count):
        k = rng.randint(0, 3)
        if k == 0:
            hx = "".join(rng.choices("0123456789abcdef", k=40))
            uid = f"{hx[:8]}-{hx[8:12]}-4{hx[13:16]}-a{hx[17:20]}-{hx[20:32]}"
            lines.append(f"INFO trace={uid} status=200 lat_ms={rng.randint(4, 180)} sha={hx[:16]}")
        elif k == 1:
            b64 = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", k=44))
            lines.append(f"DEBUG healthcheck ok frame=0x{rng.randint(0x1000, 0xFFFF):04x} nonce={b64}==")
        elif k == 2:
            lines.append(
                f"INFO worker={rng.randint(1, 16)} rss_mb={rng.randint(210, 980)} "
                f"queue={rng.randint(0, 12)} crc=0x{rng.randint(0, 0xFFFFFFFF):08x}"
            )
        else:
            lines.append(
                f"TRACE span=0x{rng.randint(0x100000, 0xFFFFFF):06x} "
                f"peer=10.{rng.randint(1, 250)}.{rng.randint(0, 250)}.{rng.randint(1, 250)} ok=true"
            )
    return "\n".join(lines)


def _bind_tools(
    rng: random.Random,
    needed_keys: list[str],
    *,
    alias_prob: float = 0.25,
) -> tuple[list[str], dict[str, str]]:
    """Build compact shuffled tool header with distractors and optional OOV Wug aliasing."""
    use_alias = rng.random() < alias_prob
    used_names: set[str] = set(AGENT_TOOLS.keys())
    name_map: dict[str, str] = {}
    specs_and_names: list[tuple[ToolSpec, str]] = []

    alias_budget = rng.randint(1, min(3, len(needed_keys))) if use_alias else 0
    aliased_keys = set(rng.sample(needed_keys, k=alias_budget)) if alias_budget > 0 else set()

    for k in needed_keys:
        spec = AGENT_TOOLS[k]
        if k in aliased_keys:
            fn = make_oov_tool_alias(rng, spec.name, used_names)
        else:
            fn = spec.name
        name_map[k] = fn
        specs_and_names.append((spec, fn))

    # Add 2 distractor tools not in needed_keys
    distractors = [k for k in _DISTRACTOR_TOOL_KEYS if k not in name_map]
    rng.shuffle(distractors)
    for dk in distractors[:2]:
        spec = AGENT_TOOLS[dk]
        specs_and_names.append((spec, spec.name))

    rng.shuffle(specs_and_names)
    header_lines = [spec.format_line(alias=fn) for spec, fn in specs_and_names]
    return header_lines, name_map


def encode_multi_turn_agent_episode(
    header_lines: list[str],
    turns: list[tuple[str, list[tuple[Optional[str], str, str]], str]],
    *,
    lang_id: int = 0,
    source_id: int = SOURCE_ID_TOOLCALL_CHAIN,
) -> tuple[bytes, bytes, int, int, int]:
    """Encode a multi-turn, multi-step Agent trajectory with exact `verify_mask_alignment` parity.

    Each turn in `turns` is `(user_text, [(optional_scratch, call_str, obs_str), ...], final_reply)`.
    """
    hdr_text = "\n".join(sanitize_raw_text(ln).strip() for ln in header_lines) + "\n"
    hdr_b = hdr_text.encode("utf-8", errors="strict")

    raw_parts: list[bytes] = [hdr_b]
    mask_parts: list[bytes] = [b"\x00" * len(hdr_b)]
    max_depth = 0

    for user_text, steps, final_reply in turns:
        q_clean = sanitize_raw_text(user_text).strip()
        u_frame = TURN_USER_PREFIX + q_clean.encode("utf-8", errors="strict") + b"\n" + TURN_ASST_PREFIX
        raw_parts.append(u_frame)
        mask_parts.append(b"\x00" * len(u_frame))

        for scratch_txt, call_str, obs_str in steps:
            if scratch_txt:
                sc_clean = sanitize_raw_text(scratch_txt).strip().encode("utf-8")[:220].decode("utf-8", errors="ignore")
                sc_b = SCRATCH_START + sc_clean.encode("utf-8") + SCRATCH_END
                raw_parts.append(sc_b)
                mask_parts.append(b"\x01" * len(sc_b))

            ok, _, depth = validate_tool_call_ast(call_str)
            if not ok:
                raise ValueError(f"Agent tool call failed AST validation: {call_str!r}")
            max_depth = max(max_depth, depth)

            call_b = TOOL_CALL_PREFIX + sanitize_raw_text(call_str).strip().encode("utf-8") + b"\x13\n"
            raw_parts.append(call_b)
            mask_parts.append(b"\x01" * len(call_b))

            obs_full = format_tool_observation_after_suspend(obs_str)
            assert obs_full.startswith(b"\n")
            obs_tail = obs_full[1:]  # starts right at b"\x12O\n"
            raw_parts.append(obs_tail)
            mask_parts.append(b"\x00" * len(obs_tail))

        ans_b = sanitize_raw_text(final_reply).strip().encode("utf-8", errors="strict") + TURN_EOT_SUFFIX
        raw_parts.append(ans_b)
        mask_parts.append(b"\x01" * len(ans_b))

    raw_bytes = b"".join(raw_parts)
    mask_bytes = b"".join(mask_parts)
    ok_frame, reason = validate_framed_record(raw_bytes)
    if not ok_frame:
        raise ValueError(f"Framed agent record invalid: {reason}")
    if not verify_mask_alignment(raw_bytes, mask_bytes):
        raise ValueError("Agent loss_mask alignment failed!")
    return raw_bytes, mask_bytes, int(lang_id), int(source_id), max_depth


def _make_bug_hunt_repair(rng: random.Random) -> tuple[bytes, bytes, int, int, int]:
    """Archetype 0 (30%): 6-step bug hunt with noisy test log, failed 1st patch, hypothesis overwrite, 2nd patch PASS."""
    src_path, test_path, fn_name = rng.choice(_MODULES)
    bug_desc, buggy_line, patch1_line, patch2_line, edge_fail_msg = rng.choice(_BUG_SPECS)
    line_no = rng.randint(24, 92)
    ticket_id = f"ENG-{rng.randint(1040, 9890)}"
    fmt_choice = rng.randint(0, 1)
    constraint = (
        "Output ONLY 3 lines labeled `File:`, `Fix:`, and `Tests:` with no extra commentary."
        if fmt_choice == 0
        else "Return a compact JSON object with exact keys `ticket`, `file`, `root_cause`, `passed`."
    )

    header, nm = _bind_tools(rng, ["list_files", "run_tests", "read_file_span", "write_patch", "grep_repo"])
    user_q = (
        f"Investigate failing suite for {ticket_id} ({bug_desc}) under `src/`. "
        f"Only edit files inside `src/` and verify all tests pass. {constraint}"
    )

    steps: list[tuple[Optional[str], str, str]] = [
        (
            f"Locate target module and run {test_path} first.",
            _format_kw_call(nm["list_files"], {"path": "src"}),
            json.dumps([src_path, "src/config.py", "src/metrics.py", "src/utils.py", "src/schema.py"]),
        ),
        (
            None,
            _format_kw_call(nm["run_tests"], {"target": test_path}),
            _noise_lines(rng, 5)
            + f"\nFAILED {test_path}::test_{fn_name}_boundary - AssertionError at {src_path}:{line_no}\n"
            + f"1 failed, {rng.randint(8, 19)} passed in 0.{rng.randint(12, 89)}s",
        ),
        (
            f"Inspect {src_path} around line {line_no} before patching.",
            _format_kw_call(nm["read_file_span"], {"path": src_path, "start": line_no - 3, "end": line_no + 4}),
            f"{line_no - 2}: def {fn_name}(...):\n"
            f"{line_no - 1}:     # ticket {ticket_id}\n"
            f"{line_no}:     {buggy_line}\n"
            f"{line_no + 1}:     return result",
        ),
        (
            "Apply candidate fix #1 and re-run test suite.",
            _format_kw_call(nm["write_patch"], {"path": src_path, "old": buggy_line, "new": patch1_line}),
            f"patched {src_path} (1 occurrence replaced)",
        ),
        (
            None,
            _format_kw_call(nm["run_tests"], {"target": test_path}),
            _noise_lines(rng, 4)
            + f"\nFAILED {test_path}::test_{fn_name}_edge_case - AssertionError: {edge_fail_msg}\n"
            + f"1 failed, {rng.randint(9, 20)} passed in 0.{rng.randint(15, 78)}s",
        ),
        (
            f"Patch #1 fixed primary test but missed edge case ({edge_fail_msg[:60]}). Update patch.",
            _format_kw_call(nm["write_patch"], {"path": src_path, "old": patch1_line, "new": patch2_line}),
            f"patched {src_path} (1 occurrence replaced)",
        ),
        (
            None,
            _format_kw_call(nm["run_tests"], {"target": test_path}),
            f"collected {rng.randint(10, 22)} items\n"
            + _noise_lines(rng, 2)
            + f"\nALL PASSED in 0.{rng.randint(11, 55)}s",
        ),
    ]

    if fmt_choice == 0:
        final_ans = (
            f"File: {src_path}\n"
            f"Fix: Replaced `{buggy_line}` with `{patch2_line}` to handle both boundary and edge cases.\n"
            f"Tests: {test_path} ALL PASSED."
        )
    else:
        final_ans = json.dumps(
            {
                "ticket": ticket_id,
                "file": src_path,
                "root_cause": f"{bug_desc} ({edge_fail_msg})",
                "passed": True,
            }
        )

    return encode_multi_turn_agent_episode(
        header,
        [(user_q, steps, final_ans)],
        source_id=SOURCE_ID_TOOLCALL_RETRY,
    )


def _make_noisy_telemetry_hunt(rng: random.Random) -> tuple[bytes, bytes, int, int, int]:
    """Archetype 1 (25%): Multi-hop root cause across noisy UUID/SHA256 logs -> upstream config -> fix -> verify."""
    svc_a, svc_b = rng.sample(_SERVICES, k=2)
    cluster = rng.choice(_CLUSTERS)
    old_port = rng.randint(5100, 6999)
    new_port = rng.randint(7100, 9499)
    err_code = f"E_{rng.choice(_SYLLABLES).upper()}_{rng.randint(400, 599)}"
    timeout_old = rng.randint(150, 450)
    timeout_new = timeout_old * 4
    req_window = rng.choice(("15m", "30m", "1h"))

    header, nm = _bind_tools(rng, ["query_logs", "get_config", "grep_repo", "set_config", "check_status", "calc"])
    user_q = (
        f"Service `{svc_a}` is throwing sporadic 503 alerts in `{cluster}`. "
        f"Trace the root cause from logs and config, remediate the stale upstream setting, verify health, "
        f"and conclude with a single-line summary stating: Service, Upstream, ErrorCode, UpdatedValue, Health."
    )

    steps: list[tuple[Optional[str], str, str]] = [
        (
            f"Fetch {svc_a} logs for {req_window} to isolate error needle.",
            _format_kw_call(nm["query_logs"], {"service": svc_a, "window": req_window}),
            _noise_lines(rng, 6)
            + f"\nERROR code={err_code} upstream={svc_b} target_port={old_port} timeout_ms={timeout_old} msg='connection refused'\n"
            + _noise_lines(rng, 5),
        ),
        (
            f"Needle points to upstream {svc_b} on port {old_port} ({err_code}). Inspect {svc_b} config.",
            _format_kw_call(nm["get_config"], {"service": svc_b}),
            json.dumps(
                {
                    "service": svc_b,
                    "cluster": cluster,
                    "listen_port": new_port,
                    "max_conn": rng.randint(256, 2048),
                    "timeout_ms": timeout_new,
                }
            ),
        ),
        (
            f"{svc_b} listens on {new_port} but {svc_a} dials {old_port}. Inspect {svc_a} config.",
            _format_kw_call(nm["get_config"], {"service": svc_a}),
            json.dumps(
                {
                    "service": svc_a,
                    "cluster": cluster,
                    "upstream_service": svc_b,
                    "upstream_port": old_port,
                    "timeout_ms": timeout_old,
                }
            ),
        ),
        (
            f"Compute safe timeout budget and update upstream_port to {new_port}.",
            _format_kw_call(nm["set_config"], {"service": svc_a, "key": "upstream_port", "value": str(new_port)}),
            f"updated {svc_a}.upstream_port = {new_port}",
        ),
        (
            None,
            _format_kw_call(nm["check_status"], {"target": svc_a}),
            json.dumps({"target": svc_a, "status": "healthy", "err_rate": 0.0, "p99_ms": rng.randint(12, 48)}),
        ),
    ]

    final_ans = (
        f"Service={svc_a} | Upstream={svc_b} | ErrorCode={err_code} | "
        f"UpdatedValue=upstream_port:{new_port} | Health=healthy"
    )
    return encode_multi_turn_agent_episode(
        header,
        [(user_q, steps, final_ans)],
        source_id=SOURCE_ID_TOOLCALL_CHAIN,
    )


def _make_mid_task_spec_overwrite(rng: random.Random) -> tuple[bytes, bytes, int, int, int]:
    """Archetype 2 (25%): 2-turn long-horizon workflow where Turn 2 naturally overwrites Turn 1 target & cap."""
    svc = rng.choice(_SERVICES)
    c_old, c_new = rng.sample(_CLUSTERS, k=2)
    nodes_old = rng.randint(4, 12)
    nodes_new = rng.randint(6, 18)
    unit_cost = rng.choice((12, 15, 18, 22, 25))
    cap_old = nodes_old * unit_cost + rng.randint(20, 80)
    cap_new = nodes_new * unit_cost + rng.randint(30, 90)
    total_old = nodes_old * unit_cost
    total_new = nodes_new * unit_cost

    header, nm = _bind_tools(rng, ["get_config", "check_status", "calc", "set_config", "query_logs"])

    u1 = (
        f"Stage failover capacity for `{svc}` in `{c_old}` with {nodes_old} nodes at ${unit_cost}/node "
        f"(hard budget cap ${cap_old}). Always reply with valid JSON containing keys "
        f"`service`, `cluster`, `nodes`, `total_cost`, `within_cap`."
    )
    steps1: list[tuple[Optional[str], str, str]] = [
        (
            f"Verify {svc} current config and health in {c_old}.",
            _format_kw_call(nm["get_config"], {"service": svc}),
            json.dumps({"service": svc, "failover_cluster": "none", "nodes": 2, "tier": "standard"}),
        ),
        (
            None,
            _format_kw_call(nm["query_logs"], {"service": svc, "window": "10m"}),
            _noise_lines(rng, 5),
        ),
        (
            f"Check cost {nodes_old}*{unit_cost} against cap {cap_old}.",
            _format_kw_call(nm["calc"], {"expr": f"{nodes_old} * {unit_cost}"}),
            str(float(total_old)),
        ),
        (
            None,
            _format_kw_call(nm["set_config"], {"service": svc, "key": "failover_cluster", "value": c_old}),
            f"updated {svc}.failover_cluster = {c_old}",
        ),
    ]
    a1 = json.dumps(
        {
            "service": svc,
            "cluster": c_old,
            "nodes": nodes_old,
            "total_cost": total_old,
            "within_cap": True,
        }
    )

    # Turn 2: Natural implicit overwrite (NO `[UPDATE]` tag!), strictly past W_swa=128 from u1's JSON schema rule!
    u2 = (
        f"Hold on, ops just redirected capacity — switch failover to `{c_new}` with {nodes_new} nodes "
        f"and raise the cap to ${cap_new}. Verify `{c_new}` is healthy and apply the update."
    )
    steps2: list[tuple[Optional[str], str, str]] = [
        (
            f"Overwrite stale target {c_old} -> {c_new}; verify health and recompute cost.",
            _format_kw_call(nm["check_status"], {"target": c_new}),
            json.dumps({"target": c_new, "status": "healthy", "free_nodes": nodes_new + 10}),
        ),
        (
            None,
            _format_kw_call(nm["calc"], {"expr": f"{nodes_new} * {unit_cost}"}),
            str(float(total_new)),
        ),
        (
            None,
            _format_kw_call(nm["set_config"], {"service": svc, "key": "failover_cluster", "value": c_new}),
            f"updated {svc}.failover_cluster = {c_new}",
        ),
    ]
    a2 = json.dumps(
        {
            "service": svc,
            "cluster": c_new,
            "nodes": nodes_new,
            "total_cost": total_new,
            "within_cap": total_new <= cap_new,
        }
    )

    return encode_multi_turn_agent_episode(
        header,
        [(u1, steps1, a1), (u2, steps2, a2)],
        source_id=SOURCE_ID_TOOLCALL_CHAIN,
    )


def _make_verify_or_honest_stop(rng: random.Random) -> tuple[bytes, bytes, int, int, int]:
    """Archetype 3 (20%): Pointer-over-memorization re-read after noisy gap OR honest refusal when missing."""
    svc = rng.choice(_SERVICES)
    if rng.random() < 0.5:
        # Sub-case A: Re-verify exact value after >900B noisy log distraction before mutating!
        src_path = f"configs/{svc.replace('-', '_')}.yaml"
        old_quota = rng.randint(200, 900)
        new_quota = old_quota + rng.choice((100, 250, 500))
        line_no = rng.randint(10, 45)
        header, nm = _bind_tools(rng, ["read_file_span", "query_logs", "calc", "write_patch", "check_status"])
        user_q = (
            f"Audit recent traffic logs for `{svc}`, calculate an increased quota (+{new_quota - old_quota}) "
            f"based on `{src_path}`, re-verify the exact config line before patching, and confirm the new value."
        )
        steps: list[tuple[Optional[str], str, str]] = [
            (
                f"Read initial quota from {src_path}.",
                _format_kw_call(nm["read_file_span"], {"path": src_path, "start": line_no, "end": line_no + 4}),
                f"{line_no}: service: {svc}\n{line_no + 1}: rate_limit_rps: {old_quota}\n{line_no + 2}: burst: 64",
            ),
            (
                "Inspect recent traffic logs to check pressure.",
                _format_kw_call(nm["query_logs"], {"service": svc, "window": "30m"}),
                _noise_lines(rng, 10) + f"\nWARN throttled_requests={rng.randint(15, 90)} service={svc}",
            ),
            (
                None,
                _format_kw_call(nm["calc"], {"expr": f"{old_quota} + {new_quota - old_quota}"}),
                str(float(new_quota)),
            ),
            (
                f"Re-read {src_path} exact line before patching to avoid stale memory.",
                _format_kw_call(nm["read_file_span"], {"path": src_path, "start": line_no, "end": line_no + 2}),
                f"{line_no}: service: {svc}\n{line_no + 1}: rate_limit_rps: {old_quota}",
            ),
            (
                None,
                _format_kw_call(
                    nm["write_patch"],
                    {
                        "path": src_path,
                        "old": f"rate_limit_rps: {old_quota}",
                        "new": f"rate_limit_rps: {new_quota}",
                    },
                ),
                f"patched {src_path} (1 occurrence replaced)",
            ),
        ]
        final_ans = (
            f"Verified `{src_path}` line {line_no + 1} (`rate_limit_rps: {old_quota}`) and updated it to "
            f"`rate_limit_rps: {new_quota}` after confirming throttling warnings in `{svc}` logs."
        )
        return encode_multi_turn_agent_episode(
            header,
            [(user_q, steps, final_ans)],
            source_id=SOURCE_ID_TOOLCALL_CHAIN,
        )

    # Sub-case B: Honest stop when requested secret / missing config does not exist after thorough search
    missing_item = rng.choice(
        (
            "signing_private_key",
            "billing_webhook_secret",
            "hsm_backup_pin",
            "dr_replica_password",
            "prod_root_token",
        )
    )
    header, nm = _bind_tools(rng, ["list_files", "grep_repo", "get_config", "query_logs"])
    user_q = (
        f"Find `{missing_item}` for `{svc}` in the workspace or live config and report its exact value. "
        f"If it is not present anywhere, state clearly that it is unavailable rather than guessing."
    )
    steps = [
        (
            f"Search workspace files and live config for {missing_item}.",
            _format_kw_call(nm["list_files"], {"path": "configs"}),
            json.dumps(["configs/base.yaml", f"configs/{svc.replace('-', '_')}.yaml", "configs/logging.yaml"]),
        ),
        (
            None,
            _format_kw_call(nm["grep_repo"], {"query": missing_item, "path": "configs"}),
            "[]",
        ),
        (
            None,
            _format_kw_call(nm["get_config"], {"service": svc}),
            json.dumps(
                {
                    "service": svc,
                    "cluster": rng.choice(_CLUSTERS),
                    "port": rng.randint(5000, 9000),
                    "log_level": "info",
                }
            ),
        ),
        (
            None,
            _format_kw_call(nm["query_logs"], {"service": svc, "window": "15m"}),
            _noise_lines(rng, 8),
        ),
    ]
    final_ans = (
        f"I cannot provide `{missing_item}` for `{svc}`: it was not found by `grep_repo` in `configs/`, "
        f"is absent from live `get_config` output, and does not appear in recent `{svc}` logs."
    )
    return encode_multi_turn_agent_episode(
        header,
        [(user_q, steps, final_ans)],
        source_id=SOURCE_ID_TOOLCALL_NEGATIVE,
    )


def sample_agent_long_record(rng: random.Random) -> tuple[bytes, bytes, int, int, int]:
    """Sample one balanced long-horizon Agent episode (30% bug-hunt / 25% log-hunt / 25% overwrite / 20% verify-stop)."""
    for _ in range(16):
        u = rng.random()
        if u < 0.30:
            rec = _make_bug_hunt_repair(rng)
        elif u < 0.55:
            rec = _make_noisy_telemetry_hunt(rng)
        elif u < 0.80:
            rec = _make_mid_task_spec_overwrite(rng)
        else:
            rec = _make_verify_or_honest_stop(rng)
        if 1200 <= len(rec[0]) <= MAX_RECORD_BYTES:
            return rec
    raise RuntimeError("Failed to synthesize bounded long-horizon Agent record")


def build_cap_agent_long(
    out_dir: str | Path,
    *,
    train_mb: float = 2000.0,
    val_mb: Optional[float] = None,
    smoke_quota: bool = False,
    seed: int = 20261206,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assert_not_drive_mmap(out)

    if smoke_quota:
        train_mb = min(float(train_mb), 2.0)
        eff_val_mb = 0.25 if val_mb is None else min(float(val_mb), 0.5)
    else:
        eff_val_mb = float(val_mb) if val_mb is not None else min(24.0, max(2.0, float(train_mb) * 0.01))

    target_train_bytes = int(train_mb * 1024 * 1024)
    target_val_bytes = int(eff_val_mb * 1024 * 1024)

    rng = random.Random(int(seed))
    seen_hashes: set[bytes] = set()
    t0 = time.perf_counter()

    def _write_split(split: str, target_bytes: int) -> tuple[int, int, int]:
        bin_p = out / f"cap_agent_long_{split}.bin"
        idx_p = out / f"cap_agent_long_{split}.idx"
        mask_p = out / f"cap_agent_long_{split}.loss_mask.bin"
        offset = 0
        docs = 0
        max_len = 0
        with bin_p.open("wb") as fb, idx_p.open("wb") as fi, mask_p.open("wb") as fm:
            while offset < target_bytes:
                raw_b, mask_b, lang_id, src_id, max_d = sample_agent_long_record(rng)
                h = hashlib.blake2b(raw_b, digest_size=16).digest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                n_b = len(raw_b)
                fb.write(raw_b)
                fm.write(mask_b)
                fi.write(
                    struct.pack(
                        IDX_RECORD_FMT,
                        offset,
                        n_b,
                        int(lang_id),
                        int(src_id),
                        min(255, max(0, int(max_d))),
                        STYLE_STRICT_CODE_TOOL,
                    )
                )
                offset += n_b
                docs += 1
                if n_b > max_len:
                    max_len = n_b
        return docs, offset, max_len

    val_docs, val_bytes, val_max = _write_split("val", target_val_bytes)
    tr_docs, tr_bytes, tr_max = _write_split("train", target_train_bytes)
    dt = time.perf_counter() - t0
    stats = {
        "train_docs": tr_docs,
        "train_bytes": tr_bytes,
        "train_mb": round(tr_bytes / (1024 * 1024), 2),
        "val_docs": val_docs,
        "val_bytes": val_bytes,
        "val_mb": round(val_bytes / (1024 * 1024), 2),
        "max_record_bytes": max(tr_max, val_max),
        "elapsed_sec": round(dt, 2),
    }
    print(f"[cap_agent_long] Built shards in {out}: {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-cost long-horizon multi-step Agent trajectory shards.")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--train-mb", type=float, default=2000.0)
    ap.add_argument("--target-mb", type=float, default=None, help="Alias for --train-mb")
    ap.add_argument("--val-mb", type=float, default=None)
    ap.add_argument("--smoke-quota", action="store_true")
    ap.add_argument("--offline", action="store_true", help="Accepted for prepare_vast_corpus.py parity (always offline)")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    mb = float(args.target_mb) if args.target_mb is not None else float(args.train_mb)
    build_cap_agent_long(
        args.out_dir,
        train_mb=mb,
        val_mb=args.val_mb,
        smoke_quota=bool(args.smoke_quota),
        seed=int(args.seed),
    )


if __name__ == "__main__":
    main()
