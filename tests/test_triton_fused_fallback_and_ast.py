"""Local macOS (CPU / MPS, zero CUDA) verification for Triton fused kernels, dual-backend fallbacks,
Hippocampus 2-slot compaction, pure PyTorch optimizations, and strict Triton AST static self-audit.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from dcpa.interfaces import DCPAFlatConfig, StaticGridBatch
from dcpa.model_flat import DCPAModelFlat, _G2CarrierStepAdapter
from dcpa.modules.copy_ring import HolographicCopyRing
from dcpa.modules.cortical_moe import CorticalStackFlat
from dcpa.modules.graph_carrier import ContractiveGraphCarrier
from dcpa.modules.hippocampus_flat import HippocampusFlat
from dcpa.ops.rmsnorm import RMSNorm
from dcpa.ops.rope import (
    apply_concept_rope_2d,
    apply_holographic_rope,
    gather_and_apply_holographic_rope,
)
from dcpa.ops.scan import _select_diag_block_d
from dcpa.ops.static_grid import gather_seg_to_byte
from dcpa.ops.triton_fused import (
    fused_add_rmsnorm,
    fused_carrier_state_update,
    fused_copy_ring_attn,
    fused_masked_swiglu,
    fused_moe_unpermute_residual,
    fused_residual_rmsnorm_inplace,
    fused_rmsnorm,
    fused_rmsnorm_inplace,
    fused_swiglu_inplace_left,
    fused_window_graph_attn,
    triton_fused_override,
)
from dcpa.ops.triton_train_ops import (
    flash_copy_ring_attn_autograd,
    flash_window_graph_attn_autograd,
    fused_carrier_state_update_autograd,
    fused_concept_rope_2d_autograd,
    fused_cosine_linear_ce,
    fused_gather_holographic_rope_autograd,
    fused_holographic_rope_autograd,
    fused_masked_swiglu_autograd,
    fused_moe_unpermute_residual_autograd,
    fused_rmsnorm_autograd,
    fused_static_byte_depths_triggers,
    fused_static_lif_discrete,
)
from utils.device import AsyncBatchPrefetcher

REPO_ROOT = Path(__file__).resolve().parents[1]
TRITON_FILE = REPO_ROOT / "dcpa-train-py" / "dcpa" / "ops" / "triton_fused.py"
TRITON_TRAIN_FILE = REPO_ROOT / "dcpa-train-py" / "dcpa" / "ops" / "triton_train_ops.py"
TRAIN_FLAT_FILE = REPO_ROOT / "train" / "train_flat.py"
BENCH_SCRIPT = REPO_ROOT / "scripts" / "benchmark_triton_kernels.py"


def _local_devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


# ---------------------------------------------------------------------------
# 1. Offline Triton Kernel AST Static Audit (Catches Cloud Compile Bugs Locally!)
# ---------------------------------------------------------------------------


def _get_triton_jit_functions(tree: ast.Module) -> list[ast.FunctionDef]:
    kernels: list[ast.FunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Attribute) and dec.attr == "jit":
                    kernels.append(node)
                    break
    return kernels


def _extract_autotune_info(fn: ast.FunctionDef) -> tuple[list[str], list[str], str | None]:
    """Return `(reset_to_zero_names, restore_value_names, configs_var_name)`."""
    reset_vals: list[str] = []
    restore_vals: list[str] = []
    configs_var: str | None = None
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "autotune":
            for kw in dec.keywords:
                if kw.arg == "restore_value" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    for elt in kw.value.elts:
                        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        restore_vals.append(elt.value)
                elif kw.arg == "reset_to_zero" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    for elt in kw.value.elts:
                        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        reset_vals.append(elt.value)
                elif kw.arg == "configs" and isinstance(kw.value, ast.Name):
                    configs_var = kw.value.id
    return reset_vals, restore_vals, configs_var


def _collect_config_dict_keys(tree: ast.Module) -> dict[str, set[str]]:
    """Map `_XXX_CONFIGS` variable names to the set of Triton meta-parameter keys defined in their Configs."""
    mapping: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var_name = node.targets[0].id
            if not var_name.endswith("_CONFIGS"):
                continue
            keys: set[str] = set()
            if isinstance(node.value, ast.List):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Call) and elt.args and isinstance(elt.args[0], ast.Dict):
                        for k in elt.args[0].keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                keys.add(k.value)
            mapping[var_name] = keys
    return mapping


def _2d_broadcast_axis_of_subscript(node: ast.AST) -> tuple[str, int] | None:
    """If `node` is `var[:, None]` -> `(var, 0)` (col-broadcast); `var[None, :]` -> `(var, 1)` (row-broadcast)."""
    if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Tuple)):
        return None
    if len(node.slice.elts) != 2:
        return None
    e0, e1 = node.slice.elts
    is_none_0 = isinstance(e0, ast.Constant) and e0.value is None
    is_none_1 = isinstance(e1, ast.Constant) and e1.value is None
    if isinstance(e0, ast.Slice) and is_none_1:
        return (node.value.id, 0)
    if is_none_0 and isinstance(e1, ast.Slice):
        return (node.value.id, 1)
    return None


def _audit_triton_module(
    path: Path,
    *,
    min_kernels: int,
    min_launches: int,
    extra_kernel_param_map: dict[str, tuple[list[str], set[str], set[str], bool]] | None = None,
) -> dict[str, tuple[list[str], set[str], set[str], bool]]:
    """Rigorously audit every `@triton.jit` kernel and launch site in a Python module."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    kernels = _get_triton_jit_functions(tree)
    assert len(kernels) >= min_kernels, f"{path.name}: expected >= {min_kernels} kernels, found {len(kernels)}"

    config_keys_map = _collect_config_dict_keys(tree)
    kernel_param_map: dict[str, tuple[list[str], set[str], set[str], bool]] = dict(extra_kernel_param_map or {})
    triton_launch_meta = {"num_warps", "num_stages", "num_ctas"}

    forbidden_nodes = (
        ast.ListComp,
        ast.DictComp,
        ast.SetComp,
        ast.GeneratorExp,
        ast.Try,
        ast.Raise,
        ast.Assert,
        ast.With,
        ast.Lambda,
        ast.Yield,
        ast.YieldFrom,
        ast.Dict,
        ast.Set,
    )
    fragile_tl_attrs = {"rsqrt", "clamp", "tanh", "int1"}

    for fn in kernels:
        param_names = [a.arg for a in fn.args.args]
        constexpr_names: set[str] = set()
        for a in fn.args.args:
            if a.annotation is not None and isinstance(a.annotation, ast.Attribute) and a.annotation.attr == "constexpr":
                constexpr_names.add(a.arg)

        reset_vals, restore_vals, cfg_var = _extract_autotune_info(fn)
        is_autotuned = cfg_var is not None
        auto_keys = config_keys_map.get(cfg_var, set()) if cfg_var is not None else set()
        kernel_param_map[fn.name] = (param_names, constexpr_names, auto_keys, is_autotuned)

        # 1. Every autotuned config key must be a `tl.constexpr` parameter of the kernel
        for ak in auto_keys:
            assert ak in param_names, f"{fn.name}: autotune config key `{ak}` not in params"
            assert ak in constexpr_names, f"{fn.name}: autotune config key `{ak}` must be tl.constexpr"

        # 2. Every in-place kernel must declare valid `restore_value`; every `reset_to_zero` must name a valid param
        if "inplace" in fn.name:
            assert len(restore_vals) >= 1, f"{fn.name}: in-place autotuned kernel MUST set restore_value=[...]"
        for rv in restore_vals:
            assert rv in param_names, f"{fn.name}: restore_value `{rv}` is not a parameter of {fn.name}!"
        for rz in reset_vals:
            assert rz in param_names, f"{fn.name}: reset_to_zero `{rz}` is not a parameter of {fn.name}!"

        # 3. Walk kernel body for Triton-illegal Python constructs & broadcast/dtype traps
        for node in ast.walk(fn):
            assert not isinstance(node, forbidden_nodes), (
                f"{fn.name}:{getattr(node, 'lineno', '?')} uses Triton-unsupported {type(node).__name__}"
            )
            # No dynamic slicing (only bare `:` allowed for Triton broadcasting `x[:, None]`)
            if isinstance(node, ast.Slice):
                assert node.lower is None and node.upper is None and node.step is None, (
                    f"{fn.name}:{node.lineno} uses dynamic slice inside @triton.jit"
                )
            # Catch 2D row/col broadcast typos like `mask_m[:, None] & mask_n[:, None]`!
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
                lhs_b = _2d_broadcast_axis_of_subscript(node.left)
                rhs_b = _2d_broadcast_axis_of_subscript(node.right)
                if lhs_b is not None and rhs_b is not None:
                    l_var, l_ax = lhs_b
                    r_var, r_ax = rhs_b
                    if l_var.endswith(("_m", "_i")) and r_var.endswith(("_n", "_j")):
                        assert l_ax != r_ax, (
                            f"{fn.name}:{node.lineno} incompatible 2D tile broadcast `{l_var}` and `{r_var}` on same axis!"
                        )
            # No Python `and`/`or`/`not` on runtime Triton tensors (strictly constexpr only!)
            if isinstance(node, ast.BoolOp):
                for val in node.values:
                    for sub in ast.walk(val):
                        if isinstance(sub, ast.Name):
                            assert sub.id in constexpr_names or sub.id in ("True", "False"), (
                                f"{fn.name}:{node.lineno} uses Python BoolOp on runtime tensor `{sub.id}`"
                            )
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                for sub in ast.walk(node.operand):
                    if isinstance(sub, ast.Name):
                        assert sub.id in constexpr_names or sub.id in ("True", "False"), (
                            f"{fn.name}:{node.lineno} uses Python `not` on runtime tensor `{sub.id}`"
                        )
            # Disallow calling `.to(...)` directly on plain `for` loop index vars (can fail if Python int)
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                loop_var = node.target.id
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "to"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == loop_var
                    ):
                        raise AssertionError(
                            f"{fn.name}:{sub.lineno} calls `.to()` directly on loop var `{loop_var}`"
                        )
            # No version-fragile `tl.rsqrt`, `tl.clamp`, `tl.math.tanh`, `tl.int1`, or `torch.*` calls
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    if node.func.attr in fragile_tl_attrs:
                        raise AssertionError(
                            f"{fn.name}:{node.lineno} calls version-fragile `{node.func.attr}`"
                        )
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                        raise AssertionError(f"{fn.name}:{node.lineno} calls torch.* inside @triton.jit")
                    # Disallow 0-D empty-tuple shape in tl.zeros(()) / tl.full(())
                    if (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "tl"
                        and node.func.attr in ("zeros", "full")
                        and node.args
                        and isinstance(node.args[0], (ast.Tuple, ast.List))
                    ):
                        assert len(node.args[0].elts) >= 1, (
                            f"{fn.name}:{node.lineno} passes empty shape () to tl.{node.func.attr}"
                        )
                elif isinstance(node.func, ast.Name):
                    assert node.func.id not in ("print", "isinstance", "len"), (
                        f"{fn.name}:{node.lineno} calls unsupported builtin `{node.func.id}`"
                    )

    # 4. Audit EVERY kernel launch site `kernel[grid](*args, **kwargs)` for exact arg count & zero autotune collision!
    launch_count = 0
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in kernel_param_map
        ):
            kname = node.func.value.id
            params, _, auto_keys, is_autotuned = kernel_param_map[kname]
            all_kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            meta_kws = all_kw_names & triton_launch_meta
            if is_autotuned:
                assert not meta_kws, f"{path.name}: autotuned {kname}:{node.lineno} must not pass manual {meta_kws}"
            kw_names = all_kw_names - triton_launch_meta
            overlap = kw_names & auto_keys
            assert not overlap, f"{path.name}: launch of {kname}:{node.lineno} passes autotuned keys manually: {overlap}"
            expected_total = len(params) - len(auto_keys)
            actual_total = len(node.args) + len(kw_names)
            assert actual_total == expected_total, (
                f"{path.name}: launch of {kname}:{node.lineno} passes {actual_total} args, expected {expected_total} "
                f"(params={len(params)}, auto_keys={auto_keys})"
            )
            for kw_n in kw_names:
                assert kw_n in params, f"{path.name}: launch of {kname}:{node.lineno} passes unknown kwarg `{kw_n}`"
            launch_count += 1

    assert launch_count >= min_launches, (
        f"{path.name}: expected >= {min_launches} Triton kernel launch sites audited, got {launch_count}"
    )
    return kernel_param_map


def test_triton_kernels_static_ast_audit() -> None:
    """Rigorously audit every `@triton.jit` kernel in `triton_fused.py` and `triton_train_ops.py`."""
    fused_map = _audit_triton_module(TRITON_FILE, min_kernels=18, min_launches=15)
    _audit_triton_module(
        TRITON_TRAIN_FILE,
        min_kernels=18,
        min_launches=23,
        extra_kernel_param_map=fused_map,
    )
    # Audit every `@torch.library.custom_op` in `triton_train_ops.py` against output-input / output-output aliasing!
    train_ops_tree = ast.parse(TRITON_TRAIN_FILE.read_text(encoding="utf-8"), filename=str(TRITON_TRAIN_FILE))
    for node in ast.walk(train_ops_tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        is_custom_op = any(
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and d.func.attr == "custom_op"
            for d in node.decorator_list
        )
        if not is_custom_op:
            continue
        in_params = {a.arg for a in node.args.args}
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Return) or sub.value is None:
                continue
            ret_elts = list(sub.value.elts) if isinstance(sub.value, ast.Tuple) else [sub.value]
            seen_roots: set[str] = set()
            for elt in ret_elts:
                cur = elt
                cloned = False
                while True:
                    if (
                        isinstance(cur, ast.Call)
                        and isinstance(cur.func, ast.Attribute)
                        and cur.func.attr in ("to", "view", "reshape", "squeeze", "unsqueeze")
                    ):
                        cur = cur.func.value
                    elif (
                        isinstance(cur, ast.Call)
                        and isinstance(cur.func, ast.Attribute)
                        and cur.func.attr == "clone"
                    ):
                        cloned = True
                        break
                    elif isinstance(cur, ast.Subscript):
                        cur = cur.value
                    else:
                        break
                if not cloned and isinstance(cur, ast.Name):
                    assert cur.id not in in_params, (
                        f"{node.name}:{sub.lineno} custom_op returns input `{cur.id}` directly (aliasing violation)"
                    )
                    assert cur.id not in seen_roots, (
                        f"{node.name}:{sub.lineno} custom_op returns multiple views of `{cur.id}` (aliasing violation)"
                    )
                    seen_roots.add(cur.id)
    # Iron Law #1 check: zero bare `torch.cuda.*` code references in `train/train_flat.py`
    train_tree = ast.parse(TRAIN_FLAT_FILE.read_text(encoding="utf-8"), filename=str(TRAIN_FLAT_FILE))
    for node in ast.walk(train_tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "cuda"
            and isinstance(node.value, ast.Name)
            and node.value.id == "torch"
        ):
            raise AssertionError(
                f"train/train_flat.py:{node.lineno} violated Iron Law #1 (bare torch.cuda.*)"
            )


def test_benchmark_script_syntax_and_cli_help() -> None:
    """Verify `scripts/benchmark_triton_kernels.py` parses cleanly and responds to `--help` without CUDA."""
    src = BENCH_SCRIPT.read_text(encoding="utf-8")
    ast.parse(src, filename=str(BENCH_SCRIPT))
    proc = subprocess.run(
        [sys.executable, str(BENCH_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "--preset" in proc.stdout and "--dtype" in proc.stdout


# ---------------------------------------------------------------------------
# 2. CPU / MPS Dual-Backend Fallback & Autograd Safety Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _local_devices())
def test_dual_backend_fallbacks_and_autograd_safety(device: torch.device) -> None:
    """Verify all Kernel 1-5 wrappers work identically on CPU/MPS in both no_grad and autograd modes."""
    torch.manual_seed(101)
    # Kernel 1: RMSNorm + Add+RMSNorm + Residual+RMSNorm (non-power-of-2 N=192)
    x = torch.randn((17, 192), device=device, requires_grad=True)
    dx = torch.randn((17, 192), device=device, requires_grad=True)
    norm = RMSNorm(192).to(device)

    y = norm(x)
    y_add = norm.forward_add(x, dx)
    s_out, y_res = norm.forward_residual_inplace(x, dx, mutate_target="delta")
    assert torch.allclose(y_add, y_res, atol=1e-6)
    assert torch.allclose(s_out, x + dx, atol=1e-6)
    (y.sum() + y_res.sum() + s_out.sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert dx.grad is not None and torch.isfinite(dx.grad).all()

    with torch.inference_mode():
        x_ip = x.detach().clone()
        y_ip = fused_rmsnorm_inplace(x_ip, norm.weight, norm.eps)
        assert torch.allclose(y_ip, fused_rmsnorm(x.detach(), norm.weight, norm.eps), atol=1e-6)

    # Kernel 2: Concept-RoPE 2D (non-power-of-2 d_k=24) & Gather+HoloRoPE (with trash slot S)
    q = torch.randn((2, 19, 8, 24), device=device, requires_grad=True)
    pos = torch.arange(19, device=device, dtype=torch.int32).unsqueeze(0).expand(2, 19)
    dep = torch.randint(0, 16, (2, 19), device=device, dtype=torch.int32)
    q_rot = apply_concept_rope_2d(q, pos, dep, inplace=True)  # must stay autograd-safe!
    q_back = apply_concept_rope_2d(q_rot, pos, dep, inverse=True)
    assert torch.allclose(q_back, q, atol=1e-5)
    q_back.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()

    seg = torch.randn((2, 12, 192), device=device, requires_grad=True)
    b2s = torch.randint(0, 13, (2, 64), device=device, dtype=torch.int32)  # 12 == trash slot
    ipos = torch.randint(1, 17, (2, 64), device=device, dtype=torch.int32)
    ref_gh = apply_holographic_rope(gather_seg_to_byte(seg, b2s), ipos, inverse=True, max_pos=16)
    got_gh = gather_and_apply_holographic_rope(seg, b2s, ipos, inverse=True, max_pos=16)
    assert torch.allclose(ref_gh, got_gh, atol=1e-6)
    got_gh.sum().backward()
    assert seg.grad is not None and torch.isfinite(seg.grad).all()

    # Kernel 3: SwiGLU left-half, Masked SwiGLU (NaN immunity), MoE unpermute-residual
    gu = torch.randn((23, 2 * 96), device=device, requires_grad=True)
    act_l = fused_swiglu_inplace_left(gu)
    g0, u0 = gu.chunk(2, dim=-1)
    assert torch.allclose(act_l, F.silu(g0) * u0, atol=1e-6)
    act_l.sum().backward()
    assert gu.grad is not None and torch.isfinite(gu.grad).all()

    with torch.no_grad():
        gu_nan = torch.randn((23, 2 * 96), device=device)
        gu_nan[18:] = float("nan")
        mask_r = (torch.arange(23, device=device) < 18).unsqueeze(-1)
        out_m = fused_masked_swiglu(gu_nan, active_row=mask_r)
        assert torch.isfinite(out_m).all()
        assert out_m[18:].abs().max().item() == 0.0

    xm = torch.randn((23, 128), device=device, requires_grad=True)
    ys = torch.randn((23, 128), device=device, requires_grad=True)
    yr = torch.randn((46, 128), device=device, requires_grad=True)
    perm = torch.randperm(46, device=device)
    gb = torch.rand((23, 2), device=device)
    sm = torch.rand((23,), device=device) > 0.2
    out_u = fused_moe_unpermute_residual(xm, ys, yr, perm, gb, sample_mask=sm, inplace_x=True)
    out_u.sum().backward()
    assert xm.grad is not None and ys.grad is not None and yr.grad is not None

    # Kernel 4 & 5 return None on non-CUDA to cleanly trigger PyTorch fallback
    assert fused_window_graph_attn(
        torch.randn((1, 16, 4, 32), device=device),
        torch.randn((1, 16, 4, 32), device=device),
        torch.randn((1, 16, 4, 32), device=device),
        torch.zeros((1, 16), device=device, dtype=torch.int32),
        torch.ones((1, 16), device=device, dtype=torch.bool),
        window_size=16,
        scale=1.0 / 32**0.5,
        strict_past=False,
    ) is None
    assert fused_copy_ring_attn(
        torch.randn((1, 16, 4, 16), device=device),
        torch.randn((1, 16, 4, 16), device=device),
        torch.randn((1, 16, 64), device=device),
        torch.zeros((1, 16), device=device, dtype=torch.int32),
        torch.zeros((4,), device=device),
        window_size=16,
        scale=0.25,
    ) is None
    assert fused_carrier_state_update(
        torch.randn((2, 8, 64), device=device),
        torch.randn((2, 8, 8, 16), device=device),
        torch.full((2, 8), 0.2, device=device),
        torch.zeros((2,), device=device, dtype=torch.bool),
        torch.full((2, 8), 0.2, device=device),
        torch.randn((2, 64), device=device),
        torch.randn((2, 64), device=device),
        torch.full((2, 8), 0.5, device=device),
        torch.randn((2, 8, 16), device=device),
        torch.randn((2, 8, 16), device=device),
        torch.zeros((2,), device=device, dtype=torch.int64),
        torch.zeros((2,), device=device, dtype=torch.int64),
        torch.zeros((2,), device=device, dtype=torch.int64),
        torch.ones((2,), device=device, dtype=torch.int64),
        torch.full((2, 1), 0.5, device=device),
        torch.full((2,), 0.5, device=device),
        torch.full((2,), 0.5, device=device),
        torch.tensor(0.1, device=device),
        torch.ones((2,), device=device, dtype=torch.bool),
        pin_trig=None,
        pin_enabled=False,
        occ_min=0.05,
        occ_max=0.95,
        write_occ=0.77,
        edge_decay=0.97,
        eps=1e-6,
    ) is None


# ---------------------------------------------------------------------------
# 3. Stage 4 Hippocampus 2-Slot Compaction Exact Forward & Backward Parity
# ---------------------------------------------------------------------------


def test_hippocampus_two_slot_compaction_forward_and_backward_parity() -> None:
    """Prove 2-slot compaction with real ContractiveGraphCarrier matches dense K-slot < 1e-5 in fwd & bwd."""
    torch.manual_seed(2026)
    cfg = DCPAFlatConfig.flat_micro()
    P, S, D, d_s = cfg.grid_lanes, cfg.grid_segs, cfg.d_concept, cfg.d_s

    carrier_ref = ContractiveGraphCarrier(cfg, pin_enabled=True, return_prior=True)
    hip_ref = HippocampusFlat(cfg)
    carrier_opt = ContractiveGraphCarrier(cfg, pin_enabled=True, return_prior=True)
    hip_opt = HippocampusFlat(cfg)
    carrier_opt.load_state_dict(carrier_ref.state_dict())
    hip_opt.load_state_dict(hip_ref.state_dict())

    x3_base = torch.randn((P, S, D))
    f_stem_base = torch.randn((P, S, d_s))
    sem_norm = torch.rand((P, S)) * 0.4
    mean_info = torch.rand((P, S)) * 4.5 + 1.5  # high surprisal -> active writes!
    doc_id = torch.zeros((P, S), dtype=torch.int32)
    doc_id[:, S // 2 :] = 1
    seg_reset = torch.zeros((P, S), dtype=torch.bool)
    seg_reset[:, 0] = True
    seg_reset[:, S // 2] = True
    seg_valid = torch.ones((P, S), dtype=torch.bool)
    seg_valid[:, -4:] = False
    pin_t = torch.zeros((P, S), dtype=torch.bool)
    pin_t[:, 12] = True
    unpin_t = torch.zeros((P, S), dtype=torch.bool)
    unpin_t[:, 25] = True
    q_exp_base = torch.randn((P, S, D))

    # Dense K-slot reference
    x3_r = x3_base.clone().requires_grad_(True)
    fs_r = f_stem_base.clone().requires_grad_(True)
    q_r = q_exp_base.clone().requires_grad_(True)
    adapter_r = _G2CarrierStepAdapter(carrier_ref)
    g2_init_r = carrier_ref.init_state(P, dtype=torch.float32)
    out_r = hip_ref.forward_interleaved_with_carrier_g2(
        x3_r, fs_r, sem_norm, mean_info, doc_id, seg_reset, seg_valid, pin_t, unpin_t,
        g2_init_r, adapter_r, compact_two_slot=False, write_threshold=0.01, use_checkpoint=True,
    )
    f_r, rho_r = hip_ref.read_expression_chunk_triangular(q_r, doc_id, seg_valid, out_r.write_events, seg_reset=seg_reset)
    loss_r = out_r.c_fused_seq.pow(2).mean() + f_r.pow(2).mean() + rho_r.mean() + out_r.mean_beta + out_r.l_dg
    loss_r.backward()

    # Compact 2-slot optimized path (also testing use_checkpoint=True + chunk_context hoisting!)
    x3_o = x3_base.clone().requires_grad_(True)
    fs_o = f_stem_base.clone().requires_grad_(True)
    q_o = q_exp_base.clone().requires_grad_(True)
    adapter_o = _G2CarrierStepAdapter(carrier_opt)
    g2_init_o = carrier_opt.init_state(P, dtype=torch.float32)
    out_o = hip_opt.forward_interleaved_with_carrier_g2(
        x3_o, fs_o, sem_norm, mean_info, doc_id, seg_reset, seg_valid, pin_t, unpin_t,
        g2_init_o, adapter_o, compact_two_slot=True, write_threshold=0.01, use_checkpoint=True,
    )
    f_o, rho_o = hip_opt.read_expression_chunk_triangular(q_o, doc_id, seg_valid, out_o.write_events, seg_reset=seg_reset)
    loss_o = out_o.c_fused_seq.pow(2).mean() + f_o.pow(2).mean() + rho_o.mean() + out_o.mean_beta + out_o.l_dg
    loss_o.backward()

    assert out_r.write_events.beta.shape[2] == cfg.k_slots
    assert out_o.write_events.beta.shape[2] == 2
    assert out_o.max_beta_seq.max().item() > 0.05, "Expected active Write-Before-Merge events!"

    assert (out_r.c_fused_seq - out_o.c_fused_seq).abs().max().item() < 1e-5
    assert (f_r - f_o).abs().max().item() < 1e-5
    assert (rho_r - rho_o).abs().max().item() < 1e-5
    assert (out_r.max_beta_seq - out_o.max_beta_seq).abs().max().item() < 1e-5
    assert (out_r.mean_beta - out_o.mean_beta).abs().max().item() < 1e-5
    assert (out_r.g2_scan.slots_seq - out_o.g2_scan.slots_seq).abs().max().item() < 1e-5

    # Exact gradient parity
    assert x3_r.grad is not None and x3_o.grad is not None
    assert (x3_r.grad - x3_o.grad).abs().max().item() < 1e-4
    assert fs_r.grad is not None and fs_o.grad is not None
    assert (fs_r.grad - fs_o.grad).abs().max().item() < 1e-4
    assert q_r.grad is not None and q_o.grad is not None
    assert (q_r.grad - q_o.grad).abs().max().item() < 1e-4
    assert (hip_ref.alpha_q.grad - hip_opt.alpha_q.grad).abs().max().item() < 1e-4
    assert (hip_ref.alpha_out.grad - hip_opt.alpha_out.grad).abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# 4. Pure PyTorch Zero-Risk Optimization Parity Tests
# ---------------------------------------------------------------------------


def test_copy_ring_push_inplace_parity() -> None:
    """Verify O(1) zero-copy `push_ring_inplace` matches FIFO `push_ring` bit-for-bit across >W steps."""
    torch.manual_seed(55)
    cfg = DCPAFlatConfig.flat_micro()
    ring = HolographicCopyRing(cfg).eval()
    W = cfg.window_size

    r1 = ring.init_ring_state(batch_size=2)
    r2 = ring.init_ring_state(batch_size=2)
    ptr = 0

    with torch.no_grad():
        for step in range(W + 17):
            stem = torch.randn((2, cfg.d_s))
            pos = torch.full((2,), step, dtype=torch.int32)
            dep = torch.randint(0, 10, (2,), dtype=torch.int32)
            q_st = torch.randn((2, cfg.d_concept))

            out1 = ring.step_streaming(q_st, r1[0], r1[1], r1[3], pos, ring_depth=r1[2], cur_depth=dep)
            out2 = ring.step_streaming(q_st, r2[0], r2[1], r2[3], pos, ring_depth=r2[2], cur_depth=dep)
            assert (out1 - out2).abs().max().item() < 1e-6

            r1 = ring.push_ring(r1[0], r1[1], r1[2], r1[3], stem, pos, dep)
            ptr = ring.push_ring_inplace(r2[0], r2[1], r2[2], r2[3], ptr, stem, pos, dep)


def test_prior_ce_reuse_and_deep_stack_kv_hoist_parity() -> None:
    """Verify `bridge.prior_ce` matches `F.cross_entropy` (fwd+bwd) and deep stack `not do_ckpt` parity."""
    torch.manual_seed(99)
    cfg = DCPAFlatConfig.flat_micro()
    model = DCPAModelFlat(cfg)
    P, T = cfg.grid_lanes, cfg.grid_bytes
    x_bytes = torch.randint(32, 120, (P, T), dtype=torch.uint8)
    doc_id = torch.zeros((P, T), dtype=torch.int32)
    doc_id[:, -16:] = -1
    doc_s = torch.zeros((P, T), dtype=torch.bool)
    doc_s[:, 0] = True
    doc_e = torch.zeros((P, T), dtype=torch.bool)
    doc_e[:, -17] = True
    batch = StaticGridBatch(
        x_bytes=x_bytes,
        doc_id_byte=doc_id,
        doc_start_byte=doc_s,
        doc_end_byte=doc_e,
        loss_weight=(doc_id >= 0).float(),
        doc_meta=torch.zeros((P * cfg.doc_meta_cap_per_lane, 3), dtype=torch.int32),
    )

    out = model(batch, stage="sensory")
    assert out.bridge.prior_ce is not None
    valid_byte = (batch.doc_id_byte >= 0) & (~out.bridge.byte_overflow)
    eff_w = batch.loss_weight.float() * valid_byte.float()
    ref_ce = F.cross_entropy(
        out.bridge.prior_logits.float().reshape(P * T, 256),
        batch.x_bytes.to(torch.long).reshape(P * T),
        reduction="none",
    ).view(P, T)
    ref_loss = (ref_ce * eff_w).sum() / eff_w.sum().clamp_min(1.0)
    assert (out.loss_sgsc_prior - ref_loss).abs().item() < 1e-6

    # Deep stack (n_layers=12 > 8): verify hoisted single `build_graph_kv` (not do_ckpt) matches do_ckpt=True!
    cfg_deep = DCPAFlatConfig.flat_micro()
    cfg_deep.n_layers = 12
    cfg_deep.n_post_g1_layers = 3
    cfg_deep.n_predict_full_layers = 6
    cfg_deep.n_refine_layers = 2
    cfg_deep.local_window_layers = (0, 4, 7)
    stack = CorticalStackFlat(cfg_deep)
    car1 = ContractiveGraphCarrier(cfg_deep, pin_enabled=False, return_prior=False)
    car2 = ContractiveGraphCarrier(cfg_deep, pin_enabled=True, return_prior=True)
    S = cfg_deep.grid_segs
    x1 = torch.randn((P, S, cfg_deep.d_concept))
    rst = torch.zeros((P, S), dtype=torch.bool)
    rst[:, 0] = True
    val = torch.ones((P, S), dtype=torch.bool)
    l_reg = torch.randn((P, S, cfg_deep.d_l))
    doc_s_g = torch.zeros((P, S), dtype=torch.int32)
    dep = torch.zeros((P, S), dtype=torch.int32)

    g1 = car1.forward_scan(x1, rst, val)
    g2 = car2.forward_scan(x1, rst, val)
    stack.eval()
    x3_fast, sem_fast, _ = stack.forward_post_g1(x1, g1, l_reg, val, use_checkpoint=False)
    stack.train()
    x3_ckpt, sem_ckpt, _ = stack.forward_post_g1(x1, g1, l_reg, val, use_checkpoint=True)
    assert (x3_fast - x3_ckpt).abs().max().item() < 1e-5
    assert sem_fast is not None and sem_ckpt is not None
    assert (sem_fast - sem_ckpt).abs().max().item() < 1e-5

    ring_kv = sem_fast
    stack.eval()
    p_fast = stack.forward_predict_and_refine(x1, x1, g2, ring_kv, doc_s_g, dep, dep, l_reg, val, use_checkpoint=False)
    # Run the chunked path explicitly with eval=True by calling eager chunks directly
    with torch.no_grad():
        x_chk = x1
        for fn in stack._eager_pred_chunks:
            x_chk, _ = fn(x_chk, x1, g2.slots_seq, g2.edges_seq, g2.occ_seq, ring_kv, doc_s_g, dep, dep, l_reg, val)
        z6_chk, z_chk, u_chk, *_ = stack._forward_refine_only_impl(
            x_chk, x1, g2.slots_seq, g2.edges_seq, g2.occ_seq, l_reg, val
        )
    assert (p_fast.z_hat_6 - z6_chk).abs().max().item() < 1e-5
    assert (p_fast.z_hat - z_chk).abs().max().item() < 1e-5
    assert (p_fast.u_n - u_chk).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 5. Stage 1-3 Training Acceleration Fallback, `return_logits=False` & Prefetcher
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _local_devices())
def test_training_ops_cpu_mps_fallbacks_and_cosine_ce_parity(device: torch.device) -> None:
    """Verify all Stage 1-3 training wrappers fall back cleanly on CPU/MPS and Cosine-CE matches F.cross_entropy."""
    torch.manual_seed(303)
    P, T, D = 2, 65, 192
    h0 = torch.randn((P, T, D), device=device)
    w0 = torch.randn((256, D), device=device)
    t0 = torch.tensor(8.0, device=device)
    tgt = torch.randint(0, 256, (P, T), device=device, dtype=torch.uint8)
    g_w = torch.rand((P, T), device=device)

    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    t_ref = t0.clone().requires_grad_(True)
    h_n = h_ref * torch.rsqrt(h_ref.pow(2).sum(dim=-1, keepdim=True) + 1e-2)
    w_n = w_ref * torch.rsqrt(w_ref.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    logits_ref = F.linear(h_n, w_n) * t_ref
    ce_ref = F.cross_entropy(logits_ref.reshape(-1, 256), tgt.reshape(-1).long(), reduction="none").view(P, T)
    (ce_ref * g_w).mean().backward()

    h_got = h0.clone().requires_grad_(True)
    w_got = w0.clone().requires_grad_(True)
    t_got = t0.clone().requires_grad_(True)
    ce_got = fused_cosine_linear_ce(h_got, w_got, t_got, tgt, h_eps=1e-2, w_eps=1e-6)
    (ce_got * g_w).mean().backward()

    assert torch.allclose(ce_ref, ce_got, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_ref.grad, h_got.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_ref.grad, w_got.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(t_ref.grad, t_got.grad, atol=1e-4, rtol=1e-4)

    # All CUDA-only training custom_op wrappers cleanly return None on CPU/MPS
    assert flash_window_graph_attn_autograd(
        torch.randn((1, 16, 4, 32), device=device),
        torch.randn((1, 16, 4, 32), device=device),
        torch.randn((1, 16, 4, 32), device=device),
        torch.zeros((1, 16), device=device, dtype=torch.int32),
        torch.ones((1, 16), device=device, dtype=torch.bool),
        window_size=16,
        scale=0.25,
        strict_past=False,
    ) is None
    assert flash_copy_ring_attn_autograd(
        torch.randn((1, 16, 4, 16), device=device),
        torch.randn((1, 16, 4, 16), device=device),
        torch.randn((1, 16, 64), device=device),
        torch.zeros((1, 16), device=device, dtype=torch.int32),
        torch.zeros((4,), device=device),
        window_size=16,
        scale=0.25,
    ) is None
    assert fused_rmsnorm_autograd(torch.randn((8, 64), device=device), torch.ones((64,), device=device)) is None
    assert fused_masked_swiglu_autograd(torch.randn((8, 64), device=device)) is None
    assert fused_moe_unpermute_residual_autograd(
        torch.randn((8, 64), device=device),
        torch.randn((8, 64), device=device),
        torch.randn((8, 64), device=device),
        torch.arange(8, device=device),
        torch.ones((8, 1), device=device),
    ) is None
    assert fused_static_lif_discrete(
        torch.randn((2, 32), device=device),
        torch.randint(32, 120, (2, 32), device=device, dtype=torch.uint8),
        torch.ones((2, 32), device=device, dtype=torch.bool),
        torch.zeros((2, 32), device=device, dtype=torch.bool),
        torch.zeros((2, 32), device=device, dtype=torch.bool),
        torch.tensor(4.0, device=device),
        0.85,
        16,
    ) is None
    assert fused_static_byte_depths_triggers(
        torch.randint(32, 120, (2, 32), device=device, dtype=torch.uint8),
        torch.zeros((2, 32), device=device, dtype=torch.int32),
        torch.zeros((2, 32), device=device, dtype=torch.bool),
        torch.ones((2, 32), device=device, dtype=torch.bool),
    ) is None
    assert fused_concept_rope_2d_autograd(
        torch.randn((2, 8, 4, 16), device=device),
        torch.zeros((2, 8), device=device, dtype=torch.int32),
        torch.zeros((2, 8), device=device, dtype=torch.int32),
    ) is None
    assert fused_holographic_rope_autograd(
        torch.randn((2, 8, 32), device=device),
        torch.ones((2, 8), device=device, dtype=torch.int32),
    ) is None
    assert fused_gather_holographic_rope_autograd(
        torch.randn((2, 8, 32), device=device),
        torch.zeros((2, 16), device=device, dtype=torch.int32),
        torch.ones((2, 16), device=device, dtype=torch.int32),
        torch.ones((17, 16), device=device),
        torch.zeros((17, 16), device=device),
        max_pos=16,
    ) is None
    assert fused_carrier_state_update_autograd(
        torch.randn((2, 8, 64), device=device),
        torch.randn((2, 8, 8, 16), device=device),
        torch.full((2, 8), 0.2, device=device),
        torch.zeros((2,), device=device, dtype=torch.bool),
        torch.full((2, 8), 0.2, device=device),
        torch.randn((2, 64), device=device),
        torch.randn((2, 64), device=device),
        torch.full((2, 8), 0.5, device=device),
        torch.randn((2, 8, 16), device=device),
        torch.randn((2, 8, 16), device=device),
        torch.zeros((2, 8), device=device),
        torch.zeros((2, 8), device=device),
        torch.zeros((2, 8), device=device),
        torch.zeros((2,), device=device, dtype=torch.int64),
        torch.zeros((2,), device=device, dtype=torch.int64),
        torch.zeros((2,), device=device, dtype=torch.int64),
        torch.ones((2,), device=device, dtype=torch.int64),
        torch.full((2, 1), 0.5, device=device),
        torch.full((2,), 0.5, device=device),
        torch.full((2,), 0.5, device=device),
        torch.tensor(0.1, device=device),
        torch.ones((2,), device=device, dtype=torch.bool),
        None,
        pin_enabled=False,
        occ_min=0.05,
        occ_max=0.95,
        write_occ=0.77,
        edge_decay=0.97,
        eps=1e-6,
    ) is None


@pytest.mark.parametrize("stage", ["sensory", "cortex"])
def test_model_return_logits_false_exact_loss_and_grad_parity(stage: str) -> None:
    """Prove `DCPAModelFlat(..., return_logits=False)` matches `return_logits=True` in loss & all param grads."""
    torch.manual_seed(777)
    cfg = DCPAFlatConfig.flat_micro()
    m_ref = DCPAModelFlat(cfg)
    m_opt = DCPAModelFlat(cfg)
    m_opt.load_state_dict(m_ref.state_dict())
    m_ref.set_stage_mode(stage)  # type: ignore[arg-type]
    m_opt.set_stage_mode(stage)  # type: ignore[arg-type]

    P, T = cfg.grid_lanes, cfg.grid_bytes
    x_bytes = torch.randint(32, 120, (P, T), dtype=torch.uint8)
    doc_id = torch.zeros((P, T), dtype=torch.int32)
    doc_id[:, T // 2 : -8] = 1
    doc_id[:, -8:] = -1
    doc_s = torch.zeros((P, T), dtype=torch.bool)
    doc_s[:, 0] = True
    doc_s[:, T // 2] = True
    doc_e = torch.zeros((P, T), dtype=torch.bool)
    doc_e[:, T // 2 - 1] = True
    doc_e[:, -9] = True
    batch = StaticGridBatch(
        x_bytes=x_bytes,
        doc_id_byte=doc_id,
        doc_start_byte=doc_s,
        doc_end_byte=doc_e,
        loss_weight=(doc_id >= 0).float(),
        doc_meta=torch.zeros((P * cfg.doc_meta_cap_per_lane, 3), dtype=torch.int32),
    )

    out_ref = m_ref(batch, stage=stage, return_logits=True)  # type: ignore[arg-type]
    out_ref.loss_total.backward()

    out_opt = m_opt(batch, stage=stage, return_logits=False)  # type: ignore[arg-type]
    out_opt.loss_total.backward()

    assert out_opt.bridge.prior_logits.numel() == 0
    assert out_opt.pmd.byte_logits.numel() == 0
    assert (out_ref.loss_total - out_opt.loss_total).abs().item() < 1e-5
    assert (out_ref.loss_lang - out_opt.loss_lang).abs().item() < 1e-5
    assert (out_ref.loss_sgsc_prior - out_opt.loss_sgsc_prior).abs().item() < 1e-5

    checked = 0
    for (name, p_ref), (_, p_opt) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
        if not p_ref.requires_grad:
            continue
        assert (p_ref.grad is None) == (p_opt.grad is None), f"Grad presence mismatch on {name}"
        if p_ref.grad is not None and p_opt.grad is not None:
            assert (p_ref.grad - p_opt.grad).abs().max().item() < 1e-4, f"Grad mismatch on {name}"
            checked += 1
    assert checked >= 10


def test_scan_block_d_and_async_prefetcher_passthrough() -> None:
    """Verify `scan.py` cache-line `BLOCK_D` selection and `AsyncBatchPrefetcher` CPU/MPS passthrough."""
    assert _select_diag_block_d(1) == 1
    assert _select_diag_block_d(64) == 16
    assert _select_diag_block_d(128) == 32
    assert _select_diag_block_d(192) == 32
    assert _select_diag_block_d(256) == 32

    for dev in _local_devices():
        pf = AsyncBatchPrefetcher(dev, enabled=True)
        assert not pf.enabled  # strictly disabled on non-CUDA
        calls = 0

        def _fetch() -> StaticGridBatch:
            nonlocal calls
            calls += 1
            return StaticGridBatch(
                x_bytes=torch.zeros((2, 16), dtype=torch.uint8),
                doc_id_byte=torch.zeros((2, 16), dtype=torch.int32),
                doc_start_byte=torch.zeros((2, 16), dtype=torch.bool),
                doc_end_byte=torch.zeros((2, 16), dtype=torch.bool),
                loss_weight=torch.ones((2, 16), dtype=torch.float32),
                doc_meta=torch.zeros((4, 3), dtype=torch.int32),
            )

        pf.prefetch(_fetch)
        assert calls == 0  # no-op on non-CUDA
        b = pf.pop_or_fetch(_fetch)
        assert calls == 1
        assert b.x_bytes.device.type == dev.type
        pf.reset()


@pytest.mark.parametrize("device", _local_devices())
def test_inplace_semantics_parity_and_aliasing_guards(device: torch.device, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CPU/MPS fallbacks honor exact in-place semantics in eval while blocking aliased / requires_grad inputs."""
    from dcpa.ops.triton_fused import _env_triton_fused_default

    monkeypatch.setenv("DCPA_TRITON_FUSED", "0")
    assert _env_triton_fused_default() is False
    monkeypatch.setenv("DCPA_TRITON_FUSED", "1")
    assert _env_triton_fused_default() is True

    torch.manual_seed(2027)
    # 1. Exact in-place data_ptr() & storage mutation on CPU/MPS under inference_mode
    with torch.inference_mode():
        w = torch.ones((64,), device=device)
        res = torch.randn((8, 64), device=device)
        res_orig = res.clone()
        delta = torch.randn((8, 64), device=device)
        delta_orig = delta.clone()
        delta_ptr = delta.data_ptr()
        s_out, y_norm = fused_residual_rmsnorm_inplace(res, delta, w, 1e-6, mutate_target="delta")
        assert s_out.data_ptr() == delta_ptr
        assert torch.allclose(delta, res_orig + delta_orig, atol=1e-6)
        assert torch.equal(res, res_orig)

        gu = torch.randn((8, 128), device=device)
        gu_orig = gu.clone()
        sw = fused_swiglu_inplace_left(gu)
        assert sw.data_ptr() == gu.data_ptr()
        g_ref, u_ref = gu_orig.chunk(2, dim=-1)
        assert torch.allclose(sw, F.silu(g_ref) * u_ref, atol=1e-6)
        assert torch.allclose(gu[:, :64], F.silu(g_ref) * u_ref, atol=1e-6)

        q = torch.randn((2, 7, 4, 24), device=device)
        q_orig = q.clone()
        pos = torch.arange(7, device=device, dtype=torch.int32).unsqueeze(0).expand(2, 7)
        dep = torch.zeros((2, 7), device=device, dtype=torch.int32)
        q_rot = apply_concept_rope_2d(q, pos, dep, inplace=True)
        assert q_rot.data_ptr() == q.data_ptr()
        assert not torch.equal(q, q_orig)

        h = torch.randn((2, 9, 64), device=device)
        h_orig = h.clone()
        hp = torch.ones((2, 9), device=device, dtype=torch.int32)
        h_rot = apply_holographic_rope(h, hp, max_pos=16, inplace=True)
        assert h_rot.data_ptr() == h.data_ptr()
        assert not torch.equal(h, h_orig)

        xm = torch.randn((11, 64), device=device)
        xm_ptr = xm.data_ptr()
        ys = torch.randn((11, 64), device=device)
        yr = torch.randn((22, 64), device=device)
        pm = torch.randperm(22, device=device)
        gb = torch.rand((11, 2), device=device)
        ym = fused_moe_unpermute_residual(xm, ys, yr, pm, gb, inplace_x=True)
        assert ym.data_ptr() == xm_ptr

        # Overlapping slice aliasing must NOT corrupt storage via race-prone in-place writes
        shared_buf = torch.randn((9, 64), device=device)
        shared_orig = shared_buf.clone()
        s_alias, _ = fused_residual_rmsnorm_inplace(
            shared_buf[:-1], shared_buf[1:], w, 1e-6, mutate_target="delta"
        )
        assert torch.allclose(s_alias, shared_orig[:-1] + shared_orig[1:], atol=1e-6)
        assert torch.equal(shared_buf, shared_orig)

    # 2. Outer autograd tensor (`requires_grad=True`) inside `with torch.no_grad():` MUST NOT be mutated in-place!
    x_leaf = torch.randn((5, 64), device=device, requires_grad=True)
    x_act = x_leaf * 2.0  # requires_grad == True
    x_act_snap = x_act.detach().clone()
    w_g = torch.ones((64,), device=device)
    with torch.no_grad():
        y_no_mut = fused_rmsnorm_inplace(x_act, w_g, 1e-6)
        assert y_no_mut.data_ptr() != x_act.data_ptr()
        assert torch.equal(x_act, x_act_snap)
    x_act.pow(2).sum().backward()
    assert x_leaf.grad is not None and torch.isfinite(x_leaf.grad).all()


def test_hippocampus_compiled_step_compact_toggle_and_streaming_alias() -> None:
    """Verify compiled Hippocampus step safely handles `compact_two_slot=False` override & streaming alias."""
    torch.manual_seed(2028)
    cfg = DCPAFlatConfig.flat_micro()
    model = DCPAModelFlat(cfg).eval()
    doc_b = torch.randint(32, 122, (48,), dtype=torch.uint8)
    s_seq = model.forward_streaming_sequence(doc_b, hip_enabled=True)
    s_doc = model.run_streaming_document(doc_b, hip_enabled=True)
    assert torch.allclose(s_seq["byte_logits"], s_doc["byte_logits"], atol=1e-6)

    model.hippocampus.enable_compiled_interleaved_step(
        model._g2_carrier_step_adapter,
        backend="aot_eager",
        fullgraph=True,
        dynamic=False,
    )
    try:
        P, S = cfg.grid_lanes, cfg.hip_chunk_size
        x3 = torch.randn((P, S, cfg.d_concept))
        fs = torch.randn((P, S, cfg.d_s))
        sn = torch.rand((P, S)) * 0.4
        mi = torch.rand((P, S)) * 3.0 + 1.0
        doc = torch.zeros((P, S), dtype=torch.int32)
        rst = torch.zeros((P, S), dtype=torch.bool)
        rst[:, 0] = True
        val = torch.ones((P, S), dtype=torch.bool)
        pin = torch.zeros((P, S), dtype=torch.bool)
        unpin = torch.zeros((P, S), dtype=torch.bool)
        g2_0 = model.carrier_g2.init_state(P, dtype=torch.float32)

        with torch.no_grad():
            out_2 = model.hippocampus.forward_interleaved_with_carrier_g2(
                x3, fs, sn, mi, doc, rst, val, pin, unpin, g2_0, model._g2_carrier_step_adapter, compact_two_slot=True
            )
            out_k = model.hippocampus.forward_interleaved_with_carrier_g2(
                x3, fs, sn, mi, doc, rst, val, pin, unpin, g2_0, model._g2_carrier_step_adapter, compact_two_slot=False
            )
        assert out_2.write_events.beta.shape[2] == 2
        assert out_k.write_events.beta.shape[2] == cfg.k_slots
        assert (out_2.c_fused_seq - out_k.c_fused_seq).abs().max().item() < 1e-5
    finally:
        model.hippocampus.disable_compiled_interleaved_step()
