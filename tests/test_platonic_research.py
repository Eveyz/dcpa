"""Unit tests for the Direction 1 falsification suite and Direction 2 Code JEPA (`tests/test_platonic_research.py`)."""

from __future__ import annotations

import ast
import json
import random
import subprocess
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.code_jepa import (
    CodeViewGenerator,
    HFCodeEncoderAdapter,
    ScratchCodeEncoder,
    TfidfCodeEncoder,
    apply_role_prefix,
    baseline_is_llm_hidden,
    cross_language_retrieval,
    evaluate_code_representation,
    evaluate_cross_encoder_alignment,
    map_at_r,
    mutual_knn_alignment,
    normalize_code_surface,
    pool_hidden_states,
    procrustes_retrieval_r1,
    rename_python_identifiers,
    resolve_baseline_spec,
    resolve_layer_index,
    supcon_loss,
)
from train.falsify_direction1 import (
    TfidfSoftmaxRouter,
    derive_verdicts,
    mcnemar_exact_p,
    paired_compare,
    wilson_ci,
)


# ---------------------------------------------------------------------------
# Direction 1
# ---------------------------------------------------------------------------


def test_statistics_match_known_values() -> None:
    # Exact binomial: b=0, c=6 -> p = 2 * 0.5^6 = 0.03125
    assert abs(mcnemar_exact_p(0, 6) - 0.03125) < 1e-9
    assert mcnemar_exact_p(5, 5) == 1.0
    lo, hi = wilson_ci(27, 60)
    assert 0.32 < lo < 0.34 and 0.57 < hi < 0.59
    a = [1] * 50 + [0] * 50
    b = [1] * 50 + [1] * 10 + [0] * 40
    st = paired_compare(a, b, n_boot=500)
    assert abs(st["diff"] - 0.10) < 1e-6 and st["b_gain"] == 10 and st["c_loss"] == 0 and st["p"] < 0.01
    assert st["ci_lo"] > 0.0


def test_tfidf_router_separates_domains_and_general() -> None:
    texts = (
        [f"Clinical Medicine: patient with eGFR {i} on metformin dosage renal" for i in range(20)]
        + [f"Financial Sentiment Analysis: revenue guidance EBITDA margin quarter {i}" for i in range(20)]
        + [f"US Case Law Holding Analysis: court opinion holding plaintiff statute {i}" for i in range(20)]
        + [f"Write a Python function to sort list number {i} with recursion" for i in range(20)]
    )
    labels = [1] * 20 + [2] * 20 + [3] * 20 + [0] * 20
    r = TfidfSoftmaxRouter(min_df=1).fit(texts, labels)
    preds = r.predict_domain([
        "A patient on metformin has reduced eGFR",
        "EBITDA margin guidance was cut this quarter",
        "The court holding concerned the statute",
        "Python function to reverse a list",
    ])
    assert preds == ["medical", "finance", "legal", "general"]
    route = r.route_texts(["The court holding concerned the statute"], pack_order=["medical_expert", "finance_expert", "legal_expert"])
    assert route["eligible_mask"].tolist() == [[False, False, True]]


def _r5_comps(per_domain: dict[str, tuple[float, float]]) -> dict[str, list[dict]]:
    """Per-domain `(diff, p)` for the treatment-minus-reference R5 comparison (gated LoRA − DCPA)."""
    return {
        dom: [{"label": "R5 gated LoRA (e5) vs DCPA", "diff": diff, "p": p}]
        for dom, (diff, p) in per_domain.items()
    }


def test_derive_verdicts_r5_scopes_significantly_worse_domains() -> None:
    # Mirrors the 1500-item readout: med tie (not worse), finance DCPA ahead (LoRA sig. worse),
    # legal LoRA ahead (not worse). `all(not_worse)` is False -> R5 fails; LoRA is NOT significantly
    # worse on every domain, so the verdict must name only the domains that actually differ.
    comps = _r5_comps({"med": (0.0047, 0.55), "finance": (-0.0613, 0.001), "legal": (0.0747, 0.001)})
    v = derive_verdicts(comps, router_quality={}, neg_drift={}, routers=["e5"], exps={3})
    assert v["R5_dcpa_zero_drift_not_unique"]["e5"] is False
    assert v["R5_details"]["e5"] == {
        "not_worse_domains": ["med", "legal"],
        "significantly_worse_domains": ["finance"],
        "missing_domains": [],
    }
    line = next(x for x in v["summary_lines"] if x.startswith("Exp3 (e5):"))
    assert "significantly worse than DCPA on every domain" not in line
    assert "significantly worse than DCPA on finance" in line
    assert "not significantly worse on med, legal" in line
    assert "NOT unique" not in line


def test_derive_verdicts_r5_holds_when_lora_not_worse_everywhere() -> None:
    comps = _r5_comps({"med": (0.0047, 0.55), "finance": (0.02, 0.3), "legal": (0.0747, 0.001)})
    v = derive_verdicts(comps, router_quality={}, neg_drift={}, routers=["e5"], exps={3})
    assert v["R5_dcpa_zero_drift_not_unique"]["e5"] is True
    line = next(x for x in v["summary_lines"] if x.startswith("Exp3 (e5):"))
    assert "NOT significantly worse than DCPA on every domain" in line
    assert "NOT unique" in line


# ---------------------------------------------------------------------------
# Direction 2
# ---------------------------------------------------------------------------


def _run_py(code: str, stdin: str) -> str:
    import contextlib
    import io

    buf = io.StringIO()
    it = iter(stdin.splitlines())
    env = {"input": lambda *a: next(it), "__name__": "__main__"}
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<t>", "exec"), env)
    return buf.getvalue()


def test_python_alpha_renaming_preserves_semantics() -> None:
    code = (
        "def solve(values, k=2):\n"
        "    total = 0\n"
        "    for idx, v in enumerate(values):\n"
        "        if idx % k == 0:\n"
        "            total += v\n"
        "    return total\n"
        "nums = list(map(int, input().split()))\n"
        "print(solve(nums, k=2), f'{len(nums)}')\n"
    )
    new = rename_python_identifiers(code, random.Random(3))
    assert new != code
    assert "total" not in new and "values" not in new
    assert "k=2" in new  # keyword-argument names are never renamed
    assert _run_py(code, "1 2 3 4 5") == _run_py(new, "1 2 3 4 5")


def test_code_view_generator_good_bad_and_mix() -> None:
    sols = [{"lang": "python", "code": "\n".join(f"alpha_{i} = {i}" for i in range(10))}, {"lang": "cpp", "code": "\n".join(f"int bravo_{i} = {i};" for i in range(10))}]
    rng = random.Random(0)
    g = CodeViewGenerator(mode="good", n_global=2, n_local=2, mask_prob=0.0)
    gv, lv, m = g.sample_views(sols, rng)
    assert m == "good" and ("alpha_" in gv[0]) != ("alpha_" in gv[1])
    b = CodeViewGenerator(mode="bad", n_global=2, n_local=2, mask_prob=0.0)
    bv, _, mb = b.sample_views(sols, rng)
    assert mb == "bad" and ("alpha_" in bv[0]) == ("alpha_" in bv[1])
    mix = CodeViewGenerator(mode="good", good_fraction=0.0, mask_prob=0.0)
    assert all(mix.sample_views(sols, rng)[2] == "bad" for _ in range(5))


def test_retrieval_and_alignment_metrics() -> None:
    torch.manual_seed(0)
    centers = torch.randn(10, 16)
    emb = centers.repeat_interleave(3, dim=0) + 0.01 * torch.randn(30, 16)
    labels = [i for i in range(10) for _ in range(3)]
    assert map_at_r(emb, labels) > 0.99
    assert map_at_r(torch.randn(30, 16), labels) < 0.5
    langs = ["python", "cpp", "java"] * 10
    pids = [str(l) for l in labels]
    r = cross_language_retrieval(emb, pids, langs, "python", "cpp")
    assert r is not None and r["r1"] == 1.0
    q, _ = torch.linalg.qr(torch.randn(16, 16))
    a = torch.randn(60, 16)
    assert mutual_knn_alignment(a, a @ q.t(), k=5) > 0.99
    assert (procrustes_retrieval_r1(a, a @ q.t()) or 0.0) > 0.95
    zv = torch.randn(4, 3, 8)
    assert torch.isfinite(supcon_loss(zv))
    t = TfidfCodeEncoder().fit(["int main() { return 0; }", "def f(x): return x"])
    assert t.encode_texts(["def g(y): return y"]).shape[1] == t.encode_texts(["int a;"]).shape[1]


def test_scratch_code_encoder_save_load_and_ntp(tmp_path: Path) -> None:
    torch.manual_seed(1)
    enc = ScratchCodeEncoder(tokenizer_name="hash", size="tiny", max_length=64, causal=True)
    ids, am = enc.tokenize(["def f(x):\n    return x + 1", "int main() { return 0; }"], torch.device("cpu"))
    opt = torch.optim.AdamW(enc.parameters(), lr=5e-3)
    l0 = float(enc.ntp_loss(ids, am).item())
    for _ in range(15):
        opt.zero_grad()
        loss = enc.ntp_loss(ids, am)
        loss.backward()
        opt.step()
    assert float(loss.item()) < l0
    enc.save(tmp_path / "enc")
    enc2 = ScratchCodeEncoder.load(tmp_path / "enc")
    a = enc.eval().encode_texts(["def f(x): return x"])
    b = enc2.encode_texts(["def f(x): return x"])
    assert torch.allclose(a, b, atol=1e-6)


def test_baseline_specs_2026_recipes() -> None:
    qwen = resolve_baseline_spec("Qwen/Qwen3-Embedding-0.6B")
    assert qwen.family == "embedding" and qwen.pooling == "last"
    assert "Instruct:" in qwen.query_prefix and qwen.doc_prefix == ""
    assert not baseline_is_llm_hidden("Qwen/Qwen3-Embedding-0.6B")
    assert resolve_baseline_spec("Qwen/Qwen3-Embedding-0.6B").batch_size == 16
    assert resolve_baseline_spec("Qwen/Qwen3-Embedding-4B").batch_size == 4
    assert resolve_baseline_spec("Qwen/Qwen3-Embedding-8B").batch_size == 2

    papr = resolve_baseline_spec("papr-ai/papr-embed-code-1-0.6b")
    assert papr.family == "embedding" and papr.pooling == "last" and "Instruct:" in papr.query_prefix
    assert resolve_baseline_spec("papr-ai/papr-embed-code-1-4b").batch_size == 4

    gemma = resolve_baseline_spec("google/embeddinggemma-2")
    assert gemma.pooling == "mean" and gemma.doc_prefix.startswith("title: none")
    assert gemma.query_prefix.startswith("task: search result")

    c2 = resolve_baseline_spec("codefuse-ai/C2LLM-0.5B")
    assert c2.pooling == "encode" and c2.trust_remote_code
    nomic = resolve_baseline_spec("nomic-ai/nomic-embed-code")
    assert nomic.pooling == "last" and "Represent this query" in nomic.query_prefix and nomic.batch_size == 2

    assert baseline_is_llm_hidden("Qwen/Qwen2.5-Coder-1.5B")
    assert resolve_baseline_spec("microsoft/unixcoder-base").pooling == "mean"
    assert resolve_baseline_spec("Salesforce/codet5p-110m-embedding").pooling == "native"
    assert resolve_baseline_spec("some/unknown-encoder").family == "encoder"
    # Role prefixes are applied only for the requested side.
    assert apply_role_prefix(["x"], gemma, role="doc") == ["title: none | text: x"]
    assert apply_role_prefix(["x"], gemma, role="query") == ["task: search result | query: x"]
    assert apply_role_prefix(["x"], qwen, role="doc") == ["x"]


def test_pool_hidden_states_mean_last_cls_padding_aware() -> None:
    h = torch.arange(2 * 4 * 2, dtype=torch.float32).reshape(2, 4, 2)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
    assert torch.allclose(pool_hidden_states(h, mask, "last")[0], h[0, 1])
    assert torch.allclose(pool_hidden_states(h, mask, "last")[1], h[1, 2])
    assert torch.allclose(pool_hidden_states(h, mask, "cls"), h[:, 0])
    assert torch.allclose(pool_hidden_states(h, mask, "mean")[0], h[0, :2].mean(0))
    # Left padding: last non-pad token is at the final position, not at mask.sum()-1.
    mask_left = torch.tensor([[0, 0, 1, 1]])
    assert torch.allclose(pool_hidden_states(h[:1], mask_left, "last")[0], h[0, 3])


class _StubBatch(dict):
    def to(self, device: Any) -> "_StubBatch":
        return self


class _StubTokenizer:
    def __init__(self) -> None:
        self.seen: list[list[str]] = []
        self.pad_token_id = 0

    def __call__(self, texts: list[str], padding: bool = True, truncation: bool = True, max_length: int = 512, return_tensors: str = "pt") -> _StubBatch:
        self.seen.append(list(texts))
        n, L = len(texts), max(1, max(len(t) for t in texts))
        ids = torch.zeros((n, L), dtype=torch.long)
        mask = torch.zeros((n, L), dtype=torch.long)
        for i, t in enumerate(texts):
            for j, ch in enumerate(t):
                ids[i, j] = (ord(ch) % 5) + 1
                mask[i, j] = 1
        return _StubBatch(input_ids=ids, attention_mask=mask)


class _StubOut:
    def __init__(self, hidden_states: tuple[torch.Tensor, ...]) -> None:
        self.hidden_states = hidden_states


class _StubModel:
    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, output_hidden_states: bool = True) -> _StubOut:
        B, T = input_ids.shape
        base = input_ids.float()
        pos = torch.arange(T, dtype=torch.float32).unsqueeze(0).expand(B, T)
        h = torch.stack([base + 0.01 * pos, base - 0.01 * pos], dim=-1)
        return _StubOut((h,) * 3)


class _StubEncodeModel:
    def encode(self, texts: list[str], **_: Any) -> torch.Tensor:
        return torch.tensor([[float(len(t)), 1.0] for t in texts])


class _StubLastOnlyOut:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class _StubLastOnlyModel:
    """Mimics composite embedding models that expose only `.last_hidden_state` (no hidden_states tuple)."""

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> _StubLastOnlyOut:
        B, T = input_ids.shape
        base = input_ids.float()
        pos = torch.arange(T, dtype=torch.float32).unsqueeze(0).expand(B, T)
        return _StubLastOnlyOut(torch.stack([base + 0.01 * pos, base - 0.01 * pos], dim=-1))


def _stub_adapter(name: str, layer: str = "last") -> HFCodeEncoderAdapter:
    ad = HFCodeEncoderAdapter.__new__(HFCodeEncoderAdapter)
    ad.name = name
    ad.spec = resolve_baseline_spec(name)
    ad.device = torch.device("cpu")
    ad.use_bf16 = False
    ad.max_length = 512
    ad.layer = layer
    ad.default_batch_size = ad.spec.batch_size
    ad.pooling = "mean" if ad.spec.family == "llm_hidden" else ad.spec.pooling
    ad.native_embedding = ad.pooling == "native"
    ad.tokenizer = _StubTokenizer()
    ad.model = _StubModel()
    return ad


def test_hf_adapter_pooling_is_padding_invariant_and_applies_role_prefix() -> None:
    ad = _stub_adapter("papr-ai/papr-embed-code-1-0.6b")
    single = ad.encode_texts(["ab"])
    batch = ad.encode_texts(["ab", "abcde"])
    assert torch.allclose(single[0], batch[0], atol=1e-6)
    assert torch.allclose(batch.norm(dim=-1), torch.ones(2), atol=1e-5)
    ad.encode_texts(["hello"], role="query")
    ad.encode_texts(["hello"], role="doc")
    assert ad.tokenizer.seen[-2][0].startswith("Instruct:")
    assert ad.tokenizer.seen[-1][0] == "hello"

    mean_ad = _stub_adapter("microsoft/unixcoder-base")
    assert torch.allclose(mean_ad.encode_texts(["ab"])[0], mean_ad.encode_texts(["ab", "abcde"])[0], atol=1e-6)

    encode_ad = _stub_adapter("codefuse-ai/C2LLM-0.5B")
    encode_ad.model = _StubEncodeModel()
    emb = encode_ad.encode_texts(["ab", "abc"])
    assert emb.shape == (2, 2) and torch.allclose(emb.norm(dim=-1), torch.ones(2), atol=1e-5)

    # Composite embedding model returning only `.last_hidden_state` (EmbeddingGemma-2 path).
    gemma_ad = _stub_adapter("google/embeddinggemma-2")
    gemma_ad.model = _StubLastOnlyModel()
    g1 = gemma_ad.encode_texts(["ab"])
    g2 = gemma_ad.encode_texts(["ab", "abcd"])
    assert g1.shape == (1, 2) and torch.allclose(g1[0], g2[0], atol=1e-6)
    assert gemma_ad.tokenizer.seen[-1][0].startswith("title: none | text: ")


def test_normalize_code_surface_strips_constants_strings_comments_and_ids() -> None:
    py = 'MOD = 1000000007 # problem constant\ndp = [0] * (n + 1)\nfor i in range(n):\n    dp[i] = (dp[i] + 42) % MOD\nprint("YES")\n'
    cpp = '#include <bits/stdc++.h>\n// problem constant\nconst long long MOD = 1000000007;\nint main() { vector<int> dp(n + 1, 0); cout << "YES"; }\n'
    java = '/* comment */\nclass Sol { static final int MOD = 1000000007; public static void main(String[] args) { System.out.println("YES"); } }\n'
    py_n = normalize_code_surface(py, "python")
    cpp_n = normalize_code_surface(cpp, "cpp")
    java_n = normalize_code_surface(java, "java")
    for s in (py_n, cpp_n, java_n):
        assert "1000000007" not in s and "YES" not in s and "MOD" not in s and "constant" not in s
    assert "dp" not in py_n and "dp" not in cpp_n and "for" in py_n and "range" in py_n and "print" in py_n
    assert "#include" in cpp_n and "vector" in cpp_n and "cout" in cpp_n and "main" in cpp_n
    assert "class" in java_n and "System" in java_n and "println" in java_n
    # Deterministic: identical structure with different variable names produces identical normalized code
    py_alt = 'PRIME = 998244353\ntable = [1] * (sz + 9)\nfor k in range(sz):\n    table[k] = (table[k] + 7) % PRIME\nprint("NO")\n'
    assert normalize_code_surface(py, "python") == normalize_code_surface(py_alt, "python")


def test_bn_projector_and_legacy_checkpoint_compat(tmp_path: Path) -> None:
    torch.manual_seed(0)
    enc_bn = ScratchCodeEncoder(tokenizer_name="hash", size="tiny", max_length=32, proj_norm="bn")
    ids, am = enc_bn.tokenize(["def f(x): return x", "def g(y): return y + 1"], torch.device("cpu"))
    pooled, proj = enc_bn.forward_tokens(ids, am, return_projected=True)
    assert pooled.shape == (2, 64) and proj.shape == (2, 256)
    enc_bn.save(tmp_path / "bn_run")
    enc_bn2 = ScratchCodeEncoder.load(tmp_path / "bn_run")
    assert enc_bn2.proj_norm == "bn"
    assert torch.allclose(enc_bn.eval().encode_texts(["def f(x): return x"]), enc_bn2.encode_texts(["def f(x): return x"]), atol=1e-6)

    # Simulate legacy checkpoint config without "proj_norm" key (must default to "ln" cleanly)
    enc_ln = ScratchCodeEncoder(tokenizer_name="hash", size="tiny", max_length=32)
    enc_ln.save(tmp_path / "legacy_run")
    cfg_p = tmp_path / "legacy_run" / "code_encoder_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg.pop("proj_norm", None)
    cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
    enc_ln2 = ScratchCodeEncoder.load(tmp_path / "legacy_run")
    assert enc_ln2.proj_norm == "ln"
    assert torch.allclose(enc_ln.eval().encode_texts(["def f(x): return x"]), enc_ln2.encode_texts(["def f(x): return x"]), atol=1e-6)


class _StubNativeNoMaskModel:
    """Mimics CodeT5+-style native embedding head whose forward(input_ids) does not accept attention_mask."""

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.stack([input_ids.float().mean(dim=1), torch.ones(input_ids.shape[0])], dim=-1)

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward(input_ids)


class _StubMultiLayerModel:
    def __init__(self, n_states: int = 29) -> None:
        self.n_states = n_states
        self.calls = 0

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, output_hidden_states: bool = True) -> _StubOut:
        self.calls += 1
        B, T = input_ids.shape
        base = input_ids.float()
        hs = tuple(
            torch.stack([base + 0.1 * idx, base - 0.1 * idx], dim=-1)
            for idx in range(self.n_states)
        )
        return _StubOut(hs)


def test_multilayer_llm_sweep_and_native_codet5p_fallback() -> None:
    assert resolve_layer_index("emb", 29) == 0
    assert resolve_layer_index("q25", 29) == 7
    assert resolve_layer_index("mid", 29) == 14
    assert resolve_layer_index("q75", 29) == 21
    assert resolve_layer_index("last", 29) == 28

    llm_ad = _stub_adapter("Qwen/Qwen2.5-Coder-1.5B", layer="mid")
    llm_model = _StubMultiLayerModel(n_states=29)
    llm_ad.model = llm_model
    out = llm_ad.encode_texts_multilayer(["ab", "abcd"], ["q25", "mid", "q75", "last"], batch_size=4)
    assert llm_model.calls == 1
    assert set(out.keys()) == {"q25", "mid", "q75", "last"}
    assert not torch.allclose(out["q25"], out["last"])

    t5_ad = _stub_adapter("Salesforce/codet5p-110m-embedding")
    t5_ad.model = _StubNativeNoMaskModel()
    t5_ad._native_accepts_mask = False
    v_single = t5_ad.encode_texts(["ab"])
    v_batch = t5_ad.encode_texts(["ab", "abcdef"])
    assert v_batch.shape == (2, 2)
    assert torch.allclose(v_single[0], v_batch[0], atol=1e-6)


def test_bidirectional_procrustes_and_surface_normalized_eval() -> None:
    groups = [
        {
            "problem_id": f"p{i}",
            "solutions": [
                {"lang": "python", "code": f"MOD = {1000 + i}\ndef f(x):\n    return (x + {i}) % MOD"},
                {"lang": "cpp", "code": f"const int MOD = {1000 + i};\nint f(int x) {{ return (x + {i}) % MOD; }}"},
            ],
        }
        for i in range(10)
    ]
    enc = ScratchCodeEncoder(tokenizer_name="hash", size="tiny", max_length=48).eval()
    fn = lambda ts: enc.encode_texts(ts, normalize=False)
    res = evaluate_code_representation(fn, groups, langs=("python", "cpp"), eval_surface_normalized=True)
    assert "xlang_map_at_r_norm" in res and "rho_problem_norm" in res
    pf = evaluate_cross_encoder_alignment(fn, fn, groups, lang_a="python", lang_b="cpp")
    assert pf is not None and "procrustes_r1_b_to_a" in pf and "procrustes_r1_mean" in pf


def test_offline_code_forge_and_notebooks(tmp_path: Path) -> None:
    out = tmp_path / "code"
    subprocess.run([sys.executable, str(_REPO_ROOT / "data" / "build_code_jepa_data.py"), "--offline", "--out-dir", str(out)], check=True)
    man = json.loads((out / "code_data_manifest.json").read_text())
    assert man["train"] >= 8 and man["eval"] >= 8 and man["poj104"] >= 16
    for nb_name, n_code, tokens in (
        ("Colab_Direction1_Falsification.ipynb", 5, ("falsify_direction1.py", "build_eval", "--exps", "train_lora_single")),
        ("Colab_Code_JEPA.ipynb", 6, ("train_code_jepa.py", "build_data", "eval_all", "jepa_good", "supcon_good", "ntp_grouped", "--good-fraction", "--proj-norm", "--llm-layers", "Qwen/Qwen3-Embedding-0.6B", "papr-ai/papr-embed-code-1-0.6b", "google/embeddinggemma-2", "Qwen2.5-Coder-0.5B", "Qwen2.5-Coder-1.5B")),
    ):
        nb = json.loads((_REPO_ROOT / "notebooks" / nb_name).read_text(encoding="utf-8"))
        cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(cells) == n_code, nb_name
        src = "\n".join("".join(c["source"]) for c in cells)
        for c in cells:
            ast.parse("".join(c["source"]))
        for tkn in tokens + ("feat/platonic-jepa-router",):
            assert tkn in src, f"{tkn} missing in {nb_name}"
