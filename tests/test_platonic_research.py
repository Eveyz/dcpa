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
    ScratchCodeEncoder,
    TfidfCodeEncoder,
    cross_language_retrieval,
    map_at_r,
    mutual_knn_alignment,
    procrustes_retrieval_r1,
    rename_python_identifiers,
    supcon_loss,
)
from train.falsify_direction1 import (
    TfidfSoftmaxRouter,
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


def test_offline_code_forge_and_notebooks(tmp_path: Path) -> None:
    out = tmp_path / "code"
    subprocess.run([sys.executable, str(_REPO_ROOT / "data" / "build_code_jepa_data.py"), "--offline", "--out-dir", str(out)], check=True)
    man = json.loads((out / "code_data_manifest.json").read_text())
    assert man["train"] >= 8 and man["eval"] >= 8 and man["poj104"] >= 16
    for nb_name, n_code, tokens in (
        ("Colab_Direction1_Falsification.ipynb", 5, ("falsify_direction1.py", "build_eval", "--exps", "train_lora_single")),
        ("Colab_Code_JEPA.ipynb", 6, ("train_code_jepa.py", "build_data", "eval_all", "jepa_good", "ntp_grouped", "--good-fraction")),
    ):
        nb = json.loads((_REPO_ROOT / "notebooks" / nb_name).read_text(encoding="utf-8"))
        cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(cells) == n_code, nb_name
        src = "\n".join("".join(c["source"]) for c in cells)
        for c in cells:
            ast.parse("".join(c["source"]))
        for tkn in tokens + ("feat/platonic-jepa-router",):
            assert tkn in src, f"{tkn} missing in {nb_name}"
