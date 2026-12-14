#!/usr/bin/env python3
"""Direction 2 data forge: multi-solution "good view" groups for Code JEPA (`data/build_code_jepa_data.py`).

Outputs (JSONL, one problem per line):
  - `code_train_groups.jsonl` : {"problem_id","source","description","solutions":[{"lang","code"}]}
  - `code_eval_groups.jsonl`  : same + "incorrect":[{"lang","code"}] + "split"
  - `poj104_eval.jsonl`       : {"id","label","code"} (POJ-104 test, balanced cap per label)
  - `code_data_manifest.json`

Sources & leakage policy (see docs/PLATONIC_RESEARCH_PLAN.md):
  - `deepmind/code_contests` (CC-BY-4.0). By default we DROP AtCoder (5) and Aizu (6) problems because
    CodeContests imports them from IBM CodeNet (keeps CodeNet-based benchmarks clean).
  - Split strictly BY PROBLEM: eval = official `valid` + `test` + `--heldout-train-problems` held out from `train`;
    problems are additionally deduplicated across splits by a normalized description hash.
  - Solutions deduplicated per problem by whitespace-normalized hash (CodeContests has no author IDs, so
    same-author resubmissions cannot be removed — documented limitation).
  - POJ-104 (Peking Univ. OJ, not part of CodeNet) is only used for evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

CC_LANG = {1: "python2", 2: "cpp", 3: "python", 4: "java"}
CC_SOURCE = {0: "unknown", 1: "codechef", 2: "codeforces", 3: "hackerearth", 4: "codejam", 5: "atcoder", 6: "aizu"}
CODENET_SOURCES = {5, 6}


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    n = 0
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def _code_hash(code: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", "", str(code)).encode("utf-8", errors="ignore")).hexdigest()[:16]


def _desc_hash(desc: str) -> str:
    return hashlib.sha1(" ".join(str(desc).lower().split())[:400].encode("utf-8", errors="ignore")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 1. Offline seeds (CPU smoke tests): 8 problems x {python, cpp, java} + extra python + 1 incorrect
# ---------------------------------------------------------------------------

_OFFLINE_PROBLEMS: list[dict[str, Any]] = [
    {
        "problem_id": "seed_sum_array",
        "description": "Read n integers and print their sum.",
        "solutions": [
            {"lang": "python", "code": "n = int(input())\nnums = list(map(int, input().split()))\ntotal = 0\nfor x in nums:\n    total += x\nprint(total)"},
            {"lang": "python", "code": "import sys\ndata = sys.stdin.read().split()\nn = int(data[0])\nprint(sum(int(v) for v in data[1:1 + n]))"},
            {"lang": "cpp", "code": "#include <bits/stdc++.h>\nusing namespace std;\nint main() {\n    int n; cin >> n;\n    long long s = 0;\n    for (int i = 0; i < n; i++) { long long a; cin >> a; s += a; }\n    cout << s << endl;\n}"},
            {"lang": "java", "code": "import java.util.*;\npublic class Main {\n    public static void main(String[] args) {\n        Scanner sc = new Scanner(System.in);\n        int n = sc.nextInt();\n        long s = 0;\n        for (int i = 0; i < n; i++) s += sc.nextLong();\n        System.out.println(s);\n    }\n}"},
        ],
        "incorrect": [{"lang": "python", "code": "n = int(input())\nnums = list(map(int, input().split()))\nprint(sum(nums[1:]))"}],
    },
    {
        "problem_id": "seed_reverse_string",
        "description": "Read a string and print it reversed.",
        "solutions": [
            {"lang": "python", "code": "s = input().strip()\nprint(s[::-1])"},
            {"lang": "python", "code": "s = input().strip()\nout = []\nfor i in range(len(s) - 1, -1, -1):\n    out.append(s[i])\nprint(''.join(out))"},
            {"lang": "cpp", "code": "#include <bits/stdc++.h>\nusing namespace std;\nint main() {\n    string s; cin >> s;\n    reverse(s.begin(), s.end());\n    cout << s << endl;\n}"},
            {"lang": "java", "code": "import java.util.*;\npublic class Main {\n    public static void main(String[] args) {\n        Scanner sc = new Scanner(System.in);\n        String s = sc.next();\n        System.out.println(new StringBuilder(s).reverse().toString());\n    }\n}"},
        ],
        "incorrect": [{"lang": "python", "code": "s = input().strip()\nprint(s[1:][::-1])"}],
    },
    {
        "problem_id": "seed_fibonacci",
        "description": "Given n, print the n-th Fibonacci number (F0=0, F1=1).",
        "solutions": [
            {"lang": "python", "code": "n = int(input())\na, b = 0, 1\nfor _ in range(n):\n    a, b = b, a + b\nprint(a)"},
            {"lang": "python", "code": "def fib(k):\n    if k < 2:\n        return k\n    prev, cur = 0, 1\n    for _ in range(k - 1):\n        prev, cur = cur, prev + cur\n    return cur\nprint(fib(int(input())))"},
            {"lang": "cpp", "code": "#include <bits/stdc++.h>\nusing namespace std;\nint main() {\n    int n; cin >> n;\n    long long a = 0, b = 1;\n    for (int i = 0; i < n; i++) { long long t = a + b; a = b; b = t; }\n    cout << a << endl;\n}"},
            {"lang": "java", "code": "import java.util.*;\npublic class Main {\n    public static void main(String[] args) {\n        Scanner sc = new Scanner(System.in);\n        int n = sc.nextInt();\n        long a = 0, b = 1;\n        for (int i = 0; i < n; i++) { long t = a + b; a = b; b = t; }\n        System.out.println(a);\n    }\n}"},
        ],
        "incorrect": [{"lang": "python", "code": "n = int(input())\na, b = 1, 1\nfor _ in range(n):\n    a, b = b, a + b\nprint(a)"}],
    },
    {
        "problem_id": "seed_max_element",
        "description": "Read n integers and print the maximum value.",
        "solutions": [
            {"lang": "python", "code": "n = int(input())\narr = list(map(int, input().split()))\nprint(max(arr))"},
            {"lang": "python", "code": "n = int(input())\narr = list(map(int, input().split()))\nbest = arr[0]\nfor v in arr[1:]:\n    if v > best:\n        best = v\nprint(best)"},
            {"lang": "cpp", "code": "#include <bits/stdc++.h>\nusing namespace std;\nint main() {\n    int n; cin >> n;\n    vector<long long> a(n);\n    for (auto &x : a) cin >> x;\n    cout << *max_element(a.begin(), a.end()) << endl;\n}"},
            {"lang": "java", "code": "import java.util.*;\npublic class Main {\n    public static void main(String[] args) {\n        Scanner sc = new Scanner(System.in);\n        int n = sc.nextInt();\n        long best = Long.MIN_VALUE;\n        for (int i = 0; i < n; i++) best = Math.max(best, sc.nextLong());\n        System.out.println(best);\n    }\n}"},
        ],
        "incorrect": [{"lang": "python", "code": "n = int(input())\narr = list(map(int, input().split()))\nprint(min(arr))"}],
    },
    {
        "problem_id": "seed_count_vowels",
        "description": "Count the vowels (a, e, i, o, u) in a lowercase string.",
        "solutions": [
            {"lang": "python", "code": "s = input().strip()\nprint(sum(1 for ch in s if ch in 'aeiou'))"},
            {"lang": "python", "code": "s = input().strip()\ncnt = 0\nfor ch in s:\n    if ch in ('a', 'e', 'i', 'o', 'u'):\n        cnt += 1\nprint(cnt)"},
            {"lang": "cpp", "code": "#include <bits/stdc++.h>\nusing namespace std;\nint main() {\n    string s; cin >> s;\n    int c = 0;\n    for (char ch : s) if (string(\"aeiou\").find(ch) != string::npos) c++;\n    cout << c << endl;\n}"},
            {"lang": "java", "code": "import java.util.*;\npublic class Main {\n    public static void main(String[] args) {\n        Scanner sc = new Scanner(System.in);\n        String s = sc.next();\n        int c = 0;\n        for (char ch : s.toCharArray()) if (\"aeiou\".indexOf(ch) >= 0) c++;\n        System.out.println(c);\n    }\n}"},
        ],
        "incorrect": [{"lang": "python", "code": "s = input().strip()\nprint(sum(1 for ch in s if ch in 'aei'))"}],
    },
    {
        "problem_id": "seed_gcd",
        "description": "Read two integers a and b and print their greatest common divisor.",
        "solutions": [
            {"lang": "python", "code": "import math\na, b = map(int, input().split())\nprint(math.gcd(a, b))"},
            {"lang": "python", "code": "a, b = map(int, input().split())\nwhile b:\n    a, b = b, a % b\nprint(a)"},
            {"lang": "cpp", "code": "#include <bits/stdc++.h>\nusing namespace std;\nlong long g(long long a, long long b) { return b == 0 ? a : g(b, a % b); }\nint main() {\n    long long a, b; cin >> a >> b;\n    cout << g(a, b) << endl;\n}"},
            {"lang": "java", "code": "import java.util.*;\npublic class Main {\n    static long g(long a, long b) { return b == 0 ? a : g(b, a % b); }\n    public static void main(String[] args) {\n        Scanner sc = new Scanner(System.in);\n        long a = sc.nextLong(), b = sc.nextLong();\n        System.out.println(g(a, b));\n    }\n}"},
        ],
        "incorrect": [{"lang": "python", "code": "a, b = map(int, input().split())\nprint(min(a, b))"}],
    },
    {
        "problem_id": "seed_is_prime",
        "description": "Read n and print YES if n is prime, otherwise NO.",
        "solutions": [
            {"lang": "python", "code": "n = int(input())\nok = n > 1\ni = 2\nwhile i * i <= n:\n    if n % i == 0:\n        ok = False\n        break\n    i += 1\nprint('YES' if ok else 'NO')"},
            {"lang": "python", "code": "def is_prime(m):\n    if m < 2:\n        return False\n    return all(m % d for d in range(2, int(m ** 0.5) + 1))\nprint('YES' if is_prime(int(input())) else 'NO')"},
            {"lang": "cpp", "code": "#include <bits/stdc++.h>\nusing namespace std;\nint main() {\n    long long n; cin >> n;\n    bool ok = n > 1;\n    for (long long i = 2; i * i <= n; i++) if (n % i == 0) { ok = false; break; }\n    cout << (ok ? \"YES\" : \"NO\") << endl;\n}"},
            {"lang": "java", "code": "import java.util.*;\npublic class Main {\n    public static void main(String[] args) {\n        Scanner sc = new Scanner(System.in);\n        long n = sc.nextLong();\n        boolean ok = n > 1;\n        for (long i = 2; i * i <= n; i++) if (n % i == 0) { ok = false; break; }\n        System.out.println(ok ? \"YES\" : \"NO\");\n    }\n}"},
        ],
        "incorrect": [{"lang": "python", "code": "n = int(input())\nprint('YES' if n % 2 == 1 else 'NO')"}],
    },
    {
        "problem_id": "seed_factorial",
        "description": "Read n and print n factorial.",
        "solutions": [
            {"lang": "python", "code": "import math\nprint(math.factorial(int(input())))"},
            {"lang": "python", "code": "n = int(input())\nres = 1\nfor k in range(2, n + 1):\n    res *= k\nprint(res)"},
            {"lang": "cpp", "code": "#include <bits/stdc++.h>\nusing namespace std;\nint main() {\n    int n; cin >> n;\n    unsigned long long r = 1;\n    for (int i = 2; i <= n; i++) r *= i;\n    cout << r << endl;\n}"},
            {"lang": "java", "code": "import java.util.*;\nimport java.math.BigInteger;\npublic class Main {\n    public static void main(String[] args) {\n        Scanner sc = new Scanner(System.in);\n        int n = sc.nextInt();\n        BigInteger r = BigInteger.ONE;\n        for (int i = 2; i <= n; i++) r = r.multiply(BigInteger.valueOf(i));\n        System.out.println(r);\n    }\n}"},
        ],
        "incorrect": [{"lang": "python", "code": "n = int(input())\nres = 1\nfor k in range(2, n):\n    res *= k\nprint(res)"}],
    },
]


def _offline_build(out: Path) -> dict[str, Any]:
    probs = [dict(p, source="offline_seed") for p in _OFFLINE_PROBLEMS]
    train = [{k: v for k, v in p.items() if k != "incorrect"} for p in probs]
    evals = [dict(p, split="offline") for p in probs]
    poj = []
    for li, p in enumerate(probs):
        for j, s in enumerate(p["solutions"]):
            poj.append({"id": f"{li}_{j}", "label": str(li), "code": s["code"]})
    return {
        "train": _write_jsonl(out / "code_train_groups.jsonl", train),
        "eval": _write_jsonl(out / "code_eval_groups.jsonl", evals),
        "poj104": _write_jsonl(out / "poj104_eval.jsonl", poj),
        "offline": True,
    }


# ---------------------------------------------------------------------------
# 2. Online CodeContests + POJ-104
# ---------------------------------------------------------------------------


def _extract_solutions(block: Any, *, langs: set[str], max_per_lang: int, max_chars: int, min_lines: int, rng: random.Random) -> list[dict[str, str]]:
    if not isinstance(block, dict):
        return []
    lang_ids = list(block.get("language") or [])
    codes = list(block.get("solution") or [])
    by_lang: dict[str, list[str]] = {}
    seen: set[str] = set()
    for lid, code in zip(lang_ids, codes):
        lg = CC_LANG.get(int(lid))
        if lg is None or lg not in langs:
            continue
        code = str(code)
        if len(code) > max_chars or sum(1 for ln in code.splitlines() if ln.strip()) < min_lines:
            continue
        h = _code_hash(code)
        if h in seen:
            continue
        seen.add(h)
        by_lang.setdefault(lg, []).append(code)
    out: list[dict[str, str]] = []
    for lg, lst in by_lang.items():
        rng.shuffle(lst)
        out.extend({"lang": lg, "code": c} for c in lst[:max_per_lang])
    return out


def _iter_code_contests(split: str):
    from datasets import load_dataset

    cols = ["name", "description", "source", "solutions", "incorrect_solutions", "difficulty", "cf_rating"]
    ds = load_dataset("deepmind/code_contests", split=split, streaming=True)
    try:
        ds = ds.select_columns(cols)
    except Exception:
        pass
    return ds


def build_code_jepa_datasets(
    out_dir: str | Path,
    *,
    offline: bool = False,
    langs: tuple[str, ...] = ("python", "cpp", "java"),
    max_train_problems: int = 8000,
    heldout_train_problems: int = 300,
    max_per_lang_train: int = 6,
    max_per_lang_eval: int = 6,
    max_incorrect_eval: int = 6,
    max_chars: int = 6000,
    min_lines: int = 3,
    drop_codenet_sources: bool = True,
    poj_per_label: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if offline:
        man = _offline_build(out)
        (out / "code_data_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(f"[CodeForge] OFFLINE manifest: {man}", flush=True)
        return man

    rng = random.Random(int(seed))
    lang_set = set(langs)
    eval_groups: list[dict[str, Any]] = []
    eval_desc: set[str] = set()
    stats = {"dropped_codenet_source": 0, "dropped_no_solutions": 0, "dropped_dup_desc": 0}

    def _row_to_group(row: dict[str, Any], *, per_lang: int, with_incorrect: bool) -> Optional[dict[str, Any]]:
        src = int(row.get("source") or 0)
        if drop_codenet_sources and src in CODENET_SOURCES:
            stats["dropped_codenet_source"] += 1
            return None
        sols = _extract_solutions(row.get("solutions"), langs=lang_set, max_per_lang=per_lang, max_chars=max_chars, min_lines=min_lines, rng=rng)
        if not sols:
            stats["dropped_no_solutions"] += 1
            return None
        g: dict[str, Any] = {
            "problem_id": str(row.get("name") or f"p{rng.random():.8f}"),
            "source": CC_SOURCE.get(src, "unknown"),
            "difficulty": row.get("difficulty"),
            "description": str(row.get("description") or "")[:2000],
            "solutions": sols,
        }
        if with_incorrect:
            inc = _extract_solutions(row.get("incorrect_solutions"), langs=lang_set, max_per_lang=max_incorrect_eval, max_chars=max_chars, min_lines=min_lines, rng=rng)
            rng.shuffle(inc)
            g["incorrect"] = inc[:max_incorrect_eval]
        return g

    for split in ("valid", "test"):
        n0 = len(eval_groups)
        for row in _iter_code_contests(split):
            g = _row_to_group(row, per_lang=max_per_lang_eval, with_incorrect=True)
            if g is None:
                continue
            dh = _desc_hash(g["description"])
            if dh in eval_desc:
                stats["dropped_dup_desc"] += 1
                continue
            eval_desc.add(dh)
            g["split"] = split
            eval_groups.append(g)
        print(f"[CodeForge] {split}: {len(eval_groups) - n0} eval problems", flush=True)

    train_groups: list[dict[str, Any]] = []
    n_hold = 0
    last_print = 0
    for row in _iter_code_contests("train"):
        is_hold = n_hold < int(heldout_train_problems) and rng.random() < 0.08
        g = _row_to_group(row, per_lang=max_per_lang_eval if is_hold else max_per_lang_train, with_incorrect=is_hold)
        if g is None:
            continue
        dh = _desc_hash(g["description"])
        if dh in eval_desc:
            stats["dropped_dup_desc"] += 1
            continue
        if is_hold:
            eval_desc.add(dh)
            g["split"] = "heldout_train"
            eval_groups.append(g)
            n_hold += 1
        else:
            train_groups.append(g)
        if len(train_groups) >= int(max_train_problems) and n_hold >= int(heldout_train_problems):
            break
        if len(train_groups) % 1000 == 0 and train_groups and len(train_groups) != last_print:
            last_print = len(train_groups)
            print(f"[CodeForge] train problems so far: {len(train_groups)} (heldout {n_hold})", flush=True)

    poj_rows: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset

        ds_p = load_dataset("google/code_x_glue_cc_clone_detection_poj104", split="test")
        by_label: dict[str, list[dict[str, Any]]] = {}
        for r in ds_p:
            by_label.setdefault(str(r["label"]), []).append({"id": str(r["id"]), "label": str(r["label"]), "code": str(r["code"])})
        for lab, lst in by_label.items():
            rng.shuffle(lst)
            poj_rows.extend(lst[: int(poj_per_label)] if poj_per_label > 0 else lst)
        print(f"[CodeForge] POJ-104 test: {len(poj_rows)} programs over {len(by_label)} labels", flush=True)
    except Exception as e:
        print(f"[CodeForge] Note: POJ-104 unavailable ({e})", flush=True)

    def _lang_counts(groups: list[dict[str, Any]]) -> dict[str, int]:
        c: dict[str, int] = {}
        for g in groups:
            for s in g["solutions"]:
                c[s["lang"]] = c.get(s["lang"], 0) + 1
        return c

    man = {
        "offline": False,
        "train_problems": _write_jsonl(out / "code_train_groups.jsonl", train_groups),
        "eval_problems": _write_jsonl(out / "code_eval_groups.jsonl", eval_groups),
        "poj104": _write_jsonl(out / "poj104_eval.jsonl", poj_rows),
        "train_solutions_by_lang": _lang_counts(train_groups),
        "eval_solutions_by_lang": _lang_counts(eval_groups),
        "drop_codenet_sources": drop_codenet_sources,
        **stats,
    }
    (out / "code_data_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"[CodeForge] manifest: {json.dumps(man, indent=2)}", flush=True)
    return man


def main() -> None:
    ap = argparse.ArgumentParser(description="Build multi-solution Good-View code groups (CodeContests) + POJ-104 eval")
    ap.add_argument("--out-dir", type=str, default="data/code")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--langs", type=str, default="python,cpp,java")
    ap.add_argument("--max-train-problems", type=int, default=8000)
    ap.add_argument("--heldout-train-problems", type=int, default=300)
    ap.add_argument("--max-per-lang-train", type=int, default=6)
    ap.add_argument("--max-per-lang-eval", type=int, default=6)
    ap.add_argument("--keep-codenet-sources", action="store_true")
    ap.add_argument("--poj-per-label", type=int, default=120, help="-1 = full POJ-104 test (12k programs)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build_code_jepa_datasets(
        a.out_dir, offline=a.offline, langs=tuple(x.strip() for x in a.langs.split(",") if x.strip()),
        max_train_problems=a.max_train_problems, heldout_train_problems=a.heldout_train_problems,
        max_per_lang_train=a.max_per_lang_train, max_per_lang_eval=a.max_per_lang_eval,
        drop_codenet_sources=not a.keep_codenet_sources, poj_per_label=a.poj_per_label, seed=a.seed,
    )


if __name__ == "__main__":
    main()
