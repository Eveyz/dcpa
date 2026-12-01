#!/usr/bin/env python3
"""Zero-download Hugging Face dataset smoke-ping utility for DCPA v5 configs.

Verifies live existence, canonical repo ID, exact config/split availability,
subpath/parquet directory existence, and (for gated repos when HF_TOKEN is set)
real zero-byte HEAD authorization status — without downloading any dataset bytes.

Usage:
    python scripts/ping_hf_datasets.py --config configs/v5/dcpa_v5_500m_surprise.yaml
    python scripts/ping_hf_datasets.py --v3-flat
    HF_TOKEN=hf_xxx python scripts/ping_hf_datasets.py --config configs/v5/dcpa_v5_500m_surprise.yaml --strict-gated
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@dataclass(frozen=True)
class PingTarget:
    repo: str
    config: Optional[str] = None
    split: str = "train"
    subpath: Optional[str] = None
    domain: str = "-"
    optional: bool = False
    role: str = "-"


@dataclass
class PingResult:
    target: PingTarget
    ok: bool
    repo_exists: bool
    gated: str
    auth_status: str
    config_status: str
    subpath_status: str
    downloads: int
    canonical_id: str
    error: str = ""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)


def _headers(token: Optional[str]) -> dict[str, str]:
    h = {"User-Agent": "dcpa-v5-dataset-ping/1.0"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _http_get_json(url: str, token: Optional[str], timeout: float = 15.0) -> tuple[int, Any]:
    req = urllib.request.Request(url, headers=_headers(token))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        return exc.code, exc.reason
    except Exception as exc:
        return -1, str(exc)


def _http_head_file(repo: str, file_path: str, token: Optional[str], timeout: float = 15.0) -> tuple[int, str]:
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(file_path, safe='/')}"
    req = urllib.request.Request(url, headers=_headers(token), method="HEAD")
    try:
        resp = _NO_REDIRECT_OPENER.open(req, timeout=timeout)
        return resp.status, "GRANTED"
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 307, 308):
            return exc.code, "GRANTED"
        if exc.code == 403:
            return exc.code, "NEEDS_AGREE"
        if exc.code == 401:
            return exc.code, "NEEDS_TOKEN"
        return exc.code, f"HTTP_{exc.code}"
    except Exception as exc:
        return -1, f"ERR({type(exc).__name__})"


def _find_sample_data_file(repo: str, subpath: Optional[str], token: Optional[str], timeout: float) -> Optional[str]:
    exts = (".parquet", ".jsonl", ".json", ".zst", ".gz", ".csv", ".txt")
    base_url = f"https://huggingface.co/api/datasets/{repo}/tree/main"
    if subpath:
        base_url = f"{base_url}/{urllib.parse.quote(subpath.strip('/'), safe='/')}"
    st, items = _http_get_json(f"{base_url}?recursive=1&limit=25", token, timeout=timeout)
    if st == 200 and isinstance(items, list):
        for it in items:
            if it.get("type") == "file" and str(it.get("path", "")).endswith(exts):
                return str(it["path"])
        # Dive one directory level if top-level recursive returned directories only
        for it in items:
            if it.get("type") == "directory":
                sub = str(it["path"])
                st2, items2 = _http_get_json(
                    f"https://huggingface.co/api/datasets/{repo}/tree/main/{urllib.parse.quote(sub, safe='/')}?limit=10",
                    token,
                    timeout=timeout,
                )
                if st2 == 200 and isinstance(items2, list):
                    for it2 in items2:
                        if it2.get("type") == "file" and str(it2.get("path", "")).endswith(exts):
                            return str(it2["path"])
    return None


def ping_one(target: PingTarget, token: Optional[str], *, check_gated_auth: bool = True, timeout: float = 15.0) -> PingResult:
    st, meta = _http_get_json(f"https://huggingface.co/api/datasets/{target.repo}", token, timeout=timeout)
    if st != 200 or not isinstance(meta, dict):
        return PingResult(
            target=target,
            ok=False,
            repo_exists=False,
            gated="err",
            auth_status=f"HTTP_{st}",
            config_status="-",
            subpath_status="-",
            downloads=0,
            canonical_id="",
            error=f"Repo metadata failed: HTTP {st} ({meta})",
        )

    gated_raw = meta.get("gated", False)
    gated = str(gated_raw)
    is_gated = bool(gated_raw)
    downloads = int(meta.get("downloads", 0) or 0)
    canonical_id = str(meta.get("id", target.repo))

    # 1. Subpath check (zero-download directory listing)
    subpath_ok = True
    subpath_status = "-"
    if target.subpath:
        sp = target.subpath.strip("/")
        t_st, t_body = _http_get_json(
            f"https://huggingface.co/api/datasets/{target.repo}/tree/main/{urllib.parse.quote(sp, safe='/')}?limit=5",
            token,
            timeout=timeout,
        )
        if t_st == 200 and isinstance(t_body, list) and len(t_body) > 0:
            subpath_status = f"OK({sp})"
        else:
            subpath_ok = False
            subpath_status = f"MISS({sp}:HTTP_{t_st})"

    # 2. Config & split check (datasets-server -> cardData.configs fallback)
    cfg_ok = True
    cfg_status = "default"
    s_st, s_body = _http_get_json(
        f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(target.repo, safe='')}",
        token,
        timeout=timeout,
    )
    if s_st == 200 and isinstance(s_body, dict) and isinstance(s_body.get("splits"), list):
        pairs = {(x.get("config"), x.get("split")) for x in s_body["splits"]}
        cfgs = sorted({str(x.get("config")) for x in s_body["splits"]})
        if target.config is None:
            has_sp = any(sp == target.split for _, sp in pairs)
            cfg_ok = has_sp
            cfg_status = f"default/{target.split}:{'OK' if has_sp else 'MISS'}"
        else:
            if (target.config, target.split) in pairs:
                cfg_status = f"{target.config}/{target.split}:OK"
            elif target.config in cfgs:
                cfg_ok = False
                avail = sorted(str(sp) for c, sp in pairs if c == target.config)
                cfg_status = f"{target.config}:SP_MISS({avail[:2]})"
            else:
                cfg_ok = False
                cfg_status = f"CFG_MISS(have:{cfgs[:2]})"
    else:
        card_cfgs = [
            str(c.get("config_name"))
            for c in ((meta.get("cardData") or {}).get("configs") or [])
            if isinstance(c, dict) and c.get("config_name")
        ]
        if target.config is not None:
            if card_cfgs:
                cfg_ok = target.config in card_cfgs
                cfg_status = f"{target.config}:{'CARD_OK' if cfg_ok else 'CARD_MISS'}"
            else:
                cfg_status = f"{target.config}:UNINDEXED(ds={s_st})"
        else:
            cfg_status = f"default:UNINDEXED(ds={s_st})"

    # 3. Gated auth status via zero-byte HEAD on 1 real file
    auth_status = "OPEN"
    if is_gated:
        if not token:
            auth_status = "GATED_NO_TOKEN"
        elif check_gated_auth:
            sample = _find_sample_data_file(target.repo, target.subpath, token, timeout=timeout)
            if sample:
                _, auth_status = _http_head_file(target.repo, sample, token, timeout=timeout)
            else:
                auth_status = "GATED_UNKNOWN"
        else:
            auth_status = "GATED_UNCHECKED"

    ok = subpath_ok and cfg_ok and (not is_gated or target.optional or auth_status == "GRANTED")
    return PingResult(
        target=target,
        ok=ok,
        repo_exists=True,
        gated=gated,
        auth_status=auth_status,
        config_status=cfg_status,
        subpath_status=subpath_status,
        downloads=downloads,
        canonical_id=canonical_id,
    )


def load_targets_from_yaml(config_path: Path) -> list[PingTarget]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    entries = ((raw.get("data") or {}).get("hf_sources")) or []
    targets: list[PingTarget] = []
    for e in entries:
        if not isinstance(e, dict) or not e.get("repo"):
            continue
        targets.append(
            PingTarget(
                repo=str(e["repo"]),
                config=(str(e["config"]) if e.get("config") not in (None, "") else None),
                split=str(e.get("split") or "train"),
                subpath=(str(e["subpath"]) if e.get("subpath") not in (None, "") else None),
                domain=str(e.get("domain") or "-"),
                optional=bool(e.get("optional", False)),
                role=str(e.get("role") or "-"),
            )
        )
    return targets


def load_targets_from_v3_flat() -> list[PingTarget]:
    from data.cognitive_v2_sources import COGNITIVE_V2_DOMAIN_NAMES, V3_FLAT_SOURCE_DESCRIPTORS

    targets: list[PingTarget] = []
    for repo, d in V3_FLAT_SOURCE_DESCRIPTORS.items():
        subpath: Optional[str] = None
        if d.parquet_glob and f"hf://datasets/{repo}/" in d.parquet_glob:
            rel = d.parquet_glob.split(f"hf://datasets/{repo}/", 1)[1]
            subpath = rel.rsplit("/", 1)[0] if "/" in rel else None
        elif d.data_dir:
            subpath = d.data_dir
        is_opt = "gated=" in d.description.lower()
        targets.append(
            PingTarget(
                repo=repo,
                config=d.config_name,
                split=d.split,
                subpath=subpath,
                domain=COGNITIVE_V2_DOMAIN_NAMES.get(d.lang_id, str(d.lang_id)),
                optional=is_opt,
                role="v3_flat",
            )
        )
    return targets


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-download Hugging Face dataset smoke-ping for DCPA v5")
    ap.add_argument("--config", type=str, default=None, help="YAML config path containing data.hf_sources")
    ap.add_argument("--v3-flat", action="store_true", help="Also ping all V3_FLAT_SOURCE_DESCRIPTORS in code")
    ap.add_argument("--hf-token", type=str, default=None, help="Optional HF token (defaults to HF_TOKEN env)")
    ap.add_argument("--strict-gated", action="store_true", help="Fail if any optional gated repo is not yet approved")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP metadata ping workers")
    ap.add_argument("--timeout", type=float, default=15.0, help="Per-request timeout in seconds")
    args = ap.parse_args()

    if not args.config and not args.v3_flat:
        args.config = "configs/v5/dcpa_v5_500m_surprise.yaml"

    token = (args.hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    targets: list[PingTarget] = []
    if args.config:
        targets.extend(load_targets_from_yaml(Path(args.config)))
    if args.v3_flat:
        seen = {(t.repo, t.config, t.split, t.subpath) for t in targets}
        for t in load_targets_from_v3_flat():
            key = (t.repo, t.config, t.split, t.subpath)
            if key not in seen:
                targets.append(t)
                seen.add(key)

    if not targets:
        print("[ping_hf] No targets found.", file=sys.stderr)
        sys.exit(2)

    print(
        f"[ping_hf] Checking {len(targets)} dataset source(s) (zero-byte metadata ping | "
        f"HF_TOKEN={'set' if token else 'unset'}) ...",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(lambda t: ping_one(t, token, timeout=args.timeout), targets))

    header = f"{'STAT':<5} | {'DOMAIN':<13} | {'REPO':<36} | {'GATED':<6} | {'ACCESS':<14} | {'CONFIG/SPLIT':<28} | {'PATH':<18} | {'DL':>8}"
    print(header)
    print("-" * len(header))

    req_fail: list[PingResult] = []
    gated_pending: list[PingResult] = []
    for r in results:
        is_gated = r.gated not in ("False", "false", "0")
        if not r.ok:
            stat = "FAIL"
            req_fail.append(r)
        elif is_gated and r.auth_status != "GRANTED":
            stat = "WARN"
            gated_pending.append(r)
        else:
            stat = "OK"
        print(
            f"{stat:<5} | {r.target.domain:<13} | {r.target.repo:<36} | {r.gated:<6} | "
            f"{r.auth_status:<14} | {r.config_status:<28} | {r.subpath_status:<18} | {r.downloads:>8}"
        )

    n_ok = sum(1 for r in results if r.ok)
    print("-" * len(header))
    print(
        f"[ping_hf] Summary: {n_ok}/{len(results)} passed | "
        f"required_failures={len(req_fail)} | optional_gated_unapproved={len(gated_pending)}"
    )
    if gated_pending:
        print("[ping_hf] Optional gated upgrades (click 'Agree' on HF to auto-enable):")
        for r in gated_pending:
            print(f"  - https://huggingface.co/datasets/{r.target.repo} ({r.auth_status})")

    if req_fail or (args.strict_gated and gated_pending):
        sys.exit(1)


if __name__ == "__main__":
    main()
