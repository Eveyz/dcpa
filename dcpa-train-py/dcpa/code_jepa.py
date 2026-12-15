"""Direction 2: Code / Execution Good-View JEPA primitives (`dcpa/code_jepa.py`).

Transfers Balestriero & LeCun (2026, arXiv:2610.39302) from image-caption "scenes" to programs:

  world state  = a programming problem / specification
  good views   = independent CORRECT solutions of the same problem (different authors and languages,
                 verified by the judge's tests) -> share only the computation, not the surface nuisance
  bad views    = two crops/masks of ONE solution ("bad"), optionally after semantics-preserving
                 identifier renaming ("bad_transform", ContraCode-style) -> share the author's nuisance
  NTP          = next-token prediction on the same code (same backbone made causal)

Everything here is pure PyTorch (no HF dependency) so the full pipeline is CPU-smoke-testable; on
Colab the tokenizer can be any HF code tokenizer (default `microsoft/unixcoder-base`) and baselines
can wrap pretrained HF encoders / code-LLM hidden states via `HFCodeEncoderAdapter`.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import keyword
import math
import os
import random
import re
import tokenize
import warnings
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from dcpa.platonic_jepa import (
    LeJEPAProjector,
    _TinyHashTokenizer,
    _safe_l2_normalize,
    atomic_write_text,
    compute_effective_rank,
    compute_scene_explained_fraction,
    fit_orthogonal_procrustes,
)

CODE_ENCODER_FORMAT: str = "dcpa_code_jepa_v1"
LANG_ALIASES: dict[str, str] = {
    "python": "python", "python3": "python", "py": "python", "py3": "python",
    "python2": "python2", "py2": "python2",
    "cpp": "cpp", "c++": "cpp", "cc": "cpp", "c": "c",
    "java": "java", "javascript": "javascript", "js": "javascript", "go": "go", "rust": "rust",
}


def canon_lang(lang: str) -> str:
    return LANG_ALIASES.get(str(lang).strip().lower(), str(lang).strip().lower())


# ---------------------------------------------------------------------------
# 1. Code View Generation (good / bad / bad_transform, with good-view fraction q)
# ---------------------------------------------------------------------------


_CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
_RESERVED_WORDS: set[str] = set(keyword.kwlist) | {
    # common C/C++/Java keywords & types (never masked/renamed)
    "int", "long", "short", "char", "float", "double", "bool", "void", "auto", "const", "static", "unsigned",
    "signed", "struct", "class", "public", "private", "protected", "return", "if", "else", "for", "while", "do",
    "switch", "case", "break", "continue", "new", "delete", "include", "using", "namespace", "std", "template",
    "typename", "String", "System", "out", "println", "main", "import", "package", "boolean", "final", "this",
}


def code_lines(code: str) -> list[str]:
    return [ln.rstrip() for ln in str(code).replace("\r\n", "\n").split("\n") if ln.strip()]


def crop_code_lines(code: str, span: tuple[float, float], rng: random.Random, *, min_lines: int = 3) -> str:
    """Keep a contiguous span covering `span` fraction of the (non-empty) lines (paper's trimming, line-level)."""
    lines = code_lines(code)
    n = len(lines)
    if n <= min_lines:
        return "\n".join(lines)
    frac = rng.uniform(float(span[0]), float(span[1]))
    keep = max(min_lines, min(n, int(round(n * frac))))
    start = rng.randint(0, n - keep)
    return "\n".join(lines[start : start + keep])


def mask_code_tokens(code: str, p: float, mask_token: str, rng: random.Random) -> str:
    """Replace identifiers / numeric literals with `mask_token` with probability `p` (keywords untouched)."""
    if p <= 0.0:
        return code

    def _sub(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in _RESERVED_WORDS:
            return tok
        return mask_token if rng.random() < p else tok

    return _CODE_TOKEN_RE.sub(_sub, code)


def rename_python_identifiers(code: str, rng: random.Random) -> str:
    """Semantics-preserving alpha-renaming of user-defined Python names (ContraCode-style transform).

    Renames only names bound in the program (assignments, defs, params, loop/comprehension targets),
    never builtins, imports, attributes (`obj.name`), keyword-argument names, or names that appear inside
    string literals (f-strings). Returns the code unchanged if it does not parse.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code
    bound: set[str] = set()
    excluded: set[str] = set(dir(__builtins__)) if not isinstance(__builtins__, dict) else set(__builtins__.keys())
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                excluded.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.keyword) and node.arg:
            excluded.add(node.arg)
        elif isinstance(node, ast.Attribute):
            excluded.add(node.attr)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            excluded.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.value))
        elif isinstance(node, ast.JoinedStr):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    excluded.add(sub.id)
    targets = sorted(n for n in bound if n not in excluded and not keyword.iskeyword(n) and not (n.startswith("__") and n.endswith("__")))
    if not targets:
        return code
    pool = [f"v{i}" for i in range(len(targets) * 4 + 8)] + [f"tmp_{c}" for c in "abcdefghijklmnopqrstuvwxyz"]
    used_names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code))
    pool = [p for p in pool if p not in used_names]
    rng.shuffle(pool)
    mapping = {t: pool[i] for i, t in enumerate(targets) if i < len(pool)}
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return code
    out_toks = []
    prev_sig: Optional[tokenize.TokenInfo] = None
    for tk in toks:
        if tk.type == tokenize.NAME and tk.string in mapping and not (prev_sig is not None and prev_sig.string == "."):
            tk = tk._replace(string=mapping[tk.string])
        out_toks.append(tk)
        if tk.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
            prev_sig = tk
    try:
        new_code = tokenize.untokenize(out_toks)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(new_code)
        return new_code
    except Exception:
        return code


class CodeViewGenerator:
    """Asymmetric multi-crop view sampler for code (global 50-100% / local 15-50% line spans + 15% identifier masking).

    Modes:
      - `good`          : each view comes from a different correct solution of the problem (cycling).
      - `bad`           : all views are crops of ONE solution.
      - `bad_transform` : all views come from ONE solution, each independently alpha-renamed (Python) then cropped.
    `good_fraction` (q) mixes per item: with prob q use `good`, else the configured bad mode (paper Sec. 4.4).
    """

    def __init__(
        self,
        *,
        mode: str = "good",
        n_global: int = 2,
        n_local: int = 2,
        global_span: tuple[float, float] = (0.5, 1.0),
        local_span: tuple[float, float] = (0.15, 0.5),
        mask_prob: float = 0.15,
        mask_token: str = "[MASK]",
        good_fraction: Optional[float] = None,
        bad_mode_for_mix: str = "bad",
    ) -> None:
        if mode not in ("good", "bad", "bad_transform"):
            raise ValueError(f"Unknown mode {mode!r}")
        self.mode = mode
        self.n_global = max(2, int(n_global))
        self.n_local = max(0, int(n_local))
        self.global_span = tuple(global_span)
        self.local_span = tuple(local_span)
        self.mask_prob = float(mask_prob)
        self.mask_token = str(mask_token)
        self.good_fraction = good_fraction
        self.bad_mode_for_mix = bad_mode_for_mix

    @property
    def n_views(self) -> int:
        return self.n_global + self.n_local

    def _render(self, sol: dict[str, Any], span: tuple[float, float], rng: random.Random, transform: bool) -> str:
        code = str(sol["code"])
        if transform and canon_lang(sol.get("lang", "")) == "python":
            code = rename_python_identifiers(code, rng)
        code = crop_code_lines(code, span, rng)
        return mask_code_tokens(code, self.mask_prob, self.mask_token, rng)

    def sample_views(self, solutions: Sequence[dict[str, Any]], rng: random.Random) -> tuple[list[str], list[str], str]:
        sols = [s for s in solutions if str(s.get("code", "")).strip()]
        if not sols:
            return [""] * self.n_global, [""] * self.n_local, "empty"
        mode = self.mode
        if self.good_fraction is not None:
            mode = "good" if rng.random() < float(self.good_fraction) else self.bad_mode_for_mix
        if mode == "good" and len(sols) >= 2:
            order = list(sols)
            rng.shuffle(order)
            srcs = [order[i % len(order)] for i in range(self.n_views)]
            transform = False
        else:
            one = rng.choice(sols)
            srcs = [one] * self.n_views
            transform = mode == "bad_transform"
            if mode == "good":
                mode = "bad(fallback:1 solution)"
        g = [self._render(srcs[i], self.global_span, rng, transform) for i in range(self.n_global)]
        lv = [self._render(srcs[self.n_global + j], self.local_span, rng, transform) for j in range(self.n_local)]
        return g, lv, mode


# ---------------------------------------------------------------------------
# 2. Pure-Torch Scratch Backbone (bidirectional JEPA encoder / causal NTP LM, identical architecture)
# ---------------------------------------------------------------------------


SIZE_PRESETS: dict[str, dict[str, int]] = {
    "tiny": {"d_model": 64, "n_layers": 2, "n_heads": 2, "d_ff": 128},
    "small": {"d_model": 384, "n_layers": 6, "n_heads": 6, "d_ff": 1536},
    "bert_s": {"d_model": 384, "n_layers": 12, "n_heads": 6, "d_ff": 1536},
    "bert_b": {"d_model": 768, "n_layers": 12, "n_heads": 12, "d_ff": 3072},
}


class CodeTransformerBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        *,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        d_ff: int = 1536,
        max_len: int = 512,
        causal: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.causal = bool(causal)
        self.max_len = int(max_len)
        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb = nn.Embedding(self.max_len, self.d_model)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    self.d_model, int(n_heads), int(d_ff), dropout=float(dropout), activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(int(n_layers))
            ]
        )
        self.norm = nn.LayerNorm(self.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t = input_ids.shape
        t = min(t, self.max_len)
        input_ids = input_ids[:, :t]
        pos = torch.arange(t, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos).unsqueeze(0)
        kpm = (attention_mask[:, :t] == 0) if attention_mask is not None else None
        causal_mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=x.device), diagonal=1) if self.causal else None
        for layer in self.layers:
            x = layer(x, src_mask=causal_mask, src_key_padding_mask=kpm)
        return self.norm(x)


class _CodeHashTokenizer(_TinyHashTokenizer):
    """Zero-download hash tokenizer for code smoke tests (pad=0, `[MASK]`=1)."""

    def __len__(self) -> int:
        return self.vocab_size

    @property
    def pad_token_id(self) -> int:
        return 0


def load_code_tokenizer(name: str) -> Any:
    if name in ("hash", "tiny_hash"):
        return _CodeHashTokenizer(vocab_size=4096)
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    return tok


class ScratchCodeEncoder(nn.Module):
    """Same-architecture encoder for all objectives (JEPA good/bad/bad_transform: bidirectional; NTP: causal + tied LM head)."""

    def __init__(
        self,
        *,
        tokenizer_name: str = "microsoft/unixcoder-base",
        size: str = "small",
        max_length: int = 256,
        causal: bool = False,
        proj_hidden: int = 1024,
        proj_out: int = 256,
        tokenizer: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.tokenizer_name = str(tokenizer_name)
        self.size = str(size)
        self.max_length = int(max_length)
        self.causal = bool(causal)
        self.proj_hidden = int(proj_hidden)
        self.proj_out = int(proj_out)
        self.tokenizer = tokenizer if tokenizer is not None else load_code_tokenizer(self.tokenizer_name)
        self.vocab_size = int(len(self.tokenizer)) if hasattr(self.tokenizer, "__len__") else int(self.tokenizer.vocab_size)
        self.mask_token = str(getattr(self.tokenizer, "mask_token", None) or "[MASK]")
        cfg = SIZE_PRESETS[self.size]
        self.backbone = CodeTransformerBackbone(self.vocab_size, max_len=self.max_length, causal=self.causal, **cfg)
        self.hidden_size = int(cfg["d_model"])
        self.projector = LeJEPAProjector(self.hidden_size, self.proj_hidden, self.proj_out)

    def num_backbone_params(self) -> int:
        return int(sum(p.numel() for p in self.backbone.parameters()))

    def tokenize(self, texts: Sequence[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        ids = enc["input_ids"][:, : self.max_length].to(device)
        am = enc.get("attention_mask")
        am = (am[:, : self.max_length] if am is not None else torch.ones_like(ids)).to(device)
        return ids, am

    def forward_tokens(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, return_projected: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(input_ids, attention_mask)
        m = attention_mask[:, : h.shape[1]].unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        if return_projected:
            return pooled, self.projector(pooled)
        return pooled

    def ntp_loss(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, chunk_tokens: int = 2048) -> torch.Tensor:
        """Exact tied-head next-token cross-entropy, chunked & checkpointed over active tokens.

        Avoids materializing the full `[B*T, V]` FP32 logits tensor (~13 GiB for 256x256x51k),
        cutting peak vocab-head memory by ~30x with identical forward values and gradients.
        """
        if not self.causal:
            raise RuntimeError("ntp_loss requires causal=True")
        h = self.backbone(input_ids, attention_mask)
        t_pred = h.shape[1] - 1
        if t_pred <= 0:
            return h.sum() * 0.0
        h_flat = h[:, :t_pred, :].reshape(-1, h.shape[-1])
        tgt_flat = input_ids[:, 1 : t_pred + 1].reshape(-1)
        active = attention_mask[:, 1 : t_pred + 1].reshape(-1) > 0
        n_act = int(active.sum().item())
        if n_act == 0:
            return h.sum() * 0.0
        h_act = h_flat[active]
        tgt_act = tgt_flat[active]
        w_emb = self.backbone.tok_emb.weight

        def _chunk_ce(hc: torch.Tensor, tc: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            lg = F.linear(hc, w.to(dtype=hc.dtype)).float()
            return F.cross_entropy(lg, tc, reduction="sum")

        total_ce = torch.zeros((), device=h.device, dtype=torch.float32)
        step = max(1, int(chunk_tokens))
        use_ckpt = bool(torch.is_grad_enabled() and h_act.requires_grad)
        for s in range(0, n_act, step):
            hc = h_act[s : s + step]
            tc = tgt_act[s : s + step]
            if use_ckpt:
                total_ce = total_ce + _grad_checkpoint(_chunk_ce, hc, tc, w_emb, use_reentrant=False)
            else:
                total_ce = total_ce + _chunk_ce(hc, tc, w_emb)
        return total_ce / float(n_act)

    @torch.no_grad()
    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
        normalize: bool = True,
        device: Optional[torch.device | str] = None,
        use_bf16: bool = False,
    ) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.hidden_size))
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        was = self.training
        self.eval()
        outs: list[torch.Tensor] = []
        try:
            for i in range(0, len(texts), int(batch_size)):
                ids, am = self.tokenize(texts[i : i + int(batch_size)], dev)
                if use_bf16 and dev.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        v = self.forward_tokens(ids, am)
                else:
                    v = self.forward_tokens(ids, am)
                v = v.float()
                outs.append((_safe_l2_normalize(v) if normalize else v).cpu())
        finally:
            if was:
                self.train()
        return torch.cat(outs, dim=0)

    def save(self, out_dir: str | Path, *, metadata: Optional[dict[str, Any]] = None) -> Path:
        from safetensors.torch import save_file

        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        cfg = {
            "format": CODE_ENCODER_FORMAT,
            "tokenizer_name": self.tokenizer_name,
            "size": self.size,
            "max_length": self.max_length,
            "causal": self.causal,
            "proj_hidden": self.proj_hidden,
            "proj_out": self.proj_out,
            "metadata": metadata or {},
        }
        atomic_write_text(json.dumps(cfg, indent=2), d / "code_encoder_config.json")
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        tmp = d / f".model.safetensors.tmp.{os.getpid()}"
        save_file(sd, str(tmp))
        os.replace(tmp, d / "model.safetensors")
        return d

    @classmethod
    def load(cls, in_dir: str | Path, *, device: Optional[torch.device | str] = None, tokenizer: Optional[Any] = None) -> "ScratchCodeEncoder":
        from safetensors.torch import load_file

        d = Path(in_dir)
        cfg = json.loads((d / "code_encoder_config.json").read_text(encoding="utf-8"))
        obj = cls(
            tokenizer_name=cfg["tokenizer_name"], size=cfg["size"], max_length=int(cfg["max_length"]), causal=bool(cfg["causal"]),
            proj_hidden=int(cfg["proj_hidden"]), proj_out=int(cfg["proj_out"]), tokenizer=tokenizer,
        )
        obj.load_state_dict(load_file(str(d / "model.safetensors")), strict=True)
        if device is not None:
            obj.to(device)
        return obj.eval()


class HFCodeEncoderAdapter:
    """Pretrained baselines: encoder models (mean pool), CodeT5+ embedding (native), decoder LLM hidden states (layer pick)."""

    def __init__(
        self,
        name: str,
        *,
        device: Optional[torch.device | str] = None,
        use_bf16: bool = True,
        max_length: int = 512,
        layer: str | int = "last",
    ) -> None:
        import transformers

        self.name = name
        self.device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        self.max_length = int(max_length)
        self.layer = layer
        self.native_embedding = "codet5p" in name.lower() and "embedding" in name.lower()
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        self.model = transformers.AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], *, batch_size: int = 32, normalize: bool = True, **_: Any) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        for i in range(0, len(texts), int(batch_size)):
            enc = self.tokenizer(list(texts[i : i + int(batch_size)]), padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
            if self.native_embedding:
                v = self.model(enc["input_ids"], attention_mask=enc["attention_mask"])
                v = v[0] if isinstance(v, (tuple, list)) else v
            else:
                out = self.model(**enc, output_hidden_states=True)
                hs = out.hidden_states
                if self.layer == "last":
                    h = hs[-1]
                elif self.layer == "mid":
                    h = hs[len(hs) // 2]
                else:
                    h = hs[int(self.layer)]
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
            v = v.float()
            outs.append((_safe_l2_normalize(v) if normalize else v).cpu())
        return torch.cat(outs, dim=0)


class TfidfCodeEncoder:
    """Lexical floor baseline (token-overlap): identifier/number/punct TF-IDF, top-K vocab, dense L2-normalized.

    Fitted lazily on the texts it is asked to encode (unsupervised, transductive) — a deliberately strong floor
    for same-language retrieval and a weak one cross-language, exposing surface-overlap shortcuts.
    """

    _TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")

    def __init__(self, max_features: int = 8192) -> None:
        self.max_features = int(max_features)
        self.vocab: Optional[dict[str, int]] = None
        self.idf: Optional[torch.Tensor] = None

    def fit(self, corpus: Sequence[str]) -> "TfidfCodeEncoder":
        docs = [self._TOK.findall(str(t)) for t in corpus]
        df: dict[str, int] = {}
        for d in docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        vocab = [w for w, _ in sorted(df.items(), key=lambda kv: -kv[1])[: self.max_features]]
        self.vocab = {w: i for i, w in enumerate(vocab)}
        n = float(max(len(docs), 1))
        self.idf = torch.tensor([math.log((1 + n) / (1 + df[w])) + 1.0 for w in vocab], dtype=torch.float32)
        return self

    def encode_texts(self, texts: Sequence[str], *, normalize: bool = True, **_: Any) -> torch.Tensor:
        if self.vocab is None or self.idf is None:
            self.fit(texts)
        assert self.vocab is not None and self.idf is not None
        x = torch.zeros((len(texts), max(1, len(self.vocab))), dtype=torch.float32)
        for i, t in enumerate(texts):
            for w in self._TOK.findall(str(t)):
                j = self.vocab.get(w)
                if j is not None:
                    x[i, j] += 1.0
        x = torch.log1p(x) * self.idf.unsqueeze(0)
        return _safe_l2_normalize(x) if normalize else x


def supcon_loss(z_views: torch.Tensor, *, temperature: float = 0.1) -> torch.Tensor:
    """Multi-positive InfoNCE (SupCon) over `[B, V, P]` views: views of the same item are positives.

    Control condition that separates *which positives* (good views) from *which objective* (LeJEPA vs contrastive).
    """
    b, v, p = z_views.shape
    z = F.normalize(z_views.reshape(b * v, p).float(), dim=-1)
    labels = torch.arange(b, device=z.device).repeat_interleave(v)
    sim = (z @ z.t()) / float(temperature)
    eye = torch.eye(b * v, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -((log_prob * pos).sum(dim=1) / pos.sum(dim=1).clamp_min(1)).mean()


# ---------------------------------------------------------------------------
# 3. Metrics: MAP@R, cross-language retrieval, correct-vs-incorrect AUC, mutual-kNN, Procrustes
# ---------------------------------------------------------------------------


def map_at_r(emb: torch.Tensor, labels: Sequence[Any], *, chunk: int = 1024) -> float:
    """CodeXGLUE / POJ-104 MAP@R (query excluded from its own ranking)."""
    x = _safe_l2_normalize(emb.float())
    lab_ids = {l: i for i, l in enumerate(sorted(set(map(str, labels))))}
    y = torch.tensor([lab_ids[str(l)] for l in labels], dtype=torch.long)
    n = x.shape[0]
    counts = torch.bincount(y, minlength=len(lab_ids))
    aps: list[float] = []
    for s in range(0, n, chunk):
        q = x[s : s + chunk]
        sims = q @ x.t()
        rows = torch.arange(s, min(s + chunk, n))
        sims[torch.arange(len(rows)), rows] = -float("inf")
        for k, qi in enumerate(rows.tolist()):
            r = int(counts[y[qi]].item()) - 1
            if r <= 0:
                continue
            top = torch.topk(sims[k], k=r).indices
            rel = (y[top] == y[qi]).float()
            prec = rel.cumsum(0) / torch.arange(1, r + 1, dtype=torch.float32)
            aps.append(float((prec * rel).sum().item() / r))
    return float(sum(aps) / max(len(aps), 1))


def cross_language_retrieval(
    emb: torch.Tensor, problem_ids: Sequence[str], langs: Sequence[str], src: str, tgt: str
) -> Optional[dict[str, float]]:
    """Queries in `src` language, gallery = all `tgt`-language solutions; relevant = same problem. MAP@R & R@1."""
    x = _safe_l2_normalize(emb.float())
    qi = [i for i, l in enumerate(langs) if l == src]
    gi = [i for i, l in enumerate(langs) if l == tgt]
    if not qi or not gi:
        return None
    g_prob = [problem_ids[i] for i in gi]
    sims = x[qi] @ x[gi].t()
    aps: list[float] = []
    r1: list[float] = []
    for k, i in enumerate(qi):
        rel_mask = torch.tensor([p == problem_ids[i] for p in g_prob], dtype=torch.bool)
        r = int(rel_mask.sum().item())
        if r == 0:
            continue
        order = torch.argsort(sims[k], descending=True)
        rel = rel_mask[order[:r]].float()
        prec = rel.cumsum(0) / torch.arange(1, r + 1, dtype=torch.float32)
        aps.append(float((prec * rel).sum().item() / r))
        r1.append(float(rel_mask[order[0]].item()))
    if not aps:
        return None
    return {"map_at_r": sum(aps) / len(aps), "r1": sum(r1) / len(r1), "n_queries": float(len(aps))}


def correct_vs_incorrect_auc(
    correct_emb: dict[str, torch.Tensor], incorrect_emb: dict[str, torch.Tensor]
) -> Optional[float]:
    """P(cos(c_i, c_j) > cos(c_i, w_k)) over problems with >=2 correct and >=1 incorrect solutions (diagnostic)."""
    wins = 0.0
    tot = 0.0
    for pid, c in correct_emb.items():
        w = incorrect_emb.get(pid)
        if w is None or c.shape[0] < 2 or w.shape[0] < 1:
            continue
        cn = _safe_l2_normalize(c.float())
        wn = _safe_l2_normalize(w.float())
        cc = cn @ cn.t()
        cw = cn @ wn.t()
        for i in range(cn.shape[0]):
            pos = torch.cat([cc[i, :i], cc[i, i + 1 :]])
            neg = cw[i]
            cmp = (pos.unsqueeze(1) > neg.unsqueeze(0)).float() + 0.5 * (pos.unsqueeze(1) == neg.unsqueeze(0)).float()
            wins += float(cmp.sum().item())
            tot += float(cmp.numel())
    return wins / tot if tot > 0 else None


def mutual_knn_alignment(a: torch.Tensor, b: torch.Tensor, *, k: int = 10) -> float:
    """PRH mutual k-NN (Huh et al.): mean |kNN_a(i) ∩ kNN_b(i)| / k; chance ≈ k / N."""
    n = a.shape[0]
    k = max(1, min(int(k), n - 1))
    an = _safe_l2_normalize(a.float())
    bn = _safe_l2_normalize(b.float())
    sa = an @ an.t()
    sb = bn @ bn.t()
    eye = torch.eye(n, dtype=torch.bool)
    sa[eye] = -float("inf")
    sb[eye] = -float("inf")
    ia = torch.topk(sa, k=k, dim=1).indices
    ib = torch.topk(sb, k=k, dim=1).indices
    ov = 0.0
    for i in range(n):
        ov += len(set(ia[i].tolist()) & set(ib[i].tolist())) / k
    return ov / n


def procrustes_retrieval_r1(src: torch.Tensor, tgt: torch.Tensor, *, train_frac: float = 0.5, seed: int = 0) -> Optional[float]:
    """Fit ONE orthonormal map on a train half of pairs, report src->tgt R@1 on the held-out half (paper Sec. 3)."""
    n = src.shape[0]
    if n < 8:
        return None
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=g)
    n_tr = max(4, int(n * train_frac))
    tr, te = perm[:n_tr], perm[n_tr:]
    fit = fit_orthogonal_procrustes(src[tr], tgt[tr], center=True)
    q, mu_s, mu_t = fit["Q"], fit["mu_src"], fit["mu_tgt"]
    s_te = _safe_l2_normalize(_safe_l2_normalize(src[te].float() - mu_s) @ q.t())
    t_te = _safe_l2_normalize(tgt[te].float() - mu_t)
    pred = (s_te @ t_te.t()).argmax(dim=1)
    return float((pred == torch.arange(len(te))).float().mean().item())


def evaluate_cross_encoder_alignment(
    encode_a: Callable[[Sequence[str]], torch.Tensor],
    encode_b: Callable[[Sequence[str]], torch.Tensor],
    eval_groups: Sequence[dict[str, Any]],
    *,
    lang_a: str,
    lang_b: str,
    k: int = 10,
    seed: int = 0,
) -> Optional[dict[str, float]]:
    """Pair-free PRH test: encoder A (trained on `lang_a` only) vs encoder B (trained on `lang_b` only).

    Exactly ONE solution per problem per side (paired by problem), as in the paper's protocol. Reports mutual-kNN
    (fits nothing), chance level, and one-rotation Procrustes R@1 (fitted on half the problems, tested on the rest).
    """
    rng = random.Random(int(seed))
    ca: list[str] = []
    cb: list[str] = []
    for g in eval_groups:
        sa = [s for s in g.get("solutions", []) if canon_lang(s.get("lang", "")) == lang_a]
        sb = [s for s in g.get("solutions", []) if canon_lang(s.get("lang", "")) == lang_b]
        if sa and sb:
            ca.append(str(rng.choice(sa)["code"]))
            cb.append(str(rng.choice(sb)["code"]))
    if len(ca) < 8:
        return None
    ea = encode_a(ca).float()
    eb = encode_b(cb).float()
    kk = max(1, min(int(k), (len(ca) - 1) // 4))
    return {
        "n_pairs": float(len(ca)),
        "mutual_knn": mutual_knn_alignment(ea, eb, k=kk),
        "chance": kk / float(len(ca) - 1),
        "procrustes_r1_a_to_b": procrustes_retrieval_r1(ea, eb, seed=seed) or 0.0,
        "procrustes_chance": 1.0 / max(1.0, len(ca) - max(4, int(len(ca) * 0.5))),
    }


def evaluate_code_representation(
    encode_fn: Callable[[Sequence[str]], torch.Tensor],
    eval_groups: Sequence[dict[str, Any]],
    *,
    poj_rows: Optional[Sequence[dict[str, Any]]] = None,
    text_encode_fn: Optional[Callable[[Sequence[str]], torch.Tensor]] = None,
    langs: Sequence[str] = ("python", "cpp", "java"),
    k_rho: int = 32,
) -> dict[str, Any]:
    """All Direction 2 metrics for one encoder (zero-shot; nothing is fitted except the optional Procrustes map)."""
    texts: list[str] = []
    pids: list[str] = []
    lgs: list[str] = []
    inc_texts: list[str] = []
    inc_pids: list[str] = []
    for g in eval_groups:
        for s in g.get("solutions", []):
            lg = canon_lang(s.get("lang", ""))
            if lg in langs:
                texts.append(str(s["code"]))
                pids.append(str(g["problem_id"]))
                lgs.append(lg)
        for s in g.get("incorrect", []) or []:
            if canon_lang(s.get("lang", "")) in langs:
                inc_texts.append(str(s["code"]))
                inc_pids.append(str(g["problem_id"]))
    res: dict[str, Any] = {"n_solutions": len(texts), "n_problems": len(set(pids))}
    if len(texts) < 4:
        return res
    emb = encode_fn(texts).float()

    by_p: dict[str, list[int]] = {}
    by_l: dict[str, list[int]] = {}
    for i, (p, l) in enumerate(zip(pids, lgs)):
        by_p.setdefault(p, []).append(i)
        by_l.setdefault(l, []).append(i)
    p_groups = [emb[ix] for ix in by_p.values() if len(ix) >= 2]
    l_groups = [emb[ix] for ix in by_l.values() if len(ix) >= 2]
    rp = compute_scene_explained_fraction(p_groups, k=min(k_rho, max(2, len(p_groups) - 1)))
    rl = compute_scene_explained_fraction(l_groups, k=min(4, max(1, len(l_groups) - 1))) if len(l_groups) >= 2 else {"rho": float("nan")}
    res["rho_problem"] = rp["rho"]
    res["rho_language"] = rl["rho"]
    res["effective_rank"] = compute_effective_rank(emb)

    xl: dict[str, Any] = {}
    present = [l for l in langs if l in by_l]
    for a in present:
        for b in present:
            if a != b:
                r = cross_language_retrieval(emb, pids, lgs, a, b)
                if r is not None:
                    xl[f"{a}->{b}"] = r
    res["xlang"] = xl
    if xl:
        res["xlang_map_at_r_mean"] = sum(v["map_at_r"] for v in xl.values()) / len(xl)
        res["xlang_r1_mean"] = sum(v["r1"] for v in xl.values()) / len(xl)
    res["all_map_at_r"] = map_at_r(emb, pids)

    if inc_texts:
        inc_emb = encode_fn(inc_texts).float()
        c_by = {p: emb[ix] for p, ix in by_p.items()}
        w_by: dict[str, list[int]] = {}
        for i, p in enumerate(inc_pids):
            w_by.setdefault(p, []).append(i)
        res["correct_vs_incorrect_auc"] = correct_vs_incorrect_auc(c_by, {p: inc_emb[ix] for p, ix in w_by.items()})

    if poj_rows:
        pe = encode_fn([str(r["code"]) for r in poj_rows]).float()
        res["poj104_map_at_r"] = map_at_r(pe, [r["label"] for r in poj_rows])

    if text_encode_fn is not None:
        descs: list[str] = []
        code_one: list[int] = []
        for g in eval_groups:
            ix = by_p.get(str(g["problem_id"]))
            desc = str(g.get("description", "")).strip()
            if ix and desc:
                pref = [i for i in ix if lgs[i] == "python"] or ix
                code_one.append(pref[0])
                descs.append(desc)
        if len(descs) >= 8:
            de = text_encode_fn(descs).float()
            ce = emb[code_one]
            k_nl = max(1, min(10, (len(descs) - 1) // 4))
            res["code_nl_mutual_knn10"] = mutual_knn_alignment(ce, de, k=k_nl)
            res["code_nl_mutual_knn_k"] = k_nl
            res["code_nl_mutual_knn_chance"] = k_nl / max(len(descs) - 1, 1)
            res["nl_to_code_procrustes_r1"] = procrustes_retrieval_r1(de, ce)
            res["nl_code_pairs"] = len(descs)
    return res
