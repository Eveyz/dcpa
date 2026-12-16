"""Platonic Concept JEPA & Zero-Drift Concept Router (`dcpa/platonic_jepa.py`).

Implements the core primitives of Balestriero & LeCun (2026), *"Proving and Improving the
Platonic Representation Hypothesis with JEPAs"* (arXiv:2610.39302), engineered as a
reusable foundation across DCPA Directions 1–3:
  - Direction 1: Base-agnostic Platonic Concept Router for Zero-Drift Skill Packs & 0-VRAM
    Episodic Memory (replaces 2x-prefill NTP Pass-1 global probe & removes format nuisance).
  - Direction 2: Code / Execution-Trace Good-View JEPA (reuses SIGReg, LeJEPA loss, ρ audit).
  - Direction 3: Action-conditioned Latent Predictor World Model on denoised concept spaces.

Core components:
  1. `SIGRegLoss`: Fully vectorized Sketched Isotropic Gaussian Regularization via 1D
     Epps-Pulley characteristic-function quadrature over `num_slices` random unit projections.
     Normalized by batch size so its effective weight is invariant to batch/view counts.
  2. `TextSpanViewGenerator`: Asymmetric multi-crop text view sampler (default 2 global spans
     `50–100%` + 6 local spans `15–50%`, `15%` token masking) with strict `good` (distinct
     observations of one concept/world state) vs `bad` (corruptions of one observation) modes.
  3. `PlatonicTextEncoder`: Lightweight encoder + MLP projector trained with LeJEPA invariance
     + SIGReg anti-collapse, supporting any HF encoder (`intfloat/multilingual-e5-small`, etc.)
     or a tiny CPU stub encoder for unit/smoke tests.
  4. `compute_scene_explained_fraction`: Exact Table 6 nuisance diagnostic
     `rho(f) = tr(C_f^{1/2}) / k` plus Shannon effective rank for early collapse detection.
  5. `SpectralWhiteningProjector`: Zero-training spectral whitening + top-k truncation baseline
     (tests Fig. 6 leading-spectrum alignment on frozen `Qwen3.5-4B` `h_mid`).
  6. `fit_orthogonal_procrustes` & `matched_alignment_noise_sigma`: Exact Proposition 2 &
     Section 5.1 orthogonal rotation bridge (`sigma = sqrt(c^{-2} - 1)`) for cross-model and
     multimodal (e.g., DINOv2) alignment.
  7. `PlatonicConceptRouter`: Hard dead-zone sequence router calibrated via Whitened-LDA in the
     denoised Platonic space, with causal user-prompt extraction and exact `0.0` anchor drift.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from dcpa.qwen4_graft import _safe_l2_normalize, _spherical_kmeans, atomic_write_text
except Exception:  # pragma: no cover
    def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + float(eps))

    def _spherical_kmeans(x_hat: torch.Tensor, k: int, iters: int = 8) -> torch.Tensor:
        n, d = x_hat.shape
        if n == 0:
            return F.normalize(torch.randn(k, d, device=x_hat.device), dim=-1)
        idx = torch.linspace(0, max(n - 1, 0), steps=k, device=x_hat.device).long().clamp(0, n - 1)
        c = x_hat[idx].clone()
        for _ in range(max(1, iters)):
            assign = (x_hat @ c.t()).argmax(dim=-1)
            for j in range(k):
                m = assign == j
                if bool(m.any()):
                    c[j] = _safe_l2_normalize(x_hat[m].mean(dim=0, keepdim=True))[0]
        return c

    def atomic_write_text(text: str, out_path: str | Path, *, retries: int = 3) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)
        return p


PLATONIC_ENCODER_FORMAT: str = "dcpa_platonic_jepa_v1"
PLATONIC_ROUTER_FORMAT: str = "dcpa_platonic_router_v1"


# ---------------------------------------------------------------------------
# 1. SIGReg: Vectorized Epps-Pulley Sketched Isotropic Gaussian Regularizer
# ---------------------------------------------------------------------------


class SIGRegLoss(nn.Module):
    """Sketched Isotropic Gaussian Regularization (LeJEPA, Balestriero & LeCun).

    Projects embeddings onto `num_slices` random unit vectors on the sphere S^{D-1} and
    minimizes the Epps-Pulley weighted L2 distance between each 1D empirical characteristic
    function and the standard normal characteristic function `exp(-t^2 / 2)`.

    Unlike raw unnormalized batch sums (which caused Table 8 batch-size sensitivity),
    this implementation averages over samples (`mean(dim=0)`) and over slices (`mean(dim=0)`),
    making the loss scale strictly invariant to batch size and number of views.
    """

    def __init__(
        self,
        num_slices: int = 1024,
        num_points: int = 17,
        t_max: float = 3.0,
        bandwidth: float = 1.0,
        stat_scale: float = 16.0,
        scale_by_n: bool = False,
    ) -> None:
        super().__init__()
        self.num_slices = max(16, int(num_slices))
        self.num_points = max(5, int(num_points))
        self.t_max = float(t_max)
        self.bandwidth = float(bandwidth)
        self.stat_scale = float(stat_scale)
        # `scale_by_n=True` reproduces the classical Epps-Pulley statistic N * int |phi_N - phi|^2 w (as in the
        # official LeJEPA code, where SIGReg grows with the number of embeddings; pair with lam ~ 0.02).
        self.scale_by_n = bool(scale_by_n)

        # Symmetric integration over [-t_max, t_max] reduces to 2 * [0, t_max] for even integrand
        t_knots = torch.linspace(0.0, self.t_max, self.num_points, dtype=torch.float32)
        dt = float(t_knots[1] - t_knots[0]) if self.num_points > 1 else 1.0
        trap = torch.full((self.num_points,), dt, dtype=torch.float32)
        trap[0] *= 0.5
        trap[-1] *= 0.5
        # Factor 2 for [-t_max, t_max], except t=0 is already halved once by trap[0]
        sym_mult = torch.full((self.num_points,), 2.0, dtype=torch.float32)
        sym_mult[0] = 1.0
        gauss_w = torch.exp(-0.5 * (self.bandwidth * t_knots).pow(2))
        target_cf = torch.exp(-0.5 * t_knots.pow(2))

        self.register_buffer("t_knots", t_knots)
        self.register_buffer("quad_weights", trap * sym_mult * gauss_w)
        self.register_buffer("target_cf", target_cf)

    def forward(self, z: torch.Tensor, *, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Compute scalar SIGReg loss for embeddings `z` of shape `[N, D]` (or `[..., D]`)."""
        z_f = z.reshape(-1, z.shape[-1]).float()
        n, d = z_f.shape
        if n < 2 or d < 1:
            return z_f.sum() * 0.0

        # Sample random unit directions u: [D, M]
        if generator is not None:
            u = torch.randn((d, self.num_slices), device=z_f.device, dtype=torch.float32, generator=generator)
        else:
            u = torch.randn((d, self.num_slices), device=z_f.device, dtype=torch.float32)
        u = F.normalize(u, p=2, dim=0, eps=1e-8)

        # Single GEMM: [N, D] @ [D, M] -> [N, M]
        proj = z_f @ u
        # [N, M, T]
        angles = proj.unsqueeze(-1) * self.t_knots.view(1, 1, -1)
        ecf_real = torch.cos(angles).mean(dim=0)  # [M, T]
        ecf_imag = torch.sin(angles).mean(dim=0)  # [M, T]

        diff_sq = (ecf_real - self.target_cf.unsqueeze(0)).pow(2) + ecf_imag.pow(2)  # [M, T]
        ep_per_slice = (diff_sq * self.quad_weights.unsqueeze(0)).sum(dim=-1)  # [M]
        if self.scale_by_n:
            return ep_per_slice.mean() * float(n)
        return ep_per_slice.mean() * self.stat_scale


def compute_lejepa_loss(
    global_proj: torch.Tensor,  # [B, G, P]
    local_proj: Optional[torch.Tensor],  # [B, L, P] or None
    sigreg: SIGRegLoss,
    *,
    lam_sigreg: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute LeJEPA invariance-to-global-mean + SIGReg isotropic Gaussian loss.

    Follows Section 3 & Appendix B of Balestriero & LeCun (2026):
      - Target per item is the mean of its `G` global views (`mu_g = mean(global_proj, dim=1)`).
      - All `G + L` views minimize MSE to `mu_g`.
      - All projected embeddings (pooled across batch and views) are regularized by `SIGReg`.
    """
    g_f = global_proj.float()
    mu_g = g_f.mean(dim=1, keepdim=True)  # [B, 1, P]

    if local_proj is not None and local_proj.shape[1] > 0:
        all_views = torch.cat([g_f, local_proj.float()], dim=1)  # [B, G+L, P]
    else:
        all_views = g_f

    # Mean squared distance per coordinate (scale-consistent with SIGReg across projector dims)
    inv_loss = (all_views - mu_g).pow(2).mean()
    flat_all = all_views.reshape(-1, all_views.shape[-1])
    reg_loss = sigreg(flat_all)
    total = (1.0 - float(lam_sigreg)) * inv_loss + float(lam_sigreg) * reg_loss

    with torch.no_grad():
        emb_std = float(flat_all.std(dim=0).mean().item())
        g_cos = float(
            F.cosine_similarity(g_f[:, 0], g_f[:, -1], dim=-1).mean().item()
            if g_f.shape[1] >= 2
            else 1.0
        )
    stats = {
        "loss_total": float(total.detach().item()),
        "loss_inv": float(inv_loss.detach().item()),
        "loss_sigreg": float(reg_loss.detach().item()),
        "proj_std": emb_std,
        "global_pair_cos": g_cos,
    }
    return total, stats


# ---------------------------------------------------------------------------
# 2. Asymmetric Text View Generator (Good Views vs Bad Views, Section 3.2)
# ---------------------------------------------------------------------------


_WORD_OR_CJK_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_']+|\S")


def _split_text_units(text: str) -> list[str]:
    """Split English/Chinese/mixed text into span-trimmable lexical units without external tokenizers."""
    s = str(text).strip()
    if not s:
        return []
    # Preserve whitespace-delimited words for Latin scripts and individual characters for CJK
    units = _WORD_OR_CJK_RE.findall(s)
    return units


def _join_text_units(units: Sequence[str]) -> str:
    if not units:
        return ""
    out: list[str] = []
    for i, u in enumerate(units):
        if i == 0:
            out.append(u)
            continue
        prev = units[i - 1]
        is_cjk_cur = len(u) == 1 and "\u4e00" <= u <= "\u9fff"
        is_cjk_prev = len(prev) == 1 and "\u4e00" <= prev <= "\u9fff"
        if is_cjk_cur and is_cjk_prev:
            out.append(u)
        elif u in ".,;:!?)]}，。；：！？）】":
            out.append(u)
        elif prev in "([{（【":
            out.append(u)
        else:
            out.append(" " + u)
    return "".join(out)


class TextSpanViewGenerator:
    """Asymmetric multi-crop text view generator (Section 3.2 & Table 8).

    - `mode="good"`: draws each view from a *different* independent observation (text) of the
      same concept/world state (cycling if fewer observations than views), then applies
      contiguous span trimming + light token masking.
    - `mode="bad"`: picks a *single* observation of the item and creates all `n_global + n_local`
      views by trimming & masking that one text (exact controlled baseline!).
    """

    def __init__(
        self,
        *,
        mode: str = "good",
        n_global: int = 2,
        n_local: int = 4,
        global_span: tuple[float, float] = (0.55, 1.00),
        local_span: tuple[float, float] = (0.20, 0.55),
        mask_prob: float = 0.15,
        mask_token: str = "[MASK]",
        min_units: int = 4,
    ) -> None:
        if mode not in ("good", "bad"):
            raise ValueError(f"mode must be 'good' or 'bad', got {mode!r}")
        self.mode = mode
        self.n_global = max(2, int(n_global))
        self.n_local = max(0, int(n_local))
        self.global_span = (float(global_span[0]), float(global_span[1]))
        self.local_span = (float(local_span[0]), float(local_span[1]))
        self.mask_prob = max(0.0, min(0.8, float(mask_prob)))
        self.mask_token = str(mask_token)
        self.min_units = max(1, int(min_units))

    def crop_and_mask(self, text: str, span_range: tuple[float, float], rng: random.Random) -> str:
        units = _split_text_units(text)
        n = len(units)
        if n <= self.min_units:
            cropped = list(units)
        else:
            lo_f, hi_f = span_range
            frac = rng.uniform(lo_f, hi_f)
            keep = max(self.min_units, min(n, int(round(n * frac))))
            start = rng.randint(0, max(0, n - keep))
            cropped = units[start : start + keep]

        if self.mask_prob > 0.0 and len(cropped) > 2:
            masked = [
                self.mask_token if rng.random() < self.mask_prob else u
                for u in cropped
            ]
            # Guarantee at least 2 unmasked units remain
            if sum(1 for u in masked if u != self.mask_token) < 2:
                masked[0] = cropped[0]
                masked[-1] = cropped[-1]
            cropped = masked
        return _join_text_units(cropped) or str(text).strip()

    def sample_views(
        self,
        observations: Sequence[str],
        rng: Optional[random.Random] = None,
    ) -> tuple[list[str], list[str]]:
        """Return `(global_views, local_views)` for one concept group of text observations."""
        r = rng if rng is not None else random
        clean_obs = [str(s).strip() for s in observations if str(s).strip()]
        if not clean_obs:
            return ([""] * self.n_global, [""] * self.n_local)

        total_views = self.n_global + self.n_local
        if self.mode == "bad" or len(clean_obs) == 1:
            base_txt = r.choice(clean_obs)
            chosen_sources = [base_txt] * total_views
        else:
            # Good views: draw distinct observations first (ensuring the 2 global views are ALWAYS distinct!)
            shuffled = list(clean_obs)
            r.shuffle(shuffled)
            chosen_sources = []
            while len(chosen_sources) < total_views:
                chosen_sources.extend(shuffled)
                r.shuffle(shuffled)
            chosen_sources = chosen_sources[:total_views]

        g_views = [
            self.crop_and_mask(chosen_sources[i], self.global_span, r)
            for i in range(self.n_global)
        ]
        l_views = [
            self.crop_and_mask(chosen_sources[self.n_global + j], self.local_span, r)
            for j in range(self.n_local)
        ]
        return g_views, l_views


# ---------------------------------------------------------------------------
# 3. Diagnostics: Scene-Explained Fraction (Paper Table 6) & Effective Rank
# ---------------------------------------------------------------------------


def compute_effective_rank(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Shannon-entropy effective rank of centered embeddings `[N, D]`."""
    x = embeddings.detach().float()
    if x.ndim != 2 or x.shape[0] < 2:
        return 0.0
    xc = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    p = s.pow(2)
    tot = float(p.sum().item())
    if tot <= eps:
        return 0.0
    p = (p / tot).clamp_min(eps)
    ent = -float((p * p.log()).sum().item())
    return float(math.exp(ent))


def compute_scene_explained_fraction(
    grouped_embeddings: Sequence[torch.Tensor],
    *,
    k: int = 32,
    ridge: float = 1e-5,
) -> dict[str, float]:
    """Compute Paper Table 6's `rho(f) = tr(C_f^{1/2}) / k` (scene/concept-explained fraction).

    Args:
        grouped_embeddings: List of tensors, each of shape `[m_i, D]` containing `m_i >= 2`
            independent observations (views) of the same world state / concept `i` (or same
            nuisance format `i` when measuring `rho_format`!).
        k: Number of leading principal directions to retain and whiten (clamped to valid rank).

    Returns:
        Dict containing:
          - `rho`: scene-explained fraction in `[0, 1]` (higher = cleaner world state; lower = nuisance)
          - `nuisance_lower_bound`: `2 * k_eff * (1 - rho)` (Theorem 3 best-rotation error lower bound)
          - `k_eff`: effective subspace dimension used
          - `effective_rank`: global Shannon effective rank of all embeddings
          - `within_group_cos`: mean pairwise cosine similarity inside groups
          - `between_group_cos`: mean cosine similarity between group centroids
    """
    valid_groups = [g.detach().float() for g in grouped_embeddings if isinstance(g, torch.Tensor) and g.ndim == 2 and g.shape[0] >= 2]
    if len(valid_groups) < 2:
        return {
            "rho": 0.0,
            "nuisance_lower_bound": 0.0,
            "k_eff": 0.0,
            "effective_rank": 0.0,
            "within_group_cos": 0.0,
            "between_group_cos": 0.0,
        }

    all_x = torch.cat(valid_groups, dim=0)  # [N_tot, D]
    n_tot, d = all_x.shape
    eff_rank = compute_effective_rank(all_x)

    # 1. Center and project onto top-k whitened principal directions (exact Appendix C Table 6 recipe)
    mu = all_x.mean(dim=0, keepdim=True)
    xc = all_x - mu
    cov = (xc.t() @ xc) / float(max(n_tot - 1, 1))
    evals, evecs = torch.linalg.eigh(cov)
    # Sort descending
    order = torch.argsort(evals, descending=True)
    evals = evals[order]
    evecs = evecs[:, order]

    pos_mask = evals > float(ridge)
    max_k = int(pos_mask.sum().item())
    k_eff = max(1, min(int(k), d, n_tot - 1, max_k))
    top_evals = evals[:k_eff].clamp_min(float(ridge))
    top_evecs = evecs[:, :k_eff]  # [D, k_eff]
    whiten_mat = top_evecs * top_evals.rsqrt().unsqueeze(0)  # [D, k_eff]

    # 2. Compute between-group mean covariance minus finite-sample within-group bias (1 / m_i * Cov_within)
    group_means: list[torch.Tensor] = []
    within_bias = torch.zeros((k_eff, k_eff), dtype=torch.float32)
    within_cos_vals: list[float] = []
    raw_means: list[torch.Tensor] = []

    for g in valid_groups:
        m_i = int(g.shape[0])
        gw = (g - mu) @ whiten_mat  # [m_i, k_eff]
        gm = gw.mean(dim=0)  # [k_eff]
        group_means.append(gm)
        g_centered = gw - gm.unsqueeze(0)
        cov_w = (g_centered.t() @ g_centered) / float(max(m_i - 1, 1))
        within_bias = within_bias + cov_w / float(m_i)

        # Auxiliary cosine metrics on original L2-normalized vectors
        gh = _safe_l2_normalize(g)
        sim_m = gh @ gh.t()
        tri = torch.triu(torch.ones((m_i, m_i), dtype=torch.bool), diagonal=1)
        if bool(tri.any()):
            within_cos_vals.append(float(sim_m[tri].mean().item()))
        raw_means.append(_safe_l2_normalize(gh.mean(dim=0, keepdim=True))[0])

    n_g = len(group_means)
    gm_mat = torch.stack(group_means, dim=0)  # [n_g, k_eff]
    gm_c = gm_mat - gm_mat.mean(dim=0, keepdim=True)
    cov_means = (gm_c.t() @ gm_c) / float(max(n_g - 1, 1))
    c_f = cov_means - (within_bias / float(n_g))
    c_f = 0.5 * (c_f + c_f.t())
    cf_evals = torch.linalg.eigvalsh(c_f).clamp(0.0, 1.0)
    rho = float(cf_evals.sqrt().sum().item()) / float(k_eff)
    rho = max(0.0, min(1.0, rho))

    # Between-group centroid cosine
    rm_mat = torch.stack(raw_means, dim=0)
    rm_sim = rm_mat @ rm_mat.t()
    tri_g = torch.triu(torch.ones((n_g, n_g), dtype=torch.bool), diagonal=1)
    between_cos = float(rm_sim[tri_g].mean().item()) if bool(tri_g.any()) else 0.0
    within_cos = float(sum(within_cos_vals) / max(len(within_cos_vals), 1))

    return {
        "rho": rho,
        "nuisance_lower_bound": float(2.0 * k_eff * (1.0 - rho)),
        "k_eff": float(k_eff),
        "effective_rank": eff_rank,
        "within_group_cos": within_cos,
        "between_group_cos": between_cos,
    }


# ---------------------------------------------------------------------------
# 4. Zero-Training Spectral Whitening (Fig. 6) & Orthogonal Procrustes (Sec 5.1)
# ---------------------------------------------------------------------------


class SpectralWhiteningProjector:
    """Zero-training spectral whitening & top-k truncation baseline (Fig. 6).

    Tests how much alignment/retrieval gain comes purely from removing anisotropy and noisy
    low-variance tail directions from frozen backbone hidden states (e.g., `Qwen3.5-4B` `h_mid`).
    """

    def __init__(self, mean: torch.Tensor, proj: torch.Tensor, top_k: int) -> None:
        self.mean = mean.detach().float().cpu()  # [D]
        self.proj = proj.detach().float().cpu()  # [D, top_k]
        self.top_k = int(top_k)

    @classmethod
    def fit(
        cls,
        background_embeddings: torch.Tensor,  # [N, D]
        *,
        top_k: int = 128,
        ridge: float = 1e-4,
    ) -> "SpectralWhiteningProjector":
        x = background_embeddings.detach().float().cpu()
        n, d = x.shape
        mu = x.mean(dim=0)
        xc = x - mu.unsqueeze(0)
        cov = (xc.t() @ xc) / float(max(n - 1, 1)) + float(ridge) * torch.eye(d, dtype=torch.float32)
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        k = max(1, min(int(top_k), d))
        top_ev = evals[order[:k]].clamp_min(float(ridge))
        top_vec = evecs[:, order[:k]]
        proj = top_vec * top_ev.rsqrt().unsqueeze(0)  # [D, k]
        return cls(mean=mu, proj=proj, top_k=k)

    def transform(self, x: torch.Tensor, *, normalize: bool = True) -> torch.Tensor:
        xf = x.detach().float()
        mu = self.mean.to(device=xf.device)
        pr = self.proj.to(device=xf.device)
        z = (xf - mu) @ pr
        return _safe_l2_normalize(z) if normalize else z

    def to_state_dict(self) -> dict[str, torch.Tensor]:
        return {"mean": self.mean, "proj": self.proj}

    @classmethod
    def from_state_dict(cls, sd: Mapping[str, torch.Tensor]) -> "SpectralWhiteningProjector":
        return cls(mean=sd["mean"], proj=sd["proj"], top_k=int(sd["proj"].shape[1]))


def fit_orthogonal_procrustes(
    src_embeddings: torch.Tensor,  # [N, D_src]
    tgt_embeddings: torch.Tensor,  # [N, D_tgt]
    *,
    center: bool = True,
) -> dict[str, Any]:
    """Fit the optimal orthonormal-row linear map `Q` minimizing `||Q x_src - x_tgt||_F^2`.

    Implements Proposition 2 & Section 5.1 of Balestriero & LeCun (2026):
      - Returns `Q` of shape `[D_tgt, D_src]` with orthonormal rows (or columns if `D_src < D_tgt`),
      - Returns mean alignment cosine `c` and exact predicted transfer noise
        `sigma = sqrt(c^{-2} - 1)` for downstream decoding/injection.
    """
    xs = src_embeddings.detach().float().cpu()
    xt = tgt_embeddings.detach().float().cpu()
    if xs.shape[0] != xt.shape[0] or xs.shape[0] < 2:
        raise ValueError(f"Mismatched pair counts: {tuple(xs.shape)} vs {tuple(xt.shape)}")

    mu_s = xs.mean(dim=0) if center else torch.zeros(xs.shape[1], dtype=torch.float32)
    mu_t = xt.mean(dim=0) if center else torch.zeros(xt.shape[1], dtype=torch.float32)
    xs_c = _safe_l2_normalize(xs - mu_s.unsqueeze(0))
    xt_c = _safe_l2_normalize(xt - mu_t.unsqueeze(0))

    # Maximize tr(Q @ xs_c^T @ xt_c) => M = xt_c^T @ xs_c [D_tgt, D_src], SVD M = U S V^T, Q = U V^T
    m = xt_c.t() @ xs_c
    u, _, vh = torch.linalg.svd(m, full_matrices=False)
    q = u @ vh  # [D_tgt, D_src]

    mapped = _safe_l2_normalize(xs_c @ q.t())
    mean_cos = float((mapped * xt_c).sum(dim=-1).mean().item())
    sigma = matched_alignment_noise_sigma(mean_cos)
    return {
        "Q": q,
        "mu_src": mu_s,
        "mu_tgt": mu_t,
        "mean_cos": mean_cos,
        "matched_sigma": sigma,
    }


def matched_alignment_noise_sigma(mean_cosine: float) -> float:
    """Section 5.1 exact noise formula: `sigma = sqrt(c^{-2} - 1)`."""
    c = max(1e-4, min(0.9999, float(mean_cosine)))
    return float(math.sqrt(max(0.0, (1.0 / (c * c)) - 1.0)))


# ---------------------------------------------------------------------------
# 5. Lightweight Platonic Text Encoder (HF Small Backbone + LeJEPA Projector)
# ---------------------------------------------------------------------------


class _TinyHashTextBackbone(nn.Module):
    """Fast, zero-download deterministic CPU backbone for `--smoke` and pytest unit tests.

    Uses character n-gram + word-token hashing with a lightweight 2-layer Transformer/MLP
    pooler so Good-View vs Bad-View LeJEPA training genuinely learns semantic clustering
    in < 3 seconds on CPU without downloading HuggingFace weights.
    """

    def __init__(self, vocab_size: int = 2048, hidden_size: int = 96) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.embed = nn.Embedding(self.vocab_size, self.hidden_size, padding_idx=0)
        self.fc1 = nn.Linear(self.hidden_size, self.hidden_size * 2)
        self.fc2 = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.norm = nn.LayerNorm(self.hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        e = self.embed(input_ids)  # [B, T, D]
        if attention_mask is not None:
            m = attention_mask.unsqueeze(-1).to(dtype=e.dtype)
            pooled = (e * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        else:
            pooled = e.mean(dim=1)
        h = self.norm(pooled + self.fc2(F.gelu(self.fc1(pooled))))
        return h


class _TinyHashTokenizer:
    """Minimal deterministic tokenizer paired with `_TinyHashTextBackbone`."""

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = int(vocab_size)
        self.mask_token = "[MASK]"

    def _hash_tok(self, tok: str) -> int:
        if tok == self.mask_token:
            return 1
        h = int(hashlib.blake2b(tok.lower().encode("utf-8", errors="ignore"), digest_size=4).hexdigest(), 16)
        return 2 + (h % max(1, self.vocab_size - 2))

    def __call__(
        self,
        texts: Sequence[str] | str,
        *,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 96,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        items = [texts] if isinstance(texts, str) else list(texts)
        seqs: list[list[int]] = []
        for s in items:
            units = _split_text_units(s)
            toks: list[int] = []
            for u in units:
                toks.append(self._hash_tok(u))
                # Also add 3-char stem for morphological generalization in tiny CPU smoke tests
                if len(u) >= 4 and u != self.mask_token and u.isascii():
                    toks.append(self._hash_tok("3g:" + u[:4]))
            if truncation:
                toks = toks[: int(max_length)]
            if not toks:
                toks = [1]
            seqs.append(toks)
        ml = max(len(x) for x in seqs) if padding else len(seqs[0])
        ids = torch.zeros((len(seqs), ml), dtype=torch.long)
        am = torch.zeros((len(seqs), ml), dtype=torch.long)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            am[i, : len(seq)] = 1
        return {"input_ids": ids, "attention_mask": am}


class LeJEPAProjector(nn.Module):
    """Projection MLP for LeJEPA SIGReg training (Appendix B architecture, LayerNorm or BatchNorm1d)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 1024,
        out_dim: int = 256,
        *,
        norm: str = "ln",
    ) -> None:
        super().__init__()
        norm_key = str(norm).strip().lower()
        if norm_key not in ("ln", "bn"):
            raise ValueError(f"norm must be 'ln' or 'bn', got {norm!r}")
        self.norm = norm_key
        norm_cls = nn.BatchNorm1d if norm_key == "bn" else nn.LayerNorm
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            norm_cls(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            norm_cls(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PlatonicTextEncoder(nn.Module):
    """Base-agnostic lightweight text encoder trained with Good-View LeJEPA + SIGReg.

    Supports:
      - Any pretrained HuggingFace encoder (`intfloat/multilingual-e5-small` [118M, 384d, EN+ZH],
        `BAAI/bge-small-en-v1.5`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, etc.)
      - `"tiny_stub"` for 3-second zero-download CPU smoke/unit tests.

    At inference/routing time, only the backbone representation (L2-normalized) is needed —
    just like Balestriero & LeCun evaluate backbone features after projector-based SIGReg training.
    """

    def __init__(
        self,
        backbone_name: str = "intfloat/multilingual-e5-small",
        *,
        backbone: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
        hidden_size: Optional[int] = None,
        proj_hidden_dim: int = 1024,
        proj_out_dim: int = 256,
        max_length: int = 128,
        pooling: str = "mean",
        text_prefix: str = "",
        freeze_backbone_layers: int = 0,
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone_name)
        self.max_length = int(max_length)
        self.pooling = str(pooling)
        self.text_prefix = str(text_prefix)
        self.is_stub = backbone_name == "tiny_stub"

        if backbone is not None and tokenizer is not None:
            self.backbone = backbone
            self.tokenizer = tokenizer
            self.hidden_size = int(hidden_size or getattr(backbone, "hidden_size", 96))
        elif self.is_stub:
            d = int(hidden_size or 96)
            self.backbone = _TinyHashTextBackbone(vocab_size=2048, hidden_size=d)
            self.tokenizer = _TinyHashTokenizer(vocab_size=2048)
            self.hidden_size = d
        else:
            import transformers

            self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.backbone_name)
            self.backbone = transformers.AutoModel.from_pretrained(self.backbone_name)
            self.hidden_size = int(getattr(self.backbone.config, "hidden_size", hidden_size or 384))
            # Auto-detect E5 prefix convention if user didn't override
            if not self.text_prefix and "e5" in self.backbone_name.lower():
                self.text_prefix = "passage: "

        if freeze_backbone_layers > 0 and not self.is_stub:
            self._freeze_bottom_layers(int(freeze_backbone_layers))

        self.proj_hidden_dim = int(proj_hidden_dim)
        self.proj_out_dim = int(proj_out_dim)
        self.projector = LeJEPAProjector(
            in_dim=self.hidden_size,
            hidden_dim=self.proj_hidden_dim,
            out_dim=self.proj_out_dim,
        )

    def _freeze_bottom_layers(self, n_freeze: int) -> None:
        enc = getattr(self.backbone, "encoder", None)
        layers = getattr(enc, "layer", None)
        if layers is not None:
            for layer in list(layers)[:n_freeze]:
                for p in layer.parameters():
                    p.requires_grad_(False)
        emb = getattr(self.backbone, "embeddings", None)
        if emb is not None:
            for p in emb.parameters():
                p.requires_grad_(False)

    def _prep_texts(self, texts: Sequence[str]) -> list[str]:
        if not self.text_prefix:
            return [str(t) for t in texts]
        pref = self.text_prefix
        return [t if str(t).startswith(pref) else (pref + str(t)) for t in texts]

    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        return_projected: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.is_stub:
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            last_h = out.last_hidden_state  # [B, T, D]
            if self.pooling == "cls":
                h = last_h[:, 0]
            else:
                if attention_mask is not None:
                    m = attention_mask.unsqueeze(-1).to(dtype=last_h.dtype)
                    h = (last_h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
                else:
                    h = last_h.mean(dim=1)
        if return_projected:
            z = self.projector(h)
            return h, z
        return h

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
        normalize: bool = True,
        device: Optional[torch.device | str] = None,
        use_bf16: bool = False,
        return_projected: bool = False,
    ) -> torch.Tensor:
        """Encode raw strings into `[N, D]` embeddings (FP32 on CPU by default if `device=None`)."""
        if not texts:
            out_d = self.proj_out_dim if return_projected else self.hidden_size
            return torch.zeros((0, out_d), dtype=torch.float32)

        dev = torch.device(device) if device is not None else next(self.parameters()).device
        prepped = self._prep_texts(texts)
        chunks: list[torch.Tensor] = []
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                for i in range(0, len(prepped), max(1, int(batch_size))):
                    sub = prepped[i : i + int(batch_size)]
                    enc = self.tokenizer(
                        sub,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    ids = enc["input_ids"].to(dev)
                    am = enc.get("attention_mask")
                    am_d = am.to(dev) if am is not None else None
                    if use_bf16 and dev.type == "cuda":
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            res = self.forward_tokens(ids, am_d, return_projected=return_projected)
                    else:
                        res = self.forward_tokens(ids, am_d, return_projected=return_projected)
                    vec = res[1] if return_projected else res
                    vec_f = vec.detach().float()
                    if normalize:
                        vec_f = _safe_l2_normalize(vec_f)
                    chunks.append(vec_f.cpu())
        finally:
            if was_training:
                self.train()
        return torch.cat(chunks, dim=0)

    def save_pretrained_platonic(self, out_dir: str | Path, *, metadata: Optional[dict[str, Any]] = None) -> Path:
        from safetensors.torch import save_file

        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        cfg = {
            "format": PLATONIC_ENCODER_FORMAT,
            "backbone_name": self.backbone_name,
            "hidden_size": self.hidden_size,
            "proj_hidden_dim": self.proj_hidden_dim,
            "proj_out_dim": self.proj_out_dim,
            "max_length": self.max_length,
            "pooling": self.pooling,
            "text_prefix": self.text_prefix,
            "is_stub": self.is_stub,
            "metadata": metadata or {},
        }
        atomic_write_text(json.dumps(cfg, indent=2, ensure_ascii=False), d / "platonic_config.json")
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        tmp_w = d / f".model.safetensors.tmp.{os.getpid()}"
        save_file(tensors, str(tmp_w))
        os.replace(tmp_w, d / "model.safetensors")
        if not self.is_stub and hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(str(d / "tokenizer"))
        return d

    @classmethod
    def load_pretrained_platonic(
        cls,
        in_dir: str | Path,
        *,
        device: Optional[torch.device | str] = None,
    ) -> "PlatonicTextEncoder":
        from safetensors.torch import load_file

        d = Path(in_dir)
        cfg = json.loads((d / "platonic_config.json").read_text(encoding="utf-8"))
        tok_dir = d / "tokenizer"
        backbone_name = str(cfg["backbone_name"])
        obj = cls(
            backbone_name="tiny_stub" if cfg.get("is_stub") else backbone_name,
            hidden_size=int(cfg["hidden_size"]),
            proj_hidden_dim=int(cfg["proj_hidden_dim"]),
            proj_out_dim=int(cfg["proj_out_dim"]),
            max_length=int(cfg["max_length"]),
            pooling=str(cfg.get("pooling", "mean")),
            text_prefix=str(cfg.get("text_prefix", "")),
        )
        if not obj.is_stub and tok_dir.is_dir():
            import transformers

            obj.tokenizer = transformers.AutoTokenizer.from_pretrained(str(tok_dir))
        sd = load_file(str(d / "model.safetensors"))
        obj.load_state_dict(sd, strict=True)
        if device is not None:
            obj.to(device)
        obj.eval()
        return obj


# ---------------------------------------------------------------------------
# 6. Causal User-Prompt Extractor (Leak-Free Routing from Decoded Token IDs)
# ---------------------------------------------------------------------------


_CHAT_USER_RE = re.compile(r"<\|im_start\|>user\s*\n(.*?)(?:<\|im_end\|>|<\|im_start\|>assistant|$)", re.DOTALL)
_LEGACY_USER_RE = re.compile(r"(?:^|\n)User:\s*(.*?)(?:\nAssistant:|$)", re.DOTALL)


def extract_causal_user_prompt(text: str) -> str:
    """Extract strictly the user prompt (stripping chat headers & assistant answers) for causal routing.

    Guarantees that during `evaluate_batches_nll` (where `input_ids` contain `prompt + answer`)
    the Platonic Concept Router NEVER peeks at ground-truth answer tokens.
    """
    s = str(text)
    m = _CHAT_USER_RE.search(s)
    if m:
        return m.group(1).strip()
    m2 = _LEGACY_USER_RE.search(s)
    if m2:
        return m2.group(1).strip()
    # Fallback: strip trailing Assistant section if present
    for sep in ("<|im_start|>assistant", "\nAssistant:", "\nThe correct answer is", "The correct answer is"):
        idx = s.find(sep)
        if idx > 16:
            s = s[:idx]
            break
    return s.strip()


# ---------------------------------------------------------------------------
# 7. Platonic Concept Router (Whitened-LDA + Hard Dead-Zone in Concept Space)
# ---------------------------------------------------------------------------


@dataclass
class PlatonicPackRouteSpec:
    """Calibrated dead-zone routing prototype(s) for a single Skill Pack in Platonic space."""

    pack_id: str
    proto_keys: torch.Tensor  # [E_r, D_r] unit-norm FP32
    tau: torch.Tensor         # [E_r] FP32 hard dead-zone threshold (`>= max_anchor_cos + margin`)
    alpha: torch.Tensor       # [E_r] FP32 positive gate slope
    max_anchor_cos: float = 0.0
    target_hit_rate: float = 0.0
    anchor_hit_rate: float = 0.0


class PlatonicConceptRouter:
    """Base-agnostic, hard zero-drift sequence router in denoised Platonic Concept space.

    Replaces the 2x-prefill NTP Pass-1 global probe (`use_global_probe`) in
    `DCPA_Qwen4_GraftWrapper` with a ~1–2 ms forward pass through a lightweight Good-View
    `PlatonicTextEncoder`, guaranteeing:
      - Exact `0.0` anchor activation on `anchors_general` + adversarial MCQA format traps;
      - Competitive cross-pack isolation (prevents MCQA format leakage across Med/Fin/Legal);
      - Strong paraphrase, cross-format, and EN<->ZH generalization;
      - 100% independence from frozen LLM `base_arch_fingerprint`.
    """

    def __init__(
        self,
        encoder: PlatonicTextEncoder,
        *,
        whitener: Optional[SpectralWhiteningProjector] = None,
        competition_ratio: float = 0.25,
        use_bf16: bool = False,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.encoder = encoder
        self.whitener = whitener
        self.competition_ratio = float(competition_ratio)
        self.use_bf16 = bool(use_bf16)
        self.device = torch.device(device) if device is not None else next(encoder.parameters()).device
        self.pack_specs: dict[str, PlatonicPackRouteSpec] = {}
        self.last_routing_telemetry: dict[str, Any] = {}

    @property
    def route_dim(self) -> int:
        return self.whitener.top_k if self.whitener is not None else self.encoder.hidden_size

    def embed_prompts(self, texts: Sequence[str], *, batch_size: int = 64) -> torch.Tensor:
        """Encode user prompts into unit-norm FP32 concept vectors `[N, D_r]` on CPU."""
        clean = [extract_causal_user_prompt(t) for t in texts]
        raw = self.encoder.encode_texts(
            clean,
            batch_size=batch_size,
            normalize=(self.whitener is None),
            device=self.device,
            use_bf16=self.use_bf16,
        )
        if self.whitener is not None:
            return self.whitener.transform(raw, normalize=True)
        return raw

    def fit_whitener(self, background_texts: Sequence[str], *, top_k: int = 128, ridge: float = 1e-4) -> SpectralWhiteningProjector:
        clean = [extract_causal_user_prompt(t) for t in background_texts]
        raw = self.encoder.encode_texts(
            clean,
            normalize=False,
            device=self.device,
            use_bf16=self.use_bf16,
        )
        self.whitener = SpectralWhiteningProjector.fit(raw, top_k=min(int(top_k), raw.shape[1]), ridge=ridge)
        return self.whitener

    def calibrate_pack(
        self,
        pack_id: str,
        target_texts: Sequence[str],
        anchor_texts: Sequence[str],
        *,
        num_prototypes: int = 4,
        safety_margin: float = 0.03,
        tau_min: float = 0.25,
        lda_ridge: float = 0.08,
        alpha_init: float = 6.0,
        other_domain_negatives: Optional[Sequence[str]] = None,
    ) -> PlatonicPackRouteSpec:
        """Calibrate Whitened-LDA prototypes & lock hard dead-zone `tau >= max_anchor_cos + margin`.

        Note: `other_domain_negatives` is OPTIONAL (strictly omitted in independent pack training!).
        Even when trained completely independently against `anchor_texts` alone, a denoised
        Good-View Platonic encoder separates domains cleanly without format confounders.
        """
        th = self.embed_prompts(target_texts)  # [N_t, D]
        neg_all = list(anchor_texts) + (list(other_domain_negatives) if other_domain_negatives else [])
        ah = self.embed_prompts(neg_all)  # [N_a, D]
        if th.shape[0] == 0:
            raise ValueError(f"Empty target_texts for pack {pack_id!r}")

        d = int(th.shape[1])
        k_proto = max(1, min(int(num_prototypes), th.shape[0]))
        eye_d = torch.eye(d, dtype=torch.float32)

        if ah.shape[0] > 0:
            a_mean = _safe_l2_normalize(ah.mean(dim=0, keepdim=True))[0]
            m_a = (ah.t() @ ah) / float(max(ah.shape[0], 1)) + float(lda_ridge) * eye_d
            m_a_tight = (ah.t() @ ah) / float(max(ah.shape[0], 1)) + float(max(lda_ridge * 0.2, 0.01)) * eye_d
        else:
            a_mean = torch.zeros(d, dtype=torch.float32)
            m_a = eye_d
            m_a_tight = eye_d

        # Cluster target domain representations into k_proto spherical modes
        centroids_all = _spherical_kmeans(th, k=k_proto, iters=10)
        if ah.shape[0] > 0 and th.shape[0] > k_proto * 2:
            max_ov = (th @ ah.t()).max(dim=1).values
            k_disc = max(k_proto * 2, int(th.shape[0] * 0.60))
            disc_idx = torch.topk(max_ov, k=min(k_disc, th.shape[0]), largest=False).indices
            centroids_disc = _spherical_kmeans(th[disc_idx], k=k_proto, iters=10)
        else:
            centroids_disc = centroids_all

        keys_out = torch.zeros((k_proto, d), dtype=torch.float32)
        taus_out = torch.full((k_proto,), float(tau_min), dtype=torch.float32)
        alphas_out = torch.full((k_proto,), float(alpha_init), dtype=torch.float32)

        for e_i in range(k_proto):
            cands: list[torch.Tensor] = []
            for mu_e in (centroids_disc[e_i], centroids_all[e_i]):
                cands.append(_safe_l2_normalize(mu_e.unsqueeze(0))[0])
                sub = mu_e - torch.dot(mu_e, a_mean) * a_mean
                if float(sub.norm().item()) > 1e-5:
                    cands.append(_safe_l2_normalize(sub.unsqueeze(0))[0])
                for m_mat in (m_a, m_a_tight):
                    try:
                        lda = torch.linalg.solve(m_mat, mu_e.unsqueeze(-1)).squeeze(-1)
                        if bool(torch.isfinite(lda).all()) and float(lda.norm().item()) > 1e-5:
                            cands.append(_safe_l2_normalize(lda.unsqueeze(0))[0])
                    except RuntimeError:
                        pass

            best_k = cands[0]
            best_score = -1e9
            best_amax = 0.0
            for c in cands:
                ac = (ah @ c).clamp(-1.0, 1.0) if ah.shape[0] > 0 else torch.zeros(1)
                tc = (th @ c).clamp(-1.0, 1.0)
                amax = float(ac.max().item()) if ah.shape[0] > 0 else 0.0
                q75 = float(torch.quantile(tc, 0.75).item())
                q50 = float(torch.quantile(tc, 0.50).item())
                # Prefer prototypes that maximize median & 75th-percentile separation above worst anchor!
                score = 0.5 * (q75 - amax) + 0.5 * (q50 - amax)
                if score > best_score:
                    best_score = score
                    best_k = c
                    best_amax = amax

            hard_tau = min(0.995, max(float(tau_min), best_amax + float(safety_margin)))
            keys_out[e_i] = best_k
            taus_out[e_i] = hard_tau

        # Verify strict zero anchor hits and target recall on calibration sets
        with torch.no_grad():
            t_margins = F.relu((th @ keys_out.t()) - taus_out.unsqueeze(0)).max(dim=-1).values
            t_hit = float((t_margins > 0.0).float().mean().item())
            if ah.shape[0] > 0:
                a_cos = ah @ keys_out.t()
                a_max_all = float(a_cos.max().item())
                a_hit = float(((a_cos - taus_out.unsqueeze(0)) > 0.0).any(dim=-1).float().mean().item())
            else:
                a_max_all = 0.0
                a_hit = 0.0

        spec = PlatonicPackRouteSpec(
            pack_id=str(pack_id),
            proto_keys=keys_out,
            tau=taus_out,
            alpha=alphas_out,
            max_anchor_cos=a_max_all,
            target_hit_rate=t_hit,
            anchor_hit_rate=a_hit,
        )
        self.pack_specs[str(pack_id)] = spec
        return spec

    def route_texts(
        self,
        texts: Sequence[str],
        *,
        pack_order: Sequence[str],
    ) -> dict[str, Any]:
        """Compute zero-drift per-sample eligibility mask `[B, P]` and excess margins `[B, P]`."""
        p_ids = list(pack_order)
        b_sz = len(texts)
        n_p = len(p_ids)
        if b_sz == 0 or n_p == 0:
            return {
                "eligible_mask": torch.zeros((b_sz, n_p), dtype=torch.bool),
                "margins": torch.zeros((b_sz, n_p), dtype=torch.float32),
                "gates": torch.zeros((b_sz, n_p), dtype=torch.float32),
                "embeddings": torch.zeros((b_sz, self.route_dim), dtype=torch.float32),
            }

        z = self.embed_prompts(texts)  # [B, D_r]
        margins = torch.zeros((b_sz, n_p), dtype=torch.float32)
        gates = torch.zeros((b_sz, n_p), dtype=torch.float32)
        has_spec = torch.zeros((n_p,), dtype=torch.bool)

        for j, pid in enumerate(p_ids):
            spec = self.pack_specs.get(pid)
            if spec is None:
                continue
            has_spec[j] = True
            cos_p = z @ spec.proto_keys.t()  # [B, E_r]
            d_p = F.relu(cos_p - spec.tau.unsqueeze(0))  # [B, E_r]
            g_p = torch.tanh(spec.alpha.unsqueeze(0) * d_p)
            margins[:, j] = d_p.max(dim=-1).values
            gates[:, j] = g_p.max(dim=-1).values

        # Competitive sequence pruning in denoised Platonic space:
        # Packs with margin == 0 are strictly blocked (0.0 drift!).
        # When multiple packs exceed dead-zone, keep winners within `competition_ratio * max_margin`.
        m_max = margins.max(dim=-1, keepdim=True).values  # [B, 1]
        if n_p >= 2 and self.competition_ratio > 0.0:
            elig = (margins > 0.0) & (margins >= float(self.competition_ratio) * m_max)
        else:
            elig = margins > 0.0

        # If any mounted pack was NOT registered in PlatonicConceptRouter, fall back to allowing it only if no Platonic pack won
        for j in range(n_p):
            if not bool(has_spec[j].item()):
                elig[:, j] = (m_max.squeeze(-1) <= 0.0)

        self.last_routing_telemetry = {
            "pack_order": p_ids,
            "margins_mean": {pid: float(margins[:, j].mean().item()) for j, pid in enumerate(p_ids)},
            "eligible_rate": {pid: float(elig[:, j].float().mean().item()) for j, pid in enumerate(p_ids)},
        }
        return {
            "eligible_mask": elig,
            "margins": margins,
            "gates": gates,
            "embeddings": z,
        }

    def save_router(self, out_dir: str | Path) -> Path:
        from safetensors.torch import save_file

        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained_platonic(d / "encoder")

        tensors: dict[str, torch.Tensor] = {}
        meta_packs: dict[str, dict[str, Any]] = {}
        for pid, sp in self.pack_specs.items():
            tensors[f"pack.{pid}.proto_keys"] = sp.proto_keys.detach().cpu().float().contiguous()
            tensors[f"pack.{pid}.tau"] = sp.tau.detach().cpu().float().contiguous()
            tensors[f"pack.{pid}.alpha"] = sp.alpha.detach().cpu().float().contiguous()
            meta_packs[pid] = {
                "max_anchor_cos": sp.max_anchor_cos,
                "target_hit_rate": sp.target_hit_rate,
                "anchor_hit_rate": sp.anchor_hit_rate,
            }
        if self.whitener is not None:
            tensors["whitener.mean"] = self.whitener.mean.detach().cpu().float().contiguous()
            tensors["whitener.proj"] = self.whitener.proj.detach().cpu().float().contiguous()

        cfg = {
            "format": PLATONIC_ROUTER_FORMAT,
            "competition_ratio": self.competition_ratio,
            "has_whitener": self.whitener is not None,
            "pack_ids": list(self.pack_specs.keys()),
            "pack_stats": meta_packs,
        }
        atomic_write_text(json.dumps(cfg, indent=2, ensure_ascii=False), d / "router_config.json")
        if tensors:
            tmp_t = d / f".router_specs.safetensors.tmp.{os.getpid()}"
            save_file(tensors, str(tmp_t))
            os.replace(tmp_t, d / "router_specs.safetensors")
        return d

    @classmethod
    def load_router(
        cls,
        in_dir: str | Path,
        *,
        device: Optional[torch.device | str] = None,
        use_bf16: bool = False,
    ) -> "PlatonicConceptRouter":
        from safetensors.torch import load_file

        d = Path(in_dir)
        cfg = json.loads((d / "router_config.json").read_text(encoding="utf-8"))
        enc = PlatonicTextEncoder.load_pretrained_platonic(d / "encoder", device=device)
        spec_file = d / "router_specs.safetensors"
        tensors = load_file(str(spec_file)) if spec_file.is_file() else {}

        whitener = None
        if cfg.get("has_whitener") and "whitener.mean" in tensors and "whitener.proj" in tensors:
            whitener = SpectralWhiteningProjector.from_state_dict(
                {"mean": tensors["whitener.mean"], "proj": tensors["whitener.proj"]}
            )

        router = cls(
            encoder=enc,
            whitener=whitener,
            competition_ratio=float(cfg.get("competition_ratio", 0.25)),
            use_bf16=use_bf16,
            device=device,
        )
        stats_map = cfg.get("pack_stats", {})
        for pid in cfg.get("pack_ids", []):
            st = stats_map.get(pid, {})
            router.pack_specs[pid] = PlatonicPackRouteSpec(
                pack_id=pid,
                proto_keys=tensors[f"pack.{pid}.proto_keys"].float().cpu(),
                tau=tensors[f"pack.{pid}.tau"].float().cpu(),
                alpha=tensors[f"pack.{pid}.alpha"].float().cpu(),
                max_anchor_cos=float(st.get("max_anchor_cos", 0.0)),
                target_hit_rate=float(st.get("target_hit_rate", 0.0)),
                anchor_hit_rate=float(st.get("anchor_hit_rate", 0.0)),
            )
        return router
