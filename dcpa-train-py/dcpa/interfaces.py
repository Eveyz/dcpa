"""Canonical configuration and frozen data/state contracts for DCPA v6 (True Ouro Loop + Midpoint Episodic Hybrid).

First-principles cognitive architecture built on 4 hardware-native, strictly O(1)-state primitives:
  1. Local Byte Encoder/Decoder (`W_byte=32` SDPA) + Unified Causal Reflex Surprise (`s_t`) Patcher
  2. True Ouro Full-BPTT Loop Hybrid Cortex (`Prelude -> Shared EpisodicSlotBank -> SharedCore x R -> Coda`,
     W_swa=128, Full BPTT `bptt=4`, unbiased multi-depth early-exit supervision, full MoE capacity)
  3. Lightweight Shared `EpisodicSlotBank` (`C_ep=64`, cosine conflict overwrite, hit-LRU refresh,
     queried in EVERY loop for native R-hop associative retrieval in O(1) memory)
  4. Surprise-Adaptive `DecoupledMoE` (zero-sync static-bucket BMM / `F.grouped_mm`, `Top-1->Top-2`,
     plus hot-mountable zero-drift Additive Dead-Zone sleep/domain plugins)

Preserves 100% compatibility with existing `.bin` / `.idx` (`<QIBBBB`) / `.loss_mask.bin` shards.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch

# ---------------------------------------------------------------------------
# 1. Dataset Protocol Constants (compatible with .idx/.bin/.loss_mask.bin)
# ---------------------------------------------------------------------------

IDX_RECORD_FMT: str = "<QIBBBB"
IDX_RECORD_SIZE: int = 16

LANG_DOMAINS_V3: dict[str, int] = {
    "en": 0,
    "zh": 1,
    "formal": 2,
    "python": 3,
    "sql_struct": 4,
    "javascript": 5,
}
LANG_ID_TO_NAME_V3: dict[int, str] = {v: k for k, v in LANG_DOMAINS_V3.items()}

STYLE_DOMAINS_V3: dict[str, int] = {
    "rigorous": 0,
    "concise_memo": 1,
    "expository": 2,
    "literary": 3,
    "strict_eng": 4,
}
STYLE_ID_TO_NAME_V3: dict[int, str] = {v: k for k, v in STYLE_DOMAINS_V3.items()}

ALLOWED_PROTOCOL_CTRL_BYTES: frozenset[int] = frozenset(
    {0x04, 0x11, 0x12, 0x13, 0x14, 0x1D, 0x1E, 0x1F}
)

LOSS_MASK_LEGACY_ONE: int = 1
LOSS_MASK_NORMAL_X10: int = 10
LOSS_MASK_SYNTAX_X10: int = 15
LOSS_MASK_ANCHOR_X10: int = 30


def decode_fixed_point_loss_mask(raw_mask: torch.Tensor) -> torch.Tensor:
    """Convert uint8 `.loss_mask.bin` values (`0, 1, 10, 15, 30`) into float32 weights."""
    m = raw_mask.to(dtype=torch.float32)
    return torch.where(raw_mask == LOSS_MASK_LEGACY_ONE, torch.ones_like(m), m * 0.1)


# ---------------------------------------------------------------------------
# 2. DCPA v6 Brain-Native Configuration
# ---------------------------------------------------------------------------

VALID_LAYER_KINDS: frozenset[str] = frozenset({"delta", "swa"})


@dataclass
class DCPAV6Config:
    """First-principles configuration for DCPA v6 (Loop Hybrid + EpisodicSlotBank + Deep Top-0 MoE)."""

    # Vocabulary: raw UTF-8 bytes 0..255 (zero external tokenizer)
    vocab_size: int = 256

    # Static 2D batch grid [P, T] -> [P, S] (allocated as S+1 with overflow trash slot S)
    grid_lanes: int = 64
    grid_bytes: int = 2048
    grid_segs: int = 384
    max_patch_len: int = 16
    target_patch_rate: float = 1.0 / 6.0  # ~6.0 bytes / patch

    # Local byte sensory / motor codec (W_byte=32 native SDPA)
    d_byte: int = 192
    n_byte_heads: int = 4
    byte_window: int = 32
    n_enc_layers: int = 2
    n_dec_layers: int = 2
    byte_ffn_hidden: int = 512

    # Three-Band Ouro Loop + Midpoint-Episodic Cortex (`prelude` -> EpisodicSlotBank -> `core x R` -> `coda`)
    # Canonical flagship uses True Ouro Full-BPTT (`R=4`, unbiased random intermediate exit, full MoE);
    # setting `core_layers=()` recovers the flat / Route-A Midpoint-Episodic control.
    d_model: int = 512
    n_heads: int = 8
    swa_kv_heads: Optional[int] = None  # None -> MHA (= n_heads); set < n_heads for GQA (e.g. 4:1 on 3B/7B/35B)
    prelude_layers: tuple[str, ...] = ("delta", "delta", "swa")
    core_layers: tuple[str, ...] = ("delta", "swa")
    coda_layers: tuple[str, ...] = ("delta", "delta", "swa")
    swa_window: int = 128  # Exact local attention window (384 % 128 == 0, 768 % 128 == 0)

    # Gated DeltaNet settings (O(1) fast associative weights, Tensor-Core chunk WY)
    delta_heads: int = 8
    delta_dk: int = 64
    delta_dv: int = 64
    delta_chunk_size: int = 64
    delta_conv_kernel: int = 4

    # Recurrent Latent Thinking Loop (True Ouro: Full BPTT + unbiased all-depth exit supervision + full MoE)
    loop_step_choices: tuple[int, ...] = (4,)
    loop_step_probs: tuple[float, ...] = (1.0,)
    loop_default_eval_steps: int = 4
    loop_bptt_steps: int = 4
    lambda_deep_sup: float = 0.30             # Ouro auxiliary early-exit CE weight (monotonic R1>R2>R3>R4!)
    loop_aux_exit_mode: str = "random"        # "penult" (R-1) | "random" (unbiased 1..R-1) | "all" (exact 1..R-1)
    loop_deep_top0_moe: bool = False          # False = full MoE capacity on all loops (no 72% Top-0 starvation)
    arousal_ramp_width: float = 0.50
    arousal_base_top2_quantile: float = 0.75  # r=0 / shallow: ~75% Top-1 + ~25% Top-2 (avg k=1.25)
    arousal_deep_skip_quantile: float = 0.72  # r>=1 / deep: ~72% Top-0 (deadband [0.66, 0.78])
    arousal_deep_top2_quantile: float = 0.90  # r>=1 / deep: ~18% Top-1 + ~10% Top-2 (avg k=0.38)
    moe_capacity_factor_base: float = 1.68    # T4 static bucket C_1 = round16(1.68 * N / E) (<1% drop!)
    moe_capacity_factor_deep: float = 0.62    # T4 static bucket C_deep = round16(0.62 * N / E) (<1% drop at top0=0.66..0.78!)
    deep_wake_threshold: float = 1.15         # `--auto-ponder` threshold on max(surp, churn_z)

    # Lightweight Shared EpisodicSlotBank (256/512 slots + cosine conflict overwrite + zero-sandwich hit refresh)
    use_episodic_bank: bool = True
    ep_num_slots: int = 256
    ep_dk: int = 64
    ep_dv: int = 192
    ep_chunk_size: int = 64
    ep_writes_per_chunk: int = 2
    ep_overwrite_sim: float = 0.82
    ep_hit_sim: float = 0.65  # Access-based LRU refresh threshold for frequently queried core facts
    ep_slot_decay: float = 0.995
    ep_write_threshold: float = 0.0  # Skip low-salience filler writes (`sal <= threshold`; 0.25 on 500M)
    ep_sink_max: float = 5.5
    lambda_ep_ortho: float = 0.01

    # Decoupled Base MoE (1 Shared + E Routed, aux-loss-free b_bal) + Additive Dead-Zone Plugins
    num_experts: int = 8
    top_k_experts: int = 1
    shared_hidden: int = 256
    routed_hidden: int = 384
    router_bias_lr: float = 1e-2
    router_logit_min: float = -4.0
    plugin_top_k: int = 2
    plugin_tau_min: float = 0.35

    # Unified Causal Reflex Predictive Surprise ("Surprise Is All You Need")
    # patcher_mode: "fixed" | "cosine" | "surprise" | "surprise_hybrid"
    patcher_mode: str = "surprise"
    lambda_fast_ce: float = 0.10
    use_surprise_memory: bool = True
    use_surprise_adaptive_moe: bool = True
    top_k_surprise: int = 2
    surprise_moe_threshold: float = 1.0

    # Standard 1D RoPE & normalization
    rope_theta: float = 10000.0
    eps: float = 1e-6

    # Training loss & optimizer defaults
    lambda_ratio: float = 0.05
    lr: float = 5e-4
    weight_decay: float = 0.05
    grad_clip_norm: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.prelude_layers, list):
            self.prelude_layers = tuple(str(x) for x in self.prelude_layers)
        if isinstance(self.core_layers, list):
            self.core_layers = tuple(str(x) for x in self.core_layers)
        if isinstance(self.coda_layers, list):
            self.coda_layers = tuple(str(x) for x in self.coda_layers)
        if isinstance(self.loop_step_choices, list):
            self.loop_step_choices = tuple(int(x) for x in self.loop_step_choices)
        if isinstance(self.loop_step_probs, list):
            self.loop_step_probs = tuple(float(x) for x in self.loop_step_probs)

        if self.vocab_size != 256:
            raise ValueError(f"vocab_size must be 256 (raw UTF-8 bytes), got {self.vocab_size}")
        if self.patcher_mode not in ("fixed", "cosine", "surprise", "surprise_hybrid"):
            raise ValueError(
                f"patcher_mode must be 'fixed' | 'cosine' | 'surprise' | 'surprise_hybrid', got {self.patcher_mode!r}"
            )
        if self.d_byte % self.n_byte_heads != 0 or (self.d_byte // self.n_byte_heads) % 2 != 0:
            raise ValueError(f"d_byte={self.d_byte} must be divisible by n_byte_heads={self.n_byte_heads} with even d_head")
        if self.d_model % self.n_heads != 0 or (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads} with even d_head")
        if self.swa_kv_heads is not None:
            if self.swa_kv_heads < 1 or self.swa_kv_heads > self.n_heads or (self.n_heads % self.swa_kv_heads) != 0:
                raise ValueError(
                    f"swa_kv_heads={self.swa_kv_heads} must be a positive divisor of n_heads={self.n_heads}"
                )
        if self.grid_bytes % self.byte_window != 0:
            raise ValueError(f"grid_bytes ({self.grid_bytes}) must be divisible by byte_window ({self.byte_window})")
        if self.grid_segs % self.swa_window != 0:
            raise ValueError(f"grid_segs ({self.grid_segs}) must be divisible by swa_window ({self.swa_window})")
        if self.grid_segs % self.delta_chunk_size != 0:
            raise ValueError(f"grid_segs ({self.grid_segs}) must be divisible by delta_chunk_size ({self.delta_chunk_size})")
        if self.use_episodic_bank and (self.grid_segs % self.ep_chunk_size != 0):
            raise ValueError(f"grid_segs ({self.grid_segs}) must be divisible by ep_chunk_size ({self.ep_chunk_size})")
        if not (0.0 <= float(self.ep_write_threshold) < 1.0):
            raise ValueError(f"ep_write_threshold must be in [0.0, 1.0), got {self.ep_write_threshold}")

        for band_name, band in (
            ("prelude_layers", self.prelude_layers),
            ("core_layers", self.core_layers),
            ("coda_layers", self.coda_layers),
        ):
            for kind in band:
                if kind not in VALID_LAYER_KINDS:
                    raise ValueError(f"Invalid layer kind {kind!r} in {band_name}; expected 'delta' or 'swa'")
        if self.n_unique_layers == 0:
            raise ValueError("Backbone must have at least one layer across prelude/core/coda")

        if self.has_loop_core:
            if len(self.loop_step_choices) == 0 or any(r < 1 for r in self.loop_step_choices):
                raise ValueError(f"loop_step_choices must be non-empty positive ints, got {self.loop_step_choices}")
            if len(self.loop_step_probs) != len(self.loop_step_choices):
                raise ValueError(
                    f"loop_step_probs length ({len(self.loop_step_probs)}) must match "
                    f"loop_step_choices length ({len(self.loop_step_choices)})"
                )
            if sum(self.loop_step_probs) <= 0.0 or any(p < 0.0 for p in self.loop_step_probs):
                raise ValueError(f"loop_step_probs must be non-negative with positive sum, got {self.loop_step_probs}")
            if self.loop_bptt_steps < 1:
                raise ValueError(f"loop_bptt_steps must be >= 1, got {self.loop_bptt_steps}")
            if self.loop_default_eval_steps < 1:
                raise ValueError(f"loop_default_eval_steps must be >= 1, got {self.loop_default_eval_steps}")
            if self.loop_aux_exit_mode not in ("penult", "random", "all"):
                raise ValueError(
                    f"loop_aux_exit_mode must be 'penult' | 'random' | 'all', got {self.loop_aux_exit_mode!r}"
                )

        if self.num_experts < 1:
            raise ValueError(f"num_experts must be >= 1 (DCPA v6 is MoE-native), got {self.num_experts}")
        if not (1 <= self.top_k_experts <= self.num_experts):
            raise ValueError(f"top_k_experts ({self.top_k_experts}) must be in [1, {self.num_experts}]")
        if not (1 <= self.top_k_surprise <= self.num_experts):
            raise ValueError(f"top_k_surprise ({self.top_k_surprise}) must be in [1, {self.num_experts}]")

    @property
    def has_loop_core(self) -> bool:
        return len(self.core_layers) > 0

    @property
    def n_unique_layers(self) -> int:
        return len(self.prelude_layers) + len(self.core_layers) + len(self.coda_layers)

    @property
    def mean_train_loop_steps(self) -> float:
        if not self.has_loop_core:
            return 0.0
        tot = sum(self.loop_step_probs)
        return sum(r * (p / tot) for r, p in zip(self.loop_step_choices, self.loop_step_probs))

    @property
    def uses_reflex_surprise(self) -> bool:
        return (
            self.patcher_mode in ("surprise", "surprise_hybrid")
            or self.use_surprise_memory
            or self.use_surprise_adaptive_moe
            or self.use_episodic_bank
            or (self.has_loop_core and self.loop_deep_top0_moe)
        )

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def effective_swa_kv_heads(self) -> int:
        return self.n_heads if self.swa_kv_heads is None else int(self.swa_kv_heads)

    @property
    def d_byte_head(self) -> int:
        return self.d_byte // self.n_byte_heads

    # ------------------------------------------------------------------
    # Canonical Presets (Micro / 22M / 48M / 200M / 500M / 3B / 7B / 35B)
    # ------------------------------------------------------------------

    @classmethod
    def v6_micro(cls) -> DCPAV6Config:
        """Tiny fast preset for unit tests, causality/parity verification, and CPU/MPS smoke runs."""
        return cls(
            grid_lanes=4,
            grid_bytes=256,
            grid_segs=64,
            d_byte=64,
            n_byte_heads=4,
            byte_window=32,
            n_enc_layers=1,
            n_dec_layers=1,
            byte_ffn_hidden=128,
            d_model=128,
            n_heads=4,
            prelude_layers=("delta",),
            core_layers=("delta", "swa"),
            coda_layers=("swa",),
            swa_window=16,
            delta_heads=4,
            delta_dk=32,
            delta_dv=32,
            delta_chunk_size=16,
            delta_conv_kernel=4,
            loop_step_choices=(2, 3, 4, 6, 8),
            loop_step_probs=(0.20, 0.28, 0.26, 0.16, 0.10),
            loop_default_eval_steps=3,
            loop_bptt_steps=2,
            lambda_deep_sup=0.25,
            loop_aux_exit_mode="penult",
            loop_deep_top0_moe=True,
            use_episodic_bank=True,
            ep_num_slots=16,
            ep_dk=32,
            ep_dv=64,
            ep_chunk_size=8,
            ep_writes_per_chunk=2,
            num_experts=4,
            top_k_experts=1,
            shared_hidden=64,
            routed_hidden=96,
            patcher_mode="surprise",
            lr=1e-3,
        )

    @classmethod
    def v6_22m(cls) -> DCPAV6Config:
        """DCPA v6 22M Flagship PoC: True Ouro + Midpoint Episodic (3L Pre -> 128-slot Bank -> 2L Core x 4 -> 3L Coda, `22.64M`)."""
        return cls(
            grid_lanes=32,
            grid_bytes=1024,
            grid_segs=256,
            d_byte=128,
            n_byte_heads=4,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=384,
            d_model=384,
            n_heads=6,
            prelude_layers=("delta", "delta", "swa"),
            core_layers=("delta", "swa"),
            coda_layers=("delta", "delta", "swa"),
            swa_window=128,
            delta_heads=6,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            loop_step_choices=(4,),
            loop_step_probs=(1.0,),
            loop_default_eval_steps=4,
            loop_bptt_steps=4,
            lambda_deep_sup=0.30,
            loop_aux_exit_mode="random",
            loop_deep_top0_moe=False,
            use_episodic_bank=True,
            num_experts=4,
            top_k_experts=1,
            shared_hidden=192,
            routed_hidden=384,
            ep_num_slots=128,
            ep_dk=64,
            ep_dv=128,
            ep_chunk_size=64,
            ep_writes_per_chunk=2,
            lr=6e-4,
        )

    @classmethod
    def v6_48m_flat(cls) -> DCPAV6Config:
        """Row A Flat Control: Exact 8L Flat (`53.12M`, `W=128`, Episodic OFF) baseline inside v6 codebase."""
        return cls(
            grid_lanes=64,
            grid_bytes=2048,
            grid_segs=384,
            d_byte=192,
            n_byte_heads=4,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=512,
            d_model=512,
            n_heads=8,
            prelude_layers=("delta", "delta", "delta", "swa", "delta", "delta", "delta", "swa"),
            core_layers=(),
            coda_layers=(),
            swa_window=128,
            delta_heads=8,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            use_episodic_bank=False,
            num_experts=8,
            top_k_experts=1,
            shared_hidden=256,
            routed_hidden=384,
            lr=5e-4,
        )

    @classmethod
    def v6_48m_flat_ep(cls) -> DCPAV6Config:
        """Route A Ablation Control: Midpoint-Episodic Hybrid (4L Pre -> 256-slot Bank -> 4L Coda, `53.39M`, `W=128`)."""
        return cls(
            grid_lanes=64,
            grid_bytes=2048,
            grid_segs=384,
            d_byte=192,
            n_byte_heads=4,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=512,
            d_model=512,
            n_heads=8,
            prelude_layers=("delta", "delta", "delta", "swa"),
            core_layers=(),
            coda_layers=("delta", "delta", "delta", "swa"),
            swa_window=128,
            delta_heads=8,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            use_episodic_bank=True,
            ep_num_slots=256,
            ep_dk=64,
            ep_dv=192,
            ep_chunk_size=64,
            ep_writes_per_chunk=2,
            num_experts=8,
            top_k_experts=1,
            shared_hidden=256,
            routed_hidden=384,
            lr=5e-4,
        )

    @classmethod
    def v6_48m(cls) -> DCPAV6Config:
        """Flagship 53.1M DCPA v6 Brain: True Ouro Full-BPTT Loop + Midpoint Episodic (3L Pre -> 256-slot Ep -> 2L Core x 4 -> 3L Coda, `W=128`)."""
        return cls(
            grid_lanes=64,
            grid_bytes=2048,
            grid_segs=384,
            d_byte=192,
            n_byte_heads=4,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=512,
            d_model=512,
            n_heads=8,
            prelude_layers=("delta", "delta", "swa"),
            core_layers=("delta", "swa"),
            coda_layers=("delta", "delta", "swa"),
            swa_window=128,
            delta_heads=8,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            loop_step_choices=(4,),
            loop_step_probs=(1.0,),
            loop_default_eval_steps=4,
            loop_bptt_steps=4,
            lambda_deep_sup=0.30,
            loop_aux_exit_mode="random",
            loop_deep_top0_moe=False,
            use_episodic_bank=True,
            ep_num_slots=256,
            ep_dk=64,
            ep_dv=192,
            ep_chunk_size=64,
            ep_writes_per_chunk=2,
            num_experts=8,
            top_k_experts=1,
            shared_hidden=256,
            routed_hidden=384,
            lr=5e-4,
        )

    @classmethod
    def v6_48m_ouro(cls) -> DCPAV6Config:
        """Backward-compatible alias for canonical `v6_48m` (True Ouro Full-BPTT + Midpoint Episodic, `53.12M`)."""
        return cls.v6_48m()

    @classmethod
    def v6_48m_loop(cls) -> DCPAV6Config:
        """Legacy Loop Ablation Ref: 53.2M TBPTT=2 + Deep Top-0 Loop Hybrid (2L+2LxR+2L, Episodic OFF)."""
        return cls(
            grid_lanes=64,
            grid_bytes=2048,
            grid_segs=384,
            d_byte=192,
            n_byte_heads=4,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=512,
            d_model=512,
            n_heads=8,
            prelude_layers=("delta", "delta"),
            core_layers=("delta", "swa"),
            coda_layers=("delta", "swa"),
            swa_window=128,
            delta_heads=8,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            loop_step_choices=(2, 3, 4, 6, 8),
            loop_step_probs=(0.20, 0.28, 0.26, 0.16, 0.10),
            loop_default_eval_steps=3,
            loop_bptt_steps=2,
            lambda_deep_sup=0.25,
            loop_aux_exit_mode="penult",
            loop_deep_top0_moe=True,
            use_episodic_bank=False,
            num_experts=8,
            top_k_experts=1,
            shared_hidden=384,
            routed_hidden=544,
            lr=5e-4,
        )

    @classmethod
    def v6_200m(cls) -> DCPAV6Config:
        """200M Scale-Up (SM80+ BF16 F.grouped_mm): True Ouro + Midpoint Episodic (3L Pre -> 512-slot Ep -> 3L Core x 4 -> 3L Coda, E=16 Top-2->3, `210.16M`, 9L->18L depth)."""
        return cls(
            grid_lanes=32,
            grid_bytes=4096,
            grid_segs=768,
            d_byte=256,
            n_byte_heads=4,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=768,
            d_model=768,
            n_heads=12,
            prelude_layers=("delta", "delta", "swa"),
            core_layers=("delta", "delta", "swa"),
            coda_layers=("delta", "delta", "swa"),
            swa_window=128,
            delta_heads=12,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            loop_step_choices=(4,),
            loop_step_probs=(1.0,),
            loop_default_eval_steps=4,
            loop_bptt_steps=4,
            lambda_deep_sup=0.30,
            loop_aux_exit_mode="random",
            loop_deep_top0_moe=False,
            use_episodic_bank=True,
            ep_num_slots=512,
            ep_dk=64,
            ep_dv=256,
            ep_chunk_size=64,
            ep_writes_per_chunk=2,
            num_experts=16,
            top_k_experts=2,
            top_k_surprise=3,
            shared_hidden=512,
            routed_hidden=512,
            lr=4e-4,
        )

    @classmethod
    def v6_500m(cls) -> DCPAV6Config:
        """500M Pure-EN Flagship (SM80+ BF16 F.grouped_mm): True Ouro R=[4,6] + Midpoint Episodic (4L Pre -> 512-slot Ep -> 4L Core x 4..6 -> 4L Coda, 3:1, W=256, E=16 Top-2->3, `510.71M` total / `153.87M` active)."""
        return cls(
            grid_lanes=16,
            grid_bytes=4096,
            grid_segs=768,
            d_byte=384,
            n_byte_heads=6,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=1024,
            d_model=1024,
            n_heads=16,
            prelude_layers=("delta", "delta", "delta", "swa"),
            core_layers=("delta", "delta", "delta", "swa"),
            coda_layers=("delta", "delta", "delta", "swa"),
            swa_window=256,
            delta_heads=16,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            loop_step_choices=(4, 6),
            loop_step_probs=(0.85, 0.15),
            loop_default_eval_steps=4,
            loop_bptt_steps=4,
            lambda_deep_sup=0.30,
            loop_aux_exit_mode="random",
            loop_deep_top0_moe=False,
            use_episodic_bank=True,
            ep_num_slots=512,
            ep_dk=64,
            ep_dv=256,
            ep_chunk_size=64,
            ep_writes_per_chunk=2,
            ep_slot_decay=0.9985,
            ep_write_threshold=0.25,
            num_experts=16,
            top_k_experts=2,
            top_k_surprise=3,
            shared_hidden=704,
            routed_hidden=704,
            lr=3e-4,
        )

    @classmethod
    def v6_3b(cls) -> DCPAV6Config:
        """3B Desktop/Single-Node Flagship: True Ouro + Midpoint Episodic + GQA 4:1 (4L Pre -> 768-slot Ep -> 4L Core x 4 -> 4L Coda, E=32 Top-2->3, `3.044B` total / `517M` active `17.0%`, 12L->24L depth, O(1) `23.1 MB` BF16)."""
        return cls(
            grid_lanes=8,
            grid_bytes=8192,
            grid_segs=1536,
            d_byte=512,
            n_byte_heads=8,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=1536,
            d_model=2048,
            n_heads=16,
            swa_kv_heads=4,
            prelude_layers=("delta", "delta", "delta", "swa"),
            core_layers=("delta", "delta", "delta", "swa"),
            coda_layers=("delta", "delta", "delta", "swa"),
            swa_window=256,
            delta_heads=16,
            delta_dk=128,
            delta_dv=128,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            loop_step_choices=(4,),
            loop_step_probs=(1.0,),
            loop_default_eval_steps=4,
            loop_bptt_steps=4,
            lambda_deep_sup=0.30,
            loop_aux_exit_mode="random",
            loop_deep_top0_moe=False,
            use_episodic_bank=True,
            ep_num_slots=768,
            ep_dk=64,
            ep_dv=384,
            ep_chunk_size=64,
            ep_writes_per_chunk=2,
            num_experts=32,
            top_k_experts=2,
            top_k_surprise=3,
            shared_hidden=1152,
            routed_hidden=1152,
            lr=2.5e-4,
        )

    @classmethod
    def v6_7b(cls) -> DCPAV6Config:
        """7B Cloud High-Concurrency Pro: True Ouro + Midpoint Episodic + GQA 4:1 (8L Pre -> 1024-slot Ep -> 4L Core x 4 -> 4L Coda, E=32 Top-2->3, `6.978B` total / `1.129B` active `16.2%`, 16L->28L depth, O(1) `38.7 MB` BF16)."""
        return cls(
            grid_lanes=4,
            grid_bytes=16384,
            grid_segs=3072,
            d_byte=640,
            n_byte_heads=10,
            byte_window=64,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=1792,
            d_model=2560,
            n_heads=20,
            swa_kv_heads=5,
            prelude_layers=("delta", "delta", "delta", "swa", "delta", "delta", "delta", "swa"),
            core_layers=("delta", "delta", "delta", "swa"),
            coda_layers=("delta", "delta", "delta", "swa"),
            swa_window=512,
            delta_heads=20,
            delta_dk=128,
            delta_dv=128,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            loop_step_choices=(4,),
            loop_step_probs=(1.0,),
            loop_default_eval_steps=4,
            loop_bptt_steps=4,
            lambda_deep_sup=0.30,
            loop_aux_exit_mode="random",
            loop_deep_top0_moe=False,
            use_episodic_bank=True,
            ep_num_slots=1024,
            ep_dk=64,
            ep_dv=512,
            ep_chunk_size=64,
            ep_writes_per_chunk=2,
            num_experts=32,
            top_k_experts=2,
            top_k_surprise=3,
            shared_hidden=1600,
            routed_hidden=1600,
            lr=2.0e-4,
        )

    @classmethod
    def v6_35b(cls) -> DCPAV6Config:
        """35B Platform Frontier Ultra (35B-A3.7B): True Ouro + Midpoint Episodic + GQA 4:1 (8L Pre -> 2048-slot Ep -> 4L Core x 4 -> 8L Coda, E=64 Top-3->4, `35.26B` total / `3.73B` active `10.6%`, 20L->32L depth, O(1) `87.3 MB` BF16)."""
        return cls(
            grid_lanes=2,
            grid_bytes=32768,
            grid_segs=6144,
            d_byte=768,
            n_byte_heads=12,
            byte_window=64,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=2048,
            d_model=4096,
            n_heads=32,
            swa_kv_heads=8,
            prelude_layers=("delta", "delta", "delta", "swa", "delta", "delta", "delta", "swa"),
            core_layers=("delta", "delta", "delta", "swa"),
            coda_layers=("delta", "delta", "delta", "swa", "delta", "delta", "delta", "swa"),
            swa_window=1024,
            delta_heads=32,
            delta_dk=128,
            delta_dv=128,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            loop_step_choices=(4,),
            loop_step_probs=(1.0,),
            loop_default_eval_steps=4,
            loop_bptt_steps=4,
            lambda_deep_sup=0.30,
            loop_aux_exit_mode="random",
            loop_deep_top0_moe=False,
            use_episodic_bank=True,
            ep_num_slots=2048,
            ep_dk=128,
            ep_dv=512,
            ep_chunk_size=128,
            ep_writes_per_chunk=2,
            num_experts=64,
            top_k_experts=3,
            top_k_surprise=4,
            shared_hidden=2112,
            routed_hidden=2112,
            lr=1.5e-4,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prelude_layers"] = list(self.prelude_layers)
        d["core_layers"] = list(self.core_layers)
        d["coda_layers"] = list(self.coda_layers)
        d["loop_step_choices"] = list(self.loop_step_choices)
        d["loop_step_probs"] = list(self.loop_step_probs)
        return d

    def arch_fingerprint(self) -> str:
        """Stable 16-hex SHA-256 fingerprint of plugin-relevant architectural geometry."""
        sig = {
            "schema_version": 6,
            "vocab_size": self.vocab_size,
            "d_byte": self.d_byte,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "prelude_layers": list(self.prelude_layers),
            "core_layers": list(self.core_layers),
            "coda_layers": list(self.coda_layers),
            "swa_window": self.swa_window,
            "delta_heads": self.delta_heads,
            "delta_dk": self.delta_dk,
            "delta_dv": self.delta_dv,
            "use_episodic_bank": self.use_episodic_bank,
            "ep_num_slots": self.ep_num_slots,
            "ep_dk": self.ep_dk,
            "ep_dv": self.ep_dv,
            "num_experts": self.num_experts,
        }
        if self.swa_kv_heads is not None and int(self.swa_kv_heads) != int(self.n_heads):
            sig["swa_kv_heads"] = int(self.swa_kv_heads)
        payload = json.dumps(sig, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> DCPAV6Config:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


# ---------------------------------------------------------------------------
# 3. Data & Hot-Mount Plugin Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticGridBatch:
    """DataLoader -> Model top-level input contract (zero mid-doc truncation)."""

    x_bytes: torch.Tensor         # [P, T] uint8
    doc_id_byte: torch.Tensor     # [P, T] int32 (0..N_docs-1 valid, -1 pad)
    doc_start_byte: torch.Tensor  # [P, T] bool
    doc_end_byte: torch.Tensor    # [P, T] bool
    loss_weight: torch.Tensor     # [P, T] float32
    doc_meta: torch.Tensor        # [P * cap, 3] int32 (optional metadata)

    def to(self, device: torch.device, non_blocking: bool = False) -> StaticGridBatch:
        return StaticGridBatch(
            x_bytes=self.x_bytes.to(device=device, non_blocking=non_blocking),
            doc_id_byte=self.doc_id_byte.to(device=device, non_blocking=non_blocking),
            doc_start_byte=self.doc_start_byte.to(device=device, non_blocking=non_blocking),
            doc_end_byte=self.doc_end_byte.to(device=device, non_blocking=non_blocking),
            loss_weight=self.loss_weight.to(device=device, non_blocking=non_blocking),
            doc_meta=self.doc_meta.to(device=device, non_blocking=non_blocking),
        )

    def pin_memory(self) -> StaticGridBatch:
        return StaticGridBatch(
            x_bytes=self.x_bytes.pin_memory(),
            doc_id_byte=self.doc_id_byte.pin_memory(),
            doc_start_byte=self.doc_start_byte.pin_memory(),
            doc_end_byte=self.doc_end_byte.pin_memory(),
            loss_weight=self.loss_weight.pin_memory(),
            doc_meta=self.doc_meta.pin_memory(),
        )


@dataclass(frozen=True)
class PluginExpertPack:
    """Orthogonal Additive Dead-Zone plugin pack hot-mountable onto all unique MoE layers."""

    pack_id: str
    proto_keys: torch.Tensor  # [n_unique_layers, E_p, D]
    tau: torch.Tensor         # [n_unique_layers, E_p]
    alpha: torch.Tensor       # [n_unique_layers, E_p]
    w_gu: torch.Tensor        # [n_unique_layers, E_p, 2*H_p, D]
    w_d: torch.Tensor         # [n_unique_layers, E_p, D, H_p]

    def validate(self, n_layers: int, d_model: int, tau_min: float = 0.35) -> None:
        if not str(self.pack_id).strip():
            raise ValueError("Plugin pack_id must be a non-empty string")
        if self.proto_keys.ndim != 3 or self.proto_keys.shape[0] != n_layers or self.proto_keys.shape[2] != d_model:
            raise ValueError(
                f"Invalid proto_keys shape {tuple(self.proto_keys.shape)}; expected ({n_layers}, E_p, {d_model})"
            )
        e_p = int(self.proto_keys.shape[1])
        if e_p <= 0:
            raise ValueError("Plugin pack must have experts_per_layer >= 1")
        if tuple(self.tau.shape) != (n_layers, e_p):
            raise ValueError(f"Invalid tau shape {tuple(self.tau.shape)}; expected ({n_layers}, {e_p})")
        if tuple(self.alpha.shape) != (n_layers, e_p):
            raise ValueError(f"Invalid alpha shape {tuple(self.alpha.shape)}; expected ({n_layers}, {e_p})")
        if self.w_d.ndim != 4 or tuple(self.w_d.shape[:3]) != (n_layers, e_p, d_model):
            raise ValueError(f"Invalid w_d shape {tuple(self.w_d.shape)}; expected ({n_layers}, {e_p}, {d_model}, H_p)")
        h_p = int(self.w_d.shape[3])
        if tuple(self.w_gu.shape) != (n_layers, e_p, 2 * h_p, d_model):
            raise ValueError(
                f"Invalid w_gu shape {tuple(self.w_gu.shape)}; expected ({n_layers}, {e_p}, {2 * h_p}, {d_model})"
            )
        for name, t in (
            ("proto_keys", self.proto_keys),
            ("tau", self.tau),
            ("alpha", self.alpha),
            ("w_gu", self.w_gu),
            ("w_d", self.w_d),
        ):
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"Plugin tensor {name!r} contains non-finite values")
        if bool((self.tau < tau_min - 1e-6).any()):
            raise ValueError(f"Plugin tau below tau_min={tau_min}")
        if bool((self.alpha < 0.0).any()):
            raise ValueError("Plugin alpha must be non-negative")

    def num_parameters(self) -> int:
        return int(
            self.proto_keys.numel()
            + self.tau.numel()
            + self.alpha.numel()
            + self.w_gu.numel()
            + self.w_d.numel()
        )

    def to(self, device: torch.device | str) -> PluginExpertPack:
        return PluginExpertPack(
            pack_id=self.pack_id,
            proto_keys=self.proto_keys.to(device=device),
            tau=self.tau.to(device=device),
            alpha=self.alpha.to(device=device),
            w_gu=self.w_gu.to(device=device),
            w_d=self.w_d.to(device=device),
        )


# ---------------------------------------------------------------------------
# 4. Strictly O(1) Streaming State Containers
# ---------------------------------------------------------------------------


@dataclass
class SlidingWindowState:
    """O(1) FIFO KV cache for one CausalSlidingWindowAttn layer."""

    k_buf: torch.Tensor     # [B, W, H, Dh]
    v_buf: torch.Tensor     # [B, W, H, Dh]
    pos_buf: torch.Tensor   # [B, W] int32
    valid_buf: torch.Tensor # [B, W] bool
    step_pos: torch.Tensor  # [B] int32 next position index
    write_ptr: int = 0

    def state_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.k_buf, self.v_buf, self.pos_buf, self.valid_buf, self.step_pos)
        )

    def clone(self) -> SlidingWindowState:
        return SlidingWindowState(
            k_buf=self.k_buf.clone(),
            v_buf=self.v_buf.clone(),
            pos_buf=self.pos_buf.clone(),
            valid_buf=self.valid_buf.clone(),
            step_pos=self.step_pos.clone(),
            write_ptr=int(self.write_ptr),
        )


@dataclass
class DeltaNetState:
    """O(1) fast associative weight & short-conv buffer for one GatedDeltaNetLayer."""

    m: torch.Tensor            # [B, H, d_k, d_v] float32
    conv_buf: torch.Tensor     # [B, K_conv - 1, D] float32
    base_doc_id: torch.Tensor  # [B] int32

    def state_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.m, self.conv_buf, self.base_doc_id))

    def clone(self) -> DeltaNetState:
        return DeltaNetState(
            m=self.m.clone(),
            conv_buf=self.conv_buf.clone(),
            base_doc_id=self.base_doc_id.clone(),
        )


@dataclass
class EpisodicBankState:
    """O(1) streaming state for Shared EpisodicSlotBank (slots + chunk staging buffer)."""

    # Active committed slots [B, N_slots, ...]
    slot_keys: torch.Tensor    # [B, N_slots, d_k] float32 (unit norm)
    slot_vals: torch.Tensor    # [B, N_slots, d_v] float32
    slot_imp: torch.Tensor     # [B, N_slots] float32
    slot_valid: torch.Tensor   # [B, N_slots] bool
    slot_doc_id: torch.Tensor  # [B, N_slots] int32
    # Chunk-aligned staging buffer [B, C_ep, ...] for exact batch <-> streaming parity
    buf_keys: torch.Tensor     # [B, C_ep, d_k] float32
    buf_vals: torch.Tensor     # [B, C_ep, d_v] float32
    buf_q_hit: torch.Tensor    # [B, C_ep, d_k] float32 (for zero-sandwich access-based LRU hit refresh)
    buf_sal: torch.Tensor      # [B, C_ep] float32
    buf_valid: torch.Tensor    # [B, C_ep] bool
    buf_doc_id: torch.Tensor   # [B, C_ep] int32
    buf_pos: int = 0

    def state_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.slot_keys,
                self.slot_vals,
                self.slot_imp,
                self.slot_valid,
                self.slot_doc_id,
                self.buf_keys,
                self.buf_vals,
                self.buf_q_hit,
                self.buf_sal,
                self.buf_valid,
                self.buf_doc_id,
            )
        )

    def clone(self) -> EpisodicBankState:
        return EpisodicBankState(
            slot_keys=self.slot_keys.clone(),
            slot_vals=self.slot_vals.clone(),
            slot_imp=self.slot_imp.clone(),
            slot_valid=self.slot_valid.clone(),
            slot_doc_id=self.slot_doc_id.clone(),
            buf_keys=self.buf_keys.clone(),
            buf_vals=self.buf_vals.clone(),
            buf_q_hit=self.buf_q_hit.clone(),
            buf_sal=self.buf_sal.clone(),
            buf_valid=self.buf_valid.clone(),
            buf_doc_id=self.buf_doc_id.clone(),
            buf_pos=int(self.buf_pos),
        )


@dataclass
class PatcherStreamState:
    """O(1) streaming boundary & patch accumulator state."""

    prev_h_enc: torch.Tensor        # [B, d_byte]
    has_prev: torch.Tensor          # [B] bool
    patch_sum: torch.Tensor         # [B, d_byte] float32 (surprise-weighted feature sum)
    patch_w_sum: torch.Tensor       # [B] float32 (surprise-weight denominator)
    patch_surp_sum: torch.Tensor    # [B] float32
    patch_count: torch.Tensor       # [B] int32
    doc_pos: torch.Tensor           # [B] int32
    steps_since_raw_fire: torch.Tensor  # [B] int32
    prev2_bytes: torch.Tensor       # [B, 2] int32
    intra_pos: torch.Tensor         # [B] int32
    cur_z_hat: torch.Tensor         # [B, D]

    def state_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.prev_h_enc,
                self.has_prev,
                self.patch_sum,
                self.patch_w_sum,
                self.patch_surp_sum,
                self.patch_count,
                self.doc_pos,
                self.steps_since_raw_fire,
                self.prev2_bytes,
                self.intra_pos,
                self.cur_z_hat,
            )
        )

    def clone(self) -> PatcherStreamState:
        return PatcherStreamState(
            prev_h_enc=self.prev_h_enc.clone(),
            has_prev=self.has_prev.clone(),
            patch_sum=self.patch_sum.clone(),
            patch_w_sum=self.patch_w_sum.clone(),
            patch_surp_sum=self.patch_surp_sum.clone(),
            patch_count=self.patch_count.clone(),
            doc_pos=self.doc_pos.clone(),
            steps_since_raw_fire=self.steps_since_raw_fire.clone(),
            prev2_bytes=self.prev2_bytes.clone(),
            intra_pos=self.intra_pos.clone(),
            cur_z_hat=self.cur_z_hat.clone(),
        )


@dataclass
class DCPAV6StreamState:
    """Complete strictly O(1) streaming inference state for DCPAModelV6."""

    enc_states: list[SlidingWindowState]
    prelude_states: list[DeltaNetState | SlidingWindowState]
    core_states: list[list[DeltaNetState | SlidingWindowState]]  # [R_base][len(core_layers)]
    coda_states: list[DeltaNetState | SlidingWindowState]
    episodic_state: Optional[EpisodicBankState]
    dec_states: list[SlidingWindowState]
    patcher: PatcherStreamState
    prev_byte: torch.Tensor  # [B] int64
    doc_id: torch.Tensor     # [B] int32
    think_steps: int = 3

    def state_bytes(self) -> int:
        tot = (
            self.patcher.state_bytes()
            + self.prev_byte.numel() * self.prev_byte.element_size()
            + self.doc_id.numel() * self.doc_id.element_size()
        )
        for s in self.enc_states:
            tot += s.state_bytes()
        for s in self.prelude_states:
            tot += s.state_bytes()
        for loop_st in self.core_states:
            for s in loop_st:
                tot += s.state_bytes()
        for s in self.coda_states:
            tot += s.state_bytes()
        if self.episodic_state is not None:
            tot += self.episodic_state.state_bytes()
        for s in self.dec_states:
            tot += s.state_bytes()
        return tot

    def clone(self) -> DCPAV6StreamState:
        """Deep-clone the complete O(1) brain state (~8-12 MB) for 1-ms Agent branching & rollback."""
        return DCPAV6StreamState(
            enc_states=[s.clone() for s in self.enc_states],
            prelude_states=[s.clone() for s in self.prelude_states],
            core_states=[[s.clone() for s in loop_st] for loop_st in self.core_states],
            coda_states=[s.clone() for s in self.coda_states],
            episodic_state=self.episodic_state.clone() if self.episodic_state is not None else None,
            dec_states=[s.clone() for s in self.dec_states],
            patcher=self.patcher.clone(),
            prev_byte=self.prev_byte.clone(),
            doc_id=self.doc_id.clone(),
            think_steps=int(self.think_steps),
        )
