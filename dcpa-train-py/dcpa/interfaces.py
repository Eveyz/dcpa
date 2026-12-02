"""Canonical configuration and frozen data/state contracts for DCPA v5 (Minimalist Parallel).

Preserves 100% compatibility with the existing `.bin` / `.idx` (`<QIBBBB`) / `.loss_mask.bin`
datasets via `StaticGridBatch` and `decode_fixed_point_loss_mask`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch

# ---------------------------------------------------------------------------
# 1. Dataset Protocol Constants (100% compatible with existing .idx/.bin shards)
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
# 2. DCPA v5 Minimalist Parallel Configuration
# ---------------------------------------------------------------------------


@dataclass
class DCPAV5Config:
    """Architectural configuration for DCPA v5 Minimalist Parallel.

    Three clean, hardware-native, strictly O(1)-state primitives:
      1. Local Byte Encoder (`W_byte` causal SDPA) + H-Net Dynamic Byte Patcher (~6x compression)
      2. Uniform Hybrid Parallel Backbone (`3:1` Chunk-Parallel Gated DeltaNet + Causal SWA + Decoupled MoE)
      3. Local Byte Decoder (`W_byte` causal SDPA conditioned on strictly causal patch state)
    """

    # Vocabulary: raw UTF-8 bytes 0..255 (zero external tokenizer)
    vocab_size: int = 256

    # Static 2D batch grid [P, T] -> [P, S] (allocated as S+1 with overflow trash slot S)
    grid_lanes: int = 64
    grid_bytes: int = 2048
    grid_segs: int = 384
    max_patch_len: int = 16
    target_patch_rate: float = 1.0 / 6.0  # ~6.0 bytes / patch

    # Local byte frontend / backend dimensions
    d_byte: int = 192
    n_byte_heads: int = 4
    byte_window: int = 32
    n_enc_layers: int = 2
    n_dec_layers: int = 2
    byte_ffn_hidden: int = 512

    # Hybrid parallel concept backbone
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    swa_layer_indices: tuple[int, ...] = (3, 7)  # 3:1 ratio: 6 DeltaNet + 2 SWA
    swa_window: int = 128

    # Gated DeltaNet settings (O(1) fast associative weights, Tensor-Core chunk WY)
    delta_heads: int = 8
    delta_dk: int = 64
    delta_dv: int = 64
    delta_chunk_size: int = 64
    delta_conv_kernel: int = 4

    # Decoupled Base MoE (1 Shared + E Routed, aux-loss-free b_bal) + optional dead-zone plugins
    # Set `num_experts=0` and `dense_ffn_hidden > 0` for a pure Dense SwiGLU backbone (e.g. grafted SmolLM2/Llama Dense).
    num_experts: int = 8
    top_k_experts: int = 1
    shared_hidden: int = 256
    routed_hidden: int = 384
    dense_ffn_hidden: int = 0
    router_bias_lr: float = 1e-3
    router_logit_min: float = -4.0
    plugin_top_k: int = 2
    plugin_tau_min: float = 0.35

    # Unified Predictive-Surprise controls ("Surprise Is All You Need")
    # patcher_mode: "fixed" | "cosine" | "surprise" | "surprise_hybrid"
    patcher_mode: str = "cosine"
    lambda_fast_ce: float = 0.1
    use_surprise_memory: bool = False
    use_surprise_adaptive_moe: bool = False
    top_k_surprise: int = 2
    surprise_moe_threshold: float = 1.0

    # Standard 1D RoPE & normalization
    rope_theta: float = 10000.0
    eps: float = 1e-6
    use_qk_norm: bool = True

    # Training loss & optimizer defaults
    lambda_ratio: float = 0.05
    lr: float = 5e-4
    weight_decay: float = 0.05
    grad_clip_norm: float = 1.0

    def __post_init__(self) -> None:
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
        if self.grid_bytes % self.byte_window != 0:
            raise ValueError(f"grid_bytes ({self.grid_bytes}) must be divisible by byte_window ({self.byte_window})")
        if self.grid_segs % self.swa_window != 0:
            raise ValueError(f"grid_segs ({self.grid_segs}) must be divisible by swa_window ({self.swa_window})")
        if self.grid_segs % self.delta_chunk_size != 0:
            raise ValueError(f"grid_segs ({self.grid_segs}) must be divisible by delta_chunk_size ({self.delta_chunk_size})")
        for idx in self.swa_layer_indices:
            if not (0 <= idx < self.n_layers):
                raise ValueError(f"swa_layer_indices entry {idx} out of range [0, {self.n_layers})")
        if self.num_experts == 0:
            if self.dense_ffn_hidden <= 0:
                raise ValueError("num_experts=0 requires dense_ffn_hidden > 0 for Dense SwiGLU backbone")
            if self.use_surprise_adaptive_moe:
                raise ValueError("use_surprise_adaptive_moe cannot be True when num_experts=0 (Dense backbone)")
        else:
            if not (1 <= self.top_k_experts <= self.num_experts):
                raise ValueError(f"top_k_experts ({self.top_k_experts}) must be in [1, {self.num_experts}]")
            if not (1 <= self.top_k_surprise <= self.num_experts):
                raise ValueError(f"top_k_surprise ({self.top_k_surprise}) must be in [1, {self.num_experts}]")

    @property
    def is_dense_backbone(self) -> bool:
        return self.num_experts == 0 and self.dense_ffn_hidden > 0

    @property
    def uses_reflex_surprise(self) -> bool:
        return (
            self.patcher_mode in ("surprise", "surprise_hybrid")
            or self.use_surprise_memory
            or self.use_surprise_adaptive_moe
        )

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_byte_head(self) -> int:
        return self.d_byte // self.n_byte_heads

    def is_swa_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.swa_layer_indices

    @classmethod
    def v5_micro(cls) -> DCPAV5Config:
        """Tiny fast config for unit tests, parity verification, and local CPU/MPS smoke runs."""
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
            n_layers=4,
            n_heads=4,
            swa_layer_indices=(3,),
            swa_window=32,
            delta_heads=4,
            delta_dk=32,
            delta_dv=32,
            delta_chunk_size=16,
            delta_conv_kernel=4,
            num_experts=4,
            top_k_experts=1,
            shared_hidden=64,
            routed_hidden=96,
            lr=1e-3,
        )

    @classmethod
    def v5_22m(cls) -> DCPAV5Config:
        """DCPA v5 22M PoC preset (Colab T4 / local MPS friendly)."""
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
            n_layers=8,
            n_heads=6,
            swa_layer_indices=(3, 7),
            swa_window=128,
            delta_heads=6,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            num_experts=4,
            top_k_experts=1,
            shared_hidden=256,
            routed_hidden=384,
            lr=6e-4,
        )

    @classmethod
    def v5_48m(cls) -> DCPAV5Config:
        """DCPA v5 48M flagship preset (~55M total / ~20M active per patch, 6 DeltaNet + 2 SWA)."""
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
            n_layers=8,
            n_heads=8,
            swa_layer_indices=(3, 7),
            swa_window=128,
            delta_heads=8,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            num_experts=8,
            top_k_experts=1,
            shared_hidden=256,
            routed_hidden=384,
            lr=5e-4,
        )

    @classmethod
    def v5_200m(cls) -> DCPAV5Config:
        """DCPA v5 200M scale-up preset (12L: 9 DeltaNet + 3 SWA, D=768, E=8 Top-2)."""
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
            n_layers=12,
            n_heads=12,
            swa_layer_indices=(3, 7, 11),
            swa_window=128,
            delta_heads=12,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            num_experts=8,
            top_k_experts=2,
            shared_hidden=512,
            routed_hidden=768,
            lr=4e-4,
        )

    @classmethod
    def v5_200m_surprise(cls) -> DCPAV5Config:
        """DCPA v5 200M Unified Surprise (~222.1M total, ~78.3M active, 12L, O(1) ~3.02 MB BF16 state)."""
        base = cls.v5_200m().to_dict()
        base["swa_layer_indices"] = tuple(base["swa_layer_indices"])
        base.update(
            top_k_experts=1,
            patcher_mode="surprise",
            lambda_fast_ce=0.1,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=True,
            top_k_surprise=2,
            surprise_moe_threshold=1.0,
        )
        return cls(**base)

    @classmethod
    def v5_500m(cls) -> DCPAV5Config:
        """DCPA v5 500M scale-up preset (~504.1M total, 16L: 12 DeltaNet + 4 SWA, D=1024, E=8 Top-2)."""
        return cls(
            grid_lanes=32,
            grid_bytes=4096,
            grid_segs=768,
            d_byte=384,
            n_byte_heads=6,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=1024,
            d_model=1024,
            n_layers=16,
            n_heads=16,
            swa_layer_indices=(3, 7, 11, 15),
            swa_window=128,
            delta_heads=16,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            num_experts=8,
            top_k_experts=2,
            shared_hidden=768,
            routed_hidden=960,
            lr=3e-4,
        )

    @classmethod
    def v5_500m_surprise(cls) -> DCPAV5Config:
        """DCPA v5 500M Flagship Unified Surprise (~504.1M total, ~184.6M active, 16L, O(1) ~5.34 MB BF16 state)."""
        base = cls.v5_500m().to_dict()
        base["swa_layer_indices"] = tuple(base["swa_layer_indices"])
        base.update(
            top_k_experts=1,
            patcher_mode="surprise",
            lambda_fast_ce=0.1,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=True,
            top_k_surprise=2,
            surprise_moe_threshold=1.0,
        )
        return cls(**base)

    @classmethod
    def v5_smollm2_1p7b_dense(cls) -> DCPAV5Config:
        """Route-2 Grafted SmolLM2-1.7B Dense (24L: 18 DeltaNet + 6 SWA, D=2048, H=32 MHA, FFN=8192, O(1) ~16MB)."""
        return cls(
            grid_lanes=16,
            grid_bytes=4096,
            grid_segs=768,
            d_byte=512,
            n_byte_heads=8,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=1536,
            d_model=2048,
            n_layers=24,
            n_heads=32,
            swa_layer_indices=(3, 7, 11, 15, 19, 23),
            swa_window=128,
            delta_heads=32,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            num_experts=0,
            top_k_experts=0,
            shared_hidden=0,
            routed_hidden=0,
            dense_ffn_hidden=8192,
            patcher_mode="surprise",
            lambda_fast_ce=0.1,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=False,
            top_k_surprise=1,
            surprise_moe_threshold=1.25,
            rope_theta=130000.0,
            eps=1e-5,
            use_qk_norm=False,
            lr=2e-4,
            weight_decay=0.05,
        )

    @classmethod
    def v5_smollm2_1p7b_moe(cls) -> DCPAV5Config:
        """Route-2 Grafted SmolLM2-1.7B Sparse-Upcycled Adaptive MoE (~2.1B total / ~1.0B active, O(1) ~16MB)."""
        return cls(
            grid_lanes=16,
            grid_bytes=4096,
            grid_segs=768,
            d_byte=512,
            n_byte_heads=8,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=1536,
            d_model=2048,
            n_layers=24,
            n_heads=32,
            swa_layer_indices=(3, 7, 11, 15, 19, 23),
            swa_window=128,
            delta_heads=32,
            delta_dk=64,
            delta_dv=64,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            num_experts=8,
            top_k_experts=1,
            shared_hidden=2048,
            routed_hidden=1536,
            dense_ffn_hidden=0,
            patcher_mode="surprise",
            lambda_fast_ce=0.1,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=True,
            top_k_surprise=2,
            surprise_moe_threshold=1.25,
            rope_theta=130000.0,
            eps=1e-5,
            use_qk_norm=False,
            lr=2e-4,
            weight_decay=0.05,
        )

    @classmethod
    def v5_llama32_1b_dense(cls) -> DCPAV5Config:
        """Route-2 Grafted Llama-3.2-1B Dense (16L: 12 DeltaNet + 4 SWA, D=2048, H=32, FFN=8192, O(1) ~11MB)."""
        base = cls.v5_smollm2_1p7b_dense().to_dict()
        base.update(
            n_layers=16,
            swa_layer_indices=(3, 7, 11, 15),
            rope_theta=500000.0,
        )
        return cls(**base)

    @classmethod
    def v5_smollm3_3b_dense(cls) -> DCPAV5Config:
        """Route-2 Grafted SmolLM3-3B Dense (36L: 27 DeltaNet + 9 SWA, D=2048, 16H*128, FFN=11008, O(1) ~37MB)."""
        return cls(
            grid_lanes=8,
            grid_bytes=4096,
            grid_segs=768,
            d_byte=512,
            n_byte_heads=8,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=1536,
            d_model=2048,
            n_layers=36,
            n_heads=16,
            swa_layer_indices=(3, 7, 11, 15, 19, 23, 27, 31, 35),
            swa_window=128,
            delta_heads=16,
            delta_dk=128,
            delta_dv=128,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            num_experts=0,
            top_k_experts=0,
            shared_hidden=0,
            routed_hidden=0,
            dense_ffn_hidden=11008,
            patcher_mode="surprise",
            lambda_fast_ce=0.1,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=False,
            top_k_surprise=1,
            surprise_moe_threshold=1.25,
            rope_theta=5000000.0,
            eps=1e-6,
            use_qk_norm=False,
            lr=1.5e-4,
            weight_decay=0.05,
        )

    @classmethod
    def v5_smollm3_3b_moe(cls) -> DCPAV5Config:
        """Route-2 Grafted SmolLM3-3B Sparse-Upcycled Adaptive MoE (36L, E=8 Top-1->2, O(1) ~37MB)."""
        base = cls.v5_smollm3_3b_dense().to_dict()
        base["swa_layer_indices"] = tuple(base["swa_layer_indices"])
        base.update(
            num_experts=8,
            top_k_experts=1,
            shared_hidden=2048,
            routed_hidden=1536,
            dense_ffn_hidden=0,
            use_surprise_adaptive_moe=True,
            top_k_surprise=2,
            surprise_moe_threshold=1.25,
        )
        return cls(**base)

    @classmethod
    def v5_qwen3_8b_dense(cls) -> DCPAV5Config:
        """Route-2 Grafted Qwen3-8B Dense (36L: 27 DeltaNet + 9 SWA, D=4096, 32H*128, FFN=12288, QK-Norm, O(1) ~74MB)."""
        return cls(
            grid_lanes=4,
            grid_bytes=4096,
            grid_segs=768,
            d_byte=768,
            n_byte_heads=12,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=2048,
            d_model=4096,
            n_layers=36,
            n_heads=32,
            swa_layer_indices=(3, 7, 11, 15, 19, 23, 27, 31, 35),
            swa_window=128,
            delta_heads=32,
            delta_dk=128,
            delta_dv=128,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            num_experts=0,
            top_k_experts=0,
            shared_hidden=0,
            routed_hidden=0,
            dense_ffn_hidden=12288,
            patcher_mode="surprise",
            lambda_fast_ce=0.1,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=False,
            top_k_surprise=1,
            surprise_moe_threshold=1.25,
            rope_theta=1000000.0,
            eps=1e-6,
            use_qk_norm=True,
            lr=1.0e-4,
            weight_decay=0.05,
        )

    @classmethod
    def v5_qwen3_8b_moe(cls) -> DCPAV5Config:
        """Route-2 Grafted Qwen3-8B Sparse-Upcycled Adaptive MoE (~8.3B total / ~3.8B active, QK-Norm, O(1) ~74MB)."""
        base = cls.v5_qwen3_8b_dense().to_dict()
        base["swa_layer_indices"] = tuple(base["swa_layer_indices"])
        base.update(
            num_experts=8,
            top_k_experts=1,
            shared_hidden=2048,
            routed_hidden=1536,
            dense_ffn_hidden=0,
            use_surprise_adaptive_moe=True,
            top_k_surprise=2,
            surprise_moe_threshold=1.25,
        )
        return cls(**base)

    @classmethod
    def v5_micro_surprise(cls) -> DCPAV5Config:
        """Tiny fast Surprise-enabled preset for unit tests and parity verification."""
        base = cls.v5_micro().to_dict()
        base["swa_layer_indices"] = tuple(base["swa_layer_indices"])
        base.update(
            patcher_mode="surprise_hybrid",
            lambda_fast_ce=0.1,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=True,
            top_k_surprise=2,
            surprise_moe_threshold=1.0,
        )
        return cls(**base)

    @classmethod
    def v5_22m_surprise(cls) -> DCPAV5Config:
        """DCPA v5 22M Unified Surprise preset."""
        base = cls.v5_22m().to_dict()
        base["swa_layer_indices"] = tuple(base["swa_layer_indices"])
        base.update(
            patcher_mode="surprise",
            lambda_fast_ce=0.1,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=True,
            top_k_surprise=2,
            surprise_moe_threshold=1.0,
        )
        return cls(**base)

    @classmethod
    def v5_48m_surprise(cls) -> DCPAV5Config:
        """DCPA v5 48M Flagship Unified Surprise preset (Surprise Patching + Memory + Adaptive MoE)."""
        base = cls.v5_48m().to_dict()
        base["swa_layer_indices"] = tuple(base["swa_layer_indices"])
        base.update(
            patcher_mode="surprise",
            lambda_fast_ce=0.1,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=True,
            top_k_surprise=2,
            surprise_moe_threshold=1.0,
        )
        return cls(**base)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["swa_layer_indices"] = list(self.swa_layer_indices)
        return d

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> DCPAV5Config:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "swa_layer_indices" in data and isinstance(data["swa_layer_indices"], list):
            data["swa_layer_indices"] = tuple(int(x) for x in data["swa_layer_indices"])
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
    doc_meta: torch.Tensor        # [P * cap, 3] int32 (optional metadata, unused by v5 core)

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
    """Optional orthogonal Additive Dead-Zone plugin pack hot-mountable onto MoE layers."""

    pack_id: str
    proto_keys: torch.Tensor  # [n_layers, E_p, D]
    tau: torch.Tensor         # [n_layers, E_p]
    alpha: torch.Tensor       # [n_layers, E_p]
    w_gu: torch.Tensor        # [n_layers, E_p, 2*H_p, D]
    w_d: torch.Tensor         # [n_layers, E_p, D, H_p]

    def validate(self, n_layers: int, d_model: int, tau_min: float = 0.35) -> None:
        if self.proto_keys.ndim != 3 or self.proto_keys.shape[0] != n_layers or self.proto_keys.shape[2] != d_model:
            raise ValueError(f"Invalid proto_keys shape {tuple(self.proto_keys.shape)}")
        if bool((self.tau < tau_min - 1e-6).any()):
            raise ValueError(f"Plugin tau below tau_min={tau_min}")


# ---------------------------------------------------------------------------
# 4. O(1) Streaming State Containers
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


@dataclass
class DeltaNetState:
    """O(1) fast associative weight & short-conv buffer for one GatedDeltaNetLayer."""

    m: torch.Tensor         # [B, H, d_k, d_v] float32
    conv_buf: torch.Tensor  # [B, K_conv - 1, D] float32
    base_doc_id: torch.Tensor  # [B] int32

    def state_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.m, self.conv_buf, self.base_doc_id))


@dataclass
class PatcherStreamState:
    """O(1) streaming boundary & patch accumulator state."""

    prev_h_enc: torch.Tensor        # [B, d_byte]
    has_prev: torch.Tensor          # [B] bool
    patch_sum: torch.Tensor         # [B, d_byte] float32
    patch_surp_sum: torch.Tensor    # [B] float32 (accumulated causal reflex surprise in current patch)
    patch_count: torch.Tensor       # [B] int32
    doc_pos: torch.Tensor           # [B] int32
    steps_since_raw_fire: torch.Tensor  # [B] int32
    prev2_bytes: torch.Tensor       # [B, 2] int32 (for causal UTF-8 completion check)
    intra_pos: torch.Tensor         # [B] int32 (0..max_patch_len)
    cur_z_hat: torch.Tensor         # [B, D] current causal backbone context

    def state_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.prev_h_enc,
                self.has_prev,
                self.patch_sum,
                self.patch_surp_sum,
                self.patch_count,
                self.doc_pos,
                self.steps_since_raw_fire,
                self.prev2_bytes,
                self.intra_pos,
                self.cur_z_hat,
            )
        )


@dataclass
class DCPAV5StreamState:
    """Complete strictly O(1) streaming inference state for DCPAModelV5."""

    enc_states: list[SlidingWindowState]
    backbone_states: list[DeltaNetState | SlidingWindowState]
    dec_states: list[SlidingWindowState]
    patcher: PatcherStreamState
    prev_byte: torch.Tensor  # [B] int64
    doc_id: torch.Tensor     # [B] int32

    def state_bytes(self) -> int:
        tot = self.patcher.state_bytes() + self.prev_byte.numel() * self.prev_byte.element_size() + self.doc_id.numel() * self.doc_id.element_size()
        for s in self.enc_states:
            tot += s.state_bytes()
        for s in self.backbone_states:
            tot += s.state_bytes()
        for s in self.dec_states:
            tot += s.state_bytes()
        return tot
