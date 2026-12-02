"""True O(1)-state multi-turn streaming chat runtime for DCPA v5 Unified Surprise.

Lives inside the `dcpa` package (immune to site-packages `scripts` namespace shadowing)
and speaks the bit-exact `0x1E / 0x1F / 0x04` raw-byte protocol trained by `build_sft_stage5.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch

from dcpa import DCPAModelV5, DCPAV5Config, DCPAV5StreamState
from utils.chat_protocol import (
    TURN_ASST_PREFIX,
    TURN_EOT_BYTE,
    TURN_EOT_SUFFIX,
    TURN_USER_PREFIX,
    sanitize_raw_text,
)
from utils.device import get_device


def load_v5_model(
    ckpt_path: str | Path,
    *,
    config_json: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
) -> tuple[DCPAModelV5, int]:
    """Load `DCPAModelV5` from `.pt` checkpoint or `.safetensors` (+ adjacent `config.json`)."""
    p = Path(ckpt_path)
    dev = device or get_device("auto")
    step = 0

    if p.suffix == ".safetensors":
        from safetensors.torch import load_file as st_load_file

        cfg_path = Path(config_json) if config_json else (p.parent / "config.json")
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"Loading .safetensors requires config.json (pass --config-json); not found at {cfg_path}"
            )
        cfg = DCPAV5Config.load_json(cfg_path)
        sd = st_load_file(str(p), device="cpu")
    else:
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        cfg_d = dict(ck["config"])
        if isinstance(cfg_d.get("swa_layer_indices"), list):
            cfg_d["swa_layer_indices"] = tuple(int(x) for x in cfg_d["swa_layer_indices"])
        cfg = DCPAV5Config(**cfg_d)
        sd = ck["model"]
        step = int(ck.get("step", 0))

    model = DCPAModelV5(cfg).to(dev).eval()
    model.load_state_dict(sd, strict=True)
    return model, step


class O1ChatSession:
    """Persistent O(1)-memory multi-turn streaming dialogue wrapper for `DCPAModelV5`."""

    def __init__(self, model: DCPAModelV5) -> None:
        self.model = model
        self.device = model.embed.weight.device
        self.state: DCPAV5StreamState = model.init_stream_state(batch_size=1, device=self.device)
        self.turns = 0
        self.total_bytes = 0

    def reset(self) -> None:
        self.state = self.model.init_stream_state(batch_size=1, device=self.device)
        self.turns = 0
        self.total_bytes = 0

    def state_kb(self) -> float:
        return self.state.state_bytes() / 1024.0

    @torch.no_grad()
    def _absorb_bytes(self, data: bytes) -> None:
        for b in data:
            _, self.state = self.model.step_streaming_predict(self.state)
            _, self.state = self.model.step_streaming_absorb(
                torch.tensor([b], device=self.device, dtype=torch.long),
                self.state,
            )
        self.total_bytes += len(data)

    @torch.no_grad()
    def ask(
        self,
        user_text: str,
        *,
        max_new_bytes: int = 320,
        temperature: float = 0.65,
        top_p: float = 0.9,
        repetition_penalty: float = 1.08,
        stream_stdout: bool = False,
    ) -> str:
        u_clean = sanitize_raw_text(user_text).strip()
        if not u_clean:
            return ""
        u_frame = TURN_USER_PREFIX + u_clean.encode("utf-8", errors="strict") + b"\n" + TURN_ASST_PREFIX
        self._absorb_bytes(u_frame)

        out = bytearray()
        recent_bytes: list[int] = []
        printed_len = 0

        for _ in range(max_new_bytes):
            logits, self.state = self.model.step_streaming_predict(self.state)
            l0 = logits[0].float().clone()
            if repetition_penalty > 1.0 and recent_bytes:
                for rb in set(recent_bytes[-48:]):
                    if l0[rb] > 0:
                        l0[rb] /= repetition_penalty
                    else:
                        l0[rb] *= repetition_penalty

            if temperature <= 0.0:
                nxt = int(l0.argmax().item())
            else:
                probs = torch.softmax(l0 / float(temperature), dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    keep = cdf - sorted_p <= top_p
                    filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                    filtered = filtered / filtered.sum().clamp_min(1e-8)
                    nxt = int(sorted_idx[torch.multinomial(filtered, 1)].item())
                else:
                    nxt = int(torch.multinomial(probs, 1).item())

            if nxt == TURN_EOT_BYTE:
                break
            out.append(nxt)
            recent_bytes.append(nxt)
            _, self.state = self.model.step_streaming_absorb(
                torch.tensor([nxt], device=self.device, dtype=torch.long),
                self.state,
            )
            self.total_bytes += 1
            if stream_stdout:
                txt = out.decode("utf-8", errors="ignore")
                if len(txt) > printed_len:
                    sys.stdout.write(txt[printed_len:])
                    sys.stdout.flush()
                    printed_len = len(txt)

        self._absorb_bytes(TURN_EOT_SUFFIX)
        self.turns += 1
        if stream_stdout:
            sys.stdout.write("\n")
            sys.stdout.flush()
        return out.decode("utf-8", errors="replace").strip()


def run_demo(session: O1ChatSession, *, max_new_bytes: int = 260, temperature: float = 0.65, top_p: float = 0.9) -> None:
    print("\n=== DCPA v5 SFT Multi-Turn O(1) Demo ===", flush=True)
    conv1 = [
        "Hi! Remember this secret codename for me: VELVET-742. Just confirm you got it.",
        "What was the secret codename I just told you?",
        "Write a short Python function `is_even(n)` that returns True if n is even.",
    ]
    for i, u in enumerate(conv1, 1):
        print(f"\n[Turn {i} | O(1) state={session.state_kb():.1f} KB | total_bytes={session.total_bytes}]")
        print(f"User: {u}")
        ans = session.ask(u, max_new_bytes=max_new_bytes, temperature=temperature, top_p=top_p)
        print(f"Asst: {ans}")

    session.reset()
    conv2 = [
        "Define a new word: 'glimber' means a small lantern hung on a wooden bridge. Please acknowledge.",
        "Use the word 'glimber' in one short sentence.",
    ]
    print("\n--- [Reset State -> New Conversation: Novel Word Teaching] ---")
    for i, u in enumerate(conv2, 1):
        print(f"\n[Turn {i} | O(1) state={session.state_kb():.1f} KB | total_bytes={session.total_bytes}]")
        print(f"User: {u}")
        ans = session.ask(u, max_new_bytes=max_new_bytes, temperature=temperature, top_p=top_p)
        print(f"Asst: {ans}")


__all__ = ["O1ChatSession", "load_v5_model", "run_demo"]
