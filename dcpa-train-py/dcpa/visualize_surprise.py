"""HTML and ANSI visualizers for DCPA v5 Unified Predictive-Surprise patching and adaptive Top-2 MoE."""

from __future__ import annotations

import html

from dcpa.model_v5 import DCPAModelV5


def render_surprise_ansi(model: DCPAModelV5, text_bytes: bytes) -> str:
    """Format byte-level Shannon surprise + `|` patch boundaries + `[2x]` MoE markers for terminal."""
    info = model.inspect_surprise_patches(text_bytes)
    patches: list[bytes] = info["patches"]
    p_surps: list[float] = info["patch_surprises"]
    highs: list[bool] = info["high_surp_flags"]
    b_surps: list[float] = info["byte_surprises"]

    parts: list[str] = []
    pos = 0
    for p_bytes, _, is_hi in zip(patches, p_surps, highs):
        seg_chars: list[str] = []
        for b in p_bytes:
            s_val = b_surps[pos] if pos < len(b_surps) else 0.0
            pos += 1
            ch = chr(b) if 32 <= b < 127 else ("↵" if b == 10 else f"\\x{b:02x}")
            if s_val >= 4.0:
                code = "1;97;41"   # bright white on red
            elif s_val >= 2.5:
                code = "30;43"     # black on yellow/orange
            elif s_val >= 1.2:
                code = "30;106"    # black on light cyan
            else:
                code = "37;40"     # muted gray on dark
            seg_chars.append(f"\033[{code}m{ch}\033[0m")
        badge = "\033[1;35m[2x]\033[0m" if is_hi else ""
        parts.append("".join(seg_chars) + badge)
    sep = "\033[1;32m|\033[0m"
    header = (
        f"[Surprise Cuts] bytes={len(text_bytes)} | patches={len(patches)} "
        f"(avg={len(text_bytes) / max(len(patches), 1):.2f} B/patch, rate={info['boundary_rate']:.3f}) | "
        f"Top-2 patches={sum(highs)}/{len(patches)}"
    )
    return header + "\n" + sep.join(parts)


def render_surprise_html(model: DCPAModelV5, text_bytes: bytes) -> str:
    """Render clean HTML heatmap with per-byte Shannon surprise shading, patch boundaries, and Top-2 tags."""
    info = model.inspect_surprise_patches(text_bytes)
    patches: list[bytes] = info["patches"]
    p_surps: list[float] = info["patch_surprises"]
    highs: list[bool] = info["high_surp_flags"]
    b_surps: list[float] = info["byte_surprises"]

    spans: list[str] = []
    pos = 0
    for p_bytes, sp, is_hi in zip(patches, p_surps, highs):
        inner: list[str] = []
        for b in p_bytes:
            s_val = b_surps[pos] if pos < len(b_surps) else 0.0
            pos += 1
            norm = max(0.0, min(1.0, s_val / 5.5))
            r = 255
            g = int(round(250 - 155 * norm))
            bl = int(round(245 - 175 * norm))
            raw_ch = "↵\n" if b == 10 else (chr(b) if 32 <= b < 127 else f"\\x{b:02x}")
            esc = html.escape(raw_ch).replace(" ", "&nbsp;")
            inner.append(
                f'<span title="{s_val:.2f} nats" style="background:rgb({r},{g},{bl});color:#111;'
                f'padding:1px 0.5px;border-radius:2px;">{esc}</span>'
            )
        border = "2px solid #9333ea" if is_hi else "1px solid #cbd5e1"
        tag = (
            '<sup style="color:#9333ea;font-weight:700;font-size:9px;margin-left:1px;">2x</sup>'
            if is_hi
            else ""
        )
        spans.append(
            f'<span title="patch_surp={sp:+.2f} sigma" '
            f'style="display:inline;border:{border};border-radius:4px;padding:1px 2px;margin:1px 2px;">'
            f'{"".join(inner)}{tag}</span>'
        )

    summary = (
        f"bytes={len(text_bytes)} · patches={len(patches)} "
        f"(avg {len(text_bytes)/max(len(patches),1):.2f} B/patch) · "
        f"Top-2 adaptive patches={sum(highs)}/{len(patches)} ({100.0*sum(highs)/max(len(patches),1):.0f}%)"
    )
    return (
        '<div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;'
        'line-height:2.1;background:#fff;color:#111;padding:12px 14px;border-radius:10px;border:1px solid #e2e8f0;">'
        f'<div style="font-size:11px;color:#475569;margin-bottom:8px;font-weight:600;">{html.escape(summary)} '
        '(hover bytes for nats · purple border = Top-2 MoE)</div>'
        f'<div>{"".join(spans)}</div></div>'
    )


__all__ = ["render_surprise_ansi", "render_surprise_html"]
