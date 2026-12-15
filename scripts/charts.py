#!/usr/bin/env python3
"""Generate paired light/dark SVG benchmark charts for mach205 into docs/charts/.

Standard library only (Python 3.9+). Run:
    python3 scripts/charts.py
"""

from html import escape
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "charts"

FONT = (
    "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "'Helvetica Neue', Arial, sans-serif"
)
MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

THEMES = {
    "light": {
        "card": "#ffffff",
        "edge": "#e5e7eb",
        "primary": "#111827",
        "secondary": "#4b5563",
        "tertiary": "#6b7280",
        "grid": "#e5e7eb",
        "track": "#f3f4f6",
        "mach_gpu": "#2563eb",
        "mach_cpu": "#0891b2",
        "mach_port": "#0d9488",
        "rustpq": "#7c3aed",
        "fastslh": "#d97706",
        "other": "#9ca3af",
    },
    "dark": {
        "card": "#161b22",
        "edge": "#30363d",
        "primary": "#f0f6fc",
        "secondary": "#9ca3af",
        "tertiary": "#8b949e",
        "grid": "#21262d",
        "track": "#21262d",
        "mach_gpu": "#60a5fa",
        "mach_cpu": "#22d3ee",
        "mach_port": "#2dd4bf",
        "rustpq": "#a78bfa",
        "fastslh": "#fbbf24",
        "other": "#6b7280",
    },
}


def fmt_ms(v: float) -> str:
    if v < 1.0:
        return f"{v:.3f} ms"
    if v < 10.0:
        return f"{v:.2f} ms"
    if v < 100.0:
        return f"{v:.1f} ms"
    return f"{v:,.0f} ms"


def fmt_us_short(v: float) -> str:
    if v < 100.0:
        return f"{v:.0f}"
    return f"{v:.0f}"


def fmt_kops(v: float) -> str:
    if v >= 1000.0:
        return f"{v / 1000.0:.2f}M/s"
    if v >= 100.0:
        return f"{v:.0f}k/s"
    return f"{v:.1f}k/s"


def svg_header(width: int, height: int, t: dict, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        "  <style>",
        f"    .t {{ font-family: {FONT}; fill: {t['primary']}; font-weight: 700; font-size: 16px; }}",
        f"    .sub {{ font-family: {FONT}; fill: {t['secondary']}; font-size: 12px; }}",
        f"    .pt {{ font-family: {FONT}; fill: {t['primary']}; font-weight: 600; font-size: 13px; }}",
        f"    .lbl {{ font-family: {FONT}; fill: {t['secondary']}; font-size: 11.5px; }}",
        f"    .lblb {{ font-family: {FONT}; fill: {t['primary']}; font-weight: 600; font-size: 11.5px; }}",
        f"    .val {{ font-family: {MONO}; fill: {t['primary']}; font-size: 11px; font-weight: 600; }}",
        f"    .valm {{ font-family: {MONO}; fill: {t['secondary']}; font-size: 11px; }}",
        f"    .ax {{ font-family: {MONO}; fill: {t['tertiary']}; font-size: 10.5px; }}",
        f"    .leg {{ font-family: {FONT}; fill: {t['secondary']}; font-size: 11px; }}",
        "  </style>",
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="14" '
        f'fill="{t["card"]}" stroke="{t["edge"]}"/>',
        f'  <text x="24" y="34" class="t">{escape(title)}</text>',
        f'  <text x="24" y="53" class="sub">{escape(subtitle)}</text>',
    ]


def approx_text_w(s: str, size: float = 11.0) -> float:
    scale = size / 11.0
    total = 0.0
    for ch in s:
        if ch in "ilI1.,|:;/()[] ":
            total += 3.6
        elif ch.isupper() or ch in "MWmw+%":
            total += 7.4
        else:
            total += 5.9
    return total * scale


def draw_legend(parts: list[str], x: int, y: int, items: list[tuple[str, str]], t: dict) -> None:
    cx = float(x)
    for label, color_key in items:
        parts.append(
            f'  <rect x="{cx:.1f}" y="{y - 9}" width="10" height="10" rx="2.5" fill="{t[color_key]}"/>'
        )
        parts.append(f'  <text x="{cx + 14:.1f}" y="{y}" class="leg">{escape(label)}</text>')
        cx += 14.0 + approx_text_w(label, 11.0) + 18.0


def render_dual_log_hbar(
    title: str,
    subtitle: str,
    legend: list[tuple[str, str]],
    left_title: str,
    left_rows: list[tuple[str, float, str, bool]],
    right_title: str,
    right_rows: list[tuple[str, float, str, bool]],
    left_ticks: list[float],
    right_ticks: list[float],
    fmt_fn,
    theme_name: str,
) -> str:
    t = THEMES[theme_name]
    width = 920
    n_rows = max(len(left_rows), len(right_rows))
    row_h = 26
    top_y = 104
    height = top_y + n_rows * row_h + 44

    parts = svg_header(width, height, t, title, subtitle)
    draw_legend(parts, 24, 74, legend, t)

    panels = [
        (24, left_title, left_rows, left_ticks),
        (472, right_title, right_rows, right_ticks),
    ]
    panel_w = 424
    lbl_w = 176
    val_pad = 64
    plot_w = panel_w - lbl_w - val_pad

    for px, ptitle, rows, ticks in panels:
        parts.append(f'  <text x="{px}" y="{top_y - 10}" class="pt">{escape(ptitle)}</text>')
        lo = math.log10(ticks[0])
        hi = math.log10(ticks[-1])
        x0 = px + lbl_w
        y_end = top_y + len(rows) * row_h

        for tk in ticks:
            frac = (math.log10(tk) - lo) / (hi - lo)
            gx = x0 + frac * plot_w
            parts.append(
                f'  <line x1="{gx:.1f}" y1="{top_y - 2}" x2="{gx:.1f}" y2="{y_end + 2}" '
                f'stroke="{t["grid"]}" stroke-dasharray="2 3"/>'
            )
            tk_lbl = f"{tk:g}"
            parts.append(
                f'  <text x="{gx:.1f}" y="{y_end + 17}" text-anchor="middle" class="ax">{tk_lbl}</text>'
            )

        for i, (name, val, color_key, bold) in enumerate(rows):
            ry = top_y + i * row_h
            bar_y = ry + 4
            bar_h = 16
            frac = max(0.02, min(1.0, (math.log10(val) - lo) / (hi - lo)))
            bw = max(4.0, frac * plot_w)
            lbl_cls = "lblb" if bold else "lbl"
            val_cls = "val" if bold else "valm"
            parts.append(
                f'  <text x="{x0 - 8}" y="{ry + 16}" text-anchor="end" class="{lbl_cls}">{escape(name)}</text>'
            )
            parts.append(
                f'  <rect x="{x0}" y="{bar_y}" width="{plot_w}" height="{bar_h}" rx="3.5" fill="{t["track"]}"/>'
            )
            parts.append(
                f'  <rect x="{x0}" y="{bar_y}" width="{bw:.1f}" height="{bar_h}" rx="3.5" fill="{t[color_key]}"/>'
            )
            parts.append(
                f'  <text x="{x0 + bw + 6:.1f}" y="{ry + 16}" class="{val_cls}">{escape(fmt_fn(val))}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_grouped_bars(
    title: str,
    subtitle: str,
    left_title: str,
    left_groups: list[str],
    left_series: list[tuple[str, str, list[float]]],
    left_ticks: list[float],
    left_log: bool,
    left_fmt,
    right_title: str,
    right_groups: list[str],
    right_series: list[tuple[str, str, list[float]]],
    right_ticks: list[float],
    right_fmt,
    theme_name: str,
) -> str:
    """Two-panel vertical grouped bar chart (left: 1T verify latency, right: batch verify throughput)."""
    t = THEMES[theme_name]
    width = 920
    height = 370
    parts = svg_header(width, height, t, title, subtitle)

    def draw_panel(
        px: int,
        pw: int,
        ptitle: str,
        groups: list[str],
        series: list[tuple[str, str, list[float]]],
        ticks: list[float],
        is_log: bool,
        fmt_fn,
    ) -> None:
        parts.append(f'  <text x="{px}" y="82" class="pt">{escape(ptitle)}</text>')
        # Panel legend
        lx = float(px)
        ly = 102
        for s_name, c_key, _ in series:
            parts.append(
                f'  <rect x="{lx:.1f}" y="{ly - 8}" width="9" height="9" rx="2" fill="{t[c_key]}"/>'
            )
            parts.append(f'  <text x="{lx + 13:.1f}" y="{ly}" class="leg">{escape(s_name)}</text>')
            lx += 13.0 + approx_text_w(s_name, 11.0) + 16.0

        plot_x = px + 42
        plot_w = pw - 48
        plot_top = 122
        plot_h = 204
        plot_bot = plot_top + plot_h

        lo = math.log10(ticks[0]) if is_log else ticks[0]
        hi = math.log10(ticks[-1]) if is_log else ticks[-1]

        def y_of(v: float) -> float:
            val = math.log10(v) if is_log else v
            frac = max(0.0, min(1.0, (val - lo) / (hi - lo)))
            return plot_bot - frac * plot_h

        for tk in ticks:
            gy = y_of(tk)
            parts.append(
                f'  <line x1="{plot_x}" y1="{gy:.1f}" x2="{plot_x + plot_w}" y2="{gy:.1f}" '
                f'stroke="{t["grid"]}" stroke-dasharray="2 3"/>'
            )
            tk_str = f"{int(tk)}k" if (not is_log and tk >= 1000) else f"{tk:g}"
            if not is_log and tk == 0:
                tk_str = "0"
            parts.append(
                f'  <text x="{plot_x - 6}" y="{gy + 3.5:.1f}" text-anchor="end" class="ax">{tk_str}</text>'
            )

        n_g = len(groups)
        n_s = len(series)
        slot_w = plot_w / n_g
        grp_pad = 12
        bar_gap = 3
        bar_w = (slot_w - grp_pad * 2 - bar_gap * (n_s - 1)) / n_s

        labels_to_draw: list[tuple[float, float, str]] = []
        for gi, gname in enumerate(groups):
            gx0 = plot_x + gi * slot_w + grp_pad
            for si, (_, c_key, vals) in enumerate(series):
                v = vals[gi]
                if v <= 0:
                    continue
                bx = gx0 + si * (bar_w + bar_gap)
                by = y_of(v)
                bh = max(2.0, plot_bot - by)
                parts.append(
                    f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                    f'rx="2.5" fill="{t[c_key]}"/>'
                )
                if si == 0:
                    labels_to_draw.append((bx + bar_w / 2.0, by - 5.0, fmt_fn(v)))
            cx = plot_x + (gi + 0.5) * slot_w
            parts.append(
                f'  <text x="{cx:.1f}" y="{plot_bot + 18}" text-anchor="middle" class="lblb">{escape(gname)}</text>'
            )
        for lx_t, ly_t, ltxt in labels_to_draw:
            parts.append(
                f'  <text x="{lx_t:.1f}" y="{ly_t:.1f}" text-anchor="middle" '
                f'class="val">{escape(ltxt)}</text>'
            )

    draw_panel(24, 424, left_title, left_groups, left_series, left_ticks, left_log, left_fmt)
    draw_panel(472, 424, right_title, right_groups, right_series, right_ticks, False, right_fmt)

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def generate_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Apple M4 Max — 128s Signing (SHA2-128s & SHAKE-128s)
    m4_sign_legend = [
        ("mach205 Metal GPU", "mach_gpu"),
        ("mach205 CPU", "mach_cpu"),
        ("mach205 Safe Portable", "mach_port"),
        ("rust-pq 0.2.0", "rustpq"),
        ("fastslhdsa 0.1.0 (unhardened)", "fastslh"),
        ("OpenSSL / slh-dsa / fips205", "other"),
    ]
    m4_sha2_128s = [
        ("mach205 GPU +d2", 0.826, "mach_gpu", True),
        ("mach205 GPU stateless", 0.953, "mach_gpu", True),
        ("rust-pq Metal GPU", 1.38, "rustpq", False),
        ("mach205 CPU 14T +d2", 2.434, "mach_cpu", True),
        ("mach205 CPU 14T", 2.93, "mach_cpu", True),
        ("fastslhdsa 10T +d2", 3.01, "fastslh", False),
        ("fastslhdsa 14T stateless", 3.65, "fastslh", False),
        ("rust-pq CPU 14T", 3.73, "rustpq", False),
        ("mach205 Portable 14T", 10.73, "mach_port", False),
        ("mach205 CPU 1T", 31.0, "mach_cpu", True),
        ("fastslhdsa 1T", 35.39, "fastslh", False),
        ("rust-pq CPU 1T", 35.53, "rustpq", False),
        ("slh-dsa 0.2.0 (1T)", 70.1, "other", False),
        ("OpenSSL 4.1.1 (1T)", 72.44, "other", False),
        ("mach205 Portable 1T", 103.9, "mach_port", False),
        ("fips205 0.5.0 (1T)", 131.5, "other", False),
    ]
    m4_shake_128s = [
        ("mach205 GPU +d2", 1.745, "mach_gpu", True),
        ("mach205 GPU stateless", 2.40, "mach_gpu", True),
        ("rust-pq Metal GPU", 4.46, "rustpq", False),
        ("mach205 CPU 14T +d2", 8.635, "mach_cpu", True),
        ("mach205 CPU 14T", 12.2, "mach_cpu", True),
        ("fastslhdsa 14T +d2", 13.98, "fastslh", False),
        ("fastslhdsa 14T stateless", 15.14, "fastslh", False),
        ("mach205 Portable 14T", 15.42, "mach_port", False),
        ("rust-pq CPU 14T", 16.64, "rustpq", False),
        ("mach205 CPU 1T", 121.8, "mach_cpu", True),
        ("rust-pq CPU 1T", 123.4, "rustpq", False),
        ("fastslhdsa 1T", 140.4, "fastslh", False),
        ("mach205 Portable 1T", 151.7, "mach_port", False),
        ("slh-dsa 0.2.0 (1T)", 301.6, "other", False),
        ("OpenSSL 4.1.1 (1T)", 382.1, "other", False),
        ("fips205 0.5.0 (1T)", 711.7, "other", False),
    ]

    # 2. Apple M4 Max — Verify (1T latency & Distinct-Key Batch Verify)
    m4_v_groups = ["SHA2-128s", "SHA2-128f", "SHAKE-128s", "SHAKE-128f"]
    m4_v_1t = [
        ("mach205", "mach_gpu", [35.0, 104.0, 129.0, 350.0]),
        ("rust-pq", "rustpq", [42.4, 115.0, 168.4, 536.3]),
        ("fastslhdsa", "fastslh", [39.7, 114.4, 146.8, 443.9]),
        ("slh-dsa", "other", [65.2, 202.8, 297.4, 864.5]),
        ("OpenSSL", "mach_port", [76.0, 203.0, 336.0, 1472.0]),
    ]
    m4_v_batch = [
        ("mach205 GPU", "mach_gpu", [712.9, 189.5, 392.6, 120.1]),
        ("mach205 CPU", "mach_cpu", [312.2, 101.7, 90.8, 29.0]),
        ("rust-pq CPU", "rustpq", [244.2, 86.8, 44.4, 18.8]),
        ("slh-dsa CPU", "other", [135.9, 44.9, 34.7, 11.3]),
    ]

    # 3. AMD Strix Halo Zen 5 + Radeon 8060S — 128s Signing
    z5_sign_legend = [
        ("mach205 ROCm GPU+CPU", "mach_gpu"),
        ("mach205 Zen 5 AVX-512", "mach_cpu"),
        ("fastslhdsa 0.1.0 (unhardened)", "fastslh"),
        ("slh-dsa / fips205 (1T)", "other"),
    ]
    z5_sha2_128s = [
        ("mach205 ROCm +d2", 0.371, "mach_gpu", True),
        ("mach205 ROCm +top", 0.440, "mach_gpu", True),
        ("mach205 ROCm stateless", 0.490, "mach_gpu", True),
        ("fastslhdsa 28T +d2", 0.743, "fastslh", False),
        ("mach205 CPU 28T +d2", 0.810, "mach_cpu", True),
        ("mach205 CPU 28T +top", 0.842, "mach_cpu", True),
        ("mach205 CPU 28T stateless", 0.939, "mach_cpu", True),
        ("fastslhdsa 28T stateless", 0.990, "fastslh", False),
        ("fastslhdsa 1T", 12.94, "fastslh", False),
        ("mach205 CPU 1T AVX-512", 14.18, "mach_cpu", True),
        ("slh-dsa 0.2.0 (1T)", 111.5, "other", False),
        ("fips205 0.5.0 (1T)", 193.6, "other", False),
    ]
    z5_shake_128s = [
        ("mach205 ROCm +d2", 1.166, "mach_gpu", True),
        ("mach205 ROCm +top", 1.344, "mach_gpu", True),
        ("mach205 ROCm stateless", 1.537, "mach_gpu", True),
        ("fastslhdsa 28T +d2", 2.300, "fastslh", False),
        ("mach205 CPU 28T +d2", 2.439, "mach_cpu", True),
        ("mach205 CPU 28T +top", 2.734, "mach_cpu", True),
        ("fastslhdsa 28T stateless", 3.073, "fastslh", False),
        ("mach205 CPU 28T stateless", 3.148, "mach_cpu", True),
        ("fastslhdsa 1T", 45.57, "fastslh", False),
        ("mach205 CPU 1T AVX-512", 46.96, "mach_cpu", True),
        ("slh-dsa 0.2.0 (1T)", 524.4, "other", False),
        ("fips205 0.5.0 (1T)", 1037.4, "other", False),
    ]

    # 4. AMD Strix Halo Zen 5 + Radeon 8060S — Verify (1T latency & Distinct-Key Batch Verify)
    z5_v_1t = [
        ("mach205 1T", "mach_gpu", [25.0, 71.0, 68.0, 176.0]),
        ("fastslhdsa 1T", "fastslh", [26.5, 64.3, 65.4, 170.1]),
        ("slh-dsa 1T", "other", [130.6, 361.3, 488.8, 1362.7]),
        ("fips205 1T", "mach_port", [199.4, 556.3, 1389.8, 3888.4]),
    ]
    z5_v_batch = [
        ("mach205 ROCm GPU", "mach_gpu", [1285.4, 369.3, 549.6, 169.4]),
        ("mach205 32T CPU", "mach_cpu", [1043.6, 353.1, 359.7, 124.3]),
        ("slh-dsa 32T CPU", "other", [205.4, 69.7, 34.3, 11.8]),
    ]

    for theme in ("light", "dark"):
        (OUT / f"m4-sign-128s-{theme}.svg").write_text(
            render_dual_log_hbar(
                "Apple M4 Max — SLH-DSA-128s Signing Latency (lower is better)",
                "Median ms (log scale). Measured head-to-head on M4 Max (10 P + 4 E cores, 32-core Metal GPU); fastslhdsa 0.1.0 built with -Dcpu=native (unhardened).",
                m4_sign_legend,
                "SLH-DSA-SHA2-128s (ms)",
                m4_sha2_128s,
                "SLH-DSA-SHAKE-128s (ms)",
                m4_shake_128s,
                [0.5, 2, 10, 50, 250],
                [1, 5, 25, 125, 1000],
                fmt_ms,
                theme,
            )
        )
        (OUT / f"m4-verify-{theme}.svg").write_text(
            render_grouped_bars(
                "Apple M4 Max — Verification Latency & Batch Throughput",
                "Measured head-to-head on M4 Max. Left: 1T verify (log µs, lower is better). Right: distinct-key batch verify (k sigs/s, higher is better).",
                "1T Verify Latency (µs, lower is better)",
                m4_v_groups,
                m4_v_1t,
                [20, 50, 100, 200, 500, 2000],
                True,
                fmt_us_short,
                "Distinct-Key Batch Verify (k sigs/s, higher is better)",
                m4_v_groups,
                m4_v_batch,
                [0, 200, 400, 600, 800],
                fmt_kops,
                theme,
            )
        )
        (OUT / f"zen5-sign-128s-{theme}.svg").write_text(
            render_dual_log_hbar(
                "AMD Strix Halo Zen 5 + Radeon 8060S — SLH-DSA-128s Signing (lower is better)",
                "Median ms (log scale). 16c/32t Zen 5 @ 5.19 GHz (AVX-512 + SHA-NI) + 40-CU gfx1151 ROCm GPU; fastslhdsa 0.1.0 built with -Dcpu=znver5 (unhardened).",
                z5_sign_legend,
                "SLH-DSA-SHA2-128s (ms)",
                z5_sha2_128s,
                "SLH-DSA-SHAKE-128s (ms)",
                z5_shake_128s,
                [0.2, 1, 5, 20, 100, 500],
                [0.5, 2, 10, 50, 250, 1500],
                fmt_ms,
                theme,
            )
        )
        (OUT / f"zen5-verify-{theme}.svg").write_text(
            render_grouped_bars(
                "AMD Strix Halo Zen 5 + Radeon 8060S — Verification Latency & Batch Throughput",
                "Left: 1T verify (log µs, lower is better). Right: distinct-key batch verify (k sigs/s, higher is better; >1M/s pure CPU, 1.29M/s GPU+CPU).",
                "1T Verify Latency (µs, lower is better)",
                m4_v_groups,
                z5_v_1t,
                [20, 50, 100, 500, 2000, 5000],
                True,
                fmt_us_short,
                "Distinct-Key Batch Verify (k sigs/s, higher is better)",
                m4_v_groups,
                z5_v_batch,
                [0, 300, 600, 900, 1200, 1500],
                fmt_kops,
                theme,
            )
        )

    print(f"Generated 8 SVG charts in {OUT}")


if __name__ == "__main__":
    generate_all()
