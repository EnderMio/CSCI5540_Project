#!/usr/bin/env python3
"""Generate reproducible SVG plots for the cross-hardware report."""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports" / "cross_hardware"
OUT = ROOT / "docs" / "figures" / "cross_hardware"
OUT.mkdir(parents=True, exist_ok=True)

CARD_ORDER = ["RTX 2080 Ti", "RTX 3090", "H100", "H200", "RTX 4060"]
COLORS = {
    "RTX 2080 Ti": "#2878B5",
    "RTX 3090": "#E07A27",
    "H100": "#3A9D5D",
    "H200": "#8B62A9",
    "RTX 4060": "#C94C4C",
}
CONCURRENCIES = [1, 4, 16, 64]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def esc(value: str) -> str:
    return (value.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def svg_start(title: str, subtitle: str, width: int = 1000, height: int = 560) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202733}.title{font-size:24px;font-weight:700}.sub{font-size:14px;fill:#526071}.axis{font-size:13px}.small{font-size:12px}.legend{font-size:13px}</style>',
        f'<text class="title" x="72" y="38">{esc(title)}</text>',
        f'<text class="sub" x="72" y="63">{esc(subtitle)}</text>',
    ]


def line_chart(filename: str, title: str, subtitle: str, field: str,
               rows: list[dict[str, str]], y_min: float, y_max: float,
               y_ticks: list[float], log: bool = False, ref: float | None = None) -> None:
    width, height = 1000, 560
    left, right, top, bottom = 88, 750, 100, 465
    sx = lambda i: left + i * (right - left) / (len(CONCURRENCIES) - 1)
    if log:
        lo, hi = math.log10(y_min), math.log10(y_max)
        sy = lambda v: bottom - (math.log10(max(float(v), y_min)) - lo) / (hi - lo) * (bottom - top)
    else:
        sy = lambda v: bottom - (float(v) - y_min) / (y_max - y_min) * (bottom - top)
    parts = svg_start(title, subtitle, width, height)
    for tick in y_ticks:
        yy = sy(tick)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="#e5e9ef"/>')
        label = f"{tick:g}" if tick < 1000 else f"{tick/1000:g}k"
        parts.append(f'<text class="axis" text-anchor="end" x="{left-12}" y="{yy+4:.1f}">{label}</text>')
    if ref is not None:
        yy = sy(ref)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="#596579" stroke-dasharray="7 6"/>')
        parts.append(f'<text class="small" x="{right+8}" y="{yy+4:.1f}">AR parity {ref:g}×</text>')
    for i, concurrency in enumerate(CONCURRENCIES):
        xx = sx(i)
        parts.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{bottom}" stroke="#f0f2f5"/>')
        parts.append(f'<text class="axis" text-anchor="middle" x="{xx:.1f}" y="{bottom+25}">B={concurrency}</text>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#667085"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#667085"/>')
    for card in CARD_ORDER:
        card_rows = {int(row["concurrency"]): row for row in rows if row["hardware"] == card}
        points = []
        for i, concurrency in enumerate(CONCURRENCIES):
            row = card_rows.get(concurrency)
            if row is not None:
                points.append((sx(i), sy(float(row[field]))))
        if points:
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS[card]}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>')
            for x, y in points:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{COLORS[card]}" stroke="#fff" stroke-width="1.5"/>')
    # Legend in a right-hand column.
    parts.append('<text class="small" x="790" y="102" font-weight="700">GPU</text>')
    for i, card in enumerate(CARD_ORDER):
        yy = 130 + i * 34
        parts.append(f'<line x1="790" y1="{yy}" x2="820" y2="{yy}" stroke="{COLORS[card]}" stroke-width="4"/>')
        parts.append(f'<circle cx="805" cy="{yy}" r="4" fill="{COLORS[card]}"/>')
        parts.append(f'<text class="legend" x="830" y="{yy+4}">{esc(card)}</text>')
    parts.append(f'<text class="axis" transform="translate(24 {(top+bottom)/2}) rotate(-90)" text-anchor="middle">{"SD speedup over per-card AR" if "speedup" in field else "AR throughput (tokens/s, log scale)"}</text>')
    parts.append('<text class="axis" text-anchor="middle" x="420" y="530">Closed-loop concurrency (requests)</text>')
    parts.append('</svg>')
    (OUT / filename).write_text("\n".join(parts), encoding="utf-8")


def b256_chart(rows: list[dict[str, str]]) -> None:
    width, height = 1000, 560
    left, right, top, bottom = 90, 910, 105, 455
    data = [row for row in rows if int(row["concurrency"]) == 256 and row["kv_cache"] == "auto"]
    cards = [card for card in CARD_ORDER if any(r["hardware"] == card for r in data)]
    vals = {r["hardware"]: (float(r["ar_tokens_per_s"]), float(r["best_sd_tokens_per_s"]),
                            int(float(r["best_sd_preemptions"]))) for r in data}
    # RTX 4060 B=256 is stored in its dedicated microbench CSV, outside the
    # common-concurrency cross-hardware aggregate.
    local_4060 = read_rows(ROOT / "reports" / "rtx4060" / "microbench_auto_b256_microbench.csv")
    ar_4060 = next(r for r in local_4060 if r["method"] == "ar")
    best_4060 = max((r for r in local_4060 if r["method"] != "ar"), key=lambda r: float(r["tokens_per_s"]))
    vals["RTX 4060"] = (float(ar_4060["tokens_per_s"]), float(best_4060["tokens_per_s"]),
                        int(float(best_4060["preemptions"])))
    cards = [card for card in CARD_ORDER if card in vals]
    ymax = 25000
    sy = lambda v: bottom - (v / ymax) * (bottom - top)
    parts = svg_start("B=256: measured AR baseline and best SD throughput",
                      "Four GPUs have measurements; the RTX 3090 has no B=256 result. Bars use a square-root visual scale.", width, height)
    # Use square-root scale to show the 4060 and datacenter cards together without hiding small bars.
    f = lambda value: math.sqrt(value / ymax)
    sy = lambda v: bottom - f(v) * (bottom - top)
    for tick in [0, 500, 2000, 5000, 10000, 20000]:
        yy = bottom - f(tick) * (bottom - top) if tick else bottom
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="#e5e9ef"/>')
        parts.append(f'<text class="axis" text-anchor="end" x="{left-10}" y="{yy+4:.1f}">{tick:,}</text>')
    group_w = (right - left) / len(cards)
    bw = 32
    for idx, card in enumerate(cards):
        ar, sd, preempts = vals[card]
        cx = left + (idx + .5) * group_w
        for offset, value, color, label in [(-bw/2-3, ar, "#8190a5", "AR"), (bw/2+3, sd, COLORS[card], "SD")]:
            x = cx + offset - bw/2
            y = sy(value)
            h = bottom-y
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{h:.1f}" rx="3" fill="{color}"/>')
            parts.append(f'<text class="small" text-anchor="middle" x="{x+bw/2:.1f}" y="{y-8:.1f}">{value:,.0f}</text>')
        parts.append(f'<text class="axis" text-anchor="middle" x="{cx:.1f}" y="{bottom+27}">{esc(card)}</text>')
        ratio = sd/ar
        note = f"SD/AR {ratio:.2f}× · {preempts} preemptions"
        parts.append(f'<text class="small" text-anchor="middle" x="{cx:.1f}" y="{bottom+48}">{note}</text>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#667085"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#667085"/>')
    parts.append('<rect x="700" y="72" width="14" height="14" fill="#8190a5"/><text class="small" x="720" y="84">AR</text>')
    parts.append('<rect x="760" y="72" width="14" height="14" fill="#586579"/><text class="small" x="780" y="84">Best measured SD (colored by GPU)</text>')
    parts.append('<text class="axis" transform="translate(25 280) rotate(-90)" text-anchor="middle">Tokens/s (square-root scale for cross-card visibility)</text>')
    parts.append('</svg>')
    (OUT / "b256_absolute_throughput.svg").write_text("\n".join(parts), encoding="utf-8")


def lowload_chart() -> None:
    sources = {
        "RTX 2080 Ti": read_rows(ROOT / "docs" / "cross_hardware_reference" / "2080ti" / "fair_lowload_combined.csv"),
        "RTX 4060": read_rows(ROOT / "reports" / "rtx4060" / "lowload_2080_comparable_cells.csv"),
    }
    methods = [("ar", "AR"), ("ngram_gpu", "GPU n-gram k2"), ("suffix", "Suffix k8")]
    rates = [0.25, 0.5]
    rows_by_key = {}
    for card, source_rows in sources.items():
        for row in source_rows:
            if float(row["rate_nominal"]) not in rates:
                continue
            rows_by_key[(card, row["method"], float(row["rate_nominal"]))] = float(row["attainment_primary"]) * 100
    width, height = 1000, 520
    left, right, top, bottom = 90, 920, 100, 410
    parts = svg_start("Matched low-load SLO attainment: two-card subset",
                      "Card-specific primary SLOs · attainment is not a shared-SLA comparison", width, height)
    for tick in [0, 20, 40, 60, 80, 100]:
        yy = bottom - tick / 100 * (bottom - top)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="#e5e9ef"/>')
        parts.append(f'<text class="axis" text-anchor="end" x="{left-10}" y="{yy+4:.1f}">{tick}%</text>')
    group_w = (right-left) / 2
    bw = 26
    method_colors = {"AR": "#7b8794", "GPU n-gram k2": "#E07A27", "Suffix k8": "#2878B5"}
    cards = ["RTX 2080 Ti", "RTX 4060"]
    for ri, rate in enumerate(rates):
        group_x = left + ri * group_w
        for ci, card in enumerate(cards):
            cx = group_x + group_w * (ci + 0.5) / 2
            for mi, (method, label) in enumerate(methods):
                value = rows_by_key.get((card, method, rate), 0)
                x = cx + (mi-1) * (bw+8) - bw/2
                y = bottom - value / 100 * (bottom-top)
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{bottom-y:.1f}" rx="2" fill="{method_colors[label]}"/>')
                parts.append(f'<text class="small" text-anchor="middle" x="{x+bw/2:.1f}" y="{y-7:.1f}">{value:.0f}%</text>')
            parts.append(f'<text class="small" text-anchor="middle" x="{cx:.1f}" y="{bottom+21}">{esc(card)}</text>')
        parts.append(f'<text class="axis" text-anchor="middle" x="{group_x+group_w/2:.1f}" y="{bottom+45}">{rate:.2f} req/s</text>')
    for i, (_, label) in enumerate(methods):
        x = 290 + i * 180
        parts.append(f'<rect x="{x}" y="470" width="14" height="14" fill="{method_colors[label]}"/><text class="small" x="{x+21}" y="482">{esc(label)}</text>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#667085"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#667085"/>')
    parts.append('<text class="axis" transform="translate(25 260) rotate(-90)" text-anchor="middle">Requests meeting that card\'s primary SLO</text>')
    parts.append('</svg>')
    (OUT / "lowload_slo_attainment_2080ti_4060.svg").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    rows = read_rows(DATA / "awq8b_best_by_concurrency.csv")
    # The common comparison uses auto KV on all cards; filter the 4060 FP8 companion rows.
    rows = [r for r in rows if r["kv_cache"] == "auto"]
    line_chart("awq8b_speedup_by_concurrency.svg", "Best measured speculative decoding gain by GPU",
               "Qwen3-8B-AWQ · common closed-loop points · each ratio uses that GPU's own AR baseline",
               "best_sd_speedup_vs_ar", rows, 0.6, 3.1, [0.8, 1.0, 1.5, 2.0, 2.5, 3.0], ref=1.0)
    line_chart("awq8b_ar_throughput_by_concurrency.svg", "AR throughput across GPUs",
               "Qwen3-8B-AWQ · auto KV · absolute tokens/s shown on a log scale",
               "ar_tokens_per_s", rows, 25, 20000, [30, 100, 300, 1000, 3000, 10000], log=True)
    b256_chart(rows)
    lowload_chart()


if __name__ == "__main__":
    main()
