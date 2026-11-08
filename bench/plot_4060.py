"""Render the RTX 4060 experiment curves as dependency-free SVG files.

Inputs are CSVs produced by ``bench/export_summaries.py``. SVG is used so the
plots can be inspected in a browser and remain reproducible without a plotting
library or a GPU container.

Example:
  python bench/plot_4060.py --microbench reports/rtx4060/*microbench.csv \
      --online reports/rtx4060/*cells.csv --out-dir reports/rtx4060/figures
"""
import argparse
import csv
import math
import re
from pathlib import Path

WIDTH, HEIGHT = 1100, 680
LEFT, RIGHT, TOP, BOTTOM = 100, 300, 80, 130
COLORS = ['#1769aa', '#d1495b', '#2a9d8f', '#f4a261', '#6a4c93', '#577590', '#bc6c25', '#386641']


def read_rows(paths):
    rows = []
    for path in paths:
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                row['_source'] = Path(path).stem
                rows.append(row)
    return rows


def num(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def method_label(row):
    method = row.get('method') or 'unknown'
    k = row.get('k')
    label = f'{method} k={k}' if k not in (None, '') else method
    kv = row.get('kv_cache_dtype')
    if kv and kv != 'auto':
        label += f' ({kv} KV)'
    return label


def svg_text(x, y, text, size=14, anchor='middle', extra=''):
    safe = (str(text).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="Arial,sans-serif" font-size="{size}" {extra}>{safe}</text>'


def chart(rows, x_key, y_key, title, x_title, y_title, path, *, x_log2=False, y_percent=False):
    groups = {}
    for row in rows:
        x, y = num(row.get(x_key)), num(row.get(y_key))
        if x is None or y is None:
            continue
        if y_percent:
            y *= 100.0
        label = method_label(row)
        groups.setdefault(label, []).append((x, y))
    groups = {k: sorted(v) for k, v in groups.items() if v}
    if not groups:
        return False

    xs = sorted({x for points in groups.values() for x, _ in points})
    ys = [y for points in groups.values() for _, y in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if ymin == ymax:
        ymin -= 1
        ymax += 1
    pad = (ymax - ymin) * 0.1
    ymin = min(0, ymin) if y_percent else ymin - pad
    ymax += pad

    plot_left, plot_right = LEFT, WIDTH - RIGHT
    plot_top, plot_bottom = TOP, HEIGHT - BOTTOM
    def tx(x):
        if x_log2:
            lo, hi = math.log2(xmin), math.log2(xmax)
            return plot_left + (math.log2(x) - lo) / (hi - lo or 1) * (plot_right - plot_left)
        return plot_left + (x - xmin) / (xmax - xmin or 1) * (plot_right - plot_left)
    def ty(y):
        return plot_bottom - (y - ymin) / (ymax - ymin or 1) * (plot_bottom - plot_top)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
           '<rect width="100%" height="100%" fill="white"/>',
           svg_text(WIDTH / 2, 38, title, 21),
           f'<path d="M {plot_left} {plot_top} V {plot_bottom} H {plot_right}" fill="none" stroke="#333" stroke-width="1.3"/>']
    for i in range(6):
        y = ymin + (ymax - ymin) * i / 5
        py = ty(y)
        out.append(f'<path d="M {plot_left} {py:.1f} H {plot_right}" stroke="#dddddd" stroke-width="1"/>')
        out.append(svg_text(plot_left - 12, py + 5, f'{y:.0f}' if y_percent else f'{y:.2f}', 12, 'end'))
    for x in xs:
        px = tx(x)
        label = f'{x:g}'
        out.append(f'<path d="M {px:.1f} {plot_bottom} v 5" stroke="#333"/>')
        out.append(svg_text(px, plot_bottom + 24, label, 13))

    for i, (label, points) in enumerate(sorted(groups.items())):
        color = COLORS[i % len(COLORS)]
        coords = ' '.join(f'{tx(x):.1f},{ty(y):.1f}' for x, y in points)
        out.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for x, y in points:
            out.append(f'<circle cx="{tx(x):.1f}" cy="{ty(y):.1f}" r="4" fill="{color}"/>')
        lx, ly = plot_right + 24, TOP + 26 * i
        out.append(f'<path d="M {lx} {ly} h 24" stroke="{color}" stroke-width="3"/>')
        out.append(svg_text(lx + 33, ly + 5, label, 12, 'start'))

    out.append(svg_text((plot_left + plot_right) / 2, HEIGHT - 38, x_title, 15))
    out.append(svg_text(24, (plot_top + plot_bottom) / 2, y_title, 15, 'middle', 'transform="rotate(-90 24 %.1f)"' % ((plot_top + plot_bottom) / 2)))
    out.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')
    return True


def render(rows, out_dir, micro=False):
    if micro:
        # Add ratios only when matching AR data exists for the same run, KV
        # dtype, and concurrency. Do not compare auto-KV with FP8-KV.
        ar = {}
        for row in rows:
            if row.get('method') == 'ar':
                key = (row.get('kv_cache_dtype') or 'auto', num(row.get('concurrency')))
                ar.setdefault(key, []).append(num(row.get('tokens_per_s')))
        ratios = []
        for row in rows:
            if row.get('method') == 'ar':
                continue
            key = (row.get('kv_cache_dtype') or 'auto', num(row.get('concurrency')))
            baseline_values, throughput = ar.get(key, []), num(row.get('tokens_per_s'))
            baseline_values = [v for v in baseline_values if v is not None]
            baseline = sum(baseline_values) / len(baseline_values) if baseline_values else None
            if baseline and throughput is not None:
                ratios.append(dict(row, tokens_per_s=throughput / baseline))
        specs = [
            ('tokens_per_s', 'Tokens/s vs concurrency', 'Aggregate output tokens/s', False),
            ('tokens_per_s', 'Speedup vs AR vs concurrency', 'Throughput ratio vs AR', False),
            ('tpot_p50', 'Median TPOT vs concurrency', 'TPOT p50 (seconds/token)', False),
            ('tau_obs', 'Committed tokens per step vs concurrency', 'Observed tokens per step', False),
            ('kv_usage_max', 'Peak KV-cache use vs concurrency', 'KV-cache use (%)', True),
        ]
        x_key, x_title = 'concurrency', 'Concurrency (log scale)'
        log = True
    else:
        specs = [
            ('goodput_rps_tight', 'Tight-SLO goodput vs arrival rate', 'Good requests/s', False),
            ('goodput_rps_primary', 'Primary-SLO goodput vs arrival rate', 'Good requests/s', False),
            ('goodput_rps_loose', 'Loose-SLO goodput vs arrival rate', 'Good requests/s', False),
            ('attainment_tight', 'Tight-SLO attainment vs arrival rate', 'SLO attainment (%)', True),
            ('attainment_primary', 'Primary-SLO attainment vs arrival rate', 'SLO attainment (%)', True),
            ('attainment_loose', 'Loose-SLO attainment vs arrival rate', 'SLO attainment (%)', True),
            ('ttft_p95', 'TTFT p95 vs arrival rate', 'TTFT p95 (seconds)', False),
            ('tpot_p95', 'TPOT p95 vs arrival rate', 'TPOT p95 (seconds/token)', False),
        ]
        x_key, x_title = 'rate_nominal', 'Nominal arrival rate (requests/s)'
        log = False
    for y_key, title, y_title, percent in specs:
        plot_rows = ratios if micro and title.startswith('Speedup') else rows
        chart(plot_rows, x_key, y_key, title, x_title, y_title,
              out_dir / (re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_') + '.svg'),
              x_log2=log, y_percent=percent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--microbench', nargs='*', default=[])
    ap.add_argument('--online', nargs='*', default=[])
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    if a.microbench:
        render(read_rows(a.microbench), out, micro=True)
    if a.online:
        render(read_rows(a.online), out, micro=False)
    if not a.microbench and not a.online:
        ap.error('provide at least one --microbench or --online CSV')
    print(f'SVG curves written under {out}')


if __name__ == '__main__':
    main()
