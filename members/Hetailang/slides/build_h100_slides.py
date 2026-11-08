#!/usr/bin/env python3
"""Build three editable H100 slides and four standalone scientific figures.

Reads only the published CSVs; never starts a model or rewrites measurements.
Requires matplotlib and python-pptx. Run from any working directory.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_MARKER_STYLE, XL_TICK_MARK
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'summaries/h100_overall_20261107'
TARGETS = ['qwen3-8b-awq', 'qwen3-8b', 'qwen3-32b']
TARGET_LABELS = ['Qwen3-8B-AWQ', 'Qwen3-8B', 'Qwen3-32B']
METHODS = [('eagle3', 2), ('dflash', 8), ('ngram_gpu', 2), ('draft', 2)]
LABELS = {'ar': 'AR', 'eagle3': 'EAGLE-3 k=2', 'dflash': 'DFlash k=8',
          'ngram_gpu': 'n-gram k=2', 'draft': 'Draft model k=2'}
COLORS = {'ar': '#9C98A1', 'eagle3': '#6F2C91', 'dflash': '#AD8108',
          'ngram_gpu': '#008FA5', 'draft': '#C34D4D', 'full': '#2F416F', 'm22': '#7896C7'}
INK, MUTED, GRID = '#302E33', '#77727C', '#E6E3E9'
BS = [1, 4, 16, 64, 256]
FONT = 'Liberation Sans'


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lookup(rows, target, method, k, b, setting='full_auto'):
    matches = [r for r in rows if r['plan'] == f'tierA_{target}_{setting}'
               and r['method'] == method and r['k'] == (str(k) if k else '')
               and r['kind'] == 'conc' and r['value'] == str(b)]
    assert len(matches) == 1, (target, method, k, b, setting, len(matches))
    row = matches[0]
    assert row['measurement_valid'] == 'True'
    return row


def crossing(points):
    if not points:
        return {'label': '—', 'estimate': None, 'bracket': None}
    for (b0, s0), (b1, s1) in zip(points, points[1:]):
        if s0 >= 1 > s1:
            value = math.exp(math.log(b0) + (s0 - 1) / (s0 - s1) * math.log(b1 / b0))
            return {'label': str(round(value)), 'estimate': value, 'bracket': [b0, b1]}
    return {'label': '<1' if points[0][1] < 1 else '>256', 'estimate': None, 'bracket': None}


def prepare_data():
    cells = csv_rows(DATA / 'cells.csv')
    assert len(cells) == 445 and sum(r['measurement_valid'] == 'True' for r in cells) == 425
    values, crossovers, records = {}, [], []
    for target in TARGETS:
        for method, k in METHODS:
            if target == 'qwen3-32b' and method == 'dflash':
                points = []
            else:
                points = [(b, float(lookup(cells, target, method, k, b)['tokens_per_s_vs_ar'])) for b in BS]
            values[target, method] = points
            crossovers.append(dict(target=target, method=method, k=k, **crossing(points)))
    for method, k in METHODS:
        for b, value in values['qwen3-8b', method]:
            records.append(dict(figure='fig1_speedup_vs_B', target='qwen3-8b', setting='full_auto',
                                method=method, k=k, B=b, metric='tokens/s vs AR', value=value))
    for target in TARGETS:
        for method, k in METHODS:
            points = values[target, method]
            records.append(dict(figure='fig2_speedup_B1_by_target', target=target, setting='full_auto',
                                method=method, k=k, B=1, metric='tokens/s vs AR',
                                value=points[0][1] if points else None))
    memory = {}
    for method, k in METHODS:
        memory[method] = {}
        for setting in ['full_auto', 'm22_auto']:
            r = lookup(cells, 'qwen3-8b', method, k, 64, setting)
            memory[method][setting] = r
            records.append(dict(figure='fig3_memory_budget_B64', target='qwen3-8b', setting=setting,
                                method=method, k=k, B=64, metric='tokens/s vs AR',
                                value=float(r['tokens_per_s_vs_ar']), kv_tokens=int(r['kv_cache_tokens'].replace(',', '')),
                                preemptions=float(r['preemptions'])))
    calib = [r for r in csv_rows(DATA / 'calibration_capacity.csv') if r['gpu'] == 'H100']
    goodput = {}
    for target in TARGETS:
        for method, k in [('ar', None), ('eagle3', 2), ('dflash', 8), ('draft', 2)]:
            matches = [r for r in calib if r['plan'] == f'calib_{target}'
                       and r['method'] == ('ar' if method == 'ar' else f'{method}_k{k}')]
            assert len(matches) == (0 if target == 'qwen3-32b' and method == 'dflash' else 1)
            r = matches[0] if matches else None
            goodput[target, method] = r
            records.append(dict(figure='fig4_goodput_slo', target=target, setting='full_calib', method=method,
                                k=k, metric='peak goodput req/s', value=float(r['peak_goodput_rps']) if r else None,
                                offered_rate=float(r['peak_goodput_offered_rate']) if r else None,
                                unstable=r['peak_goodput_unstable'] if r else None,
                                stable_rate_95pct=r['max_tested_stable_rate_with_95pct_attainment'] if r else None))
    return cells, values, crossovers, memory, goodput, records


def plot_style(ax, ylabel, ymax, step=1):
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, ymax + 0.01, step))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}×'))
    ax.set_ylabel(ylabel, fontsize=13, fontweight='bold', labelpad=10)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(1, color='#A39DA8', lw=1.1)
    ax.tick_params(length=0, labelsize=12, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_figure(fig, path):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(path.with_suffix('.' + ext), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def figures(out, values, memory, goodput):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(10.8, 5.7))
    plot_style(ax, 'Speedup over AR\n(tokens/s ratio)', 3.5)
    for method, _ in METHODS:
        ys = [s for _, s in values['qwen3-8b', method]]
        ax.plot(range(5), ys, marker='o', lw=2.6, ms=7, color=COLORS[method], label=LABELS[method])
        ax.annotate(f'{ys[0]:.2f}×', (0, ys[0]), xytext=(0, -22 if method == 'draft' else 12),
                    textcoords='offset points', ha='center', fontsize=11, fontweight='bold')
    ax.set_xticks(range(5), [f'B={b}' for b in BS])
    ax.set_xlabel('Concurrency B (requests in flight), Qwen3-8B BF16', fontweight='bold', labelpad=12)
    ax.legend(ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(.5, -.2), fontsize=11)
    fig.subplots_adjust(bottom=.22, left=.12, right=.98, top=.96)
    save_figure(fig, out / 'fig1_speedup_vs_B')

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    plot_style(ax, 'Speedup over AR at B=1\n(tokens/s ratio)', 3.5)
    xs, width = np.arange(3), .19
    for j, (method, _) in enumerate(METHODS):
        ys = [values[t, method][0][1] if values[t, method] else np.nan for t in TARGETS]
        bars = ax.bar(xs + (j-1.5)*width, ys, width*.93, color=COLORS[method], label=LABELS[method])
        for x, y in zip(xs + (j-1.5)*width, ys):
            if np.isfinite(y): ax.text(x, y+.06, f'{y:.2f}×', ha='center', fontsize=9.5, fontweight='bold')
            else: ax.text(x, .06, 'n/a', ha='center', fontsize=10, rotation=90)
    ax.set_xticks(xs, TARGET_LABELS)
    ax.set_xlabel('Target model (full H100)', fontweight='bold', labelpad=10)
    ax.legend(ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(.5, -.22), fontsize=10)
    fig.subplots_adjust(bottom=.24, left=.14, right=.98, top=.96)
    save_figure(fig, out / 'fig2_speedup_B1_by_target')

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    plot_style(ax, 'Speedup over AR at B=64\n(tokens/s ratio)', 1.75, .5)
    xs = np.arange(4)
    for j, (setting, label, color) in enumerate([('full_auto','Full card (71.7 GiB)',COLORS['full']),
                                               ('m22_auto','22 GiB budget',COLORS['m22'])]):
        ys = [float(memory[m][setting]['tokens_per_s_vs_ar']) for m,_ in METHODS]
        ax.bar(xs + (j-.5)*.32, ys, .3, color=color, label=label)
        for x, y in zip(xs + (j-.5)*.32, ys): ax.text(x,y+.04,f'{y:.2f}',ha='center',fontsize=11,fontweight='bold')
    labels = [f'{LABELS[m].split(" k=")[0]}\n(KV {int(memory[m]["m22_auto"]["kv_cache_tokens"].replace(",", ""))/1000:.1f}K)' for m,_ in METHODS]
    ax.set_xticks(xs, labels)
    ax.set_xlabel('Method (KV tokens at 22 GiB), Qwen3-8B BF16', fontweight='bold', labelpad=10)
    ax.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.27),fontsize=10)
    fig.subplots_adjust(bottom=.28,left=.14,right=.98,top=.96)
    save_figure(fig, out / 'fig3_memory_budget_B64')

    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    xs,width=np.arange(3),.19
    for j,method in enumerate(['ar','eagle3','dflash','draft']):
        for i,target in enumerate(TARGETS):
            r=goodput[target,method]
            x=xs[i]+(j-1.5)*width
            if not r:
                ax.text(x,.3,'n/a',rotation=90,ha='center',fontsize=11)
                continue
            value=float(r['peak_goodput_rps']); unstable=r['peak_goodput_unstable']=='True'
            ax.bar(x,value,width*.93,color=COLORS[method],hatch='///' if unstable else None,
                   edgecolor='white',label=LABELS[method] if i==0 else None)
            ax.text(x,value+.35,f'{value:.1f}{"*" if unstable else ""}',ha='center',fontsize=11,fontweight='bold')
    ax.set_ylim(0,28);ax.set_yticks(range(0,26,5));ax.set_axisbelow(True);ax.grid(axis='y',color=GRID)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.set_xticks(xs,TARGET_LABELS);ax.set_ylabel('Max observed goodput under SLO\n(requests/s)',fontweight='bold')
    ax.set_xlabel('Target model (full H100, open-loop arrivals)',fontweight='bold',labelpad=12)
    ax.legend(ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.2),fontsize=10)
    fig.text(.12,.015,'* Peak occurs in an unstable run; not a sustainable-load estimate.',fontsize=10,color=MUTED)
    fig.subplots_adjust(bottom=.25,left=.12,right=.98,top=.96)
    save_figure(fig,out/'fig4_goodput_slo')


def rgb(color): return RGBColor.from_string(color.lstrip('#'))


def format_p(p, size=18, bold=False, color=INK, align=None):
    p.font.name=FONT;p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color)
    p.space_before=Pt(0);p.space_after=Pt(0)
    if align is not None:p.alignment=align


def text(slide,x,y,w,h,content,size=18,bold=False,color=INK,align=None):
    shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=shape.text_frame;tf.clear();tf.word_wrap=True
    tf.margin_left=tf.margin_right=Inches(.01);tf.margin_top=tf.margin_bottom=0
    for i,line in enumerate(content.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text=line;format_p(p,size,bold,color,align)
    return shape


def rect(slide,x,y,w,h,color,rounded=False):
    shape=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x),Inches(y),Inches(w),Inches(h))
    shape.fill.solid();shape.fill.fore_color.rgb=rgb(color);shape.line.fill.background()
    shape._element.spPr.append(OxmlElement('a:effectLst'))
    if rounded:shape.adjustments[0]=.12
    return shape


def legend(slide,x,y,items,gaps,size=14,line=False):
    for (label,color),gap in zip(items,gaps):
        rect(slide,x,y+.08,.25,.045 if line else .15,color)
        text(slide,x+.36,y-.015,gap-.4,.35,label,size,True)
        x+=gap


def axis_title(axis,value,size=13):
    axis.has_title=True
    tf=axis.axis_title.text_frame;tf.text=value
    for p in tf.paragraphs:format_p(p,size,True)


def native_chart(slide,x,y,w,h,categories,series,kind,ymax,unit=1,ylabel='',xlabel='',number_format='0.0"×"'):
    data=CategoryChartData();data.categories=categories
    for label,values,color in series:data.add_series(label,values)
    chart=slide.shapes.add_chart(kind,Inches(x),Inches(y),Inches(w),Inches(h),data).chart
    chart.has_legend=False;chart.has_title=False
    ca,va=chart.category_axis,chart.value_axis
    for axis in [ca,va]:
        axis.tick_labels.font.name=FONT;axis.tick_labels.font.size=Pt(12)
        axis.tick_labels.font.color.rgb=rgb(INK)
        axis.major_tick_mark=XL_TICK_MARK.NONE;axis.minor_tick_mark=XL_TICK_MARK.NONE
        axis.format.line.fill.background()
    va.minimum_scale=0;va.maximum_scale=ymax;va.major_unit=unit
    va.tick_labels.number_format=number_format
    va.has_major_gridlines=True;va.major_gridlines.format.line.color.rgb=rgb(GRID)
    va.major_gridlines.format.line.width=Pt(.65)
    if ylabel:axis_title(va,ylabel,12)
    if xlabel:axis_title(ca,xlabel,12)
    for native,(label,values,color) in zip(chart.series,series):
        if kind==XL_CHART_TYPE.LINE_MARKERS:
            native.format.line.color.rgb=rgb(color);native.format.line.width=Pt(2.2)
            native.marker.style=XL_MARKER_STYLE.CIRCLE;native.marker.size=7
            native.marker.format.fill.solid();native.marker.format.fill.fore_color.rgb=rgb(color)
            native.marker.format.line.color.rgb=rgb('#FFFFFF')
            native.marker.format.line.width=Pt(1)
        else:
            native.format.fill.solid();native.format.fill.fore_color.rgb=rgb(color)
            native.format.line.fill.background()
    if kind==XL_CHART_TYPE.COLUMN_CLUSTERED:
        plot=chart.plots[0];plot.gap_width=65;plot.has_data_labels=True
        plot.data_labels.position=XL_LABEL_POSITION.OUTSIDE_END
        plot.data_labels.number_format='0.00' if ymax<4 else '0.0'
        plot.data_labels.font.name=FONT;plot.data_labels.font.size=Pt(11)
        plot.data_labels.font.bold=True;plot.data_labels.font.color.rgb=rgb(INK)
    return chart


def header(slide,title,subtitle,index):
    text(slide,.55,.42,14.9,.76,title,31)
    text(slide,.58,1.22,14.8,.42,subtitle,14,color=MUTED)
    text(slide,15.0,8.55,.5,.23,str(index),10,color=MUTED,align=PP_ALIGN.RIGHT)


def footer(slide,value): text(slide,.58,8.55,14.3,.28,value,10,color=MUTED)


def block(slide,x,y,w,title,body):
    text(slide,x,y,w,.32,title,17,True)
    text(slide,x,y+.35,w,.42,body,15)


def callout(slide,y,number,title,body,color='#FCF4E2',height=1.65):
    rect(slide,9.45,y,5.98,height,color,True)
    circle=slide.shapes.add_shape(MSO_SHAPE.OVAL,Inches(9.63),Inches(y+.20),Inches(.43),Inches(.43))
    circle.fill.solid();circle.fill.fore_color.rgb=rgb('#C99A1C' if number!=3 else COLORS['eagle3'])
    circle.line.fill.background()
    circle._element.spPr.append(OxmlElement('a:effectLst'))
    tf=circle.text_frame;tf.text=str(number);tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    format_p(tf.paragraphs[0],18,True,'#FFFFFF',PP_ALIGN.CENTER)
    text(slide,10.22,y+.17,4.98,.42,title,17.5,True)
    text(slide,10.22,y+.66,4.98,height-.72,body,15)


def slides(path,values,crossovers,memory,goodput):
    prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
    prs.core_properties.title='H100 speculative decoding results'
    prs.core_properties.author='Hetailang'
    prs.core_properties.subject='H100 counterparts of the three H200 summary slides; result summary published 7 Nov 2026'
    blank=prs.slide_layouts[6]
    slide=prs.slides.add_slide(blank)
    header(slide,'H100: Speculation wins at low B; AR catches up on 8B',
           'Qwen3-8B BF16  •  Full card (90% of 79.65 GiB)  •  Fixed draft lengths',1)
    series=[(LABELS[m],[v for _,v in values['qwen3-8b',m]],COLORS[m]) for m,_ in METHODS]
    chart=native_chart(slide,.65,1.94,8.95,4.93,[f'B={b}' for b in BS],series,
                       XL_CHART_TYPE.LINE_MARKERS,3.5,1,'Speedup over AR (tokens/s ratio)','Concurrency B (requests in flight)')
    for native,(_,ys,_) in zip(chart.series,series):
        label=native.points[0].data_label;label.text_frame.text=f'{ys[0]:.2f}×'
        label.position=XL_LABEL_POSITION.LEFT
        for p in label.text_frame.paragraphs:format_p(p,12,True)
    legend(slide,.95,7.18,[(LABELS[m],COLORS[m]) for m,_ in METHODS],[2.25,2.1,2.0,2.55],13,line=True)
    text(slide,1.05,7.75,8.6,.40,'1× is AR. Four fixed-k methods shown; Suffix and the full k sweep are outside this panel.',12,color=MUTED)
    text(slide,10.0,1.82,5.45,.4,'Crossover B* (speedup falls to 1×)',18.5,True)
    table=slide.shapes.add_table(5,4,Inches(10),Inches(2.40),Inches(5.35),Inches(2.25)).table
    for column,width in zip(table.columns,[1.95,1.13,1.13,1.14]):column.width=Inches(width)
    cross={(r['target'],r['method']):r['label'] for r in crossovers}
    data=[['','8B-AWQ','8B','32B']]
    for m,_ in METHODS:
        data.append([{'eagle3':'EAGLE-3','dflash':'DFlash','ngram_gpu':'n-gram','draft':'Draft'}[m]]+
                    [cross[t,m]+('*' if m=='dflash' and t=='qwen3-8b-awq' else
                                  '†' if t=='qwen3-32b' and cross[t,m]!='—' else '') for t in TARGETS])
    for r,row in enumerate(data):
        for c,value in enumerate(row):
            cell=table.cell(r,c);cell.text=value;cell.margin_left=Inches(.1);cell.margin_right=Inches(.05)
            cell.margin_top=Inches(.07);cell.margin_bottom=Inches(.03)
            cell.fill.solid();cell.fill.fore_color.rgb=rgb('#F0EAF5' if r==0 else '#FAF9F7')
            for p in cell.text_frame.paragraphs:format_p(p,17,r==0 or c==0,
                    COLORS['dflash'] if value=='10*' else INK,PP_ALIGN.LEFT if c==0 else PP_ALIGN.CENTER)
    text(slide,10.02,4.9,5.25,.72,'Log-B interpolation between measured points.\n† 32B crossings include KV-capacity effects.',12,color=MUTED)
    block(slide,10.02,5.85,5.2,'EAGLE-3 k=2 lasts longest on 8B.',
          'B* ≈ 216 (AWQ), 240 (BF16).')
    block(slide,10.02,6.9,5.2,'32B crosses much earlier.',
          'EAGLE-3 / Draft: B* ≈ 53–54.')
    text(slide,10.02,7.88,5.2,.32,'* AWQ + DFlash degrades with load.',12,color=COLORS['dflash'])
    footer(slide,'H100 80GB HBM3  |  vLLM 0.32.0  |  InstructCoder  |  greedy decoding  |  one retained measurement per cell')
    slide.notes_slide.notes_text_frame.text=(
        'Data: members/Hetailang/summaries/h100_overall_20261107/cells.csv, full_auto groups. '
        'Curves are the measured total tokens/s divided by the same-plan, same-B AR tokens/s. '
        'B* is the first downward crossing of 1, linearly interpolated in log(B), not a measured concurrency '
        'or a fitted hardware constant. <1 means slower than AR from the first tested B. '
        'Fixed k: EAGLE-3 2, DFlash 8, n-gram GPU 2, Draft 2. '
        '32B is already KV-saturated at B=64; its B* cannot be interpreted as a pure compute crossover. '
        'The larger all-k winners from the overall report are deliberately not substituted into these fixed-k panels. '
        'Suffix is omitted to mirror the H200 panel, not because it was untested. It wins among tested methods at high B.')

    slide=prs.slides.add_slide(blank)
    header(slide,'Target size and KV capacity change the H100 result',
           'Same four methods and draft lengths as the H200 comparison',2)
    series=[(LABELS[m],[values[t,m][0][1] if values[t,m] else None for t in TARGETS],COLORS[m]) for m,_ in METHODS]
    native_chart(slide,.55,1.82,7.25,3.65,TARGET_LABELS,series,XL_CHART_TYPE.COLUMN_CLUSTERED,3.5,1,
                 'Speedup over AR at B=1','Target model (full H100)')
    text(slide,6.21,4.43,.37,.25,'n/a',10,color=MUTED,align=PP_ALIGN.CENTER)
    memlabels=[f'{LABELS[m].split(" k=")[0]}\nKV {int(memory[m]["m22_auto"]["kv_cache_tokens"].replace(",", ""))/1000:.1f}K' for m,_ in METHODS]
    series=[(label,[float(memory[m][setting]['tokens_per_s_vs_ar']) for m,_ in METHODS],COLORS[color])
            for setting,label,color in [('full_auto','Full card (71.7 GiB)','full'),('m22_auto','22 GiB budget','m22')]]
    native_chart(slide,8.28,1.82,7.1,3.65,memlabels,series,XL_CHART_TYPE.COLUMN_CLUSTERED,1.75,.5,
                 'Speedup over AR at B=64','Qwen3-8B BF16; KV tokens at 22 GiB')
    legend(slide,.85,5.61,[(LABELS[m],COLORS[m]) for m,_ in METHODS],[1.9,1.7,1.7,2.0],11.3)
    legend(slide,8.77,5.61,[('Full card (71.7 GiB)',COLORS['full']),('22 GiB budget',COLORS['m22'])],[3.45,2.9],12)
    block(slide,.75,6.28,14.5,'Larger target amortises drafting.',
          'Draft k=2 at B=1: 0.88× on 8B BF16, versus 2.01× on 32B BF16.')
    block(slide,.75,7.04,14.5,'Drafters leave less room for KV.',
          'At 22 GiB: AR 34.7K tokens, EAGLE-3 18.4K, DFlash 9.2K, Draft 13.5K; all preempt at B=64.')
    block(slide,.75,7.80,14.5,'FP8 KV matters for 32B on H100.',
          'AR at B=256: +56.5% (1,803 → 2,823 token/s); 8B: +5.7%. Some high-load preemptions remain.')
    footer(slide,'Full card = 0.9 × 79.647 GiB; ratios use the AR baseline at the same memory budget. DFlash has no 32B result.')
    slide.notes_slide.notes_text_frame.text=(
        'Data: fig2_speedup_B1_by_target and fig3_memory_budget_B64 in figures/figures_data.csv. '
        'Full-card budget is 71.6827 GiB, rounded to 71.7. Fixed budget is 22 GiB for every method including AR. '
        'The plotted KV capacities are per-server logged token capacities, not nominal byte ceilings. '
        'At B=64, even the 22-GiB AR baseline has 3 preemptions. '
        'FP8 numbers come from same-method AR full_fp8 versus full_auto for BF16 targets. '
        '32B AR B=256: 1803.46 to 2822.96 token/s, KV tokens 29344 to 58704. '
        'This differs materially from the H200 slide: capacity pressure on H100 makes FP8 useful for 32B. '
        'No claim of a fixed 12-ms drafter cost is carried over from H200; no new step-time fit was performed.')

    slide=prs.slides.add_slide(blank)
    header(slide,'EAGLE-3 leads on 8B; 32B is capacity-limited',
           "Maximum observed goodput under each target's primary latency SLO",3)
    order=['ar','eagle3','dflash','draft']
    series=[(LABELS[m],[float(goodput[t,m]['peak_goodput_rps']) if goodput[t,m] else None for t in TARGETS],COLORS[m]) for m in order]
    chart=native_chart(slide,.58,2.06,8.55,4.85,TARGET_LABELS,series,XL_CHART_TYPE.COLUMN_CLUSTERED,28,5,
                       'Max observed goodput (requests/s)','Full H100, open-loop arrivals',number_format='0')
    for native,method in zip(chart.series,order):
        for index,target in enumerate(TARGETS):
            r=goodput[target,method]
            if not r:continue
            label=native.points[index].data_label
            label.text_frame.text=f'{float(r["peak_goodput_rps"]):.1f}'+('*' if r['peak_goodput_unstable']=='True' else '')
            for p in label.text_frame.paragraphs:format_p(p,12,True)
    text(slide,7.80,5.88,.36,.25,'n/a',10,color=MUTED,align=PP_ALIGN.CENTER)
    legend(slide,.91,7.12,[(LABELS[m],COLORS[m]) for m in order],[1.15,2.25,2.1,2.5],12.5)
    text(slide,.87,7.70,8.15,.68,
         '* 32B peaks occur in unstable runs; not sustainable.\nStable tested rate with ≥95% attainment: 2 req/s for all three 32B methods.',12,color=MUTED)
    callout(slide,1.95,1,'AWQ + DFlash degrades with load',
            'τ: 2.87 → 1.27 → 1.00 at B=1/16/64.\nPeak goodput: 2.27 req/s (k=8).',height=1.55)
    callout(slide,3.72,2,'Suffix: repeated-prompt workload',
            'Same 800 prompts replayed across cells;\ncache is not reset between B values.\nHigh-B gains should be read as reuse-sensitive.',height=1.82)
    callout(slide,5.78,3,'Coverage and exclusions',
            '425 valid / 445 planned cells.\n32B m80 exceeds 79.65 GiB visible.\nH200 exclusions retained for AWQ\n8-GiB drafters and FP8 + DFlash.',color='#F0EAF5',height=2.05)
    footer(slide,'Primary TTFT / TPOT (ms): AWQ 97.1 / 7.21; 8B 111.4 / 9.93; 32B 338.9 / 36.72. Per-target calibrated thresholds.')
    slide.notes_slide.notes_text_frame.text=(
        'Data: calibration_capacity.csv filtered to gpu=H100. Each bar is max goodput_rps over the tested arrival grid, '
        'not max stable offered load. Peak 32B values are from unstable runs: AR 3.7528 at 4 req/s, '
        'EAGLE-3 2.8698 at 4, Draft 2.8256 at 4. These are marked with *. '
        'Highest stable tested rate with primary attainment >=95% is 2 req/s for all three 32B methods. '
        'For 8B BF16 the corresponding stable rates are AR 16, EAGLE-3 24, DFlash 16, Draft 16; '
        'for AWQ: AR 8, EAGLE-3 16, DFlash 2, Draft none. '
        'Each target calibrates its own absolute SLO, and H200 thresholds are separately calibrated, so these bars '
        'are not a fixed cross-GPU or cross-model latency standard. '
        'Suffix is not in the open-loop calibration plans. Its repeat/cache caveat refers to the closed-loop results: '
        'the same 800-prompt trace is cycled, and the server is reused across concurrency cells. '
        'No cache-isolated or unseen-prompt Suffix experiment was performed. '
        'AWQ 8-GiB neural-drafter and AWQ FP8 DFlash exclusions were inherited from the committed H200 matrix, '
        'not re-proven by H100 feasibility tests. 32B m80 was separately rejected by the H100 capacity check.')
    prs.save(path)
    reread=Presentation(path)
    assert len(reread.slides)==3
    assert sum(s.has_chart for slide in reread.slides for s in slide.shapes)==4
    assert sum(s.has_table for slide in reread.slides for s in slide.shapes)==1
    for i,slide in enumerate(reread.slides,1):
        for shape in slide.shapes:
            assert shape.left>=0 and shape.top>=0 and shape.left+shape.width<=prs.slide_width and shape.top+shape.height<=prs.slide_height,(i,shape.name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'h100_summary_20261107')
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    figs=out/'figures';figs.mkdir(exist_ok=True)
    cells,values,crossovers,memory,goodput,records=prepare_data()
    fields=list(dict.fromkeys(k for r in records for k in r))
    with (figs/'figures_data.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(records)
    with (figs/'crossover.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['target','method','k','label','estimate','bracket'],lineterminator='\n');writer.writeheader();writer.writerows(crossovers)
    figures(figs,values,memory,goodput)
    slides(out/'H100_summary.pptx',values,crossovers,memory,goodput)
    metadata=dict(source_commit='4eeecedb254323025439f129fd6284b73c0b0e56',
                  sources={str((DATA/n).relative_to(HERE.parents[2])):digest(DATA/n) for n in ['cells.csv','calibration_capacity.csv']},
                  slides=3,native_editable_charts=4,native_editable_tables=1,figure_rows=len(records),
                  source_cells=len(cells),valid_cells=425,excluded_cells=20,
                  crossover_definition='First downward crossing of measured tokens/s ratio=1, linear interpolation in log B. Not tau/c and not a hardware-only model.',
                  goodput_definition='Maximum observed primary-SLO goodput over tested rates. Unstable maxima are explicitly marked; sustainable tested rates are reported separately.',
                  methods={m:k for m,k in METHODS},
                  limitations=['Single retained measurement per cell; no confidence interval.',
                               '32B high-B full-card results include KV-capacity and preemption effects.',
                               'No 32B DFlash checkpoint in reference matrix.',
                               'Suffix is not in the open-loop calibration and is omitted from fixed-k comparison figures.',
                               'Per-target, per-GPU SLO calibration means thresholds differ across targets and GPUs.'])
    (out/'data_provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2));print(out/'H100_summary.pptx')


if __name__=='__main__':main()
