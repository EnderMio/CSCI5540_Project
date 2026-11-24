from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


OUT = Path(__file__).parent
PDF = OUT / "REPORT_SICHENG_LENG_2080TI.pdf"
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=TA_CENTER, fontSize=20, leading=24))
styles.add(ParagraphStyle(name="SubCenter", parent=styles["Normal"], alignment=TA_CENTER, fontSize=10, textColor=colors.HexColor("#444444")))
styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=8, leading=10))


def p(text, style="BodyText"):
    return Paragraph(text, styles[style])


def make_table(data, widths):
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243447")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b8c2cc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f7")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def figure(filename, caption):
    image = Image(str(OUT / filename))
    image._restrictSize(6.6 * inch, 3.3 * inch)
    return [image, p(caption, "Small"), Spacer(1, 8)]


story = [
    p("RTX 2080 Ti Validation of Speculative Decoding under KV-Cache Growth", "TitleCenter"),
    p("Sicheng Leng | CSCI 5540 Group 5 | Qwen3-8B-AWQ + Qwen3-8B FP16 | 2026-11-14", "SubCenter"),
    Spacer(1, 16),
    p("Abstract", "Heading1"),
    p("This report evaluates speculative decoding with Qwen3-8B-AWQ and establishes a separate Qwen3-8B FP16 autoregressive baseline on one RTX 2080 Ti. It combines low-load and longer-context AWQ comparisons, a full-card auto-KV scan, the AWQ online rerun, and an FP16 AR concurrency sweep. Each cell was run once. Successful formal runs produced zero request-level errors; the DFlash k=16 concurrency-256 timeout is retained as a runtime limitation."),
    p("1. Research question and scope", "Heading1"),
    p("The validation asks when speculative decoding provides a practical serving benefit under limited GPU memory. The AWQ study covers AR, GPU n-gram, draft-model speculation, EAGLE-3, Suffix, and DFlash. Qwen3-8B FP16 is evaluated separately as an AR hardware baseline for comparison with larger-memory platforms."),
    p("2. Workload and measurement protocol", "Heading1"),
    p("The shared InstructCoder validation data and Qwen tokenizer were used with seed 5540. The main trace contains 800 requests with input-token p10/p50/p90/max of 80.9/128.0/216.1/508. The fair low-load comparison uses rates 0.1, 0.25, and 0.5 requests/s with max_num_seqs=4, eager execution, an 18 GiB GPU budget, max_model_len=2048, and max_tokens=1024. The stress trace contains 32 real requests padded to approximately 1.5K input tokens. The FP16 baseline uses max_tokens=1024, max_model_len=2048, a 20 GiB GPU budget, and fixed client concurrency from 1 through 256."),
    p("The earlier rate-based AWQ comparisons use TTFT &lt;= 0.505 s and TPOT &lt;= 21.1 ms. The compiled-mode AWQ online rerun was recalibrated to TTFT 0.407 s and TPOT 19.0 ms."),
    p("3. Fair low-load results", "Heading1"),
]

low = [
    ["Method", "Rate", "Goodput", "SLO", "TTFT P50", "TPOT P50", "Accept len"],
    ["AR", "0.10", "0", "0.000", "0.219 s", "83.3 ms", "--"],
    ["AR", "0.25", "0", "0.000", "23.468 s", "84.2 ms", "--"],
    ["AR", "0.50", "0", "0.000", "146.435 s", "82.4 ms", "--"],
    ["n-gram k=2", "0.10", "0", "0.000", "0.252 s", "62.0 ms", "1.275"],
    ["n-gram k=2", "0.25", "0", "0.000", "12.747 s", "62.8 ms", "1.288"],
    ["n-gram k=2", "0.50", "0", "0.000", "92.494 s", "61.9 ms", "1.311"],
    ["Suffix k=8", "0.10", "0", "0.000", "0.176 s", "54.8 ms", "1.657"],
    ["Suffix k=8", "0.25", "0.135", "0.870", "0.163 s", "10.7 ms", "6.440"],
    ["Suffix k=8", "0.50", "0.219", "0.528", "0.179 s", "10.2 ms", "5.829"],
]
story += [make_table(low, [1.05 * inch, .48 * inch, .62 * inch, .55 * inch, .78 * inch, .78 * inch, .72 * inch]), Spacer(1, 8), p("Suffix is the only method with positive primary-SLO goodput in this controlled comparison. AR and n-gram requests completed successfully, but their TPOT values exceeded the fixed SLO threshold."), PageBreak()]
for name, caption in [
    ("fair_lowload_goodput.png", "Fair low-load goodput"),
    ("fair_lowload_slo_attainment.png", "Fair low-load SLO attainment"),
    ("fair_lowload_ttft_p50.png", "Fair low-load TTFT"),
    ("fair_lowload_tpot_p50.png", "Fair low-load TPOT"),
]:
    story += figure(name, caption)

story += [p("4. 1.5K-token stress results", "Heading1")]
stress = [
    ["Method", "Rate", "TTFT P50", "TPOT P50", "KV max", "Wait slope", "Accept rate", "Accept len", "Stable"],
    ["AR", "0.25", "0.955 s", "109.4 ms", "15.7%", "0.003", "--", "--", "Yes"],
    ["n-gram k=2", "0.25", "0.942 s", "87.4 ms", "15.4%", "0.000", "11.0%", "1.22", "Yes"],
    ["Suffix k=8", "0.25", "0.904 s", "74.9 ms", "13.8%", "0.000", "32.2%", "1.58", "Yes"],
    ["AR", "0.50", "22.868 s", "109.1 ms", "16.1%", "0.274", "--", "--", "No"],
    ["n-gram k=2", "0.50", "14.686 s", "95.3 ms", "15.9%", "0.212", "10.7%", "1.21", "No"],
    ["Suffix k=8", "0.50", "0.962 s", "34.5 ms", "15.8%", "0.014", "78.8%", "4.49", "Yes"],
]
story += [make_table(stress, [.93 * inch, .45 * inch, .68 * inch, .7 * inch, .55 * inch, .62 * inch, .65 * inch, .65 * inch, .48 * inch]), Spacer(1, 8), p("At 0.5 requests/s, Suffix remains stable while AR and n-gram accumulate substantial waiting. Suffix also has the highest acceptance rate and accepted-token length. KV peaks are similar across methods, so the advantage is associated with decoding efficiency rather than a large reduction in KV occupancy."), PageBreak()]
for name, caption in [
    ("kvstress_1536_ttft.png", "1.5K stress TTFT"),
    ("kvstress_1536_tpot.png", "1.5K stress TPOT"),
    ("kvstress_1536_kv.png", "1.5K stress KV usage"),
    ("kvstress_1536_waiting.png", "1.5K stress waiting slope"),
]:
    story += figure(name, caption)

story += [
    p("5. Findings", "Heading1"),
    p("1. <b>Suffix provides the clearest AWQ serving benefit.</b> It lowers TPOT in both workload regimes and remains stable at the highest tested stress rate."),
    p("2. <b>Raw throughput and capacity pressure must be read together.</b> EAGLE-3 k=2 reaches 1299.94 tokens/s at concurrency 256, but with 51 preemptions; Suffix has stronger accepted-token length and stable scaling without preemption."),
    p("3. <b>n-gram speculation is modest.</b> It reduces TPOT relative to AR, but acceptance remains low and it becomes unstable at 0.5 requests/s in the stress run."),
    p("4. <b>FP16 reaches a hardware throughput ceiling.</b> Its throughput grows with concurrency until approximately 64 and then remains near 708 tokens/s."),
    p("5. <b>AWQ and FP16 are comparable for capacity trends, not a direct speedup ratio.</b> The AWQ study uses rate-based goodput/SLO metrics and speculative methods, while FP16 uses fixed-concurrency AR tokens/s."),
    p("6. Limitations and interpretation", "Heading1"),
    p("Each cell was run once. The 1.5K trace is padded from real requests. The contribution covers one AWQ full-card auto-KV scan plus earlier comparison runs; other memory settings and repeated trials are outside scope. DFlash k=16 at concurrency 256 is reported as a runtime limitation. FP16 speculative decoding was not run in this contribution."),
    p("7. Reproducibility assets", "Heading1"),
    p("The output directory contains the report, AWQ plans and calibration provenance, DFlash timeout evidence, AWQ CSV files, the FP16 concurrency summary, AWQ and FP16 figures, and the scripts used to regenerate the summaries. The submitted command record also preserves trace-generation and online-run commands."),
    p("8. Full-card auto-KV fixed-concurrency scan", "Heading1"),
    p("The formal scan used full-card allocation (gpu_util=0.90), kv_cache_dtype=auto, max_model_len=8192, max_num_seqs=256, and concurrency levels 1, 4, 16, 64, and 256. Successful configurations include n-gram GPU k=2/4/8, draft k=2/4/8, EAGLE-3 k=2/4/8, Suffix k=8/16, and DFlash k=8 plus successful DFlash k=16 cells through concurrency 64."),
    p("DFlash k=16 completed at concurrency 1, 4, 16, and 64. At concurrency 256, 116 of 256 requests reached the 900-second client timeout. The server showed no OOM or KV preemption and reported approximately 30% KV usage, so this cell is treated as a runtime limitation rather than a performance result."),
    p("The combined export contains 69 successful microbenchmark rows. Draft k=8 reached 100% KV usage and 93 preemptions at concurrency 256, while Suffix k=8 reached 90.6% KV usage without preemption. Only successful configurations are included in the formal tables and exports."),
]
for name, caption in [
    ("full_auto_figures/full_auto_throughput.png", "Full-card throughput"),
    ("full_auto_figures/full_auto_kv_usage.png", "Full-card KV usage"),
    ("full_auto_figures/full_auto_preemptions.png", "Full-card preemptions"),
    ("full_auto_figures/full_auto_acceptance_length.png", "Full-card mean accepted length"),
    ("full_auto_figures/full_auto_step_time.png", "Full-card engine step time"),
]:
    story += figure(name, caption)

story += [
    p("9. Qwen3-8B FP16 autoregressive baseline", "Heading1"),
    p("The FP16 experiment is a separate AR hardware baseline. It uses the full-precision Qwen3-8B model, the shared ic_main_n800 trace, max_tokens=1024, max_model_len=2048, a 20 GiB GPU budget, and fixed client concurrency from 1 through 256. FP16 speculative-decoding methods were not run in this contribution."),
    make_table([
        ["Concurrency", "Tokens/s", "Peak KV", "TPOT P50", "Errors", "Preemptions"],
        ["1", "15.76", "2.6%", "--", "0", "0"],
        ["4", "61.36", "8.7%", "64.9 ms", "0", "0"],
        ["8", "127.64", "14.9%", "61.4 ms", "0", "0"],
        ["16", "247.88", "27.2%", "64.7 ms", "0", "0"],
        ["32", "456.08", "56.3%", "69.5 ms", "0", "0"],
        ["64", "702.58", "95.0%", "95.2 ms", "0", "0"],
        ["128", "706.52", "92.5%", "--", "0", "0"],
        ["256", "707.80", "92.1%", "--", "0", "0"],
    ], [.9 * inch, .8 * inch, .7 * inch, .8 * inch, .55 * inch, .75 * inch]),
    Spacer(1, 8),
    p("The FP16 server reported 15.27 GiB of model weights, 4.40 GiB of available KV memory, and 32,048 KV-cache tokens. Throughput rises with concurrency up to approximately 64 and then plateaus near 708 tokens/s. No request error, out-of-memory event, or KV preemption occurred."),
]
for name, caption in [
    ("fp16_ar_throughput.png", "FP16 AR throughput"),
    ("fp16_ar_kv_usage.png", "FP16 AR KV usage"),
    ("fp16_ar_tpot_p50.png", "FP16 AR TPOT"),
    ("fp16_ar_errors.png", "FP16 AR request errors"),
]:
    story += figure(name, caption)

story += [
    p("10. Final scope statement", "Heading1"),
    p("The completed 2080 Ti contribution consists of one AWQ full-card auto-KV scan, earlier AWQ low-load and KV-stress comparisons, the AWQ online rerun, and an FP16 AR capacity baseline. Other AWQ memory settings and repeated trials are outside this single-run contribution. This report does not claim that every possible AWQ or FP16 configuration has been completed."),
    p("11. AWQ online rerun", "Heading1"),
    p("The final rate-based AWQ rerun used compiled vLLM with CUDA graphs, an 18 GiB GPU ceiling, auto KV, max_model_len=2048, max_num_seqs=8, max_tokens=1024, max-num-batched-tokens=4096, disabled prefix caching, and rates 0.25, 0.5, 0.75, 1, 1.5, and 2 requests/s. Each rate used 90 seconds of arrivals; summaries excluded the first 10 seconds and last 5 seconds. Calibration on ic_calib_n1000 produced primary SLOs of TTFT 0.407 s and TPOT 19.0 ms."),
    p("The formal methods were AR, GPU n-gram k=2, EAGLE-3 k=2, draft model k=2, and Suffix k=8. Suffix was measured with normal caching and with suffix_decoding_max_cached_requests=0. All 32 server entries and all 36 formal cells completed with zero request errors and zero unfinished requests. EAGLE-3 was unstable at 2 requests/s, so the conditional 3 requests/s extension was not run."),
    make_table([
        ["Method", "0.25", "0.5", "0.75", "1.0", "1.5", "2.0"],
        ["AR", "0.155", "0.415", "0.482", "0.292*", "0.112*", "0.092*"],
        ["GPU n-gram k=2", "0.155", "0.369", "0.325", "0.153*", "0.062*", "0.053*"],
        ["EAGLE-3 k=2", "0.155", "0.415", "0.542", "0.407*", "0.161*", "0.092*"],
        ["Draft model k=2", "0", "0", "0*", "0*", "0*", "0*"],
        ["Suffix k=8 normal", "0.081", "0.196", "0.133*", "0.038*", "0.037*", "0.026*"],
        ["Suffix k=8 no-cache", "0.061", "0.150", "0.072*", "0.038*", "0.025*", "0.013*"],
    ], [.95 * inch, .58 * inch, .58 * inch, .58 * inch, .58 * inch, .58 * inch, .58 * inch]),
    Spacer(1, 8),
    p("The online goodput table is a rate-based SLO result and should not be merged with the fixed-concurrency tokens/s ranking. The output package includes the exact plans, recalibrated calibration JSON, checkpoint/specification metadata, command record, run log, CSV, and four online figures."),
]
for name, caption in [
    ("online_goodput_rps.png", "AWQ online goodput"),
    ("online_slo_attainment.png", "AWQ online SLO attainment"),
    ("online_ttft_p50.png", "AWQ online TTFT P50"),
    ("online_kv_usage_max.png", "AWQ online maximum KV usage"),
]:
    story += figure(name, caption)
story += [p("Author: Sicheng Leng")]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(.7 * inch, .45 * inch, "CSCI 5540 Group 5 | Sicheng Leng")
    canvas.drawRightString(7.8 * inch, .45 * inch, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(
    str(PDF),
    pagesize=letter,
    rightMargin=.65 * inch,
    leftMargin=.65 * inch,
    topMargin=.6 * inch,
    bottomMargin=.65 * inch,
    title="RTX 2080 Ti Validation Report",
    author="Sicheng Leng",
)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(PDF)
