# H100 总结幻灯片

这套三页英文 PowerPoint 对应 H200 总结页的主题、配色和布局，所有数字来自本分支已发布的 H100 结果。标题、说明、表格和四个图表均为 PowerPoint 原生元素，图表附带可编辑的数据工作簿。

本目录保留 **2026-11-07 的历史版本**。后续审计发现 Suffix 缓存复用及 DFlash FP16 接受率问题，使用相关结论前应查阅 [11 月 16 日受控补测](../docs/H100_REVIEW_RETESTS_20261116.md)；本轮尚未将新结果重新绘制进这套 PPT。

- [H100_summary.pptx](h100_summary_20261107/H100_summary.pptx)：三页演示文稿。
- [H100_summary.pdf](h100_summary_20261107/H100_summary.pdf)：从 PPT 实际渲染的 PDF。
- [图像目录](h100_summary_20261107/figures/)：四张独立图，每张提供 PNG、PDF、SVG。
- [H100_figures.zip](h100_summary_20261107/H100_figures.zip)：四张独立图、绘图数据和来源说明的压缩包。
- 逐页预览：[第 1 页](h100_summary_20261107/slide-1.png)、[第 2 页](h100_summary_20261107/slide-2.png)、[第 3 页](h100_summary_20261107/slide-3.png)。
- [figures_data.csv](h100_summary_20261107/figures/figures_data.csv)：绘图点的完整精度数据，含缺失项和不稳定标志。
- [crossover.csv](h100_summary_20261107/figures/crossover.csv)：B* 估计值及相邻实测并发区间。
- [data_provenance.json](h100_summary_20261107/data_provenance.json)：输入文件指纹、统计口径和限制。

## 三页内容

1. Qwen3-8B BF16 的固定 k 加速比曲线，以及三种目标模型的 crossover 表。
2. B=1 的目标模型对照、B=64 的全卡/22 GiB 对照，以及 H100 上 32B 的 FP8 KV 收益。
3. 开放环路下观测到的峰值 goodput，以及 AWQ + DFlash、Suffix 重复请求和容量排除的说明。

使用与 H200 图中相同的固定长度：EAGLE-3 k=2、DFlash k=8、N-gram GPU k=2、Draft k=2。它们不是全 k 扫描中的逐点赢家，因此数值可能与[整体结果报告](../docs/H100_RESULTS_20261107.md)的最佳方法表不同。

B* 使用实际吞吐比，取从 ≥1 向 <1 的第一次下降交点，在 log(B) 上线性插值。它不是额外测得的并发值，也不是 `tau/c` 的拟合结果。H100 的 32B 在 B=64/256 受到 KV 容量限制，不能把交点仅解释为计算效率变化。

第三页保留 H200 的“最大 goodput”统计方式；32B 的三个峰值均来自不稳定负载，图中用星号注明。稳定且 primary SLO 达标率 ≥95% 的最高实测到达率另行标为 2 req/s。各模型和 GPU 的 SLO 阈值分别校准，不能直接视为统一的绝对延迟标准。

Suffix 未列入开放环路校准，这套固定 k 图也不展示 Suffix。旧闭环表中的“高并发 Suffix 最优”来自循环使用 800 条 trace、跨并发复用服务的协议，受到响应缓存复用影响；应以独立服务、无重复请求的受控补测核对该结论。

## 重新生成

从仓库根目录，在一个包含 `matplotlib` 和 `python-pptx==1.0.2` 的独立 Python 环境中运行：

```bash
python members/Hetailang/slides/build_h100_slides.py
```

脚本只读取已提交 CSV，生成四组科学绘图和三个幻灯片，不访问 GPU，也不覆盖原始测量数据。PowerPoint 使用 Liberation Sans 字体；另存图片使用 DejaVu Sans。

安装了 LibreOffice 和 Poppler 后，可用以下命令实际渲染并导出逐页预览：

```bash
soffice --headless --convert-to pdf \
  --outdir members/Hetailang/slides/h100_summary_20261107 \
  members/Hetailang/slides/h100_summary_20261107/H100_summary.pptx
pdftoppm -png -r 120 \
  members/Hetailang/slides/h100_summary_20261107/H100_summary.pdf \
  members/Hetailang/slides/h100_summary_20261107/slide
```

演讲者备注记录了每页的数据来源和统计边界，特别是 32B 的容量影响、goodput 峰值与稳定负载的区别，以及 H200 继承的排除项。

最终版本经 LibreOffice 实际渲染并逐页检查；四个原生图表中的 50 个非缺失数值与导出的 CSV 一致，两个 DFlash/32B 缺失项保留为空并显示 `n/a`。
