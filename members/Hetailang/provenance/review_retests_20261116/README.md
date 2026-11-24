# H100 受控补测的复现记录

本目录对应 2026-11-16 的 27 个实际 GPU 测量，解读见 [补测报告](../../docs/H100_REVIEW_RETESTS_20261116.md)。

- [run_metadata.json](run_metadata.json)：四次作业的实际 plan、命令、环境、模型 revision、数据/源码身份、trace 元数据、运行/清理记录、服务器配置和逐 cell 汇总。
- [frozen_sources.zip](frozen_sources.zip)：各作业实际冻结的 benchmark 和驱动源码，以及经 SHA-256 核验未改变的成员工具依赖。
- [manifest.json](manifest.json)：上述文件和压缩包内每个文件的 SHA-256、字节数、trace 指纹及测量数。

实验发生在 `9b150132486ecc464cbf0d05fc14a713f4db7cb7` 基础上的未提交工作区。发布结果的 commit 不代表当时执行的代码；应以各作业的冻结源码及指纹为准。初始 5 个诊断 cell 使用不循环的 worker-stride replay，后续 22 个 cell 使用 shared-sequential replay；压缩包保留两者。最终可复用入口增加了 `dtype-matrix` 阶段，而实际四格精度对照分两次完成，均使用同一冻结 benchmark 和 trace。

压缩包以各 run 名称为顶层目录，`source/bench/run_cells.py` 可读取对应的实际 plan。异机复现应先安装成员目录固定依赖、下载固定 revision 的模型和 InstructCoder 数据，再调整 plan/命令中的主机路径；运行参数与源码指纹须继续保留。生成唯一请求流所需的数据指纹、split、seed、筛选参数和 trace SHA 均在元数据中。

原始请求、metrics 和完整服务日志保存在实验主机的以下目录，未加入 Git；需要逐请求重新统计时，应获取完整目录，而非仅使用本目录中的摘要：

```text
results/h100/review_diagnostic_20261116_v2/
results/h100/review_dtype_20261116/
results/h100/review_suffix_20261116_v2/
results/h100/review_dtype_matched_controls_20261116/
```

文件中的绝对路径是当时的主机定位信息。在其他机器上使用时不会自动映射；源码压缩包也不包含模型、数据、虚拟环境或编译缓存。
