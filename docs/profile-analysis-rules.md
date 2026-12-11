# Profile 分析规则（nsys / torch profiler）

本文定义 AutoRes 判断一份 LLM 推理 profile「合理 / 不合理」的规则。规则分两类：

- **代码规则**：`tools/profile_rules.py` 里的注册表，`nsys_report.py` / `torch_report.py` 出报告时和 AutoRes 服务端
  `analyze_profile` 都跑同一份代码，结果写进 `diagnosis.json` 的 `findings`（每条带 `rule` 编号）。
  规则改动必须同时升 `RULES_VERSION`，服务端缓存按版本分目录，旧结果不会被覆盖。
- **文本规则**：需要结合模型结构、负载、跨 run 对比做判断、写死成代码容易误报的分析，写在
  `autores/server/profile/rules_text.md`，由 agent 用 `profile_sql` 查 SQLite 后按规则推理。

阈值来源分三种，表里逐条标注：
- **官方**：Nsight Systems Expert System、Meta HTA（Holistic Trace Analysis）、CUDA Best Practices 的原文阈值或定义；
- **改编**：思路来自官方，但口径按我们的数据调整过（会写明改了什么、为什么）；
- **经验**：团队在 H20 + vLLM / SGLang 上的经验值，没有权威出处，**结论要配合证据数字看**，误报时优先调这一类。

## 0. 口径

| 概念 | 定义 |
|---|---|
| 时间基准 | 相对整份报告第一个 kernel 开始，单位 ms |
| 分析阶段 | `full` 整个采集区间；`steady` 去掉冷启动（最后一次 >2ms 慢加载 API 之后）；`decode` 冷启动后最长一段连续纯 decode step（vLLM NVTX `execute_context_0(0)_generation_N(...)`）|
| 主阶段 | 有 `decode` 用 decode，否则 `steady`，否则 `full`。除注明外，规则都在主阶段上算 |
| 忙碌率 | 每卡所有 stream 的 kernel 区间并集 / 该卡首末 kernel 跨度（不含 memcpy）。这是**时间**利用率，不是 SM 利用率（Nsight 文档特别强调两者不同）|
| 暴露通信 | 通信 kernel 区间中没被计算 kernel 覆盖的部分 |
| 每步 | decode 段按 step 数归一；没有 decode 段（SGLang 无 step NVTX）时，规则退化为“每 ms”或总量，并在证据里注明 |
| 级别 | `问题`：大概率有可优化空间，需要处理；`信息`：正常或需结合场景判断 |

采集开销：nsys `--cuda-graph-trace=node` 和 torch profiler 都会放大 kernel / API 耗时，所有规则只看**占比、次数、相对关系**，
不拿绝对吞吐下结论（R6 / P02）。

## 1. 代码规则一览

### P 采集质量

| 编号 | 规则 | 条件 | 阈值 | 来源 | 合理范围 / 建议 |
|---|---|---|---|---|---|
| P01 | 冷启动混入 | 存在单次 >2ms 的 `cuModuleLoad` / `cuLibraryLoad` / `cuKernelGetFunction` / `cudaFuncSetAttribute` 等 | 合计 ≥100ms 或首 step ≥5× 稳态 step → 问题 | 改编（CUDA lazy loading 机制：首次用到 kernel 才加载）+ 经验阈值 | 预热 ≥2×CONCURRENCY 条、输入长度一致；结论以 steady/decode 为准 |
| P02 | 采集开销提示 | 恒有 | — | 官方（nsys / torch 文档都说明 CUPTI 逐条记录有开销）| 看占比和形状，绝对值以不开 profile 的 bench 为准 |
| P03 | 分类覆盖不足 | kernel 分类里“其他”占比 | >15% | 经验 | 分类是名字正则，新 kernel 落不进去；补 `CATEGORIES` 后结论才可靠 |

### B GPU 空闲与气泡

| 编号 | 规则 | 条件 | 阈值 | 来源 | 合理范围 / 建议 |
|---|---|---|---|---|---|
| B01 | 忙碌率归类（原 R2）| 主阶段平均忙碌率 | ≥90% GPU-bound（信息）；<75% 问题，并按 <100us 小空泡 / ≥100us 大空泡归因 | 经验 | decode + CUDA graph 稳态通常 ≥85%；小空泡多 = launch 跟不上，大空泡多 = 同步 / 调度 / 等请求 |
| B02 | 空闲拆分 | 每段空闲按下一个 kernel 的发射时刻分三类：**host wait**（发射 API 在空闲开始之后才结束 = CPU 没喂上）、**kernel wait**（已发射、空闲 ≤10us）、**other wait**（已发射、空闲 >10us：等 event / 其他 stream / memcpy）| host wait ≥50% 空闲 且 空闲 ≥20% 跨度 → 问题 | 改编自 HTA Idle Time Breakdown：HTA 按 stream 算、kernel wait 阈值 30ns；我们按卡合并所有 stream（与忙碌率口径一致），Hopper 上已排队 kernel 之间的调度间隔就有 1–数 us，30ns 会把它们全算成 other，故取 10us（经验）| CUDA graph 内 kernel 的发射 API 是整张图一次 `cudaGraphLaunch`，graph 内部的空闲会落到 kernel/other wait |
| B03 | GPU 饥饿 | 同一卡两个 kernel 之间空闲 | >500ms → 问题 | 官方（Nsight Expert System “GPU Starvation”，默认 500ms，不计首尾空闲）| 推理稳态不应出现；常见于调度器卡住、等请求、Python GC、权重 / KV 换入换出 |
| B04 | 低利用率时间段 | 主阶段按卡等分 100 块（每块 ≥1ms），统计 kernel 时间占比 <50% 的块 | 低利用块 ≥20% → 问题；>0 → 信息 | 官方思路（Nsight “GPU Low Utilization”：等分时间块、低于阈值报出、相邻块合并）；块数和 20% 为经验 | 报出最差的几段时间，去 timeline 对应位置看 |
| B05 | decode 步长与异步调度（原 R5）| decode 段：步长 / NVTX 时长 ≥1.5 | GPU 忙碌 ≥90% → 信息（异步调度正常）；<75% → 问题（CPU 侧跟不上）| 经验 | 不能用 CPU 空闲判断 decode 快慢 |

### C 同步

| 编号 | 规则 | 条件 | 阈值 | 来源 | 合理范围 / 建议 |
|---|---|---|---|---|---|
| C01 | 同步 API | `cudaDeviceSynchronize` / `cudaStreamSynchronize` / `cudaEventSynchronize` / `cuCtxSynchronize` / `cuStreamSynchronize` / `cuEventSynchronize` | decode 每步每进程 >2 次 → 问题；否则有就信息 | 官方规则（Expert System “Synchronization APIs”）；每步 2 次为经验 | vLLM / SGLang 每个 decode step 通常 1 次（取采样结果回 CPU），开异步调度 / overlap scheduler 后可以更少 |
| C02 | 同步 memcpy | 非 Async 的 `cudaMemcpy*` / `cuMemcpy*` | decode 每步每进程 ≥1 次 → 问题；否则有就信息 | 官方（Expert System “Synchronous Memcpy”）| 改成 `*Async` + pinned 内存；`.item()` / `.tolist()` / `.cpu()` 是常见来源 |
| C03 | 同步 memset | 非 Async 的 `cudaMemset*` / `cuMemsetD*` | 同 C02 | 官方（Expert System “Synchronous Memset”）| 改用 `cudaMemsetAsync` |
| C04 | pageable 内存拷贝 | H2D / D2H 的 host 侧是 pageable 内存 | decode 每步 ≥1 次或主阶段 ≥10 次 → 问题 | 官方（Expert System “Async memcpy with pageable memory”：pageable 会让 Async 拷贝退化成同步）| host 侧张量用 `pin_memory()`；torch trace 从 memcpy 名字 `(Pageable -> Device)` 识别 |

### D 数据搬运

| 编号 | 规则 | 条件 | 阈值 | 来源 | 合理范围 / 建议 |
|---|---|---|---|---|---|
| D01 | 每步 H2D / D2H 数据量 | decode 段每步每卡 | H2D >8MiB 或 D2H >1MiB → 问题；H2D >1MiB → 信息 | 经验（decode 每步只需 token id / position / slot mapping / block table 增量，通常 KB 到百 KB 级；D2H 只回采样结果）| 大 H2D 多半是每步全量拷 block table / 输入张量；大 D2H 多半是回传 logits / logprobs |
| D02 | 重复的同尺寸拷贝 | 同一卡、同方向、同字节数的拷贝次数 ≥3×step 数（或主阶段 ≥100 次）且 ≥4KB | 合计耗时 ≥2% 跨度 → 问题；否则信息 | 经验 | 每步多次拷同一尺寸的数据，通常可以合并成一次或在 GPU 上缓存 |
| D03 | 小拷贝洪泛 | <4KB 的拷贝每步每卡次数 | ≥50 → 问题；≥20 → 信息 | 经验（每次拷贝有 us 级固定开销，CPU 侧还要一次 API 调用）| 合并到一块 pinned buffer 一次拷贝 |
| D04 | D2D 拷贝占比 | DtoD memcpy 时间 / 跨度 | ≥5% → 问题；≥2% → 信息 | 经验 | 多余的 `.contiguous()` / `clone()` / KV 搬运；能 in-place 的尽量 in-place |
| D05 | 拷贝没和计算重叠 | H2D / D2H 时间中没被同卡 kernel 覆盖的部分 / 跨度 | ≥3% → 问题 | 改编（CUDA Best Practices：用多 stream 让拷贝和计算重叠）；阈值经验 | 拷贝放独立 stream、提前发起；或减少拷贝 |

### E 通信与负载均衡

| 编号 | 规则 | 条件 | 阈值 | 来源 | 合理范围 / 建议 |
|---|---|---|---|---|---|
| E01 | 暴露通信（原 R3）| 主阶段暴露通信 / 跨度 | ≥15% 问题；≥5% 信息 | 改编（HTA comm/comp overlap：重叠越高越好）；阈值经验 | TP8 decode 小 batch 下 allreduce 很难完全盖住，5–15% 常见 |
| E02 | 卡间等待（原 R4）| 各卡通信时长差 ≥30%，或单次通信 ≥2ms 且 ≥20× 该 kernel 平均 | → 问题 | 经验 | 快卡在 allreduce 里等慢卡；看谁最晚进通信 |
| E03 | 计算负载不均 | 各卡非通信 kernel 总时长 (max−min)/max | ≥10% → 问题；≥5% → 信息 | 经验 | TP 下各卡计算量应几乎一样；不均多见于 MoE / EP 专家负载不均、DP attention 各 rank batch 不同 |

### F Kernel 与发射

| 编号 | 规则 | 条件 | 阈值 | 来源 | 合理范围 / 建议 |
|---|---|---|---|---|---|
| F01 | 短 kernel | 直接发射（非 graph）的 kernel 中，GPU 耗时 < 其发射 API 耗时的比例 | ≥30% 且每步直接发射 ≥100 个 → 问题；≥30% → 信息 | 官方定义（HTA “Short GPU kernels”：kernel 比发射它的 CPU 调用还短；CPU 发射一般 5–20us）；30% / 100 为经验 | 走 CUDA graph 或做 kernel 融合 |
| F02 | 发射延迟 | 直接发射 kernel 的 launch delay（GPU 开始 − 发射 API 结束）中位数 / p95 | 中位数 <50us 且忙碌率 <75% → 问题（CPU 刚发 GPU 就跑完，在等 CPU）；中位数 >1ms → 信息（GPU 队列深，CPU 领先）| 官方定义（HTA “Launch delay”）；阈值经验 | — |
| F03 | decode 没走 CUDA graph | 主阶段 `cudaGraphLaunch` 次数为 0 而直接发射 kernel >0；或 decode 段为 0 而全段有 | → 问题；启动命令带 `--enforce-eager` / `--disable-cuda-graph` → 信息 | 经验（vLLM / SGLang decode 默认走 CUDA graph）| batch 超出 capture 范围（`--cuda-graph-max-bs` / `max_cudagraph_capture_size`）时会回退 eager |
| F04 | 量化交叉检查 | 模型声明量化（metadata `quantization` / `model_dtype` / 模型名含 fp8、w8a8、int4…），统计 GEMM + MoE kernel 时间里名字带量化标记（fp8 / e4m3 / int8 / w8a8 / scaled_mm / deep_gemm / marlin …）的比例 | <30% → 问题；未声明量化但 ≥30% → 信息 | 经验 | 量化没生效时 GEMM 仍走 bf16 kernel，显存和速度都不达预期；也可能只是 kernel 名里看不出精度，要结合 `profile_sql` 看完整名字 |

## 2. 文本规则（agent 结合 SQL）

见 `autores/server/profile/rules_text.md`，覆盖：
- T01 MoE 专家负载不均（按卡 / 按 kernel 网格大小看 MoE 时间分布）
- T02 attention 耗时与 input_len、batch 是否匹配（H20 显存带宽估算 decode attention 下限）
- T03 重复的逐元素 kernel 序列（融合候选）
- T04 跨 run 对比（同维度不同版本 / 参数，按每步类别耗时对比）
- T05 什么时候该上 Nsight Compute（ncu）

## 3. 维护

- 新增 / 修改代码规则：改 `tools/profile_rules.py`，升 `RULES_VERSION`，在本文对应表格加一行，跑 `test/check_profile_rules.py`。
- 阈值误报：先看证据数字是否被采集开销放大；“经验”类阈值可以直接调，但要在本文记录调整原因。
- 规则输出格式：`{"rule", "level", "title", "evidence": [...], "advice": [...], "data": {...}}`，
  `data` 放结构化数字，供 HTML 和 agent 引用，不要只把数字写进 evidence 文本。

## 参考

- Nsight Systems Analysis Guide – Expert Systems Analysis（CUDA Synchronous Operation Rules / GPU Low Utilization Rules）
  https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html
- Nsight Systems SQLite schema（`CUPTI_ACTIVITY_KIND_*`、`ENUM_CUDA_MEM_KIND`）同上文档 “SQLite Schema Reference”
- Meta HTA：Idle Time Breakdown / CUDA Kernel Launch Statistics / Communication Computation Overlap
  https://hta.readthedocs.io/
- CUDA C++ Best Practices Guide – Data Transfer Between Host and Device（pinned memory、异步拷贝与计算重叠）
  https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- vLLM profiling：https://docs.vllm.ai/en/latest/contributing/profiling.html
- SGLang benchmark and profiling：https://docs.sglang.ai/developer_guide/benchmark_and_profiling.html
