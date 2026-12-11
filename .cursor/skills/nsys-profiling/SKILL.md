---
name: nsys-profiling
description: >-
  Profile sglang / vLLM serving with Nsight Systems or torch.profiler on a GPU
  machine without GUI, then auto-analyze into per-phase reports, a Gantt /
  pipeline chart (SVG / Perfetto trace) and rule-based diagnosis. Use when the
  user mentions nsys, Nsight Systems, torch profiler, profile, 采样, 甘特图,
  流水图, 时间线, kernel 耗时, GPU 忙碌率, 空泡, 通信暴露, .nsys-rep, .sqlite,
  .trace.json.gz, nsys_profile_bench.sh, or torch_profile_bench.sh.
---

# GPU 性能分析（nsys / torch profiler）：采样 → 报告 → 甘特图 → 自动诊断

**代码（单一实现，两种采样器共用一套分析）**
- `tools/nsys_profile_bench.sh`：在 GPU 机器上一键跑。在 nsys 下拉起 server（sglang / vLLM 自动识别），预热后开始 profile，跑 bench，导出 SQLite，自动分析，最后打包。
- `tools/nsys_report.py`：只依赖标准库。SQLite → 分阶段 `summary.md` / `timeline.svg` / `trace.json` + `diagnosis.md` / `diagnosis.json`。
- `tools/torch_profile_bench.sh`：同上，但用 torch.profiler 采样，每个 rank 出一份 `*.trace.json.gz`。
- `tools/torch_report.py`：把各 rank 的 torch trace 合成 nsys 表结构的 SQLite，再调用 `nsys_report.analyze()`。产物、阶段切分和诊断规则与 nsys 完全一致，见下方“torch profiler 路径”。

**分工**：冷启动识别、阶段切分、指标计算和规则判断都在代码里，Agent 只负责配置、解读和给下一步建议。
**所有数字必须来自脚本输出（diagnosis.json / summary.md），不得手算、不得凭印象估。**

## 最重要的约束

- 用户在**远程 Linux GPU 机器**上操作，Agent 的 shell 是用户本地的 Mac。**需要在 GPU 机器上做的事一律给命令，让用户自己跑**，不要在本地执行。
- 本地只做一件事：用户把产物拷回来之后，读文件、解读。本地缺 nsys 没关系，`nsys_report.py` 不依赖 nsys。
- 只关心当前会话，不要去翻用户的其他会话。

## 工作流

```
[1] 改配置：nsys_profile_bench.sh 或 torch_profile_bench.sh 配置区（模型、TP、EXTRA_ARGS、负载点）
[2] 给用户命令：bash tools/<nsys|torch>_profile_bench.sh（GPU 机器上跑）
[3] 用户拷回 <OUT_DIR>/<NAME>_report.tgz（或 .sqlite / traces/），本地解压
[4] 读 report/diagnosis.md + diagnosis.json；需要细节再看 report/<phase>/summary.md
[5] 按下方模板汇报：先结论，再证据，再下一步
```

**要入库就用 `RUN_TO_NAS=1`**（推荐）：脚本出完报告后调 `tools/profile_to_nas.py`，把 `metadata.json` + `report/` + `profile.sqlite`
写进 `NAS_DIR/<时间戳>/`，AutoRes scanner 自动入 `profile_runs` 表。之后不用拷文件，直接走 AutoRes：

```
list_profiles → show_profile（返回 HTML 链接给用户点）→ analyze_profile（按当前规则版本重算）
             → 规则外的问题：get_profile_rules + profile_sql（只读 SQL）
```

MCP 和 AutoRes 对话页都有这组工具。不支持上传；没在 GPU 机上 `RUN_TO_NAS=1` 的结果只能走上面的本地流程。

### 1. 配置（改脚本配置区，不要改逻辑）

| 变量 | 说明 |
|---|---|
| `SERVER_FRAMEWORK` / `BENCH_FRAMEWORK` | 默认 `auto`：看镜像里装的是 sglang 还是 vllm。两个都装了要显式指定，也可以用环境变量覆盖 |
| `MODEL_PATH` / `MODEL` / `TP_SIZE` | TP 参数由脚本按框架翻译（sglang `--tp-size`，vllm `--tensor-parallel-size`），**不要**写进 EXTRA_ARGS |
| `SGLANG_EXTRA_ARGS` / `VLLM_EXTRA_ARGS` | 照搬生产启动参数，按框架分开写，只有当前框架那组生效 |
| `CONCURRENCY` / `INPUT_LEN` / `OUTPUT_LEN` / `PROMPTS` | 一次只采一个负载点 |
| `WARMUP_REQUESTS` | 默认 `2×CONCURRENCY`；太少会让冷启动混进采集区间 |
| `PROFILE_STEPS` | 采 N 个 forward step 后自动停；默认 50，报告几百 MB |
| `NSYS_BIN` | nsys 不在 PATH 时写绝对路径 |
| `NSYS_CUDA_GRAPH_TRACE` | `node`：graph 内每个 kernel 都可见（开销大）；`graph`：整张图一块 |
| `AUTO_REPORT` | 1 = 采完自动跑 `nsys_report.py` 并打包 |
| `RUN_TO_NAS` | 1 = 报告出完后落盘 NAS 入库（要求 `AUTO_REPORT=1`、`NAS_DIR` 可写） |
| `NAS_DIR` | 默认 `/mnt/nas/benchmark_root`（= AutoRes `scanner.benchmark_root`） |
| `GPU_TYPE` | 留空按显存自动判断 H20-96G / H20-141G；必须是 `tools/gpu_types.json` 里的型号 |
| `MODEL_VERSION` / `FRAMEWORK_VERSION` / `MODEL_CONFIG` | 入库元信息；框架版本留空读 pip 包版本，`MODEL_CONFIG` 默认 `$MODEL_PATH/config.json` |

### 2. 给用户的命令（GPU 机器）

```bash
cd <AutoRes 目录>
bash tools/nsys_profile_bench.sh
# 结束时会打印：诊断路径 <OUT_DIR>/report/diagnosis.md 和打包文件 <OUT_DIR>/<NAME>_report.tgz
```

同一镜像换框架时：`SERVER_FRAMEWORK=vllm bash tools/nsys_profile_bench.sh`。

只有 `.nsys-rep` 时（例如别处采的），在**有 nsys 的机器**上先导出，再分析：

```bash
nsys export --type sqlite --output X.sqlite X.nsys-rep
python3 tools/nsys_report.py X.sqlite            # 产物在 X_report/
```

### 3. 拷回与解压（本地）

用户拷回 `<NAME>_report.tgz`（只有几 MB）后：`tar xzf <NAME>_report.tgz`，得到 `report/`。
如果用户拷回的是 `.sqlite`，本地直接跑 `python3 tools/nsys_report.py <file>.sqlite`。大库也只需十几秒。

### 4. 产物

```
report/
  diagnosis.md / diagnosis.json   规则结论 + 证据 + 分阶段对比表（先读这个）
  full/     整个采集区间
  steady/   去掉冷启动后（有冷启动才有）
  decode/   冷启动之后最长的连续纯 decode 段（能认出 vLLM step 才有）
    summary.md    忙碌率 / 空泡分布 / 暴露通信 / 分类占比 / Top kernel / Memcpy / CUDA API / NVTX / step 列表
    timeline.svg  甘特图，浏览器打开，鼠标悬停看 kernel 名和耗时
    trace.json    拖进 https://ui.perfetto.dev 交互缩放（本地解析，不上传）
```

**自动切分规则**
- 冷启动终点：最后一次 > 2 ms 的 kernel 懒加载 / JIT API（`cuKernelSetAttribute`、`cuLibraryLoad*`、`cuModuleLoad*` 等）结束的时刻。
- decode 段：vLLM NVTX `execute_context_0(0)_generation_N(N)` 连续 ≥ 5 个，并去掉首尾超过 2× 中位数的 step。
- decode 的 SVG 默认画中间 3 个 step。

**手动模式**：看 summary.md 的 step 列表挑区间，再跑
`python3 tools/nsys_report.py X.sqlite --range-ms A:B -o X_custom`。
换甘特图窗口用 `--svg-start-ms` / `--svg-ms`，只画部分卡用 `--gpus 0,1`。

## torch profiler 路径

配置区和 nsys 脚本相同（框架自动识别、`TP_SIZE`、`*_EXTRA_ARGS`、负载点、`WARMUP_REQUESTS`、`AUTO_REPORT`），另有这些专属参数：

| 变量 | 说明 |
|---|---|
| `PROFILE_STEPS` | 默认 20。prefill 和混合 step 一个就要几百 ms，20 个 step 里纯 decode 往往只有十几个；decode 段少于 5 个 step 就不会生成 decode/，这时调大到 40~60 |
| `RECORD_SHAPES` / `WITH_STACK` | 打开后 CPU 开销和文件体积都会变大；只看 GPU 时间线时可以关掉 |
| `PROFILE_BY_STAGE`（sglang） | prefill（EXTEND）和 decode（DECODE）各出一份 trace，`torch_report.py` 会合到同一张卡上 |
| `MERGE_PROFILES`（sglang） | merged trace 和单 rank trace 内容重复，分析时自动跳过 |

GPU 机器上的命令：

```bash
cd <AutoRes 目录>
bash tools/torch_profile_bench.sh
# 结束时打印 <OUT_DIR>/report/diagnosis.md 和 <OUT_DIR>/<NAME>_report.tgz
```

用户拷回的是整个结果目录（或 `traces/`）而不是 tgz 时，本地跑：

```bash
python3 tools/torch_report.py <OUT_DIR>/traces              # 产物在 <OUT_DIR>/report/
```

与 nsys 的差异：
- 输入是每个 rank 一份的 Chrome trace。同一台机器上各 rank 共用时钟，可以直接对齐；如果各 rank 第一个 kernel 相差超过 1 s，脚本会警告（多机 trace），这时不要做卡间对比。
- NVTX 表放的是 `user_annotation`（vLLM step、`CompiledFxGraph` 等 record_function 区间），不含 `aten::*`。CPU 算子耗时看 `*.cpu_op_summary.csv`。
- vLLM 的前端 trace（`*.async_llm.*`）没有 kernel，会自动跳过。
- `report/<目录名>.sqlite` 是转换结果，可以直接写 SQL；trace 没变时会复用，加 `--rebuild` 强制重建。打包的 tgz 不含它。

## 诊断规则（代码实现，Agent 照读）

规则全集、阈值和出处在 `docs/profile-analysis-rules.md`，实现在 `tools/profile_rules.py`（`RULES_VERSION` 写进 diagnosis.json）。
每条结论带规则 id，汇报时引用 id 和证据里的数字。

| 组 | 规则 | 看什么 |
|---|---|---|
| P 采集 | P01 冷启动混入、P02 采集开销、P03 kernel 分类覆盖不足 | full/ 是否被污染；绝对耗时偏大；"其他"类太多 |
| B 忙碌与空闲 | B01 忙碌率归类、B02 空闲拆分（host 等待 / kernel 等待）、B03 GPU 饥饿（> 500 ms）、B04 低利用率时间段、B05 decode 步长与异步调度 | GPU 在等谁 |
| C 同步与内存 | C01 同步 API、C02 同步 memcpy、C03 同步 memset、C04 pageable 内存拷贝 | CPU 卡在同步点上 / 没走 pinned |
| D 拷贝 | D01 每步 H2D / D2H 数据量、D02 同尺寸重复拷贝、D03 小拷贝洪泛、D04 D2D 占比、D05 拷贝没和计算重叠 | 搬运是否多余 |
| E 通信与负载 | E01 暴露通信、E02 卡间等待、E03 计算负载不均 | 通信在关键路径 / 慢卡 |
| F launch / graph / 量化 | F01 短 kernel、F02 发射延迟、F03 decode 没走 CUDA graph、F04 量化交叉检查 | CPU 发射瓶颈 / 配置没生效 |

“主阶段”取 decode，没有 decode 时取 steady，再没有取 full。

代码规则覆盖不到的（MoE 专家不均、attention 是否贴近带宽上限、重复 kernel 序列、跨 run 对比、什么时候上 ncu）
写在 `autores/server/profile/rules_text.md`（T01–T05，含 SQL 模板）。已入库的 profile 用 `profile_sql` 按模板查；
本地只有 SQLite 时，同样的 SQL 去掉视图换成原表也能跑。

## 解读要点（代码给不了，需要 Agent 判断）

- **先看分阶段对比表**。full 和 steady 差距大，就说明采集被冷启动污染，后面所有判断都以 steady/decode 为准。
- **GPU-bound 时往下拆**：看 Top kernel 的类别和平均耗时。
  - MoE 占比高：检查 fused_moe 配置、EP 和专家负载。
  - GEMM 高：检查量化路径是否命中（kernel 名里是否有 fp8/w8a8 等）。
  - Attention 高：结合 input_len / batch 判断。
  - 要定位是算力受限还是带宽受限，用 ncu，nsys 给不了。
- **卡间等待** 在 trace.json（Perfetto）里看同一次通信各卡的开始时间，最晚开始的那张卡就是慢卡。
- **decode tok/s** 带采集开销，只用于对比同一套采集设置下的不同配置。
- **sglang**：没有 vLLM 的 step NVTX，就不会有 decode/ 目录。用 steady/ 加手动 `--range-ms` 即可；step 列表里有该线程的其他 NVTX。
- kernel 分类靠名字正则（`nsys_report.py` 的 `CATEGORIES`）。“其他”占比高时，说明有新 kernel 没归类，可以补正则。

## 汇报模板

```
结论：<一句话，例如 decode 段 GPU-bound（忙碌率 95%），MoE kernel 占 43%，采集前段混进冷启动>
证据：
- <来自 diagnosis.md 的数字，注明阶段>
下一步：
- <具体动作：改哪个参数重采 / 用 ncu 看哪个 kernel / 对比哪个配置>
附：report/decode/timeline.svg（甘特图）、trace.json（Perfetto）
```

## 常见坑

| 现象 | 原因 / 处理 |
|---|---|
| `[ERR] 找不到 nsys` | 装了但不在 PATH：配置区 `NSYS_BIN` 写绝对路径，或 `ln -s <nsys 安装目录>/bin/nsys /usr/local/bin/nsys` |
| vllm 报 `unrecognized arguments: --tp-size` | TP 写进了 EXTRA_ARGS；只用 `TP_SIZE` |
| 两个框架都装了 | `SERVER_FRAMEWORK=sglang` 或 `SERVER_FRAMEWORK=vllm` 显式指定 |
| 只有 `.nsys-rep` | `nsys_report.py` 只吃 SQLite，在有 nsys 的机器上 `nsys export --type sqlite` |
| full 忙碌率很低、通信有几十 ms 的长尾 | 多半是冷启动，看 steady/decode，下次加大 `WARMUP_REQUESTS` |
| kernel 耗时比线上 bench 慢 | `--cuda-graph-trace=node` 的采集开销，属正常 |
| 报告太大 | 调小 `PROFILE_STEPS`，或者用 `NSYS_CUDA_GRAPH_TRACE=graph`（但看不到 graph 内 kernel） |
| 用户给的包里没有 trace（例如 `AutoRes-<commit>.tar.gz`） | 那是仓库源码快照，不是采样结果。让用户打包 `profile_torch_*` / `profile_nsys_*` 结果目录，或者直接拷 `<NAME>_report.tgz` |
| `RUN_TO_NAS=1` 后 AutoRes 里查不到 | 看 `<OUT_DIR>/to_nas.log` 是否打印 `[OK] profile 落盘完成`；再看 scanner 日志该目录是否入库失败 |
| torch 报告没有 decode/ | 采到的纯 decode step 少于 5 个：调大 `PROFILE_STEPS`；sglang 没有 vLLM step 标注，本来就不会有 decode/ |
