# Profile 文本规则（agent 结合 profile_sql 分析）

代码规则（P/B/C/D/E/F 编号，`analyze_profile` 的 findings）已经覆盖“能写死阈值”的检查；本文件是**需要结合模型结构、
负载和跨 run 对比做判断**的分析方法。先跑 `analyze_profile` 看代码规则结论，再按需用下面的 SQL 深挖。
规则定义与阈值出处见 `docs/profile-analysis-rules.md`。

## 0. profile_sql 可用的视图

`profile_sql(run_id, sql)` 在该 run 的 SQLite 上只读执行**一条** SELECT / WITH；时间都是相对第一个 kernel 的 ms。
除原始 nsys 表（`CUPTI_ACTIVITY_KIND_KERNEL` 等）外，预置了这些视图，优先用视图：

| 视图 | 列 |
|---|---|
| `kernels` | gpu, stream, start_ms, end_ms, dur_us, name（短名）, full_name（带模板）, category（分类，同报告）, corr, pid |
| `apis` | start_ms, end_ms, dur_us, name（去掉 _v3020 等后缀）, pid, tid, corr |
| `memcpy` | gpu, stream, kind（HtoD / DtoH / DtoD …）, bytes, start_ms, dur_us, src_kind, dst_kind（0=pageable 1=pinned 2=device，没有则 NULL）|
| `nvtx` | start_ms, end_ms, dur_us, text, pid, tid（torch trace 里是 record_function / user_annotation）|
| `phases` | name（full / steady / decode）, start_ms, end_ms —— 与诊断同一窗口 |
| `steps` | idx, start_ms, end_ms, phase（prefill / decode / mixed）, ctx_reqs, ctx_tokens, gen_reqs —— vLLM step NVTX，SGLang 没有 |

函数：`category(name, full_name)` 返回 kernel 分类。分类：通信、Attention、MoE、GEMM、Norm、RoPE、量化、采样、访存/逐元素、其他。

常用窗口写法：`WHERE start_ms >= (SELECT start_ms FROM phases WHERE name='decode') AND start_ms < (SELECT end_ms FROM phases WHERE name='decode')`
（没有 decode 段时换成 steady / full）。结果默认最多 200 行，先聚合再看明细。

## T01 MoE 专家负载不均

**什么时候查**：E03（各卡计算量不均）或 E02（卡间等待）报问题，且模型是 MoE（model_arch 里有专家数，或 MoE 类 kernel 占比 >10%）。

**怎么判断**：
1. 按卡看 MoE 类时间。TP 下各卡 MoE 时间应几乎相同；EP 下差异来自专家路由不均。
   ```sql
   SELECT gpu, ROUND(SUM(dur_us)/1000, 2) AS moe_ms, COUNT(*) AS n
   FROM kernels WHERE category = 'MoE'
     AND start_ms >= (SELECT start_ms FROM phases WHERE name='decode')
     AND start_ms <  (SELECT end_ms   FROM phases WHERE name='decode')
   GROUP BY gpu ORDER BY moe_ms DESC
   ```
2. 同一个 grouped GEMM kernel 在各卡的平均耗时：差距 >20% 基本可以确定是 token 分布不均（kernel 时长 ∝ 分到的 token 数）。
   ```sql
   SELECT name, gpu, COUNT(*) n, ROUND(AVG(dur_us),1) avg_us, ROUND(MAX(dur_us),1) max_us
   FROM kernels WHERE category = 'MoE' GROUP BY name, gpu ORDER BY name, avg_us DESC
   ```
3. 结论写法：给出最慢 / 最快卡的 MoE ms 和比值；如果最慢卡同时是通信里最晚到的卡（E02 的 slowest_comm），说明不均直接拖慢了整体。

**建议**：EPLB / 冗余专家、调大 batch 让路由更平均；注意 profile 只有几十步，单步的路由抖动会放大差异，要看多步平均。

## T02 attention 耗时与 input_len / batch 是否匹配

**原理**：decode 阶段 attention 是访存受限，每步至少要把所有请求的 KV 读一遍：
`KV 字节 ≈ kv_bytes_per_token（model_arch）× 平均上下文长度 × batch`。
H20 显存带宽厂商标称 H20-96G ≈ 4.0 TB/s、H20-141G ≈ 4.8 TB/s（实测可达约 80–90%）；TP 下每卡只读自己那份 KV。
`理论下限 ms ≈ KV 字节 / TP / (带宽 × 0.85)`。

**怎么判断**：
1. 每步 attention 时间：
   ```sql
   SELECT ROUND(SUM(dur_us)/1000.0 / (SELECT COUNT(*) FROM steps WHERE phase='decode'), 3) AS attn_ms_per_step_all_gpus,
          COUNT(DISTINCT gpu) AS gpus
   FROM kernels WHERE category = 'Attention'
     AND start_ms >= (SELECT start_ms FROM phases WHERE name='decode')
     AND start_ms <  (SELECT end_ms   FROM phases WHERE name='decode')
   ```
   除以卡数得到每卡每步 attention ms。
2. 平均上下文长度 ≈ input_len + output_len / 2（decode 中段）；batch 用 steps.gen_reqs 的中位数。
3. 实测 / 理论下限：≤2× 合理；2–4× 偏慢（看是否用了合适的 attention backend、page_size、kv_cache_dtype）；>4× 不合理。
   MLA（DeepSeek 系）kv_bytes_per_token 很小，此时 attention 往往不是访存受限，改看是否走了专用 MLA kernel。
4. prefill 段（steps.phase='prefill'）attention 是算力受限：耗时应随 ctx_tokens² 增长，若随 ctx_tokens 线性增长且很慢，可能走了 decode kernel 做 prefill。

## T03 重复的逐元素 kernel 序列（融合候选）

**什么时候查**：F01（短 kernel）报问题、或“访存/逐元素”类占比 >15%。

**怎么判断**：同一卡上相邻 kernel 的名字二元组 / 三元组出现次数 ≈ step 数 × 层数，且都是短 kernel，就是融合候选。
```sql
WITH k AS (
  SELECT gpu, start_ms, dur_us, name,
         LEAD(name) OVER (PARTITION BY gpu ORDER BY start_ms) AS next_name
  FROM kernels WHERE gpu = 0
    AND start_ms >= (SELECT start_ms FROM phases WHERE name='decode')
    AND start_ms <  (SELECT end_ms   FROM phases WHERE name='decode'))
SELECT name, next_name, COUNT(*) AS n, ROUND(AVG(dur_us),1) AS avg_us
FROM k WHERE dur_us < 20 GROUP BY name, next_name HAVING n >= 20 ORDER BY n DESC LIMIT 30
```
**结论写法**：列出出现次数最多的 3 组（次数、平均 us、每步合计 us），说明这些 kernel 通常可以被 torch.compile 或手写 fused kernel 合并
（典型：add + rms_norm、silu + mul、量化 + GEMM 前的 cast）。每步合计 <2% 步长的不值得优化。

## T04 跨 run 对比

**什么时候用**：用户问“A 和 B 哪个好 / 为什么变慢了”，或者 list_profiles 里有同模型同负载、只差一个维度（框架版本、参数）的多次 profile。

**做法**：
1. `list_profiles` 找候选，确认除对比轴外其余维度一致（模型、GPU、profiler、concurrency、input_len、output_len、tp …）；
   不一致要先告诉用户，profile 本身有采集开销，不同 profiler（nsys vs torch）之间**不能**比绝对值。
2. 对每个 run 调 `analyze_profile`，对比主阶段 busy_pct、exposed_comm、decode 步长，以及 findings 的差集（只在一边出现的问题最有价值）。
3. 按类别对比每步耗时（两个 run 分别执行，再对齐类别）：
   ```sql
   SELECT category, ROUND(SUM(dur_us)/1000.0 / COUNT(DISTINCT gpu) / (SELECT COUNT(*) FROM steps WHERE phase='decode'), 3) AS ms_per_step_per_gpu
   FROM kernels
   WHERE start_ms >= (SELECT start_ms FROM phases WHERE name='decode')
     AND start_ms <  (SELECT end_ms   FROM phases WHERE name='decode')
   GROUP BY category ORDER BY ms_per_step_per_gpu DESC
   ```
4. 结论写法：变化最大的 1–2 个类别 + 对应的 Top kernel 名字变化（换了 kernel 实现往往是版本差异的根因）。
   decode 步长差 <5% 视为持平（采集抖动范围内）。

## T05 什么时候该上 Nsight Compute（ncu）

nsys / torch profiler 只能回答“时间花在哪个 kernel”，回答不了“这个 kernel 为什么慢”。满足下面全部条件时建议用户跑 ncu：
1. B01 判定 GPU-bound（忙碌率 ≥90%），launch / 同步 / 搬运类规则没有问题；
2. 单个 kernel（Top kernel）占主阶段 kernel 时间 ≥20%；
3. 该 kernel 的耗时明显偏离理论值（T02 的带宽估算，或 GEMM 按 2·M·N·K / 峰值算力估算；H20 稠密峰值厂商标称 BF16 ≈ 148 TFLOPS、FP8 ≈ 296 TFLOPS）。

给用户的 ncu 建议命令（只采目标 kernel，几次即可）：
`ncu --kernel-name regex:<kernel 名片段> --launch-skip 100 --launch-count 5 --set full -o <输出> <server 启动命令>`，
看 Speed Of Light（算力 vs 显存吞吐占峰值比例）判断是算力受限还是带宽受限，再看 occupancy / 寄存器 / shared memory。

## 输出要求

- 每个结论都带证据数字（来自 findings 的 data 或 SQL 结果），注明阶段（decode / steady / full）。
- 区分“规则判定的问题”（代码规则 `问题` 级）和“需要人工确认的推断”（本文件的分析）。
- profile 有采集开销：不给吞吐 / 延迟的绝对结论，只说占比、相对变化和形状。
