#!/usr/bin/env python3
"""
性能测试结果落盘脚本 (to_csv.py)

把 sglang / vllm 的 bench 原始输出，整理成固定 schema 的 result.csv + metadata.json，
写入 NAS 上以时间戳命名的目录，供 Scanner 入库。

用法示例：
  # sglang（server 与 bench 同为 sglang，压测前未清缓存）
  #   metadata 字段与 autores/db/schema.py METADATA_DIRECT_FIELDS 一致
  python to_csv.py \
      --framework sglang --bench-framework sglang \
      --framework-version 0.4.6 \
      --bench-flush-cache false \
      --benchmark-kind text \
      --input-dir ./logs_H20G144_GLM52 \
      --nas-dir /mnt/nas/benchmark_root \
      --gpu-type H20-141G \
      --model GLM-4.5 \
      --launch-cmd "python -m sglang.launch_server --tp-size 8 --enable-hierarchical-cache"

  # VLM
  python to_csv.py \
      --framework sglang --bench-framework sglang \
      --framework-version 0.4.6 \
      --bench-flush-cache false \
      --benchmark-kind vlm \
      --input-dir ./vlm_logs --nas-dir /mnt/nas/benchmark_root \
      --gpu-type H800 --model Qwen2.5-VL-72B \
      --launch-cmd "python -m sglang.launch_server --tp-size 8"

设计文档见 docs/design.md §5。
"""
import os
import re
import sys
import csv
import json
import glob
import argparse
from datetime import datetime

# Windows 控制台默认 GBK，重配为 UTF-8 避免中文/符号打印崩溃
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass


# ============================================================================
# 1. 指标字段映射（§5.2）
#    把两框架 bench JSON 的 key 统一到同一套 CSV 列。
#    值为 None 表示该框架无此字段，落盘填 "N/A"。
# ============================================================================

# 统一列名 -> {框架: 该框架 JSON 里的 key}
# 维度段按 kind 拆分；性能指标段两个 kind 共用。
# 维度优先读 record["_autores_dims"].<key>（由 inject_dims.py / 脚本注入）。

_SHARED_METRIC_FIELD_MAP = {
    # 吞吐
    "Request_Throughput":  {"sglang": "request_throughput", "vllm": "request_throughput"},
    # vllm 无原生 input 侧吞吐；record_to_row 用 total_token_throughput - output_throughput 派生
    "Input_Throughput":    {"sglang": "input_throughput",   "vllm": None},
    "Output_Throughput":   {"sglang": "output_throughput",  "vllm": "output_throughput"},
    "Total_Throughput":    {"sglang": "total_throughput",   "vllm": "total_token_throughput"},
    # TTFT
    "TTFT_Mean(ms)":       {"sglang": "mean_ttft_ms",   "vllm": "mean_ttft_ms"},
    "TTFT_Median(ms)":     {"sglang": "median_ttft_ms", "vllm": "median_ttft_ms"},
    "TTFT_Std(ms)":        {"sglang": "std_ttft_ms",    "vllm": "std_ttft_ms"},
    "TTFT_P90(ms)":        {"sglang": "p90_ttft_ms",    "vllm": "p90_ttft_ms"},
    "TTFT_P95(ms)":        {"sglang": "p95_ttft_ms",    "vllm": "p95_ttft_ms"},
    "TTFT_P99(ms)":        {"sglang": "p99_ttft_ms",    "vllm": "p99_ttft_ms"},
    # TPOT
    "TPOT_Mean(ms)":       {"sglang": "mean_tpot_ms",   "vllm": "mean_tpot_ms"},
    "TPOT_Median(ms)":     {"sglang": "median_tpot_ms", "vllm": "median_tpot_ms"},
    "TPOT_Std(ms)":        {"sglang": "std_tpot_ms",    "vllm": "std_tpot_ms"},
    "TPOT_P90(ms)":        {"sglang": "p90_tpot_ms",    "vllm": "p90_tpot_ms"},
    "TPOT_P95(ms)":        {"sglang": "p95_tpot_ms",    "vllm": "p95_tpot_ms"},
    "TPOT_P99(ms)":        {"sglang": "p99_tpot_ms",    "vllm": "p99_tpot_ms"},
    # ITL
    "ITL_Mean(ms)":        {"sglang": "mean_itl_ms",    "vllm": "mean_itl_ms"},
    "ITL_Median(ms)":      {"sglang": "median_itl_ms",  "vllm": "median_itl_ms"},
    "ITL_Std(ms)":         {"sglang": "std_itl_ms",     "vllm": "std_itl_ms"},
    "ITL_P90(ms)":         {"sglang": "p90_itl_ms",     "vllm": "p90_itl_ms"},
    "ITL_P95(ms)":         {"sglang": "p95_itl_ms",     "vllm": "p95_itl_ms"},
    "ITL_P99(ms)":         {"sglang": "p99_itl_ms",     "vllm": "p99_itl_ms"},
    # E2E（vllm 叫 e2el）
    "E2E_Mean(ms)":        {"sglang": "mean_e2e_latency_ms",   "vllm": "mean_e2el_ms"},
    "E2E_Median(ms)":      {"sglang": "median_e2e_latency_ms", "vllm": "median_e2el_ms"},
    "E2E_Std(ms)":         {"sglang": "std_e2e_latency_ms",    "vllm": "std_e2el_ms"},
    "E2E_P90(ms)":         {"sglang": "p90_e2e_latency_ms",    "vllm": "p90_e2el_ms"},
    "E2E_P95(ms)":         {"sglang": "p95_e2e_latency_ms",    "vllm": "p95_e2el_ms"},
    "E2E_P99(ms)":         {"sglang": "p99_e2e_latency_ms",    "vllm": "p99_e2el_ms"},
    "Completed":           {"sglang": "completed",            "vllm": "completed"},
    "Failed":              {"sglang": None,                   "vllm": "failed_requests"},
    "Total_Input_Tokens":  {"sglang": "total_input_tokens",   "vllm": "total_input_tokens"},
    "Total_Output_Tokens": {"sglang": "total_output_tokens",  "vllm": "total_output_tokens"},
    "KV_Cache_Hit_Rate(%)": {"sglang": "cache_report.cache_hit_rate_pct",
                             "vllm": "kv_cache_hit_rate"},
    # 跨实例共享 KV 池命中率（D28），口径 = 共享/外部池命中 token ÷ 总 prompt token × 100：
    #   sglang bench：脚本注入 cache_report.shared_hit_rate_pct（server=vllm 时）；
    #                 未注入时 record_to_row 用 sglang 原生
    #                 cache_report.storage_cached_tokens / total_prompt_tokens 派生
    #                 （sglang/benchmark/serving.py，storage 只在 L3 后端命中时出现）
    #   vllm bench  ：脚本按 /metrics 的 external_prefix_cache_hits /
    #                 prefix_cache_queries 计数器 delta 注入 kv_shared_hit_rate
    "KV_Shared_Hit_Rate(%)": {"sglang": "cache_report.shared_hit_rate_pct",
                              "vllm": "kv_shared_hit_rate"},
    "SGLang_Spec_Accept_Length": {"sglang": "accept_length",              "vllm": None},
    # vLLM spec 两列的来源是 server 的 /metrics（spec_decode_* 计数器），与 bench
    # 框架无关：bench=vllm 时由 vllm bench serve 原生写入，bench=sglang 时由
    # vllm_sgl_benchs.sh 的 capture_spec_from_vllm_server 抓 delta 后注入同名 key。
    # 所以两侧都映射到同一组 key；server=sglang 时 JSON 里没这些 key，自然落 N/A。
    "vLLM_Spec_Accept_Rate(%)":  {"sglang": "spec_decode_acceptance_rate",
                                  "vllm": "spec_decode_acceptance_rate"},
    "vLLM_Spec_Accept_Length":   {"sglang": "spec_decode_acceptance_length",
                                  "vllm": "spec_decode_acceptance_length"},
}

# 行键维度：原生 JSON key（_autores_dims 优先，见 _dim_from_record）
_TEXT_DIM_FIELD_MAP = {
    "Input_Length":  {"sglang": "random_input_len", "vllm": None},
    "Concurrency":   {"sglang": "max_concurrency",   "vllm": "max_concurrency"},
    "Prefix_Rate":   {"sglang": None, "vllm": None},  # 仅来自 _autores_dims
}

_VLM_DIM_FIELD_MAP = {
    "Input_Length":      {"sglang": "random_input_len", "vllm": None},
    "Concurrency":       {"sglang": "max_concurrency",   "vllm": "max_concurrency"},
    "Image_Count":       {"sglang": None, "vllm": None},
    "Video_Count":       {"sglang": None, "vllm": None},
    "Image_Resolution":  {"sglang": None, "vllm": None},
}

# _autores_dims 内的键名（与 inject_dims.py 对齐）
_AUTORES_DIM_KEYS = {
    "Input_Length": "random_input_len",
    "Concurrency": "max_concurrency",  # 一般不需要注入，原生有
    "Prefix_Rate": "prefix_rate",
    "Image_Count": "image_count",
    "Video_Count": "video_count",
    "Image_Resolution": "image_resolution",
}


def metric_field_map_for(kind: str) -> dict:
    dims = _TEXT_DIM_FIELD_MAP if kind == "text" else _VLM_DIM_FIELD_MAP
    return {**dims, **_SHARED_METRIC_FIELD_MAP}


# 兼容旧名：默认 text
METRIC_FIELD_MAP = metric_field_map_for("text")
CSV_HEADERS = list(METRIC_FIELD_MAP.keys())

NA = "N/A"


def format_num(val):
    """数字最多保留两位小数；非数字原样返回。"""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return round(float(val), 2)
    return val


# 缺失标记：区别于合法的 0 / 0.0（命中率、接受率可能就是 0）
_MISSING = object()


def _dig(record, key):
    """
    从 record 取值，支持点号嵌套 key（如 cache_report.cache_hit_rate_pct）。
    命中返回值；缺失返回 _MISSING（供上层区分"没有该字段"与"值为 0"）。

    显式的 null 也算缺失：sglang bench 打 vllm server 时会写
    `"accept_length": null`（accept_length 只在 backend 含 sglang 时才去
    /server_info 取），键存在但无意义，应落 N/A 而不是空值。
    """
    cur = record
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return _MISSING if cur is None else cur


# ============================================================================
# 2. 启动参数提取规则（§5.4，D17）
#
#    ⚠ 2026-08-04 重写：旧版在这里手写了两段并列的
#    `if framework == "sglang" / elif "vllm"` 分支，外加一份必须手工同步的
#    flag 白名单（_collect_known_flags）。问题有三：
#      1. 默认值表与上游源码脱节，且 ep 语义写错（sglang 记 1、vllm 记 0，
#         两边都是"没开 EP"却被当成有差异，每份报告都会出现假差异）；
#      2. 同一个概念要在两段分支里各写一遍，容易只改一边；
#      3. 白名单与解析分支必须手工保持一致，漏加就会把已支持的 flag
#         误判成 unrecognized。
#
#    现在改为全部由 tools/param_map.py 的配对表驱动：flag 别名、默认值、
#    语义类型（开关 vs 宽度、极性相反、量纲不同）都在那张表里，
#    本文件只负责"按表解析"。新增参数改 param_map.py 一处即可，
#    白名单由 known_flags() 自动派生，不再手工维护。
#
#    配对表的上游基线与校验方式见 param_map.py 顶部说明；
#    升级 vllm/sglang 后请跑 `python tools/verify_param_map.py`。
# ============================================================================

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cmd_lex  # noqa: E402  (剥 bash -c 外壳 / 宽松 JSON，三张解析表共用)
import param_map as pm  # noqa: E402
import param_map_pd as pm_pd  # noqa: E402  (PD 分离解析表，与网页上传同源)
import param_map_kvshare as kvs  # noqa: E402  (跨实例共享 KV 池解析表)
import gpu_count as gc  # noqa: E402
import model_config as mc  # noqa: E402  (config.json → 我们的字段 + DERIVED 参数推导)
from autores.db import schema as db_schema  # noqa: E402


def _iter_flag_tokens(tokens):
    """
    遍历 token 列表，产出 (flag_name, value)。

    支持三种写法：
      --flag value  /  --flag=value  /  --flag（布尔开关，value 为 True）
    布尔开关的判定：下一个 token 以 '-' 开头（或没有下一个）即视为无值。
    注意负数值（如 -1）不算 flag，需放行给上一个 flag 当取值。
    """
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not tok.startswith("-") or _looks_like_negative_number(tok):
            i += 1
            continue
        name, sep, inline = tok.partition("=")
        if sep:
            yield name, inline
            i += 1
            continue
        nxt = tokens[i + 1] if i + 1 < n else None
        if nxt is not None and (not nxt.startswith("-") or _looks_like_negative_number(nxt)):
            yield name, nxt
            i += 2
        else:
            yield name, True
            i += 1


def _looks_like_negative_number(tok):
    """'-1' / '-0.5' 是取值不是 flag；'-tp' 是 flag。"""
    if not tok.startswith("-") or len(tok) < 2:
        return False
    return tok[1].isdigit() or (tok[1] == "." and len(tok) > 2 and tok[2].isdigit())


def _resolve_flag(name, flag_to_key):
    """
    flag 名 → 配对表 key。

    先精确匹配；未命中时按 argparse 前缀缩写规则兜底
    （SGLang 的 --tp 就是 --tp-size 的缩写，官方 cookbook 里用了 400 次，
    但它并非显式 alias，必须靠前缀匹配才能认出来）。
    仅当唯一匹配时才接受，避免歧义缩写误判。
    """
    if name in flag_to_key:
        return flag_to_key[name]
    if not name.startswith("--"):
        return None
    hits = {k for f, k in flag_to_key.items() if f.startswith(name)}
    return hits.pop() if len(hits) == 1 else None


def _coerce(kind, raw):
    """按配对表声明的语义类型把字符串取值转成合适的 Python 类型。"""
    if raw is True:  # 裸开关
        return True
    if kind == pm.K_INT:
        try:
            return int(raw)
        except (TypeError, ValueError):
            return raw
    if kind == pm.K_FLOAT:
        try:
            return float(raw)
        except (TypeError, ValueError):
            return raw
    if kind in (pm.K_BOOL, pm.K_INVERTED, pm.K_SWITCH_WIDTH):
        if isinstance(raw, str) and raw.lower() in ("true", "false"):
            return raw.lower() == "true"
        return raw
    return raw


# 解释器/启动噪声 flag，不算业务参数
NOISE_FLAGS = {"-m", "-c", "-u"}

VLLM_SPEC_FLAG = "--speculative-config"
_merge_json_flag = cmd_lex.merge_json_flag


def extract_launch_params(framework, launch_cmd, model_cfg=None, gpu_type=None):
    """
    从启动命令字符串提取结构化参数（由 param_map.py 配对表驱动），
    再用模型 config.json + 显卡型号把 DERIVED 参数补成实际生效值。

    返回 (params: dict, extra: dict)：
      params  入库顶层字段，key 与 autores/db/schema.py:PARAM_DIMENSIONS 对齐。
              语义是**实际生效值**：命令里写了就用写的，没写就按 vllm/sglang
              上游逻辑推导（见 tools/model_config.py）。
      extra   命令里出现、但未提升为一等列的参数 + 未识别 flag，另加：
                params_explicit  只含命令里真正写了的参数（追溯"用户意图"用）
                param_sources    每个参数的来源 explicit|config|gpu|static
                param_notes      推导说明与精度提示
                model_arch       config.json 归一后的模型结构字段（有传才有）

    model_cfg 为 None（未上传 config.json）时，依赖模型的参数留空，其余照常回填。
    framework 可为 vllm-ascend；参数解析走 vllm 分支，入库 framework 仍存原名。
    """
    pm_fw = "vllm" if framework == "vllm-ascend" else framework
    params = {}
    extra = {}

    if not launch_cmd:
        return params, extra

    # 剥 nohup bash -c "..." 外壳、续行、重定向、环境变量前缀；引号不成对时退化为空格切分
    tokens = cmd_lex.split_cmd(launch_cmd)

    flag_to_key = pm.flags_for(pm_fw)
    unrecognized = []
    raw = {}  # key -> 原始取值
    spec_cfg = {}  # vllm --speculative-config 解析后的 dict

    for name, value in _iter_flag_tokens(tokens):
        if name in NOISE_FLAGS:
            continue
        if pm_fw == "vllm" and _merge_json_flag(spec_cfg, name, VLLM_SPEC_FLAG, value):
            continue
        key = _resolve_flag(name, flag_to_key)
        if key is None:
            unrecognized.append(name if value is True else f"{name} {value}")
            continue
        raw[key] = value

    for key, value in raw.items():
        pair = pm.PARAM_BY_KEY[key]
        params[key] = _coerce(pair["kind"], value)

    # vLLM 投机解码收在一个 JSON 里：method → spec_algorithm，
    # num_speculative_tokens → spec_num_steps / spec_num_draft_tokens（见 param_map.py note）
    if spec_cfg:
        extra["speculative_config"] = spec_cfg
        if spec_cfg.get("method") not in (None, ""):
            params["spec_algorithm"] = str(spec_cfg["method"])
        n_spec = _coerce(pm.K_INT, spec_cfg.get("num_speculative_tokens"))
        if isinstance(n_spec, int) and not isinstance(n_spec, bool):
            params["spec_num_steps"] = n_spec
            params["spec_num_draft_tokens"] = n_spec

    # ── 语义归一（详见 param_map.py 各条 note）────────────────────────
    # EP：sglang 是并行宽度、vllm 是布尔开关，必须归一后才能比较
    if "ep" in params:
        enabled, width = pm.normalize_ep(pm_fw, raw["ep"])
        params.pop("ep")
        params["ep_enabled"] = enabled
        params["ep_width"] = width

    # torch_compile：sglang --enable-torch-compile 是开启；
    # vllm --enforce-eager 是关闭（极性相反）
    if "torch_compile" in params:
        params["torch_compile"] = (pm_fw == "sglang")

    # prefix_caching：sglang --disable-radix-cache 与
    # vllm --no-enable-prefix-caching 都表示关闭；--enable-prefix-caching 表示开启
    if "prefix_caching" in params:
        flags_seen = {n for n, _ in _iter_flag_tokens(tokens)}
        if "--enable-prefix-caching" in flags_seen:
            params["prefix_caching"] = True
        else:
            params["prefix_caching"] = False

    # hicache：两边机制不同（sglang 分层缓存 vs vllm KV 卸载），
    # 只标注"启用了某种 KV 分层/卸载"，具体容量等细节留在 extra
    if "hicache" in params:
        val = params["hicache"]
        params["hicache"] = True
        if val is not True:
            extra["hicache_detail"] = val

    # 跨实例共享 KV 池 / 本机卸载 connector（param_map_kvshare.py）。
    # 这些 flag 由 kvs 解析，不算"未识别"；vllm 的 kv-transfer-config 若是 PD 传输
    # connector，PD 路径（extract_role）也会再剔除一次，口径一致。
    kv_share = kvs.extract_kv_share(framework, launch_cmd)
    if kv_share:
        extra["kv_share"] = kv_share
        if kv_share.get("local_offload") and "hicache" not in params:
            params["hicache"] = True
    kvs_flags = kvs.kvshare_flag_names(pm_fw)
    unrecognized = [u for u in unrecognized
                    if not _is_kv_flag(u.split(" ", 1)[0], kvs_flags)]

    if unrecognized:
        extra["unrecognized"] = unrecognized

    # 命令里真正写了哪些参数——必须在任何默认值回填之前留档，
    # 否则 tp=1 这类回填值会和"命令写了 tp 1"混为一谈。
    explicit_keys = set(params)
    extra["params_explicit"] = dict(params)

    # 回填 tp/pp/dp 静态默认值并计算实际卡数（design.md D-默认值 + 卡数对齐）
    gc.annotate_gpu_count(pm_fw, params, extra)

    # DERIVED 参数补全：模型 config.json + 显卡显存 → 实际生效值
    resolved = mc.resolve(pm_fw, params, explicit_keys=explicit_keys,
                          cfg=model_cfg, gpu_type=gpu_type)
    extra["param_sources"] = resolved["sources"]
    if resolved["notes"]:
        extra["param_notes"] = resolved["notes"]
    if resolved.get("model_arch"):
        extra["model_arch"] = resolved["model_arch"]
    # 元信息列（model_dtype / model_params_b / model_weight_gb）的推导值。
    # 留在 extra 里是推导留档：用户手填值与推导值不一致时，事后能查到两边各是多少。
    # 真正写进 metadata 顶层的生效值由 ingest 层（本文件 main / upload.py）合并。
    if resolved.get("model_meta"):
        extra["model_meta"] = resolved["model_meta"]

    return params, extra


# ============================================================================
# 2b. PD 分离（Prefill-Decode Disaggregation）解析
#     与 autores/server/ingest/launch_params.extract_role / upload._build_pd 同逻辑，
#     同源复用 param_map_pd + gpu_count，保证脚本落盘的 pd 块与网页上传/入库一致。
# ============================================================================

def _is_kv_flag(name, flags):
    """--kv_transfer_config / --kv-transfer-config.kv_role 这类 vllm 写法也算已解析。"""
    norm = "--" + name[2:].replace("_", "-") if name.startswith("--") else name
    return name in flags or norm in flags or norm.split(".", 1)[0] in flags


def _pd_flag_names():
    """PD 专属 flag 名集合（从 unrecognized 里剔除，避免误报"未识别"）。"""
    return set(pm_pd.SGL_PD_FLAGS) | {pm_pd.VLLM_KV_FLAG}


def extract_role(framework, cmd, model_cfg=None, gpu_type=None):
    """
    解析一条 PD 角色（prefill 或 decode）server 命令，返回：
      {role, params, disagg, unrecognized, extra}
    role 为 'prefill'/'decode'/'both'；非 PD 角色命令 role=None（调用方据此报错）。

    prefill 与 decode 跑的是同一个模型，共用同一份 model_cfg。
    """
    role = pm_pd.detect_role(framework, cmd)
    params, extra = extract_launch_params(framework, cmd, model_cfg, gpu_type)
    disagg = pm_pd.extract_disagg(framework, cmd)

    pd_flags = _pd_flag_names()
    unrecognized = []
    for item in extra.pop("unrecognized", []):
        first = item.split(" ", 1)[0]
        if _is_kv_flag(first, pd_flags):
            continue
        unrecognized.append(item)

    return {
        "role": role,
        "params": params,
        "disagg": disagg,
        "unrecognized": unrecognized,
        "extra": extra,
    }


def build_pd(framework, prefill_cmd, decode_cmd, router_cmd="",
             model_cfg=None, gpu_type=None,
             prefill_instances=1, decode_instances=1):
    """
    解析 PD 分离三条命令 → (combined_launch_cmd, pd_meta)。
    pd_meta 结构与 upload._build_pd 完全一致，供 scanner._split_pd 正确入库。

    prefill_instances / decode_instances 为各角色实例台数（默认各 1）；
    prefill_gpu_count / decode_gpu_count / gpu_count 均为实例放大后的合计。
    """
    pf = extract_role(framework, prefill_cmd, model_cfg, gpu_type)
    dc = extract_role(framework, decode_cmd, model_cfg, gpu_type)

    if pf["role"] not in ("prefill", "both"):
        raise SystemExit(
            "[ERR] --prefill-cmd 未检测到 prefill 角色："
            "sglang 需含 --disaggregation-mode prefill，vllm 需 kv_role=kv_producer/kv_both")
    if dc["role"] not in ("decode", "both"):
        raise SystemExit(
            "[ERR] --decode-cmd 未检测到 decode 角色："
            "sglang 需含 --disaggregation-mode decode，vllm 需 kv_role=kv_consumer/kv_both")

    router = pm_pd.parse_router(router_cmd)
    transfer_backend = (pf["disagg"].get("transfer_backend")
                        or dc["disagg"].get("transfer_backend"))
    pf_share = (pf.get("extra") or {}).get("kv_share") or {}
    dc_share = (dc.get("extra") or {}).get("kv_share") or {}
    kv_shared_backend = pf_share.get("backend") or dc_share.get("backend")

    pm_fw = "vllm" if framework == "vllm-ascend" else framework
    pf_gpus, dc_gpus, total_gpus = gc.annotate_pd_gpu_counts(
        pm_fw, pf["params"], dc["params"],
        prefill_instances, decode_instances)

    combined = f"# PREFILL\n{prefill_cmd}\n\n# DECODE\n{decode_cmd}"
    if router_cmd:
        combined += f"\n\n# ROUTER\n{router_cmd}"

    # prefill 与 decode 跑同一个模型，model_arch / model_meta / 推导说明提到 pd_meta
    # 顶层只存一份；param_sources 是逐角色的（两条命令显式写的 flag 不同），留在各角色块里。
    pf_extra, dc_extra = pf.get("extra") or {}, dc.get("extra") or {}
    pd_meta = {
        "transfer_backend": transfer_backend,
        "kv_shared_backend": kv_shared_backend,
        "gpu_count": total_gpus,
        "prefill_gpu_count": pf_gpus,
        "decode_gpu_count": dc_gpus,
        "prefill_instances": prefill_instances,
        "decode_instances": decode_instances,
        "model_arch": pf_extra.get("model_arch"),
        "model_meta": pf_extra.get("model_meta"),
        "param_notes": pf_extra.get("param_notes"),
        "prefill": {
            "params": pf["params"], "launch_cmd": prefill_cmd,
            "disagg": pf["disagg"], "unrecognized": pf["unrecognized"],
            "gpu_count": pf_gpus,
            "params_explicit": pf_extra.get("params_explicit"),
            "param_sources": pf_extra.get("param_sources"),
            "kv_share": pf_extra.get("kv_share"),
        },
        "decode": {
            "params": dc["params"], "launch_cmd": decode_cmd,
            "disagg": dc["disagg"], "unrecognized": dc["unrecognized"],
            "gpu_count": dc_gpus,
            "params_explicit": dc_extra.get("params_explicit"),
            "param_sources": dc_extra.get("param_sources"),
            "kv_share": dc_extra.get("kv_share"),
        },
        "router": {**router, "launch_cmd": router_cmd},
    }
    return combined, pd_meta


def parse_bench_cmd_input_len(bench_cmd):
    """从 --bench-cmd 提取 --random-input-len（vllm 用，JSON 里没有）。返回 int 或 None。"""
    if not bench_cmd:
        return None
    tokens = cmd_lex.split_cmd(bench_cmd)
    # 注意：这里解析的是 bench 命令而非 launch 命令，与 param_map 配对表无关，
    # 因此直接复用 token 遍历，不走 flag_to_key 解析。
    for name, value in _iter_flag_tokens(tokens):
        if name == "--random-input-len" and value is not True:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    return None


# ============================================================================
# 3. bench 输出解析（§5.2）
#    sglang: JSONL（逐行）；vllm: 每次 run 一个 JSON 文件。
# ============================================================================

def load_bench_records(framework, input_dir):
    """
    读取 input_dir 下的 bench 输出，返回原始 record dict 列表。
    sglang: 所有 *.jsonl / *.json 逐行解析（JSONL）。
    vllm:   所有 *.json 各作为一个整体 JSON。
    """
    records = []
    if framework == "sglang":
        patterns = ["*.jsonl", "*.json"]
        for pat in patterns:
            for fp in glob.glob(os.path.join(input_dir, pat)):
                with open(fp, "r", encoding="utf-8") as f:
                    for line_no, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            print(f"[WARN] 跳过无法解析的行: {fp}:{line_no}")
    else:  # vllm
        for fp in glob.glob(os.path.join(input_dir, "*.json")):
            with open(fp, "r", encoding="utf-8") as f:
                try:
                    records.append(json.load(f))
                except json.JSONDecodeError:
                    print(f"[WARN] 跳过无法解析的文件: {fp}")

    return records


def _dim_from_record(record, col, fw_key, fallback_input_len, pm_fw):
    """
    取行键维度值：优先 _autores_dims，再回落原生 JSON key / fallback。
    """
    autores = record.get("_autores_dims")
    if isinstance(autores, dict):
        ak = _AUTORES_DIM_KEYS.get(col)
        if ak and ak in autores and autores[ak] is not None:
            return format_num(autores[ak])
        # 也接受小写列名直接作键
        low = col.lower()
        if low in autores and autores[low] is not None:
            return format_num(autores[low])
    if fw_key is not None:
        val = _dig(record, fw_key)
        if val is not _MISSING:
            return format_num(val)
    if col == "Input_Length" and pm_fw == "vllm":
        return fallback_input_len if fallback_input_len is not None else NA
    return NA


def _sglang_shared_hit_rate(record):
    """
    sglang bench --cache-report：storage_cached_tokens / total_prompt_tokens × 100。
    sglang 只在 L3 命中 > 0 时写 storage_cached_tokens；有逐来源 details
    （device_cached_tokens 非 None）却没有 storage 说明 L3 命中为 0。
    没有 cache_report / 没有 details 时返回 None（落 N/A）。
    """
    cr = record.get("cache_report")
    if not isinstance(cr, dict):
        return None
    total = cr.get("total_prompt_tokens")
    try:
        total = float(total)
    except (TypeError, ValueError):
        return None
    if total <= 0:
        return None
    storage = cr.get("storage_cached_tokens")
    if storage is None:
        if cr.get("device_cached_tokens") is None:
            return None
        storage = 0
    try:
        return round(float(storage) / total * 100.0, 2)
    except (TypeError, ValueError):
        return None


def record_to_row(framework, record, fallback_input_len, kind="text"):
    """把一条 bench record 映射为 CSV 行（统一列名）。"""
    pm_fw = "vllm" if framework == "vllm-ascend" else framework
    field_map = metric_field_map_for(kind)
    dim_cols = set(db_schema.metric_dimension_keys(kind))
    row = {}
    for col, fw_keys in field_map.items():
        key = fw_keys.get(pm_fw)
        if col in dim_cols:
            row[col] = _dim_from_record(record, col, key, fallback_input_len, pm_fw)
            continue
        if key is None:
            row[col] = NA
            continue
        val = _dig(record, key)
        row[col] = format_num(val) if val is not _MISSING else NA

    # vllm 无 input 侧吞吐：total_token_throughput - output_throughput
    if pm_fw == "vllm" and row.get("Input_Throughput") in (NA, None):
        tot = _dig(record, "total_token_throughput")
        out = _dig(record, "output_throughput")
        if tot is not _MISSING and out is not _MISSING:
            try:
                row["Input_Throughput"] = format_num(float(tot) - float(out))
            except (TypeError, ValueError):
                pass

    # vllm 分位常存 percentiles_*_ms 列表（非扁平 p90_*）；扁平缺失时回填
    if pm_fw == "vllm":
        _fill_vllm_percentiles_from_lists(row, record)

    if pm_fw == "sglang" and row.get("KV_Shared_Hit_Rate(%)") in (NA, None):
        shared = _sglang_shared_hit_rate(record)
        if shared is not None:
            row["KV_Shared_Hit_Rate(%)"] = format_num(shared)

    # sglang 失败数：errors → num_prompts-completed → len(output_lens)-completed → N/A
    if pm_fw == "sglang" and row.get("Failed") in (NA, None):
        comp = _dig(record, "completed")
        errs = _dig(record, "errors")
        olens = _dig(record, "output_lens")
        nprompts = _dig(record, "num_prompts")
        failed = None
        if isinstance(errs, list):
            failed = sum(1 for e in errs if e)
        elif nprompts is not _MISSING and comp is not _MISSING:
            try:
                failed = int(nprompts) - int(comp)
            except (TypeError, ValueError):
                failed = None
        elif isinstance(olens, list) and comp is not _MISSING:
            try:
                failed = len(olens) - int(comp)
            except (TypeError, ValueError):
                failed = None
        if failed is not None:
            row["Failed"] = format_num(failed)

    return row


def _fill_vllm_percentiles_from_lists(row: dict, record: dict) -> None:
    """从 percentiles_{ttft,tpot,itl,e2el}_ms 列表回填 P90/P95/P99 列。"""
    metric_to_prefix = {
        "ttft": "TTFT",
        "tpot": "TPOT",
        "itl": "ITL",
        "e2el": "E2E",
    }
    for metric, prefix in metric_to_prefix.items():
        plist = _dig(record, f"percentiles_{metric}_ms")
        if not isinstance(plist, list):
            continue
        for item in plist:
            p_val = None
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                p_val = (item[0], item[1])
            elif isinstance(item, dict):
                p = item.get("percentile", item.get("p"))
                v = item.get("value", item.get("val"))
                if p is not None and v is not None:
                    p_val = (p, v)
            if p_val is None:
                continue
            try:
                p_int = int(float(p_val[0]))
            except (TypeError, ValueError):
                continue
            col = f"{prefix}_P{p_int}(ms)"
            if col in row and row[col] in (NA, None):
                row[col] = format_num(p_val[1])


def build_rows(framework, records, fallback_input_len, kind="text"):
    rows = [record_to_row(framework, r, fallback_input_len, kind) for r in records]
    dim_cols = list(db_schema.metric_dimension_keys(kind))

    def sort_key(item):
        parts = []
        for col in dim_cols:
            v = item.get(col)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                parts.append((0, float(v), ""))
            elif v is None or v == NA:
                parts.append((2, 0, ""))
            else:
                parts.append((1, 0, str(v)))
        return tuple(parts)

    rows.sort(key=sort_key)
    return rows


# ============================================================================
# 4. 落盘（§5.1、§5.3）
# ============================================================================

def write_outputs(out_dir, rows, metadata, kind="text", model_cfg=None):
    """
    落盘 result.csv + metadata.json（+ 有 config 时的 model_config.json）。

    model_config.json 存的是**原封不动的模型 config.json**：推导规则会随
    vllm/sglang 版本变，留下原文才能日后按新规则重算，只存推导结果就废了。
    Scanner 重扫同一目录时会读它，保证目录流与上传流得到同一份 params。
    """
    os.makedirs(out_dir, exist_ok=True)
    headers = list(metric_field_map_for(kind).keys())

    csv_path = os.path.join(out_dir, "result.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    if model_cfg is not None:
        with open(os.path.join(out_dir, mc.RUN_DIR_FILENAME), "w", encoding="utf-8") as f:
            json.dump(model_cfg, f, ensure_ascii=False, indent=2)

    return csv_path, meta_path


def _cli_flag(field: str) -> str:
    """DB/metadata 字段名 → argparse CLI 名（--model_version → --model-version）。"""
    return f"--{field.replace('_', '-')}"


def _collect_metadata_from_args(args) -> dict:
    """
    从 argparse 结果收集 metadata 顶层字段。
    键集合与 schema.METADATA_DIRECT_FIELDS 一致，供 build_metadata / 校验复用。
    """
    meta = {}
    for field in db_schema.METADATA_DIRECT_FIELDS:
        if field == "bench_flush_cache":
            meta[field] = args.bench_flush_cache == "true"
        else:
            meta[field] = getattr(args, field)
    return meta


def build_metadata(meta: dict, params: dict, extra: dict,
                   bench_cmd: str = "", pd: dict | None = None,
                   router: dict | None = None) -> dict:
    """
    组织 metadata.json（§5.3）。
    顶层键仅含 schema.METADATA_DIRECT_FIELDS + 派生块 params/extra/gpu_count。
    bench_cmd 非 DB 列，若提供则写入 extra 供追溯。
    PD 分离（deployment_mode=pd_disagg）额外写 pd 块 + prefill/decode 卡数，
    结构与 persist.build_metadata 一致，供 scanner._split_pd 入库。
    """
    if bench_cmd:
        extra = dict(extra)
        extra["bench_cmd"] = bench_cmd
    out = {k: meta[k] for k in db_schema.METADATA_DIRECT_FIELDS}
    out["params"] = params
    out["extra"] = extra
    out["gpu_count"] = extra.get("gpu_count")
    out["kv_shared_backend"] = (extra.get("kv_share") or {}).get("backend")
    if meta.get("deployment_mode") == "pd_disagg" and pd is not None:
        out["pd"] = pd
        out["instances"] = None
        out["gpu_count"] = pd.get("gpu_count", out["gpu_count"])
        out["prefill_gpu_count"] = pd.get("prefill_gpu_count")
        out["decode_gpu_count"] = pd.get("decode_gpu_count")
        out["prefill_instances"] = pd.get("prefill_instances")
        out["decode_instances"] = pd.get("decode_instances")
        out["kv_shared_backend"] = pd.get("kv_shared_backend")
    elif router:
        out["router"] = router
    return out


def resolve_instances(instances, router: dict | None) -> tuple[int, list[str]]:
    """
    单机/分布式实例数：显式给了用给的；没给（None）且 router 有 N 个 --worker-urls 就取 N；
    都没有为 1。显式值与 worker-urls 个数不一致时返回告警（以显式值为准）。
    与 autores/server/ingest/upload.py 共用本函数，保证两条入库路径口径一致。
    """
    notes: list[str] = []
    workers = pm_pd.router_worker_count(router)
    if instances is None:
        if workers:
            notes.append(f"实例数未填写，按 router --worker-urls 个数取 {workers}")
            return workers, notes
        return 1, notes
    n = int(instances)
    if n < 1:
        raise ValueError(f"实例数必须是 ≥1 的整数，收到: {instances}")
    if workers and workers != n:
        notes.append(f"实例数={n} 与 router --worker-urls 个数 {workers} 不一致，以填写值为准")
    return n, notes


def parse_args():
    p = argparse.ArgumentParser(
        description="性能测试结果落盘脚本：整理 bench 输出为 result.csv + metadata.json。"
                    "metadata 字段与 autores/db/schema.py METADATA_DIRECT_FIELDS 对齐。"
    )
    # ── 落盘路径（非 DB 列，脚本运行参数）──
    p.add_argument("--input-dir", required=True,
                   help="bench 原始输出目录（sglang / vllm 均为 *.json）")
    p.add_argument("--nas-dir", required=True,
                   help="NAS 挂载根路径，脚本在其下创建时间戳目录")
    p.add_argument("--timestamp", default="",
                   help="可选，指定时间戳目录名（默认用当前时刻 YYYYMMDD_HHMMSS）")
    p.add_argument("--bench-cmd", default="",
                   help="（非 DB 列）vllm bench 完整命令，用于补 JSON 里没有的 Input_Length；"
                        "写入 extra.bench_cmd 供追溯")
    # ── PD 分离命令（非单独 DB 列，合并进 launch_cmd 并拆到 prefill_/decode_ 列）──
    p.add_argument("--prefill-cmd", default="",
                   help="（PD 分离必填）prefill 实例启动命令；需含角色标识"
                        "（sglang --disaggregation-mode prefill / vllm kv_role=kv_producer）")
    p.add_argument("--decode-cmd", default="",
                   help="（PD 分离必填）decode 实例启动命令；需含角色标识"
                        "（sglang --disaggregation-mode decode / vllm kv_role=kv_consumer）")
    p.add_argument("--router-cmd", default="",
                   help="（PD 分离 / 多实例可选）router/proxy 启动命令，"
                        "解析 --policy/--prefill-policy/--decode-policy/--worker-urls")
    p.add_argument("--prefill-instances", type=int, default=1,
                   help="（PD 分离可选）prefill 实例台数，默认 1；"
                        "总卡数 = prefill 单实例卡数 × 台数 + decode 单实例卡数 × 台数")
    p.add_argument("--decode-instances", type=int, default=1,
                   help="（PD 分离可选）decode 实例台数，默认 1")
    p.add_argument("--model-config", default="",
                   help="（非 DB 列，强烈建议）模型目录下的 config.json 路径。"
                        "vllm/sglang 的 context_length / dtype / quantization / "
                        "max-num-batched-tokens 等默认值都是从它推导的，"
                        "不给则这些列留空。落盘时会拷一份到 model_config.json")

    # ── metadata 直接列（与 test_runs / METADATA_DIRECT_FIELDS 一一对应）──
    for field in db_schema.METADATA_DIRECT_FIELDS:
        flag = _cli_flag(field)
        if field == "model_params_b":
            p.add_argument(flag, type=float, default=None,
                           help="参数量，单位 B（7B 模型填 7.62 或 7）→ test_runs.model_params_b；"
                                "不填则由 --model-config 推导，仅在没有 config 时必填")
        elif field == "model_weight_gb":
            p.add_argument(flag, type=float, default=None,
                           help="权重实际占用，单位 GiB → test_runs.model_weight_gb；"
                                "不填则由 --model-config 推导")
        elif field == "model_dtype":
            p.add_argument(flag, default=None,
                           choices=list(db_schema.MODEL_DTYPE_CHOICES),
                           help="权重精度 → test_runs.model_dtype；"
                                "不填则由 --model-config 推导（量化块优先）")
        elif field == "framework":
            p.add_argument(flag, required=True, choices=list(db_schema.FRAMEWORK_CHOICES),
                           help="server（推理服务）框架 → test_runs.framework")
        elif field == "bench_framework":
            p.add_argument(flag, required=True, choices=list(db_schema.FRAMEWORK_CHOICES),
                           help="压测工具框架 → test_runs.bench_framework（必填，禁止默认等于 framework）")
        elif field == "bench_flush_cache":
            p.add_argument(flag, required=True, choices=["true", "false"],
                           help="压测前是否清 KV 缓存 → test_runs.bench_flush_cache")
        elif field == "deployment_mode":
            p.add_argument(flag, default=db_schema.METADATA_OPTIONAL_DEFAULTS[field],
                           choices=list(db_schema.DEPLOYMENT_MODES),
                           help="部署模式 → test_runs.deployment_mode")
        elif field == "instances":
            p.add_argument(flag, type=int, default=None,
                           help="（单机/分布式可选）实例台数：router 后面挂了几个相同实例"
                                "（多实例集群 / Mooncake 共享 KV 池）→ test_runs.instances。"
                                "不填时按 --router-cmd 的 --worker-urls 个数推，再没有则为 1；"
                                "总卡数 = 单实例卡数 × 实例数")
        elif field == "benchmark_kind":
            p.add_argument(flag, default=db_schema.DEFAULT_BENCH_KIND,
                           choices=list(db_schema.BENCH_KIND_CHOICES),
                           help="压测类型 text|vlm → metadata.benchmark_kind（路由入库表）")
        elif field == "launch_cmd":
            # colocated 必填、pd_disagg 由 prefill/decode 合成；统一改为可选，main 里按模式校验
            p.add_argument(flag, default="",
                           help="server 启动命令原文（colocated 必填）→ test_runs.launch_cmd；"
                                "PD 分离改用 --prefill-cmd/--decode-cmd 自动合成")
        elif field in db_schema.METADATA_OPTIONAL_DEFAULTS:
            default = db_schema.METADATA_OPTIONAL_DEFAULTS[field]
            p.add_argument(flag, default=default,
                           help=f"→ test_runs.{field}（可选，默认 {default!r}）")
        elif field in db_schema.METADATA_REQUIRED:
            help_map = {
                "framework_version": "server 框架版本 → test_runs.framework_version",
                "gpu_type": "显卡型号 → test_runs.gpu_type",
                "model": "模型名 → test_runs.model",
                "launch_cmd": "server 启动命令原文 → test_runs.launch_cmd",
            }
            p.add_argument(flag, required=True, help=help_map.get(field, f"→ test_runs.{field}"))
    return p.parse_args()


def main():
    args = parse_args()
    meta = _collect_metadata_from_args(args)
    bench_framework = meta["bench_framework"]
    bench_flush_cache = meta["bench_flush_cache"]
    deployment = meta.get("deployment_mode", "colocated")
    try:
        kind = db_schema.resolve_kind(meta.get("benchmark_kind")).name
    except ValueError as e:
        raise SystemExit(f"[ERR] {e}") from e
    meta["benchmark_kind"] = kind

    # 按部署模式校验命令参数（colocated 需 launch_cmd；pd_disagg 需 prefill+decode）
    if deployment == "pd_disagg":
        if not args.prefill_cmd or not args.decode_cmd:
            raise SystemExit(
                "[ERR] --deployment-mode pd_disagg 需同时提供 --prefill-cmd 与 --decode-cmd")
        if args.prefill_instances < 1 or args.decode_instances < 1:
            raise SystemExit(
                "[ERR] --prefill-instances / --decode-instances 必须是 ≥1 的整数")
    elif not meta["launch_cmd"]:
        raise SystemExit("[ERR] colocated 模式需提供 --launch-cmd")

    # 时间戳目录（唯一标识）
    ts = args.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    if not re.match(r"^\d{8}_\d{6}$", ts):
        raise SystemExit(f"[ERR] 时间戳格式非法（需 YYYYMMDD_HHMMSS）: {ts}")
    out_dir = os.path.join(args.nas_dir, ts)
    if os.path.exists(out_dir):
        raise SystemExit(f"[ERR] 目标目录已存在，避免覆盖: {out_dir}")

    # 解析 bench 输出（按 bench 框架，因为 JSON 结构由压测工具决定）
    records = load_bench_records(bench_framework, args.input_dir)
    if not records:
        raise SystemExit(
            f"[ERR] 在 {args.input_dir} 未找到有效 bench 结果，请检查 --bench-framework 与路径")

    fallback_input_len = parse_bench_cmd_input_len(args.bench_cmd)
    if bench_framework in ("vllm", "vllm-ascend") and fallback_input_len is None:
        # 有 _autores_dims.random_input_len 时仍可补齐；此处仅告警
        has_autores = any(
            isinstance(r.get("_autores_dims"), dict)
            and r["_autores_dims"].get("random_input_len") is not None
            for r in records
        )
        if not has_autores:
            print("⚠️  vllm bench 场景未能从 --bench-cmd / _autores_dims 解析出 "
                  "random_input_len，Input_Length 将填 N/A")

    rows = build_rows(bench_framework, records, fallback_input_len, kind)

    # 模型 config.json：DERIVED 参数（context_length / dtype / 批量默认值…）的推导输入
    model_cfg = None
    if args.model_config:
        try:
            with open(args.model_config, "rb") as f:
                model_cfg = mc.load_config(f.read())
        except OSError as e:
            raise SystemExit(f"[ERR] 读取 --model-config 失败: {args.model_config}: {e}") from e
        except mc.ModelConfigError as e:
            raise SystemExit(f"[ERR] {e}") from e
    else:
        print("⚠️  未传 --model-config：context_length / dtype / quantization 以及 "
              "model_dtype / model_weight_gb 等由模型 config 推导的列将留空")

    # 提取启动参数（按 server 框架，因为 launch_cmd 是服务端启动命令）
    pd_meta = None
    router = None
    if deployment == "pd_disagg":
        combined, pd_meta = build_pd(
            meta["framework"], args.prefill_cmd, args.decode_cmd, args.router_cmd,
            model_cfg, meta["gpu_type"],
            args.prefill_instances, args.decode_instances)
        meta["launch_cmd"] = combined
        params = {}
        extra = {
            "gpu_count": pd_meta["gpu_count"],
            "prefill_gpu_count": pd_meta["prefill_gpu_count"],
            "decode_gpu_count": pd_meta["decode_gpu_count"],
            "prefill_instances": pd_meta["prefill_instances"],
            "decode_instances": pd_meta["decode_instances"],
        }
        for key in ("model_arch", "param_notes"):
            if pd_meta.get(key):
                extra[key] = pd_meta[key]
    else:
        params, extra = extract_launch_params(
            meta["framework"], meta["launch_cmd"], model_cfg, meta["gpu_type"])
        if args.router_cmd:
            router = {**pm_pd.parse_router(args.router_cmd), "launch_cmd": args.router_cmd}
        try:
            instances, inst_notes = resolve_instances(meta.get("instances"), router)
        except ValueError as e:
            raise SystemExit(f"[ERR] --instances: {e}") from e
        meta["instances"] = instances
        gc.apply_instances(extra, instances)
        if inst_notes:
            extra["param_notes"] = list(extra.get("param_notes") or []) + inst_notes

    # 模型元信息列：命令行填了就用填的，没填用 config 推的；两者不符时告警
    meta_notes = mc.merge_model_meta(
        meta, (pd_meta or {}).get("model_meta") or extra.get("model_meta"))
    if meta_notes:
        extra = dict(extra)
        extra["param_notes"] = list(extra.get("param_notes") or []) + meta_notes

    # 参数量是唯一"必须有值"的元信息列（分组对比的主轴）。推不出来只有两种原因：
    # 没给 --model-config，或 config 缺核心形状字段——两者都得回退到手填。
    if meta.get("model_params_b") is None:
        sys.exit("[ERR] 无法确定模型参数量：未给 --model-config 或 config 缺核心形状字段"
                 "（num_hidden_layers / hidden_size / vocab_size），请显式指定 --model-params-b")

    metadata = build_metadata(meta, params, extra, bench_cmd=args.bench_cmd, pd=pd_meta,
                              router=router)
    csv_path, meta_path = write_outputs(out_dir, rows, metadata, kind, model_cfg)

    print(f"[OK] 落盘完成：{len(rows)} 条指标记录")
    print(f"[目录] {out_dir}")
    print(f"       - {os.path.basename(csv_path)}")
    print(f"       - {os.path.basename(meta_path)}")
    print(f"[bench] kind={kind} server={meta['framework']} bench={bench_framework} "
          f"flush_cache={bench_flush_cache} deployment={deployment}")
    if deployment == "pd_disagg" and pd_meta is not None:
        pf_p, dc_p = pd_meta["prefill"]["params"], pd_meta["decode"]["params"]
        print(f"[PD] transfer_backend={pd_meta['transfer_backend']}  "
              f"kv_shared_backend={pd_meta.get('kv_shared_backend') or '无'}  "
              f"gpu={pd_meta['gpu_count']}"
              f"(prefill {pd_meta['prefill_gpu_count']}卡/{pd_meta['prefill_instances']}台"
              f"+decode {pd_meta['decode_gpu_count']}卡/{pd_meta['decode_instances']}台)")
        print("[prefill] " + "  ".join(f"{k}={pf_p[k]}" for k in sorted(pf_p)))
        print("[decode]  " + "  ".join(f"{k}={dc_p[k]}" for k in sorted(dc_p)))
    else:
        share = extra.get("kv_share") or {}
        print(f"[部署] 实例数={meta.get('instances')} "
              f"单实例{extra.get('instance_gpu_count')}卡 总{extra.get('gpu_count')}卡  "
              f"共享KV={share.get('backend') or '无'}"
              + (f"({share.get('connector_raw')})" if share.get("connector_raw") else "")
              + (f"  router_policy={router.get('policy')}" if router and router.get("policy") else ""))
        if params:
            src = extra.get("param_sources", {})
            print("[参数] " + "  ".join(
                f"{k}={params[k]}({src.get(k, '?')})" for k in sorted(params)))
        if extra.get("unrecognized"):
            print(f"[未识别] {' '.join(extra['unrecognized'])}")
    arch = extra.get("model_arch") or {}
    if arch:
        print(f"[模型] {arch.get('arch')} layers={arch.get('num_layers')} "
              f"kv_heads={arch.get('num_kv_heads')} head_dim={arch.get('head_dim')} "
              f"kv/token={arch.get('kv_bytes_per_token')}B")
    print(f"[元信息] params={meta.get('model_params_b')}B "
          f"weight={meta.get('model_weight_gb')}GiB dtype={meta.get('model_dtype')}")
    for note in extra.get("param_notes", []):
        print(f"[推导] {note}")


if __name__ == "__main__":
    main()
