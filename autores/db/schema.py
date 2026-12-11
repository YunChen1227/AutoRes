"""
SQLite 表结构定义与共享常量（design.md §6）。

两套 bench kind，表列结构相同，metric 行键不同：
  text → test_runs      行键 Input_Length / Concurrency / Prefix_Rate
  vlm  → vlm_test_runs  行键 Input_Length / Concurrency / Image_Count /
                           Video_Count / Image_Resolution

一次测试 = 一行（run 级维度为表列；场景维度在 metrics JSON 数组里）。
  run_id            : TEXT PRIMARY KEY（= timestamp 目录名，天然唯一/幂等）
  run_timestamp     : TEXT（ISO 8601）
  model / model_version / framework / framework_version / gpu_type / launch_cmd : TEXT
  model_params_b    : REAL（参数量，单位 B = 10^9；7B 模型记 7.62）
  model_weight_gb   : REAL（权重实际占用，单位 GiB；7B bf16 约 14.2）
  model_dtype       : TEXT（权重精度，见 MODEL_DTYPE_CHOICES）
  deployment_mode   : TEXT（'colocated' = 单机/分布式；'pd_disagg' = PD 分离，D22）
  <param>           : 单机/分布式的结构化启动参数（独立列，D18）
  prefill_<param>   : PD 分离时 prefill 实例的同名参数（非 PD 记录为 NULL）
  decode_<param>    : PD 分离时 decode 实例的同名参数（非 PD 记录为 NULL）
  pd_transfer_backend             : PD 专属（KV 传输后端）
  router_*          : 路由策略（PD 的 prefill/decode 策略；多实例集群也用 router_policy）
  instances         : 单机/分布式的实例台数（router 后挂 N 个相同实例，默认 1；PD 为 NULL，
                      用 prefill_instances / decode_instances）
  kv_shared_backend : 跨实例共享 KV 池后端（mooncake / lmcache / hf3fs / ...），无则 NULL；
                      单机/分布式与 PD 都可能有（param_map_kvshare.py，D28）
  extra             : TEXT（JSON，框架专属细节 + 未识别参数 + PD 原文/长尾字段）
  metrics           : TEXT（JSON 数组，每个场景行键组合一条）
  created_at        : TEXT（ISO 8601）

  单行存储约定（D22，用户确认）：
    - 单机/分布式记录：<param> 有值，prefill_/decode_/pd_ 全部 NULL；
      instances 有值；多实例集群给了 router 命令时 router_policy 有值（D28 放宽）。
    - PD 分离记录：<param> 全部 NULL，prefill_/decode_ 有值，router_/pd_transfer_backend 有值。
    - kv_shared_backend 两种模式都可能有值。
    这样"不再为 PD 单独维护一套表结构"，靠 deployment_mode 区分即可。

ingest_log 表：已入库目录台账。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

# ── 元信息维度（表直接列）──
META_DIMENSIONS = [
    "model",
    "model_version",
    "model_params_b",
    "model_weight_gb",
    "model_dtype",
    "framework",
    "framework_version",
    "gpu_type",
]

# 权重精度可选值。三处必须同步：
#   tools/model_config.py:MODEL_DTYPE_BYTES  各取值的位宽（推导 model_weight_gb 用）
#   tools/model_config.py:derive_model_dtype 从 config.json 推出该取值
# tools/ 不 import 本模块（那边要能脱离 autores 包单独跑），故是约定而非引用。
MODEL_DTYPE_CHOICES: tuple[str, ...] = ("bf16", "fp16", "fp8", "int8", "int4", "fp4")

# ── 结构化启动参数维度（同样是直接列；文档/接口上仍归为 params）──
#
# 与 tools/param_map.py 的配对表一一对应（D17）。(名字, SQL 类型, 是否布尔) 三元组，
# 由此同时派生 PARAM_DIMENSIONS / BOOL_PARAMS / DDL 列定义，避免三处手工同步。
#
# 注意几个"看起来能比、实际不能比"的列（详见 param_map.py 各条 note）：
#   mem_fraction / max_running_requests / chunked_prefill_size / ep_enabled 等。
_PARAM_SPECS = [
    # 并行度
    ("tp", "INTEGER", False),
    ("pp", "INTEGER", False),
    ("dp", "INTEGER", False),
    ("dcp", "INTEGER", False),
    ("ep_enabled", "INTEGER", True),
    ("ep_width", "INTEGER", False),
    # 显存 / KV
    ("mem_fraction", "REAL", False),
    ("kv_cache_dtype", "TEXT", False),
    ("page_size", "INTEGER", False),
    ("prefix_caching", "INTEGER", True),
    # 调度
    ("max_running_requests", "INTEGER", False),
    ("chunked_prefill_size", "INTEGER", False),
    ("context_length", "INTEGER", False),
    # 模型 / 量化
    ("dtype", "TEXT", False),
    ("quantization", "TEXT", False),
    ("trust_remote_code", "INTEGER", True),
    ("served_model_name", "TEXT", False),
    # 编译
    ("torch_compile", "INTEGER", True),
    # 后端（sglang 专属，vllm 无等价 CLI flag）
    ("attention_backend", "TEXT", False),
    ("moe_a2a_backend", "TEXT", False),
    ("dp_attention", "INTEGER", True),
    # 投机解码
    ("spec_algorithm", "TEXT", False),
    ("spec_num_steps", "INTEGER", False),
    ("spec_eagle_topk", "INTEGER", False),
    ("spec_num_draft_tokens", "INTEGER", False),
    # KV 分层 / 卸载（两边机制不同，仅粗略近似）
    ("hicache", "INTEGER", True),
]

PARAM_DIMENSIONS = [name for name, _t, _b in _PARAM_SPECS]
_PARAM_SQL_TYPE = {name: t for name, t, _b in _PARAM_SPECS}
_BASE_BOOL = {name for name, _t, b in _PARAM_SPECS if b}

# ── bench（压测）相关 run 级维度 ──
#
# 与 launch 参数不同：这些描述的是"压测本身"，会影响结果、必须作为对比轴区分。
#   bench_framework   : 压测工具框架（sglang / vllm）。可与 server 侧 framework 不同
#                       （sglang bench 能打 vllm server，反之亦然，共 4 种组合）。
#   bench_flush_cache : 压测前是否清空 server KV 缓存（bool）。
#                       flush=冷启动无前缀命中；不 flush=复用缓存，两者结果差异大。
# prefix_rate 已下沉为 metric 行键（仅 text kind），不再是表列。
_BENCH_SPECS = [
    ("bench_framework", "TEXT", False),
    ("bench_flush_cache", "INTEGER", True),
]
BENCH_DIMENSIONS = [name for name, _t, _b in _BENCH_SPECS]
_BENCH_SQL_TYPE = {name: t for name, t, _b in _BENCH_SPECS}
_BENCH_BOOL = {name for name, _t, b in _BENCH_SPECS if b}

# ── PD 分离（D22）──
DEPLOYMENT_MODES = ("colocated", "pd_disagg")
PD_ROLES = ("prefill", "decode")

# prefill_/decode_ 前缀维度（列存在、可存储/展示；暂不进 Agent 对比枚举，见 ALL_DIMENSIONS）
PREFILL_DIMENSIONS = [f"prefill_{n}" for n in PARAM_DIMENSIONS]
DECODE_DIMENSIONS = [f"decode_{n}" for n in PARAM_DIMENSIONS]

# PD 专属独立列（非参数配对，单独定义）
_PD_META_COLUMNS = [
    ("gpu_count", "INTEGER"),
    ("prefill_gpu_count", "INTEGER"),
    ("decode_gpu_count", "INTEGER"),
    ("prefill_instances", "INTEGER"),
    ("decode_instances", "INTEGER"),
    ("pd_transfer_backend", "TEXT"),
    ("router_policy", "TEXT"),
    ("router_prefill_policy", "TEXT"),
    ("router_decode_policy", "TEXT"),
    # 多实例集群 / 共享 KV 池（D28）
    ("instances", "INTEGER"),
    ("kv_shared_backend", "TEXT"),
]
PD_META_DIMENSIONS = [name for name, _t in _PD_META_COLUMNS]

# 部署规模 / 共享缓存维度：可作为 Agent 对比轴与筛选条件（D28）
DEPLOY_DIMENSIONS = ["instances", "kv_shared_backend", "router_policy"]

# 布尔型参数（SQLite 存 0/1，读出还原 bool）——含前缀版本，便于两处判定复用
BOOL_PARAMS = set(_BASE_BOOL)
for _role in PD_ROLES:
    for _n in _BASE_BOOL:
        BOOL_PARAMS.add(f"{_role}_{_n}")


def _base_dim(dim: str) -> str:
    """去掉 prefill_/decode_ 前缀，得到基础参数名（用于查类型/是否布尔）。"""
    for role in PD_ROLES:
        pfx = f"{role}_"
        if dim.startswith(pfx):
            return dim[len(pfx):]
    return dim


def is_bool_dim(dim: str) -> bool:
    base = _base_dim(dim)
    return base in _BASE_BOOL or base in _BENCH_BOOL


# Agent 可用于对比/筛选的 run 级维度（design.md §7.2 list_dimension_values 枚举）。
# 行键（metric 维度）不在此列表——只能进 metric_filters，不能做 compare_on。
ALL_DIMENSIONS = (META_DIMENSIONS + PARAM_DIMENSIONS
                  + ["deployment_mode"] + DEPLOY_DIMENSIONS + BENCH_DIMENSIONS)

# 硬必填的 metric 行键（两个 kind 共用）；其余行键缺列填 N/A。
REQUIRED_METRIC_DIMENSION_KEYS = ("Input_Length", "Concurrency")

# 兼容旧代码：默认按 text kind 的行键；新代码请用 metric_dimension_keys(kind)。
METRIC_DIMENSION_KEYS = ["Input_Length", "Concurrency", "Prefix_Rate"]


# ── BenchKind 注册表 ──

@dataclass(frozen=True)
class BenchKind:
    """一种压测类型：独立表 + 独立 metric 行键。"""
    name: str
    table: str
    metric_dimension_keys: tuple[str, ...]


BENCH_KINDS: dict[str, BenchKind] = {
    "text": BenchKind(
        name="text",
        table="test_runs",
        metric_dimension_keys=("Input_Length", "Concurrency", "Prefix_Rate"),
    ),
    "vlm": BenchKind(
        name="vlm",
        table="vlm_test_runs",
        metric_dimension_keys=(
            "Input_Length", "Concurrency",
            "Image_Count", "Video_Count", "Image_Resolution",
        ),
    ),
}

DEFAULT_BENCH_KIND = "text"
BENCH_KIND_CHOICES: tuple[str, ...] = tuple(BENCH_KINDS.keys())


def resolve_kind(kind: str | None) -> BenchKind:
    """校验并返回 BenchKind；None / 空串 → text。"""
    name = (kind or DEFAULT_BENCH_KIND).strip().lower()
    if name not in BENCH_KINDS:
        raise ValueError(
            f"未知 benchmark_kind: {kind!r}；可选: {list(BENCH_KINDS)}")
    return BENCH_KINDS[name]


def table_for(kind: str | None = None) -> str:
    return resolve_kind(kind).table


def metric_dimension_keys(kind: str | None = None) -> tuple[str, ...]:
    """CSV / 表头用的规范列名（Pascal_Case）。"""
    return resolve_kind(kind).metric_dimension_keys


def metric_dims(kind: str | None = None) -> tuple[str, ...]:
    """metrics JSON 里的小写键名。"""
    return tuple(k.lower() for k in metric_dimension_keys(kind))


# ── metadata.json 顶层字段 ↔ 表直接列（to_csv / upload / parser 共用）──
#
# 仅列「用户/脚本提供、入库为直接列」的键；params/extra/metrics 等
# 由 launch_cmd 解析或 bench 输出派生，不在此清单。
# CLI 名 = 字段名把 _ 换成 -（argparse 惯例），如 model_version → --model-version。
# benchmark_kind 写入 metadata.json，但不作为表列（由 Scanner 路由到哪张表）。
METADATA_DIRECT_FIELDS: tuple[str, ...] = (
    "model",
    "model_version",       # DB NOT NULL，但允许空串；upload 不要求用户填写
    "model_params_b",      # 参数量，单位 B（10^9）；由 config.json 推导，可手工覆盖
                           # （推不出来时才要求手填，见 model_config.merge_model_meta）
    "model_weight_gb",     # 权重实际占用，单位 GiB；由 config.json 推导，可手工覆盖
    "model_dtype",         # 权重精度（MODEL_DTYPE_CHOICES）；由 config.json 推导，可手工覆盖
    "framework",           # server（推理服务）框架
    "framework_version",
    "gpu_type",
    "launch_cmd",
    "deployment_mode",     # 默认 colocated
    "instances",           # 单机/分布式实例台数，默认 1（PD 用 prefill/decode_instances）
    "bench_framework",
    "bench_flush_cache",
    "benchmark_kind",      # text | vlm；路由到哪张表，非表列
)

# to_csv.py / 上传入库时用户必须提供的 metadata 字段（model_version 可缺省为空串）
# Scanner 读老 NAS 目录时不强制 bench_*（缺了入库为 NULL）。
METADATA_REQUIRED: frozenset[str] = frozenset({
    "model",
    "framework",
    "framework_version",
    "gpu_type",
    "launch_cmd",
    "bench_framework",
    "bench_flush_cache",
})

# to_csv.py 可选 metadata 字段 → 默认值
METADATA_OPTIONAL_DEFAULTS: dict[str, object] = {
    "model_version": "",
    "deployment_mode": "colocated",
    "instances": 1,
    "benchmark_kind": DEFAULT_BENCH_KIND,
}

# server / bench 框架 CLI 可选值（与 launch_params.supported_frameworks 对齐）
FRAMEWORK_CHOICES: tuple[str, ...] = ("sglang", "vllm", "vllm-ascend")


# ── 表列清单（DDL 与迁移共用同一份定义；两张表列结构完全相同）──
def _test_runs_columns() -> list[tuple[str, str]]:
    """返回 [(列名, 完整 SQL 类型定义)]，顺序即建表顺序。"""
    cols: list[tuple[str, str]] = [
        ("run_id", "TEXT PRIMARY KEY"),
        ("run_timestamp", "TEXT NOT NULL"),
        ("model", "TEXT NOT NULL"),
        ("model_version", "TEXT NOT NULL"),
        ("model_params_b", "REAL"),
        ("model_weight_gb", "REAL"),
        ("model_dtype", "TEXT"),
        ("framework", "TEXT NOT NULL"),
        ("framework_version", "TEXT NOT NULL"),
        ("gpu_type", "TEXT NOT NULL"),
        ("launch_cmd", "TEXT NOT NULL"),
        ("deployment_mode", "TEXT NOT NULL DEFAULT 'colocated'"),
    ]
    # bench 维度列（可空：老数据迁移后为 NULL；新数据在 ingest 层强制必填）
    for name in BENCH_DIMENSIONS:
        cols.append((name, _BENCH_SQL_TYPE[name]))
    # 单机/分布式参数列
    for name in PARAM_DIMENSIONS:
        cols.append((name, _PARAM_SQL_TYPE[name]))
    # PD：prefill_/decode_ 前缀列（沿用基础类型，可空）
    for role in PD_ROLES:
        for name in PARAM_DIMENSIONS:
            cols.append((f"{role}_{name}", _PARAM_SQL_TYPE[name]))
    # PD 专属独立列
    cols.extend(_PD_META_COLUMNS)
    # 尾部
    cols.extend([
        ("extra", "TEXT NOT NULL DEFAULT '{}'"),
        ("metrics", "TEXT NOT NULL"),
        ("created_at", "TEXT NOT NULL"),
    ])
    return cols


TEST_RUNS_COLUMNS = _test_runs_columns()
TEST_RUNS_COLUMN_NAMES = [c for c, _ in TEST_RUNS_COLUMNS]

_COLUMN_DEFS = ",\n    ".join(f"{name} {sqltype}" for name, sqltype in TEST_RUNS_COLUMNS)


# ── profile（nsys / torch profile，D29）──
#
# 和 bench 同一套 NAS 目录规则、同一个 ingest_log 台账，但单独一张表：
# 一次 profile 只有一个负载点，没有 metrics 数组；存的是诊断摘要 + findings。
# 不注册进 BENCH_KINDS——QuerySpec / 对比报告 / 饱和度分析都只认 bench 表，profile 混进去会算错。
# 只支持单机/分布式（采样脚本只拉起一个 server），故没有 prefill_/decode_ 列。
PROFILE_KIND = "profile"
PROFILE_TABLE = "profile_runs"
PROFILERS: tuple[str, ...] = ("nsys", "torch")

_PROFILE_SPECS = [
    ("profiler", "TEXT NOT NULL"),
    ("concurrency", "INTEGER"),
    ("input_len", "INTEGER"),
    ("output_len", "INTEGER"),
    ("prompts", "INTEGER"),
    ("profile_steps", "INTEGER"),
    # 诊断摘要（取 report/diagnosis.json 主阶段：decode > steady > full）
    ("main_phase", "TEXT"),
    ("busy_pct", "REAL"),
    ("exposed_comm_pct", "REAL"),
    ("idle_ms_per_gpu", "REAL"),
    ("decode_step_ms", "REAL"),
    ("problem_count", "INTEGER"),
    ("rules_version", "TEXT"),
    ("findings", "TEXT NOT NULL DEFAULT '[]'"),
    ("phases", "TEXT NOT NULL DEFAULT '{}'"),
    ("profile", "TEXT NOT NULL DEFAULT '{}'"),   # metadata.profile 原文（采集选项等）
]
PROFILE_FIELDS = [name for name, _ in _PROFILE_SPECS]
_PROFILE_JSON_FIELDS = ("findings", "phases", "profile")

# list_profiles 可筛选的维度（等值 / IN）
PROFILE_DIMENSIONS = (META_DIMENSIONS + PARAM_DIMENSIONS
                      + ["bench_framework", "profiler", "concurrency", "input_len", "output_len"])

_PROFILE_BASE_COLUMNS = {"run_id", "run_timestamp", "model", "model_version", "model_params_b",
                         "model_weight_gb", "model_dtype", "framework", "framework_version",
                         "gpu_type", "launch_cmd", "deployment_mode", "gpu_count", "instances",
                         "kv_shared_backend", "extra"}


def _profile_runs_columns() -> list[tuple[str, str]]:
    cols = [(c, t) for c, t in TEST_RUNS_COLUMNS
            if c in _PROFILE_BASE_COLUMNS or c in BENCH_DIMENSIONS or c in PARAM_DIMENSIONS]
    cols.extend(_PROFILE_SPECS)
    cols.append(("created_at", "TEXT NOT NULL"))
    return cols


PROFILE_RUNS_COLUMNS = _profile_runs_columns()
_PROFILE_COLUMN_DEFS = ",\n    ".join(f"{name} {sqltype}" for name, sqltype in PROFILE_RUNS_COLUMNS)


def run_table(kind: str | None) -> str:
    """bench kind → 表名，另认 profile（不在 BENCH_KINDS 里）。"""
    if (kind or "").strip().lower() == PROFILE_KIND:
        return PROFILE_TABLE
    return table_for(kind)

# 建表与建索引分开：老库已存在时 CREATE TABLE 会跳过，须先 migrate 补列再建索引。
DDL_TABLES = f"""
CREATE TABLE IF NOT EXISTS test_runs (
    {_COLUMN_DEFS}
);
CREATE TABLE IF NOT EXISTS vlm_test_runs (
    {_COLUMN_DEFS}
);
CREATE TABLE IF NOT EXISTS {PROFILE_TABLE} (
    {_PROFILE_COLUMN_DEFS}
);
CREATE TABLE IF NOT EXISTS ingest_log (
    source_dir  TEXT PRIMARY KEY,
    run_id      TEXT,
    ingested_at TEXT NOT NULL
);
"""

DDL_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_test_runs_dims
    ON test_runs (model, framework, framework_version, gpu_type);
CREATE INDEX IF NOT EXISTS idx_test_runs_parallel
    ON test_runs (tp, pp, dp, dcp, ep_enabled);
CREATE INDEX IF NOT EXISTS idx_test_runs_deployment
    ON test_runs (deployment_mode);
CREATE INDEX IF NOT EXISTS idx_vlm_test_runs_dims
    ON vlm_test_runs (model, framework, framework_version, gpu_type);
CREATE INDEX IF NOT EXISTS idx_vlm_test_runs_parallel
    ON vlm_test_runs (tp, pp, dp, dcp, ep_enabled);
CREATE INDEX IF NOT EXISTS idx_vlm_test_runs_deployment
    ON vlm_test_runs (deployment_mode);
CREATE INDEX IF NOT EXISTS idx_profile_runs_dims
    ON profile_runs (model, framework, framework_version, gpu_type, profiler);
"""

DDL = DDL_TABLES + DDL_INDEXES


def migrate(conn) -> None:
    """
    对已存在的 test_runs / vlm_test_runs 表补齐缺失列。
    仅做 ADD COLUMN（可空或带默认值），不改动/删除既有列，安全幂等。
    不做数据回填（prefix_rate 等已下沉到 metrics，库无旧数据）。

    已废弃的列（如口径不清的 model_size，现拆为 model_params_b + model_weight_gb）
    在老库里会作为死列留着：SQLite 删列要重建表，而这些列既不读也不写，
    留着比冒重建风险划算。新建的库里没有它们。
    """
    for table, columns in (("test_runs", TEST_RUNS_COLUMNS), ("vlm_test_runs", TEST_RUNS_COLUMNS),
                           (PROFILE_TABLE, PROFILE_RUNS_COLUMNS)):
        existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if not existing:
            continue  # 表还不存在，DDL 会负责创建
        for name, sqltype in columns:
            if name in existing:
                continue
            # 迁移时不能带 PRIMARY KEY / 无默认的 NOT NULL；这些列都是后加的可空/带默认列
            add_type = sqltype
            if "PRIMARY KEY" in add_type:
                continue
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {add_type}")
            if name == "instances":
                # D28 之前的单机/分布式记录都是单实例；回填 1，SQL 筛选 instances=1 才能命中老数据
                conn.execute(
                    f"UPDATE {table} SET instances = 1 "
                    "WHERE instances IS NULL AND deployment_mode != 'pd_disagg'")


def dimension_column(dimension: str) -> str:
    """维度名 → 列名。所有 run 级维度都是表的直接列；非法维度抛 ValueError。"""
    if dimension not in ALL_DIMENSIONS:
        raise ValueError(f"未知维度: {dimension}")
    return dimension


def _store_val(dim: str, val):
    """写库前的值归一：None 保持；布尔参数转 0/1。dim 可带前缀。"""
    if val is None:
        return None
    if is_bool_dim(dim):
        return 1 if val else 0
    return val


def _load_val(dim: str, val):
    """读库后的值还原：布尔参数由 0/1 还原为 bool。dim 可带前缀。"""
    if val is not None and is_bool_dim(dim):
        return bool(val)
    return val


def _rget(row, key, default=None):
    """兼容尚未迁移出该列的 Row（正常迁移后所有列都在）。"""
    try:
        return row[key]
    except (IndexError, KeyError):
        return default


def doc_to_row(doc: dict, kind: str | None = None) -> dict:
    """入库文档（parser 产出的 dict 形态）→ 表行。kind 仅用于校验，不写入表列。"""
    resolve_kind(kind or doc.get("benchmark_kind"))
    deployment = doc.get("deployment_mode", "colocated")
    params = doc.get("params") or {}
    pd = doc.get("pd") or {}
    pf_params = (pd.get("prefill") or {}).get("params") or {}
    dc_params = (pd.get("decode") or {}).get("params") or {}
    router = pd.get("router") or doc.get("router") or {}
    instances = doc.get("instances")
    if deployment != "pd_disagg" and instances is None:
        instances = 1

    extra_raw = doc.get("extra") or {}
    row = {
        "run_id": doc["_id"],
        "run_timestamp": _iso(doc["run_timestamp"]),
        "model": doc["model"],
        "model_version": doc["model_version"],
        "model_params_b": doc.get("model_params_b"),
        "model_weight_gb": doc.get("model_weight_gb"),
        "model_dtype": doc.get("model_dtype"),
        "framework": doc["framework"],
        "framework_version": doc["framework_version"],
        "gpu_type": doc["gpu_type"],
        "launch_cmd": doc["launch_cmd"],
        "deployment_mode": deployment,
        "bench_framework": doc.get("bench_framework"),
        "bench_flush_cache": _store_val("bench_flush_cache", doc.get("bench_flush_cache")),
        "gpu_count": doc.get("gpu_count") or extra_raw.get("gpu_count"),
        "prefill_gpu_count": doc.get("prefill_gpu_count"),
        "decode_gpu_count": doc.get("decode_gpu_count"),
        "prefill_instances": doc.get("prefill_instances"),
        "decode_instances": doc.get("decode_instances"),
        "pd_transfer_backend": pd.get("transfer_backend"),
        "router_policy": router.get("policy"),
        "router_prefill_policy": router.get("prefill_policy"),
        "router_decode_policy": router.get("decode_policy"),
        "instances": instances if deployment != "pd_disagg" else None,
        "kv_shared_backend": doc.get("kv_shared_backend"),
        "extra": json.dumps(doc.get("extra", {}), ensure_ascii=False),
        "metrics": json.dumps(doc.get("metrics", []), ensure_ascii=False),
        "created_at": _iso(doc["created_at"]),
    }
    for dim in PARAM_DIMENSIONS:
        row[dim] = _store_val(dim, params.get(dim))
        row[f"prefill_{dim}"] = _store_val(dim, pf_params.get(dim))
        row[f"decode_{dim}"] = _store_val(dim, dc_params.get(dim))
    return row


def row_to_doc(row, kind: str | None = None) -> dict:
    """表行（sqlite3.Row）→ 文档形态（下游对齐/工具层统一消费的 dict 结构）。"""
    bk = resolve_kind(kind).name
    deployment = _rget(row, "deployment_mode", "colocated") or "colocated"
    params = {dim: _load_val(dim, row[dim]) for dim in PARAM_DIMENSIONS}
    extra = json.loads(row["extra"]) if _rget(row, "extra") else {}

    doc = {
        "_id": row["run_id"],
        "run_timestamp": datetime.fromisoformat(row["run_timestamp"]),
        "model": row["model"],
        "model_version": row["model_version"],
        "model_params_b": _rget(row, "model_params_b"),
        "model_weight_gb": _rget(row, "model_weight_gb"),
        "model_dtype": _rget(row, "model_dtype"),
        "framework": row["framework"],
        "framework_version": row["framework_version"],
        "gpu_type": row["gpu_type"],
        "launch_cmd": row["launch_cmd"],
        "deployment_mode": deployment,
        "bench_framework": _rget(row, "bench_framework"),
        "bench_flush_cache": _load_val("bench_flush_cache", _rget(row, "bench_flush_cache")),
        "benchmark_kind": bk,
        "gpu_count": _rget(row, "gpu_count"),
        "prefill_gpu_count": _rget(row, "prefill_gpu_count"),
        "decode_gpu_count": _rget(row, "decode_gpu_count"),
        "prefill_instances": _rget(row, "prefill_instances"),
        "decode_instances": _rget(row, "decode_instances"),
        # 老数据（D28 之前）无此列或为 NULL：单机/分布式按 1 个实例理解
        "instances": (_rget(row, "instances") or 1) if deployment != "pd_disagg" else None,
        "kv_shared_backend": _rget(row, "kv_shared_backend"),
        "router_policy": _rget(row, "router_policy"),
        "params": params,
        "extra": extra,
        "metrics": json.loads(row["metrics"]),
        "created_at": datetime.fromisoformat(row["created_at"]),
    }

    if deployment == "pd_disagg":
        raw_pd = extra.get("pd", {}) if isinstance(extra, dict) else {}
        pf_params = {dim: _load_val(dim, _rget(row, f"prefill_{dim}")) for dim in PARAM_DIMENSIONS}
        dc_params = {dim: _load_val(dim, _rget(row, f"decode_{dim}")) for dim in PARAM_DIMENSIONS}
        doc["pd"] = {
            "transfer_backend": _rget(row, "pd_transfer_backend"),
            "prefill": {"params": pf_params, **(raw_pd.get("prefill") or {})},
            "decode": {"params": dc_params, **(raw_pd.get("decode") or {})},
            "router": {
                "policy": _rget(row, "router_policy"),
                "prefill_policy": _rget(row, "router_prefill_policy"),
                "decode_policy": _rget(row, "router_decode_policy"),
                **(raw_pd.get("router") or {}),
            },
        }
    return doc


def profile_doc_to_row(doc: dict) -> dict:
    """parse_profile_dir 产出的文档 → profile_runs 行。"""
    params = doc.get("params") or {}
    row = {
        "run_id": doc["_id"],
        "run_timestamp": _iso(doc["run_timestamp"]),
        "model": doc["model"],
        "model_version": doc.get("model_version") or "",
        "model_params_b": doc.get("model_params_b"),
        "model_weight_gb": doc.get("model_weight_gb"),
        "model_dtype": doc.get("model_dtype"),
        "framework": doc["framework"],
        "framework_version": doc["framework_version"],
        "gpu_type": doc["gpu_type"],
        "launch_cmd": doc["launch_cmd"],
        "deployment_mode": doc.get("deployment_mode") or "colocated",
        "bench_framework": doc.get("bench_framework"),
        "bench_flush_cache": _store_val("bench_flush_cache", doc.get("bench_flush_cache")),
        "gpu_count": doc.get("gpu_count"),
        "instances": doc.get("instances") or 1,
        "kv_shared_backend": doc.get("kv_shared_backend"),
        "extra": json.dumps(doc.get("extra") or {}, ensure_ascii=False),
        "created_at": _iso(doc["created_at"]),
    }
    for dim in PARAM_DIMENSIONS:
        row[dim] = _store_val(dim, params.get(dim))
    for name in PROFILE_FIELDS:
        val = doc.get(name)
        if name in _PROFILE_JSON_FIELDS:
            val = json.dumps(val if val is not None else ([] if name == "findings" else {}),
                             ensure_ascii=False)
        row[name] = val
    return row


def profile_row_to_doc(row, full: bool = True) -> dict:
    """profile_runs 行 → 文档。full=False 时不解析 findings / phases（列表页用）。"""
    keys = row.keys()
    doc = {"run_id": row["run_id"], "benchmark_kind": PROFILE_KIND}
    for name in keys:
        if name == "run_id":
            continue
        val = row[name]
        if name in _PROFILE_JSON_FIELDS or name == "extra":
            if not full and name in ("findings", "phases"):
                continue
            try:
                val = json.loads(val) if val else ({} if name != "findings" else [])
            except (TypeError, ValueError):
                val = {} if name != "findings" else []
        elif name in PARAM_DIMENSIONS or name in BENCH_DIMENSIONS:
            val = _load_val(name, val)
        doc[name] = val
    doc["params"] = {dim: doc.pop(dim) for dim in PARAM_DIMENSIONS if dim in doc}
    return doc


def _iso(dt) -> str:
    return dt.isoformat() if isinstance(dt, datetime) else str(dt)
