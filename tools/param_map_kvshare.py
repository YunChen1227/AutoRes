"""
多实例共享 KV 缓存（跨实例 KV 池）启动参数解析表。

与 param_map_pd.py 同源、同风格（stdlib only），回答两个问题：
  a) 一条 server 命令挂了哪种 KV connector / 存储后端，是 PD 传输、跨实例共享池，
     还是本机 CPU 卸载（classify_vllm_connector / extract_kv_share）；
  b) 共享池后端统一归到 kv_shared_backend 一个字段（存归一后的后端名，原始取值留 extra）。

抽取基线：
  vLLM  : vllm/distributed/kv_transfer/kv_connector/factory.py 的 register_connector 列表
          vllm/config/kv_transfer.py（MultiConnector 的子 connector 在
          kv_connector_extra_config["connectors"] 里，各自带 kv_role）
          vllm/config/cache.py + config/vllm.py:_post_init_kv_transfer_config
          （--kv-offloading-size / --kv-offloading-backend {native,lmcache} 是本机 CPU 卸载）
  SGLang: python/sglang/srt/arg_groups/fields/memory.py
          （--enable-hierarchical-cache + --hicache-storage-backend；
            --enable-unified-cache-external-linker + --unified-cache-external-linker-backend；
            --enable-lmcache；--enable-flexkv）
          python/sglang/srt/arg_groups/hicache_hook.py：storage backend 只在
          enable_hierarchical_cache（或 PD decode 侧 offload）时才生效。

────────────────────────────────────────────────────────────────────────
vLLM connector 分类（factory.py 注册名）
────────────────────────────────────────────────────────────────────────
  PD 传输   : NixlConnector / NixlPullConnector / NixlPushConnector /
              MooncakeConnector / MoRIIOConnector / DecodeBenchConnector
              → 角色按 kv_role 判定（param_map_pd.detect_role）
  共享 KV 池: MooncakeStoreConnector / LMCacheConnectorV1 / LMCacheMPConnector /
              UMBPStoreConnector / HF3FSKVConnector / FlexKVConnectorV1 / ExampleConnector
              → kv_shared_backend；kv_role=kv_both 在这里**不是** PD
  本机卸载  : OffloadingConnector / SimpleCPUOffloadConnector / HiSparseConnector
              → 只算"启用了 KV 分层/卸载"（hicache），不是跨实例共享
  MultiConnector 逐个子 connector 分类，可同时是 PD + 共享池。
  LMCache 是否真跨实例取决于 LMCache 自己的配置（remote_url 等），命令里看不出，
  统一记 lmcache 并在 notes 里提示。
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmd_lex  # noqa: E402

VLLM_KV_FLAG = "--kv-transfer-config"

# connector 注册名 → 类别
PD_TRANSFER = "pd_transfer"
SHARED_STORE = "shared_store"
LOCAL_OFFLOAD = "local_offload"

VLLM_PD_CONNECTORS = frozenset({
    "NixlConnector", "NixlPullConnector", "NixlPushConnector",
    "MooncakeConnector", "MoRIIOConnector", "DecodeBenchConnector",
})

# 共享池 connector → 归一后端名
VLLM_SHARED_CONNECTORS = {
    "MooncakeStoreConnector": "mooncake",
    "LMCacheConnectorV1": "lmcache",
    "LMCacheMPConnector": "lmcache",
    "UMBPStoreConnector": "umbp",
    "HF3FSKVConnector": "hf3fs",
    "FlexKVConnectorV1": "flexkv",
    "ExampleConnector": "example",
}

VLLM_LOCAL_OFFLOAD_CONNECTORS = frozenset({
    "OffloadingConnector", "SimpleCPUOffloadConnector", "HiSparseConnector",
})

# SGLang --hicache-storage-backend 可选值（memory.py choices，dynamic 由 extra_config 指定）
SGL_HICACHE_STORAGE_BACKENDS = (
    "file", "fast_file", "sim", "mooncake", "npu_memcache", "hf3fs", "nixl",
    "aibrix", "dynamic", "eic", "simm", "mori", "shm", "tensorcast", "seaweedfs",
)
# --unified-cache-external-linker-backend 可选值，默认 mooncake
SGL_LINKER_BACKENDS = ("mooncake", "mori", "dynamic")
SGL_LINKER_DEFAULT = "mooncake"

SGL_HICACHE_FLAGS = ("--enable-hierarchical-cache", "--enable-hicache")
SGL_STORAGE_FLAG = "--hicache-storage-backend"
SGL_STORAGE_EXTRA_FLAG = "--hicache-storage-backend-extra-config"
SGL_LINKER_FLAG = "--enable-unified-cache-external-linker"
SGL_LINKER_BACKEND_FLAG = "--unified-cache-external-linker-backend"
SGL_LINKER_CONFIG_FLAG = "--unified-cache-external-linker-config"
SGL_LMCACHE_FLAG = "--enable-lmcache"
SGL_LMCACHE_CONFIG_FLAG = "--lmcache-config-file"
SGL_FLEXKV_FLAG = "--enable-flexkv"
SGL_FLEXKV_CONFIG_FLAG = "--flexkv-config-file"
SGL_DECODE_OFFLOAD_FLAG = "--disaggregation-decode-enable-offload-kvcache"

# 共享池相关、已由本表解析的 flag（从 unrecognized 里剔除）
SGL_KVSHARE_FLAGS = frozenset({
    SGL_STORAGE_FLAG, SGL_STORAGE_EXTRA_FLAG,
    "--hicache-storage-prefetch-policy", "--hicache-storage-key-scheme",
    "--hicache-storage-head-partition", "--hicache-storage-layer-partition",
    "--hicache-storage-prefetch-retry-poll-interval",
    "--hicache-storage-prefetch-retry-max-attempts",
    SGL_LINKER_FLAG, SGL_LINKER_BACKEND_FLAG, SGL_LINKER_CONFIG_FLAG,
    "--enable-linker-mla-dedup",
    SGL_LMCACHE_FLAG, SGL_LMCACHE_CONFIG_FLAG,
    SGL_FLEXKV_FLAG, SGL_FLEXKV_CONFIG_FLAG,
})
VLLM_KVSHARE_FLAGS = frozenset({VLLM_KV_FLAG, "--kv-offloading-backend"})


# ════════════════════════════════════════════════════════════════════════
# 解析工具
# ════════════════════════════════════════════════════════════════════════
def _split(cmd: str) -> list[str]:
    # 剥 nohup bash -c "..." 外壳、续行、重定向、环境变量前缀，见 cmd_lex
    return cmd_lex.split_cmd(cmd)


def _is_negative_number(tok: str) -> bool:
    if not tok.startswith("-") or len(tok) < 2:
        return False
    return tok[1].isdigit() or (tok[1] == "." and len(tok) > 2 and tok[2].isdigit())


def _iter_flags(tokens):
    """产出 (flag_name, value)；value 为 True 表示裸开关。与 param_map_pd._iter_flags 同规则。"""
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        if not tok.startswith("-") or _is_negative_number(tok):
            i += 1
            continue
        name, sep, inline = tok.partition("=")
        if sep:
            yield name, inline
            i += 1
            continue
        nxt = tokens[i + 1] if i + 1 < n else None
        if nxt is not None and (not nxt.startswith("-") or _is_negative_number(nxt)):
            yield name, nxt
            i += 2
        else:
            yield name, True
            i += 1


def _flags(cmd: str) -> dict:
    """命令 → {flag: value}（后出现的覆盖先出现的，与 argparse 一致）。"""
    out: dict = {}
    for name, value in _iter_flags(_split(cmd)):
        out[name] = value
    return out


def _json_or_raw(raw):
    if raw is True or raw is None:
        return raw
    obj = cmd_lex.loads_lenient(raw)
    return raw if obj is None else obj


_KV_KEY_RE = re.compile(r"""["']?(kv_connector|kv_role)["']?\s*[:=]\s*["']?([A-Za-z0-9_.]+)""")


def vllm_kv_config(cmd: str) -> dict | None:
    """
    取出 --kv-transfer-config 并解析；无该 flag 或解析不出返回 None。

    兼容：标准 JSON / 带 \\" 转义 / 引号被 shell 吃掉的 {k:v} / Python 字面量；
    vLLM 的点号写法 --kv-transfer-config.kv_role kv_producer；下划线写法 --kv_transfer_config。
    """
    cfg: dict = {}
    for name, value in _iter_flags(_split(cmd)):
        cmd_lex.merge_json_flag(cfg, name, VLLM_KV_FLAG, value)
    raw_value = cfg.pop("_raw", None)
    if not cfg and isinstance(raw_value, str):
        # 实在解析不了时，至少把 connector / 角色抠出来，别让 PD 判定落空
        cfg = {k: v for k, v in _KV_KEY_RE.findall(raw_value)}
    return cfg or None


def vllm_connectors(cfg: dict | None) -> list[dict]:
    """
    KVTransferConfig → 子 connector 列表 [{kv_connector, kv_role, kv_connector_extra_config}]。
    MultiConnector 按 kv_transfer.py:_connector_roles 的口径展开（只看子 connector 的 kv_role）。
    """
    if not cfg:
        return []
    name = cfg.get("kv_connector")
    if not name:
        return []
    if name == "MultiConnector":
        children = (cfg.get("kv_connector_extra_config") or {}).get("connectors") or []
        return [c for c in children if isinstance(c, dict) and c.get("kv_connector")]
    return [cfg]


def classify_vllm_connector(name: str | None) -> str | None:
    """connector 注册名 → pd_transfer / shared_store / local_offload；未知返回 None。"""
    if not name:
        return None
    if name in VLLM_PD_CONNECTORS:
        return PD_TRANSFER
    if name in VLLM_SHARED_CONNECTORS:
        return SHARED_STORE
    if name in VLLM_LOCAL_OFFLOAD_CONNECTORS:
        return LOCAL_OFFLOAD
    return None


def vllm_pd_connectors(cmd: str) -> list[dict]:
    """
    命令里属于 PD 传输类的子 connector（param_map_pd.detect_role 据此判角色）。
    未登记的 connector（自定义 kv_connector_module_path 等）按老行为当 PD 传输处理。
    """
    return [c for c in vllm_connectors(vllm_kv_config(cmd))
            if classify_vllm_connector(c.get("kv_connector")) not in (SHARED_STORE, LOCAL_OFFLOAD)]


# ════════════════════════════════════════════════════════════════════════
# 主入口
# ════════════════════════════════════════════════════════════════════════
def extract_kv_share(framework: str, cmd: str) -> dict:
    """
    从一条 server 命令提取共享 KV 池信息。返回 dict（无共享池且无卸载时返回 {}）：
      backend         归一后端名（mooncake / lmcache / hf3fs / ...），无共享池为 None
      connector_raw   原始取值（vllm connector 注册名 / sglang 'hicache:<backend>' 等）
      extra_config    connector / backend 的额外配置原文（留档）
      local_offload   是否启用了本机 KV 卸载（不跨实例）
      notes           推导说明
    """
    if not cmd:
        return {}
    out: dict = {"backend": None, "connector_raw": None, "extra_config": None,
                 "local_offload": False, "notes": []}

    if framework in ("vllm", "vllm-ascend"):
        flags = _flags(cmd)
        for child in vllm_connectors(vllm_kv_config(cmd)):
            name = child.get("kv_connector")
            kind = classify_vllm_connector(name)
            if kind == SHARED_STORE and out["backend"] is None:
                out["backend"] = VLLM_SHARED_CONNECTORS[name]
                out["connector_raw"] = name
                out["extra_config"] = child.get("kv_connector_extra_config") or None
                if out["backend"] == "lmcache":
                    out["notes"].append(
                        "LMCache 是否跨实例共享取决于 LMCache 配置（remote_url 等），启动命令里看不出。")
            elif kind == LOCAL_OFFLOAD:
                out["local_offload"] = True
        if flags.get("--kv-offloading-size") not in (None, True):
            # config/vllm.py:_post_init_kv_transfer_config：native→OffloadingConnector、
            # lmcache→LMCacheConnectorV1，均为本机 CPU 卸载
            out["local_offload"] = True
            backend = flags.get("--kv-offloading-backend")
            out["notes"].append(
                f"--kv-offloading-size 启用本机 KV 卸载（backend={backend or 'native'}），不是跨实例共享。")

    elif framework == "sglang":
        flags = _flags(cmd)
        hicache_on = any(flags.get(f) is True for f in SGL_HICACHE_FLAGS)
        decode_offload = flags.get(SGL_DECODE_OFFLOAD_FLAG) is True
        storage = flags.get(SGL_STORAGE_FLAG)
        if flags.get(SGL_LINKER_FLAG) is True:
            backend = flags.get(SGL_LINKER_BACKEND_FLAG)
            backend = backend if isinstance(backend, str) else SGL_LINKER_DEFAULT
            out["backend"] = backend
            out["connector_raw"] = f"external_linker:{backend}"
            out["extra_config"] = _json_or_raw(flags.get(SGL_LINKER_CONFIG_FLAG))
        elif isinstance(storage, str):
            if hicache_on or decode_offload:
                out["backend"] = storage
                out["connector_raw"] = f"hicache:{storage}"
                out["extra_config"] = _json_or_raw(flags.get(SGL_STORAGE_EXTRA_FLAG))
            else:
                out["notes"].append(
                    f"写了 --hicache-storage-backend {storage}，但未开 --enable-hierarchical-cache，"
                    "按 hicache_hook 该后端不生效。")
        elif flags.get(SGL_LMCACHE_FLAG) is True:
            out["backend"] = "lmcache"
            out["connector_raw"] = "enable_lmcache"
            out["extra_config"] = flags.get(SGL_LMCACHE_CONFIG_FLAG)
            out["notes"].append(
                "LMCache 是否跨实例共享取决于 LMCache 配置（remote_url 等），启动命令里看不出。")
        elif flags.get(SGL_FLEXKV_FLAG) is True or flags.get("--radix-cache-backend") == "flexkv":
            out["backend"] = "flexkv"
            out["connector_raw"] = "enable_flexkv"
            out["extra_config"] = flags.get(SGL_FLEXKV_CONFIG_FLAG)
        if hicache_on and out["backend"] is None:
            out["local_offload"] = True

    if out["backend"] is None and not out["local_offload"] and not out["notes"]:
        return {}
    if not out["notes"]:
        out.pop("notes")
    return out


def shared_backend_of(kv_share: dict | None) -> str | None:
    return (kv_share or {}).get("backend")


def kvshare_flag_names(framework: str) -> frozenset:
    """本表负责解析的 flag（供 unrecognized 剔除）。"""
    if framework == "sglang":
        return SGL_KVSHARE_FLAGS
    return VLLM_KVSHARE_FLAGS
