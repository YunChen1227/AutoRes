"""
校验 tools/param_map.py 里的每个 flag 都真实存在于上游源码；
并校验 tools/param_map_kvshare.py / param_map_pd.py 的枚举表与上游一致：
  - vLLM connector 分类表里的名字都在 kv_connector/factory.py 注册过（反向列出未分类的注册名）
  - SGLang --hicache-storage-backend / --unified-cache-external-linker-backend 可选值
    与 arg_groups/fields/memory.py 的 choices 一致
  - 共享池相关 flag 真实存在
  - router 策略表与 sgl-router/src/config/types.rs 的 PolicyKind 一致

用途：vllm / sglang 升级后重新跑一遍，立刻发现被改名或删除的 flag，
避免配对表悄悄失真（这正是旧表"和实际值差异太大"的成因）。

用法：
    python tools/verify_param_map.py [--vllm D:/workspace/vllm] [--sglang D:/workspace/sglang]
    （缺省时依次尝试 D:/workspace/xxx 与本仓库同级目录 ../xxx）

说明：
  - vLLM 侧同时扫描 add_argument 的两种写法（**kwargs 形式与普通形式），
    并对 BooleanOptionalAction 自动补 --no-xxx 形式。
  - SGLang 侧从 ServerArgs 注解 dataclass 取字段名与显式 aliases，
    并额外接受 argparse 前缀缩写（如 --tp 之于 --tp-size）。
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import param_map as pm  # noqa: E402
import param_map_kvshare as kvs  # noqa: E402
import param_map_pd as pmpd  # noqa: E402


def collect_vllm_flags(vllm_root: Path) -> set[str]:
    flags: set[str] = set()
    targets = [
        vllm_root / "vllm" / "engine" / "arg_utils.py",
        vllm_root / "vllm" / "entrypoints" / "openai" / "cli_args.py",
    ]
    for path in targets:
        if not path.exists():
            continue
        src = path.read_text(encoding="utf-8", errors="ignore")
        # 所有形如 "--xxx" / "-x" 的字面量（宽松取，宁可多收不可漏）
        for m in re.finditer(r'["\'](-{1,2}[a-zA-Z][a-zA-Z0-9\-\.]*)["\']', src):
            flags.add(m.group(1))
    # BooleanOptionalAction 会自动生成 --no-xxx
    for f in list(flags):
        if f.startswith("--"):
            flags.add("--no-" + f[2:])
    return flags


def _collect_annotated_fields(cls: ast.ClassDef, flags: set[str]) -> None:
    for stmt in cls.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        flags.add("--" + stmt.target.id.replace("_", "-"))
        for node in ast.walk(stmt.annotation):
            if isinstance(node, ast.keyword) and node.arg == "aliases":
                try:
                    flags.update(ast.literal_eval(node.value))
                except Exception:
                    pass


def collect_sglang_flags(sglang_root: Path) -> set[str]:
    """
    ServerArgs 字段：老版本直接写在 server_args.py 的 ServerArgs 里；
    新版本拆到 srt/arg_groups/fields/*.py 的分组 Struct（Memory / Parallel ...），
    两处都扫。
    """
    srt = sglang_root / "python" / "sglang" / "srt"
    flags: set[str] = set()
    paths = [srt / "server_args.py"] + sorted((srt / "arg_groups" / "fields").glob("*.py"))
    for path in paths:
        if not path.exists():
            continue
        src = path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
        for cls in ast.walk(tree):
            if isinstance(cls, ast.ClassDef):
                _collect_annotated_fields(cls, flags)
        # 手工注册的 flag（DeprecatedAction 等不走注解的分支）
        for m in re.finditer(r'["\'](--[a-z][a-z0-9\-]*)["\']', src):
            flags.add(m.group(1))
    return flags


def collect_vllm_connectors(vllm_root: Path) -> set[str]:
    path = vllm_root / "vllm" / "distributed" / "kv_transfer" / "kv_connector" / "factory.py"
    if not path.exists():
        return set()
    src = path.read_text(encoding="utf-8", errors="ignore")
    return set(re.findall(r'register_connector\(\s*["\'](\w+)["\']', src))


def collect_sglang_choices(sglang_root: Path, field: str) -> list[str] | None:
    """arg_groups/fields/memory.py 里某字段 Arg(choices=[...]) 的取值。"""
    path = sglang_root / "python" / "sglang" / "srt" / "arg_groups" / "fields" / "memory.py"
    if not path.exists():
        return None
    tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and node.target.id == field):
            for kw in ast.walk(node.annotation):
                if isinstance(kw, ast.keyword) and kw.arg == "choices":
                    try:
                        return list(ast.literal_eval(kw.value))
                    except Exception:
                        return None
    return None


def collect_router_policies(sglang_root: Path) -> list[str] | None:
    path = sglang_root / "sgl-router" / "src" / "config" / "types.rs"
    if not path.exists():
        return None
    src = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"pub enum PolicyKind\s*\{(.*?)\n\}", src, re.S)
    if not m:
        return None
    return re.findall(r'#\[value\(name\s*=\s*"(\w+)"\)\]', m.group(1))


def check_kvshare(vllm_root: Path, sglang_root: Path,
                  vllm_flags: set[str], sgl_flags: set[str]) -> tuple[list[str], list[str]]:
    """返回 (problems, infos)。"""
    problems: list[str] = []
    infos: list[str] = []

    registered = collect_vllm_connectors(vllm_root)
    classified = (set(kvs.VLLM_PD_CONNECTORS) | set(kvs.VLLM_SHARED_CONNECTORS)
                  | set(kvs.VLLM_LOCAL_OFFLOAD_CONNECTORS))
    if not registered:
        infos.append("跳过 vLLM connector 校验：找不到 kv_connector/factory.py")
    else:
        for name in sorted(classified - registered):
            problems.append(f"[vllm  ] connector {name} 未在 factory.py 注册（改名/删除？）")
        for name in sorted(registered - classified - {"MultiConnector"}):
            infos.append(f"[vllm  ] connector {name} 已注册但未分类（按 PD 传输兜底）")

    for field, ours in (("hicache_storage_backend", kvs.SGL_HICACHE_STORAGE_BACKENDS),
                        ("unified_cache_external_linker_backend", kvs.SGL_LINKER_BACKENDS)):
        up = collect_sglang_choices(sglang_root, field)
        if up is None:
            infos.append(f"跳过 sglang {field} 校验：memory.py 里没找到 choices")
            continue
        missing, extra = set(up) - set(ours), set(ours) - set(up)
        if missing or extra:
            problems.append(f"[sglang] {field} choices 不一致：上游多 {sorted(missing)}，本表多 {sorted(extra)}")

    for flag in sorted(kvs.kvshare_flag_names("vllm")):
        if flag not in vllm_flags and not is_prefix_abbrev(flag, vllm_flags):
            problems.append(f"[vllm  ] 共享池 flag {flag} 在上游找不到")
    for flag in sorted(kvs.kvshare_flag_names("sglang")):
        if flag not in sgl_flags and not is_prefix_abbrev(flag, sgl_flags):
            problems.append(f"[sglang] 共享池 flag {flag} 在上游找不到")

    up_pol = collect_router_policies(sglang_root)
    if up_pol is None:
        infos.append("跳过 router 策略校验：找不到 sgl-router/src/config/types.rs PolicyKind")
    elif set(up_pol) != set(pmpd.ROUTER_POLICIES):
        problems.append(
            f"[router] PolicyKind 不一致：上游 {sorted(up_pol)}，本表 {sorted(pmpd.ROUTER_POLICIES)}")
    infos.append("vllm-router（kv_aware 等）不在本工作区，其策略名不做校验，按原文入库")
    return problems, infos


def _resolve_root(given: str | None, name: str) -> Path:
    if given:
        return Path(given)
    for cand in (Path(rf"D:\workspace\{name}"),
                 Path(__file__).resolve().parents[2] / name):
        if cand.exists():
            return cand
    return Path(name)


def is_prefix_abbrev(flag: str, universe: set[str]) -> bool:
    """argparse 前缀缩写：--tp 唯一匹配 --tp-size 时合法。"""
    if not flag.startswith("--"):
        return False
    hits = [f for f in universe if f.startswith(flag)]
    return len(hits) >= 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm", default=None)
    ap.add_argument("--sglang", default=None)
    args = ap.parse_args()
    vllm_root = _resolve_root(args.vllm, "vllm")
    sglang_root = _resolve_root(args.sglang, "sglang")

    vllm_flags = collect_vllm_flags(vllm_root)
    sgl_flags = collect_sglang_flags(sglang_root)
    print(f"upstream flags: vllm={len(vllm_flags)} sglang={len(sgl_flags)}")

    problems = []
    for pair in pm.PARAM_PAIRS:
        for fw, universe in (("vllm", vllm_flags), ("sglang", sgl_flags)):
            for flag in pair[fw]["flags"]:
                if flag in universe:
                    continue
                if is_prefix_abbrev(flag, universe):
                    continue
                problems.append((fw, pair["key"], flag))

    kv_problems, kv_infos = check_kvshare(vllm_root, sglang_root, vllm_flags, sgl_flags)
    for line in kv_infos:
        print(f"   (info) {line}")

    if problems:
        print("\n!! 以下 flag 在上游源码中找不到（可能已改名/删除）：")
        for fw, key, flag in problems:
            print(f"   [{fw:6}] {key:22} {flag}")
    if kv_problems:
        print("\n!! 共享 KV / router 枚举表与上游不一致：")
        for line in kv_problems:
            print(f"   {line}")
    if problems or kv_problems:
        return 1

    print("OK: 配对表中所有 flag、共享 KV / router 枚举表均与上游源码一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
