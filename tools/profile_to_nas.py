#!/usr/bin/env python3
"""
profile 落盘脚本 (profile_to_nas.py)：把 nsys / torch profile 的结果整理成和 bench 同一套规则的
NAS 时间戳目录，供 Scanner 入库（design.md D29）。

由 nsys_profile_bench.sh / torch_profile_bench.sh 在采样 + 自动分析结束后调用（RUN_TO_NAS=1），
也可以手工补落盘：

  python3 tools/profile_to_nas.py --profiler nsys \
      --out-dir tools/profile_nsys_20261211_101500 --sqlite tools/profile_nsys_.../vllm_c16_i2048_o256.sqlite \
      --nas-dir /mnt/nas/benchmark_root --framework vllm --bench-framework vllm \
      --gpu-type H20-141G --model deepseek_v4 \
      --concurrency 16 --input-len 2048 --output-len 256 --prompts 32 --profile-steps 50 \
      --model-config /models/xxx/config.json \
      -- vllm serve /models/xxx --tensor-parallel-size 8 ...

目录结构（与 to_csv.py 的 bench 目录同一个 NAS 根、同一个时间戳命名规则）：

  {nas_dir}/YYYYMMDD_HHMMSS/
    metadata.json        benchmark_kind=profile；run 级字段与 bench 完全一致（params / extra 同一 schema）
                         另有 profile 块：profiler / 负载点 / 采集选项
    report/              nsys_report.py / torch_report.py 的产物（diagnosis.json|md、full|steady|decode/）
    profile.sqlite       nsys 导出的 SQLite，或 torch_report.py 转出来的 SQLite（同一套表结构）
    bench.json(l) / bench.log
    model_config.json    传了 --model-config 才有

不落 .nsys-rep 和 torch 原始 trace（体积大，分析只需要 SQLite）。

先写到 {nas_dir}/.YYYYMMDD_HHMMSS.tmp，全部写完再 rename 成正式目录名：
临时目录名不匹配 Scanner 的 dir_pattern，Scanner 永远看不到写了一半的目录。
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import shlex
import shutil
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_memory_presets as gmp  # noqa: E402
import model_config as mc  # noqa: E402
import to_csv  # noqa: E402  (extract_launch_params / build_metadata 与 bench 落盘同源)

PROFILERS = ("nsys", "torch")
SQLITE_NAME = "profile.sqlite"
BENCH_FILES = ("bench.json", "bench.jsonl", "bench.log")
SECRET_FLAGS = ("--api-key", "--admin-api-key")


def mask_secrets(argv: list[str]) -> list[str]:
    """启动命令里的 API key 不落盘。"""
    out, hide = [], False
    for tok in argv:
        if hide:
            out.append("***")
            hide = False
            continue
        name, eq, _ = tok.partition("=")
        if name in SECRET_FLAGS:
            if eq:
                out.append(f"{name}=***")
            else:
                out.append(tok)
                hide = True
            continue
        out.append(tok)
    return out


def detect_framework_version(framework: str) -> str:
    pkg = "vllm" if framework.startswith("vllm") else framework
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return ""


def find_sqlite(profiler: str, out_dir: str, report_dir: str) -> str | None:
    if profiler == "torch":
        cands = [os.path.join(report_dir, f) for f in os.listdir(report_dir) if f.endswith(".sqlite")]
    else:
        cands = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith(".sqlite")]
    return max(cands, key=os.path.getmtime) if cands else None


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="nsys / torch profile 结果 → NAS 时间戳目录（metadata.json + report/ + SQLite）")
    p.add_argument("--profiler", required=True, choices=PROFILERS)
    p.add_argument("--out-dir", required=True, help="采样脚本的 OUT_DIR（含 report/、bench.json 等）")
    p.add_argument("--report-dir", default="", help="默认 <out-dir>/report")
    p.add_argument("--sqlite", default="", help="默认自动找：nsys 在 out-dir 下，torch 在 report-dir 下")
    p.add_argument("--nas-dir", required=True, help="NAS 挂载根路径（= Scanner benchmark_root）")
    p.add_argument("--timestamp", default="", help="时间戳目录名，默认当前时刻 YYYYMMDD_HHMMSS")
    p.add_argument("--framework", required=True, choices=list(to_csv.db_schema.FRAMEWORK_CHOICES))
    p.add_argument("--framework-version", default="", help="留空读本机 pip 包版本")
    p.add_argument("--bench-framework", required=True, choices=list(to_csv.db_schema.FRAMEWORK_CHOICES))
    p.add_argument("--gpu-type", required=True, help="必须是 tools/gpu_types.json 里登记过的型号")
    p.add_argument("--model", required=True)
    p.add_argument("--model-version", default="")
    p.add_argument("--model-config", default="", help="模型目录下的 config.json")
    p.add_argument("--model-params-b", type=float, default=None)
    p.add_argument("--model-weight-gb", type=float, default=None)
    p.add_argument("--model-dtype", default=None, choices=list(to_csv.db_schema.MODEL_DTYPE_CHOICES))
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--input-len", type=int, required=True)
    p.add_argument("--output-len", type=int, required=True)
    p.add_argument("--prompts", type=int, required=True)
    p.add_argument("--profile-steps", type=int, default=None)
    p.add_argument("--warmup-requests", type=int, default=None)
    p.add_argument("--options", default="{}", help="采集选项 JSON（nsys trace / cuda-graph-trace 等），原样进 metadata")
    p.add_argument("server_cmd", nargs=argparse.REMAINDER, help="-- 之后是实际执行的 server 启动命令")
    args = p.parse_args(argv)
    if args.server_cmd and args.server_cmd[0] == "--":
        args.server_cmd = args.server_cmd[1:]
    if not args.server_cmd:
        p.error("缺少 server 启动命令（写在 -- 之后）")
    return args


def build(args: argparse.Namespace) -> tuple[str, dict]:
    report_dir = args.report_dir or os.path.join(args.out_dir, "report")
    if not os.path.isfile(os.path.join(report_dir, "diagnosis.json")):
        raise SystemExit(f"[ERR] {report_dir}/diagnosis.json 不存在：先跑 nsys_report.py / torch_report.py（AUTO_REPORT=1）")
    sqlite_path = args.sqlite or find_sqlite(args.profiler, args.out_dir, report_dir)
    if not sqlite_path or not os.path.isfile(sqlite_path):
        raise SystemExit("[ERR] 找不到 profile 的 SQLite（nsys 需导出 .sqlite；torch 由 torch_report.py 生成）")
    if gmp.get_type(args.gpu_type) is None:
        known = ", ".join(e["name"] for e in gmp.all_types())
        raise SystemExit(f"[ERR] --gpu-type {args.gpu_type} 不在 gpu_types.json 里；已登记：{known}")

    ts = args.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    if not re.match(r"^\d{8}_\d{6}$", ts):
        raise SystemExit(f"[ERR] 时间戳格式非法（需 YYYYMMDD_HHMMSS）: {ts}")
    final_dir = os.path.join(args.nas_dir, ts)
    if os.path.exists(final_dir):
        raise SystemExit(f"[ERR] 目标目录已存在，避免覆盖: {final_dir}")

    model_cfg = None
    if args.model_config:
        try:
            with open(args.model_config, "rb") as f:
                model_cfg = mc.load_config(f.read())
        except (OSError, mc.ModelConfigError) as e:
            raise SystemExit(f"[ERR] 读取 --model-config 失败: {e}") from e

    launch_cmd = shlex.join(mask_secrets(args.server_cmd))
    params, extra = to_csv.extract_launch_params(args.framework, launch_cmd, model_cfg, args.gpu_type)
    to_csv.gc.apply_instances(extra, 1)

    version = args.framework_version or detect_framework_version(args.framework)
    if not version:
        raise SystemExit(f"[ERR] 读不到 {args.framework} 的版本号，请用 --framework-version 指定")
    meta = {
        "model": args.model,
        "model_version": args.model_version,
        "model_params_b": args.model_params_b,
        "model_weight_gb": args.model_weight_gb,
        "model_dtype": args.model_dtype,
        "framework": args.framework,
        "framework_version": version,
        "gpu_type": args.gpu_type,
        "launch_cmd": launch_cmd,
        "deployment_mode": "colocated",
        "instances": 1,
        "bench_framework": args.bench_framework,
        "bench_flush_cache": False,
        "benchmark_kind": "profile",
    }
    notes = mc.merge_model_meta(meta, extra.get("model_meta"))
    if notes:
        extra["param_notes"] = list(extra.get("param_notes") or []) + notes
    if meta.get("model_params_b") is None:
        raise SystemExit("[ERR] 无法确定模型参数量：请传 --model-config（模型目录的 config.json）或 --model-params-b")

    try:
        options = json.loads(args.options or "{}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"[ERR] --options 不是合法 JSON: {e}") from e
    metadata = to_csv.build_metadata(meta, params, extra)
    metadata["profile"] = {
        "profiler": args.profiler,
        "concurrency": args.concurrency,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "prompts": args.prompts,
        "profile_steps": args.profile_steps,
        "warmup_requests": args.warmup_requests,
        "options": options,
        "source_dir": os.path.abspath(args.out_dir),
    }

    tmp_dir = os.path.join(args.nas_dir, f".{ts}.tmp")
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)
    try:
        shutil.copytree(report_dir, os.path.join(tmp_dir, "report"), ignore=shutil.ignore_patterns("*.sqlite"))
        shutil.copy2(sqlite_path, os.path.join(tmp_dir, SQLITE_NAME))
        for name in BENCH_FILES:
            src = os.path.join(args.out_dir, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(tmp_dir, name))
        if model_cfg is not None:
            with open(os.path.join(tmp_dir, mc.RUN_DIR_FILENAME), "w", encoding="utf-8") as f:
                json.dump(model_cfg, f, ensure_ascii=False, indent=2)
        with open(os.path.join(tmp_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        os.rename(tmp_dir, final_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return final_dir, metadata


def main() -> None:
    args = parse_args(sys.argv[1:])
    final_dir, metadata = build(args)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(final_dir) for f in fs)
    prof = metadata["profile"]
    print(f"[OK] profile 落盘完成：{final_dir}（{size / 2**20:,.1f} MiB）")
    print(f"     profiler={prof['profiler']} {metadata['framework']} {metadata['framework_version']} "
          f"{metadata['gpu_type']}×{metadata.get('gpu_count')} model={metadata['model']} "
          f"c={prof['concurrency']} in={prof['input_len']} out={prof['output_len']}")
    for note in metadata["extra"].get("param_notes", []):
        print(f"[推导] {note}")


if __name__ == "__main__":
    main()
