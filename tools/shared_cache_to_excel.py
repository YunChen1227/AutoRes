#!/usr/bin/env python3
# ============================================================================
# 把 vllm_shared_cache_bench.sh 产出的每个服务 / 每个组合的 bench JSON 汇总成
# 一个 Excel，用于“分布式共享 KV 缓存”对比。
#
# 每行 = (prefix_rate, input_len, concurrency) 一个组合；
# 每列 = svc1..svcN 的 TTFT（或命中率）；
# svc1 = 冷启动基准，svc2..N 若命中共享池应更快。
#
# 产出的 sheet：
#   · TTFT_mean_ms     —— 各服务平均 TTFT
#   · TTFT_p99_ms      —— 各服务 p99 TTFT
#   · Speedup_vs_svc1  —— svcN 相对 svc1 的 TTFT 加速比（svc1_mean / svcN_mean）
#   · PrefixCacheHit%  —— 各服务 prefix cache 命中率（若脚本抓到）
#   · Raw              —— 明细（每个 JSON 一行）
#
# 无 pandas/openpyxl 时自动降级为多份 CSV。
# 用法：
#   python3 shared_cache_to_excel.py --input-dir DIR --output out.xlsx --num-svc 8
# ============================================================================
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys


def _get(d: dict, *keys):
    """按优先级取第一个存在且非 None 的 key。"""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def load_records(input_dir: str) -> list[dict]:
    recs = []
    for path in sorted(glob.glob(os.path.join(input_dir, "*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] 跳过无法解析的 JSON: {path} ({e})")
            continue
        dims = data.get("_shared_cache_dims")
        if not isinstance(dims, dict):
            # 不是本脚本产出的结果文件，跳过
            continue
        rec = {
            "svc_index": int(dims.get("svc_index", 0)),
            "prefix_rate": float(dims.get("prefix_rate", 0.0)),
            "input_len": int(dims.get("input_len", 0)),
            "concurrency": int(dims.get("concurrency", 0)),
            "prefix_cache_hit_rate": dims.get("prefix_cache_hit_rate"),
            "mean_ttft_ms": _get(data, "mean_ttft_ms"),
            "median_ttft_ms": _get(data, "median_ttft_ms", "p50_ttft_ms"),
            "p99_ttft_ms": _get(data, "p99_ttft_ms"),
            "file": os.path.basename(path),
        }
        recs.append(rec)
    return recs


def combo_key(r: dict):
    return (r["prefix_rate"], r["input_len"], r["concurrency"])


def build_pivot(recs: list[dict], value_field: str, num_svc: int):
    """返回 (header, rows)。header=维度列+svc1..N；rows=各组合一行。"""
    combos = {}
    for r in recs:
        combos.setdefault(combo_key(r), {})[r["svc_index"]] = r.get(value_field)
    header = ["prefix_rate", "input_len", "concurrency"] + [f"svc{i}" for i in range(1, num_svc + 1)]
    rows = []
    for key in sorted(combos.keys()):
        pr, inlen, conc = key
        row = [pr, inlen, conc]
        for i in range(1, num_svc + 1):
            row.append(combos[key].get(i))
        rows.append(row)
    return header, rows


def build_speedup(recs: list[dict], num_svc: int):
    """svcN 相对 svc1 的 TTFT 加速比 = svc1_mean / svcN_mean（>1 表示更快）。"""
    combos = {}
    for r in recs:
        combos.setdefault(combo_key(r), {})[r["svc_index"]] = r.get("mean_ttft_ms")
    header = ["prefix_rate", "input_len", "concurrency"] + [f"svc{i}_x" for i in range(1, num_svc + 1)]
    rows = []
    for key in sorted(combos.keys()):
        pr, inlen, conc = key
        base = combos[key].get(1)
        row = [pr, inlen, conc]
        for i in range(1, num_svc + 1):
            v = combos[key].get(i)
            if base and v:
                row.append(round(base / v, 3))
            else:
                row.append(None)
        rows.append(row)
    return header, rows


def build_raw(recs: list[dict]):
    header = [
        "prefix_rate", "input_len", "concurrency", "svc_index",
        "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
        "prefix_cache_hit_rate", "file",
    ]
    rows = []
    for r in sorted(recs, key=lambda x: (x["prefix_rate"], x["input_len"], x["concurrency"], x["svc_index"])):
        rows.append([r.get(h) for h in header])
    return header, rows


def write_csv(path: str, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"[OK] CSV → {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output", default="shared_cache_ttft.xlsx")
    ap.add_argument("--num-svc", type=int, default=8)
    args = ap.parse_args()

    recs = load_records(args.input_dir)
    if not recs:
        print(f"[ERR] {args.input_dir} 下没有找到带 _shared_cache_dims 的结果 JSON")
        sys.exit(1)
    # 若实际服务数比参数小，按实测最大值收敛，避免多出空列
    max_svc = max(r["svc_index"] for r in recs)
    num_svc = max(args.num_svc, max_svc)

    sheets = {
        "TTFT_mean_ms": build_pivot(recs, "mean_ttft_ms", num_svc),
        "TTFT_p99_ms": build_pivot(recs, "p99_ttft_ms", num_svc),
        "Speedup_vs_svc1": build_speedup(recs, num_svc),
        "PrefixCacheHit%": build_pivot(recs, "prefix_cache_hit_rate", num_svc),
        "Raw": build_raw(recs),
    }

    # 优先写 Excel；没有依赖则降级为多份 CSV
    try:
        from openpyxl import Workbook

        wb = Workbook()
        wb.remove(wb.active)
        for name, (header, rows) in sheets.items():
            ws = wb.create_sheet(title=name[:31])
            ws.append(header)
            for row in rows:
                ws.append(row)
        wb.save(args.output)
        print(f"[OK] Excel → {args.output}  （{len(recs)} 条明细，{num_svc} 个服务）")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] 写 Excel 失败（{e}），降级为 CSV")
        base = os.path.splitext(args.output)[0]
        for name, (header, rows) in sheets.items():
            write_csv(f"{base}__{name}.csv", header, rows)


if __name__ == "__main__":
    main()
