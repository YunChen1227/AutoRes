#!/usr/bin/env python3
# ============================================================================
# vllm_lmcache_tier_bench.sh 的配套工具（一个文件，多个子命令）：
#
#   gen     用 vLLM 自带 RandomDataset 生成某个 (长度, prefix_rate) 的全部 prompt，
#           落成 JSONL（vllm bench serve --dataset-name custom 可直接读）。
#           预热和正式压测共用这份文件 → 正式压测发出的 prompt 与预热逐 token 相同，
#           才能真的命中预热写进去的 KV。
#   subset  从预热 JSONL 里按固定随机排列取一段（不同轮次取不同段，尽量不重复），
#           旁边写一个 .idx.json 记录每条在预热里的序号（越小=越早写入=越可能已被挤到 L2）。
#   scrape  抓 vLLM /metrics 和 LMCache（经 OTel collector 暴露的）/metrics 的累计计数。
#   inject  把本轮维度 + 前后 metrics 差值写进 bench 结果 JSON 的 _tier_dims。
#   excel   解析 bench JSON + collector 导出的 trace 文件，汇总成 Excel。
#
# 每条请求的 L1 / L2 拆分来自 LMCache MP server 的 mp.lookup_prefetch span
# （MP_LOOKUP_PREFETCH_END 事件），span 的 session_id = vLLM 内部 request_id，
# 其中包含 bench 发出的 x-request-id（= <tag>__q<序号>），据此和 bench 每条请求对上。
# ============================================================================
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import sys
import urllib.request
from collections import defaultdict

# --------------------------------------------------------------------------- gen


def cmd_gen(args) -> None:
    meta_path = args.out + ".meta.json"
    meta = {
        "tokenizer": args.tokenizer,
        "length": args.length,
        "prefix_len": args.prefix_len,
        "num": args.num,
        "seed": args.seed,
        "output_len": args.output_len,
    }
    if os.path.exists(args.out) and os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            if json.load(f) == meta:
                print(f"[skip] 已生成且参数一致: {args.out}")
                return

    from vllm.benchmarks.datasets import RandomDataset
    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(
        args.tokenizer,
        tokenizer_mode=args.tokenizer_mode,
        trust_remote_code=args.trust_remote_code,
    )
    remain = args.length - args.prefix_len
    reqs = RandomDataset(random_seed=args.seed).sample(
        tokenizer=tokenizer,
        num_requests=args.num,
        prefix_len=args.prefix_len,
        input_len=remain,
        output_len=args.output_len,
        range_ratio=0.0,
    )
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for i, r in enumerate(reqs):
            f.write(
                json.dumps(
                    {
                        "prompt": r.prompt,
                        "output_tokens": args.output_len,
                        "warm_idx": i,
                        "prompt_len": r.prompt_len,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    os.replace(tmp, args.out)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(f"[OK] 生成 {len(reqs)} 条 → {args.out}")


# ------------------------------------------------------------------------ subset


def cmd_subset(args) -> None:
    with open(args.src, encoding="utf-8") as f:
        lines = f.readlines()
    total = len(lines)
    perm = list(range(total))
    random.Random(args.perm_seed).shuffle(perm)
    picked = [perm[(args.offset + i) % total] for i in range(args.n)]
    with open(args.out, "w", encoding="utf-8") as f:
        for idx in picked:
            f.write(lines[idx])
    with open(args.out + ".idx.json", "w", encoding="utf-8") as f:
        json.dump(picked, f)
    wrapped = args.offset + args.n > total
    print(
        f"[OK] subset {args.n}/{total} offset={args.offset}"
        + ("（已绕回，会复用之前发过的 prompt）" if wrapped else "")
        + f" → {args.out}"
    )


# ------------------------------------------------------------------------ scrape

_KEEP_PREFIXES = (
    "vllm:prefix_cache",
    "vllm:external_prefix_cache",
    "vllm:prompt_tokens",
    "lmcache_mp_lookup",
)
_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")
_SOURCE_RE = re.compile(r'source="([^"]*)"')


def scrape_one(url: str, api_key: str) -> dict[str, float]:
    req = urllib.request.Request(url)
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] 抓取 {url} 失败: {e}", file=sys.stderr)
        return {}
    out: dict[str, float] = defaultdict(float)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", m.group(3)
        if not name.startswith(_KEEP_PREFIXES) or name.endswith("_created"):
            continue
        try:
            v = float(value)
        except ValueError:
            continue
        key = name
        sm = _SOURCE_RE.search(labels)
        if sm:
            key = f"{name}|source={sm.group(1)}"
        out[key] += v
    return dict(out)


def cmd_scrape(args) -> None:
    data: dict[str, float] = {}
    for url in args.url:
        if url:
            data.update(scrape_one(url, args.api_key))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f)


# ------------------------------------------------------------------------ inject


def cmd_inject(args) -> None:
    try:
        with open(args.result, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] 读取 {args.result} 失败: {e}")
        return
    dims = json.loads(args.dims)

    def load(p):
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return {}

    before, after = load(args.before), load(args.after)
    if before and after:
        dims["metrics_delta"] = {k: after[k] - before.get(k, 0.0) for k in after}
    data["_tier_dims"] = dims
    with open(args.result, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"[OK] 注入 {dims.get('tag')}")


# ------------------------------------------------------------------------- excel

_SESSION_RE = re.compile(r"([A-Za-z0-9_.]+)__q(\d+)")


def _unwrap(v: dict):
    for k in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if k in v:
            return v[k]
    return None


def _num(x) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def _iter_spans(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            for rs in obj.get("resourceSpans", []):
                for ss in rs.get("scopeSpans", rs.get("instrumentationLibrarySpans", [])):
                    yield from ss.get("spans", [])


def load_traces(paths: list[str]) -> dict[tuple[str, int], dict]:
    """(tag, idx) → 该请求最后一次 lookup 的 L1/L2 拆分。"""
    by_req: dict[tuple[str, int], dict] = {}
    roots: dict[tuple[str, int], dict] = {}
    n_spans = 0
    for p in paths:
        for sp in _iter_spans(p):
            name = sp.get("name")
            if name not in ("mp.lookup_prefetch", "request"):
                continue
            attrs = {a["key"]: _unwrap(a.get("value", {})) for a in sp.get("attributes", [])}
            sid = str(attrs.get("session_id", ""))
            m = _SESSION_RE.search(sid)
            if not m:
                continue
            key = (m.group(1), int(m.group(2)))
            if "l1_hit_tokens" not in attrs:
                continue
            rec = {
                "session_id": sid,
                "requested_tokens": _num(attrs.get("requested_tokens")),
                "hit_tokens": _num(attrs.get("hit_tokens")),
                "l1_hit_tokens": _num(attrs.get("l1_hit_tokens")),
                "l2_hit_tokens": _num(attrs.get("l2_hit_tokens")),
                "early_exit_reason": attrs.get("early_exit_reason") or "",
                "end_ns": _num(sp.get("endTimeUnixNano")),
            }
            n_spans += 1
            if name == "request":
                roots[key] = rec
                continue
            prev = by_req.get(key)
            rec["lookups"] = (prev["lookups"] + 1) if prev else 1
            if prev is None or rec["end_ns"] >= prev["end_ns"]:
                by_req[key] = rec
            else:
                prev["lookups"] = rec["lookups"]
    for key, rec in roots.items():
        if key not in by_req:
            rec["lookups"] = 1
            by_req[key] = rec
    print(f"[trace] 解析到 {n_spans} 个带 L1/L2 拆分的 span，覆盖 {len(by_req)} 条请求")
    return by_req


def _tier_label(t: dict | None) -> str:
    if t is None:
        return "no_trace"
    if t["hit_tokens"] <= 0:
        return "miss"
    if t["l2_hit_tokens"] <= 0:
        return "L1"
    if t["l1_hit_tokens"] <= 0:
        return "L2"
    return "L1+L2"


def _pick(delta: dict, prefix: str) -> float | None:
    """按前缀取 counter 差值，兼容 _total / _tokens / _tokens_total 后缀，排除 *_keys。"""
    vals = [
        v
        for k, v in delta.items()
        if k.startswith(prefix) and k[len(prefix):] in ("", "_total", "_tokens", "_tokens_total")
    ]
    return sum(vals) if vals else None


def _by_source(delta: dict) -> dict[str, float]:
    out = {}
    for k, v in delta.items():
        if k.startswith("vllm:prompt_tokens_cached_by_source") and "|source=" in k:
            out[k.split("|source=", 1)[1]] = v
    return out


def _ratio(a, b):
    return round(a / b, 4) if a is not None and b else None


def load_runs(input_dir: str) -> list[dict]:
    runs = []
    for path in sorted(glob.glob(os.path.join(input_dir, "**", "*.json"), recursive=True)):
        if path.endswith((".idx.json", ".meta.json")) or os.sep + "metrics" + os.sep in path:
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:  # noqa: BLE001
            continue
        dims = data.get("_tier_dims")
        if isinstance(dims, dict):
            runs.append({"dims": dims, "data": data, "file": os.path.basename(path)})
    return runs


_TIER_SOURCES = ("device", "host", "disk", "p2p", "external_unspecified")

_RUN_BASE_COLS = [
    "phase", "concurrency", "rep", "input_len", "prefix_rate", "num_prompts",
    "completed", "duration_s", "req_throughput", "mean_ttft_ms", "median_ttft_ms",
    "p90_ttft_ms", "p99_ttft_ms", "mean_e2el_ms",
]
_RUN_TIER_COLS = [
    "vllm_prompt_tok",
    "gpu_tok", "cpu_tok", "ssd_tok", "p2p_tok", "ext_unspec_tok", "recompute_tok",
    "gpu_share", "cpu_share", "ssd_share", "p2p_share", "ext_unspec_share", "recompute_share",
]
_RUN_LMC_COLS = [
    "trace_reqs", "lmc_requested_tok", "lmc_l1_hit_tok", "lmc_l2_hit_tok",
    "lmc_miss_tok", "lmc_l1_share", "lmc_l2_share", "lmc_miss_share",
    "reqs_L1", "reqs_L2", "reqs_L1+L2", "reqs_miss", "reqs_no_trace",
    "lmc_metric_l1_tok", "lmc_metric_l2_tok",
]
_REQ_BASE_COLS = [
    "phase", "concurrency", "rep", "input_len", "prefix_rate", "req_idx", "warm_idx",
    "prompt_len", "ttft_ms", "e2el_ms", "error",
]
_REQ_LMC_COLS = [
    "session_id", "lmc_requested_tok", "lmc_hit_tok", "lmc_l1_hit_tok", "lmc_l2_hit_tok",
    "lmc_miss_tok", "tier", "lookups", "early_exit_reason",
]


def _tier_tokens(delta: dict) -> dict:
    """按 vllm:prompt_tokens_cached_by_source 拆分本轮 prompt token 的来源。"""
    src = _by_source(delta)
    prompt_tok = _pick(delta, "vllm:prompt_tokens")
    out = {"vllm_prompt_tok": prompt_tok}
    names = {"device": "gpu", "host": "cpu", "disk": "ssd", "p2p": "p2p",
             "external_unspecified": "ext_unspec"}
    cached = 0.0
    for s in _TIER_SOURCES:
        v = src.get(s)
        out[f"{names[s]}_tok"] = v
        cached += v or 0
    out["recompute_tok"] = max(prompt_tok - cached, 0) if prompt_tok is not None else None
    for s in list(names.values()) + ["recompute"]:
        out[f"{s}_share"] = _ratio(out[f"{s}_tok"], prompt_tok)
    return out


def build_sheets(runs: list[dict], traces: dict, per_request_warmup: bool, backend: str):
    use_lmc = backend == "lmcache"
    run_cols = _RUN_BASE_COLS + _RUN_TIER_COLS + (_RUN_LMC_COLS if use_lmc else []) + ["tag", "file"]
    req_cols = _REQ_BASE_COLS + (_REQ_LMC_COLS if use_lmc else [])
    runs_out, reqs_out = [], []

    for run in runs:
        d, data = run["dims"], run["data"]
        tag = d.get("tag", "")
        n = int(d.get("num_prompts", 0))
        warm_idx = d.get("warm_idx") or []
        ttfts = data.get("ttfts") or []
        lats = data.get("latencies") or []
        ilens = data.get("input_lens") or []
        errs = data.get("errors") or []

        sums = defaultdict(int)
        labels = defaultdict(int)
        for i in range(n):
            t = traces.get((tag, i)) if use_lmc else None
            if use_lmc:
                lab = _tier_label(t)
                labels[lab] += 1
                if t:
                    sums["req"] += t["requested_tokens"]
                    sums["l1"] += t["l1_hit_tokens"]
                    sums["l2"] += t["l2_hit_tokens"]
                    sums["hit"] += t["hit_tokens"]
                    sums["n"] += 1
            if d.get("phase") != "bench" and not per_request_warmup:
                continue
            row = {
                "phase": d.get("phase"), "concurrency": d.get("concurrency"),
                "rep": d.get("rep"), "input_len": d.get("input_len"),
                "prefix_rate": d.get("prefix_rate"), "req_idx": i,
                "warm_idx": warm_idx[i] if i < len(warm_idx) else (i if d.get("phase") == "warmup" else None),
                "prompt_len": ilens[i] if i < len(ilens) else None,
                "ttft_ms": round(ttfts[i] * 1000, 2) if i < len(ttfts) and ttfts[i] else None,
                "e2el_ms": round(lats[i] * 1000, 2) if i < len(lats) and lats[i] else None,
                "error": (errs[i] or None) if i < len(errs) else None,
            }
            if use_lmc:
                row.update({
                    "session_id": t["session_id"] if t else None,
                    "lmc_requested_tok": t["requested_tokens"] if t else None,
                    "lmc_hit_tok": t["hit_tokens"] if t else None,
                    "lmc_l1_hit_tok": t["l1_hit_tokens"] if t else None,
                    "lmc_l2_hit_tok": t["l2_hit_tokens"] if t else None,
                    "lmc_miss_tok": (t["requested_tokens"] - t["hit_tokens"]) if t else None,
                    "tier": lab,
                    "lookups": t["lookups"] if t else None,
                    "early_exit_reason": t["early_exit_reason"] if t else None,
                })
            reqs_out.append(row)

        delta = d.get("metrics_delta") or {}
        row = {
            "phase": d.get("phase"), "concurrency": d.get("concurrency"), "rep": d.get("rep"),
            "input_len": d.get("input_len"), "prefix_rate": d.get("prefix_rate"),
            "num_prompts": n, "completed": data.get("completed"),
            "duration_s": data.get("duration"), "req_throughput": data.get("request_throughput"),
            "mean_ttft_ms": data.get("mean_ttft_ms"), "median_ttft_ms": data.get("median_ttft_ms"),
            "p90_ttft_ms": data.get("p90_ttft_ms"), "p99_ttft_ms": data.get("p99_ttft_ms"),
            "mean_e2el_ms": data.get("mean_e2el_ms"), "tag": tag, "file": run["file"],
            **_tier_tokens(delta),
        }
        if use_lmc:
            req_tok = sums["req"]
            row.update({
                "trace_reqs": sums["n"], "lmc_requested_tok": req_tok,
                "lmc_l1_hit_tok": sums["l1"], "lmc_l2_hit_tok": sums["l2"],
                "lmc_miss_tok": req_tok - sums["hit"],
                "lmc_l1_share": _ratio(sums["l1"], req_tok),
                "lmc_l2_share": _ratio(sums["l2"], req_tok),
                "lmc_miss_share": _ratio(req_tok - sums["hit"], req_tok),
                "reqs_L1": labels["L1"], "reqs_L2": labels["L2"], "reqs_L1+L2": labels["L1+L2"],
                "reqs_miss": labels["miss"], "reqs_no_trace": labels["no_trace"],
                "lmc_metric_l1_tok": _pick(delta, "lmcache_mp_lookup_hit_l1"),
                "lmc_metric_l2_tok": _pick(delta, "lmcache_mp_lookup_hit_l2"),
            })
        runs_out.append(row)

    def key(r):
        return (r["phase"] != "warmup", r["concurrency"] or 0, r["rep"] or 0,
                r["input_len"] or 0, r["prefix_rate"] or 0)

    runs_out.sort(key=key)
    reqs_out.sort(key=lambda r: (*key(r), r["req_idx"]))
    warm = [r for r in runs_out if r["phase"] == "warmup"]
    bench = [r for r in runs_out if r["phase"] == "bench"]

    # 正式压测按 (并发, 长度, prefix_rate) 合并多次重复：时延取均值，token 量求和后再算占比
    agg: dict[tuple, list] = defaultdict(list)
    for r in bench:
        agg[(r["concurrency"], r["input_len"], r["prefix_rate"])].append(r)

    def avg(rows, col):
        vals = [x.get(col) for x in rows if isinstance(x.get(col), (int, float))]
        return round(sum(vals) / len(vals), 2) if vals else None

    def tot(rows, col):
        vals = [x.get(col) for x in rows if isinstance(x.get(col), (int, float))]
        return sum(vals) if vals else None

    sum_cols = ["concurrency", "input_len", "prefix_rate", "reps", "mean_ttft_ms",
                "median_ttft_ms", "p99_ttft_ms", "req_throughput",
                "gpu_share", "cpu_share", "ssd_share", "p2p_share", "ext_unspec_share",
                "recompute_share"]
    if use_lmc:
        sum_cols += ["lmc_l1_share", "lmc_l2_share", "lmc_miss_share",
                     "reqs_L1", "reqs_L2", "reqs_L1+L2", "reqs_miss", "reqs_no_trace"]
    sums_out = []
    for k in sorted(agg):
        rows = agg[k]
        prompt_t = tot(rows, "vllm_prompt_tok")
        r = {"concurrency": k[0], "input_len": k[1], "prefix_rate": k[2], "reps": len(rows),
             "mean_ttft_ms": avg(rows, "mean_ttft_ms"),
             "median_ttft_ms": avg(rows, "median_ttft_ms"),
             "p99_ttft_ms": avg(rows, "p99_ttft_ms"),
             "req_throughput": avg(rows, "req_throughput")}
        for s in ("gpu", "cpu", "ssd", "p2p", "ext_unspec", "recompute"):
            r[f"{s}_share"] = _ratio(tot(rows, f"{s}_tok"), prompt_t)
        if use_lmc:
            req_t = tot(rows, "lmc_requested_tok")
            r.update({
                "lmc_l1_share": _ratio(tot(rows, "lmc_l1_hit_tok"), req_t),
                "lmc_l2_share": _ratio(tot(rows, "lmc_l2_hit_tok"), req_t),
                "lmc_miss_share": _ratio(tot(rows, "lmc_miss_tok"), req_t),
                **{c: tot(rows, c) for c in
                   ("reqs_L1", "reqs_L2", "reqs_L1+L2", "reqs_miss", "reqs_no_trace")},
            })
        sums_out.append(r)

    concs = sorted({k[0] for k in agg})
    cells = sorted({(k[1], k[2]) for k in agg})

    def pivot(col):
        idx = {(r["concurrency"], r["input_len"], r["prefix_rate"]): r.get(col) for r in sums_out}
        header = ["input_len", "prefix_rate"] + [f"c{c}" for c in concs]
        return header, [[L, pr] + [idx.get((c, L, pr)) for c in concs] for (L, pr) in cells]

    def table(cols, rows):
        return cols, [[r.get(c) for c in cols] for r in rows]

    sheets = {
        "Warmup": table(run_cols, warm),
        "Bench_Summary": table(sum_cols, sums_out),
        "TTFT_mean_by_conc": pivot("mean_ttft_ms"),
        "GPU_share_by_conc": pivot("gpu_share"),
        "CPU_share_by_conc": pivot("cpu_share"),
        "SSD_share_by_conc": pivot("ssd_share"),
        "Recompute_share_by_conc": pivot("recompute_share"),
    }
    if use_lmc:
        sheets.update({
            "LMC_L1_share_by_conc": pivot("lmc_l1_share"),
            "LMC_L2_share_by_conc": pivot("lmc_l2_share"),
            "LMC_miss_share_by_conc": pivot("lmc_miss_share"),
        })
    sheets.update({
        "Bench_Runs": table(run_cols, bench),
        "PerRequest": table(req_cols, reqs_out),
        "Notes": (["note"], [[x] for x in (_NOTES_COMMON + (_NOTES_LMC if use_lmc else _NOTES_OFFLOAD))]),
    })
    return sheets


_NOTES_COMMON = [
    "gpu/cpu/ssd/p2p/ext_unspec/recompute 列来自 vLLM /metrics 的 vllm:prompt_tokens_cached_by_source（source=device/host/disk/p2p/external_unspecified），每轮前后各抓一次求差，按轮汇总，不能按条拆。",
    "*_share = 该层 token ÷ 本轮 vllm:prompt_tokens；recompute = 没有命中任何一层、需要重新计算的 token。",
    "一段 token 同时在多层都有时，vLLM 记到离显卡最远的那一层（例如 CPU 和 SSD 都有，记 SSD）。",
    "warm_idx：该 prompt 在预热中的序号，越小越早写入，越可能已被挤出 CPU 层、落到 SSD。",
]
_NOTES_OFFLOAD = [
    "当前为 OffloadingConnector 模式：host=CPU 内存层，disk=文件层（SSD）。",
    "如果 SSD 命中全部出现在 ext_unspec 列、ssd 列为 0，说明自定义的文件层模块没有声明自己是存储介质，ext_unspec 即 SSD。",
    "PerRequest 只有单条时延，没有单条分层：这种模式下 vLLM 不提供单条请求的分层命中。",
]
_NOTES_LMC = [
    "lmc_* 列来自 LMCache MP tracing 的 mp.lookup_prefetch span（MP_LOOKUP_PREFETCH_END）。",
    "lmc_l1_hit_tok：L1（LMCache CPU 内存）已有的 token；lmc_l2_hit_tok：L1 之外由 L2 adapter（磁盘/远端）补上的 token。",
    "lmc_requested_tok 只算按 chunk 对齐的部分，尾部不足一个 chunk 的 token 不参与查找。",
    "LMCache 看不到 vLLM 显卡上的 prefix cache：lmc_l1 可能与 GPU 已命中的前缀重叠。",
    "tier：L1=只从内存命中；L2=只从 L2 命中；L1+L2=前段内存后段 L2；miss=没命中；no_trace=没对上 span（看 collector 是否丢 span、x-request-id 是否透传）。",
    "lmc_metric_l1/l2_tok：LMCache OTel counter 按轮差值（推送间隔 10s，作交叉校验）。",
]


def write_sheets(sheets: dict, output: str) -> None:
    try:
        from openpyxl import Workbook

        wb = Workbook()
        wb.remove(wb.active)
        for name, (header, rows) in sheets.items():
            ws = wb.create_sheet(title=name[:31])
            ws.append(header)
            for row in rows:
                ws.append(row)
        wb.save(output)
        print(f"[OK] Excel → {output}")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] 写 Excel 失败（{e}），降级为 CSV")
        base = os.path.splitext(output)[0]
        for name, (header, rows) in sheets.items():
            p = f"{base}__{name}.csv"
            with open(p, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)
            print(f"[OK] CSV → {p}")


def cmd_excel(args) -> None:
    runs = load_runs(args.input_dir)
    if not runs:
        print(f"[ERR] {args.input_dir} 下没有带 _tier_dims 的结果 JSON")
        sys.exit(1)
    for run in runs:
        f = run["dims"].get("idx_file")
        if f and os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                run["dims"]["warm_idx"] = json.load(fh)
    traces: dict = {}
    if args.backend == "lmcache":
        trace_paths = []
        for pat in args.trace:
            trace_paths.extend(sorted(glob.glob(pat)))
        if not trace_paths:
            print("[WARN] 没找到 trace 文件，L1/L2 列将为空（检查 collector 的 file exporter 路径）")
        traces = load_traces(trace_paths)
    write_sheets(
        build_sheets(runs, traces, args.per_request_warmup, args.backend), args.output
    )


# -------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen")
    g.add_argument("--tokenizer", required=True)
    g.add_argument("--tokenizer-mode", default="auto")
    g.add_argument("--trust-remote-code", action="store_true")
    g.add_argument("--length", type=int, required=True)
    g.add_argument("--prefix-len", type=int, required=True)
    g.add_argument("--num", type=int, required=True)
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--output-len", type=int, default=8)
    g.add_argument("--out", required=True)
    g.set_defaults(func=cmd_gen)

    s = sub.add_parser("subset")
    s.add_argument("--src", required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--perm-seed", type=int, required=True)
    s.add_argument("--offset", type=int, required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_subset)

    c = sub.add_parser("scrape")
    c.add_argument("--url", action="append", default=[])
    c.add_argument("--api-key", default="")
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_scrape)

    i = sub.add_parser("inject")
    i.add_argument("--result", required=True)
    i.add_argument("--dims", required=True)
    i.add_argument("--before", default="")
    i.add_argument("--after", default="")
    i.set_defaults(func=cmd_inject)

    e = sub.add_parser("excel")
    e.add_argument("--input-dir", required=True)
    e.add_argument("--trace", action="append", default=[])
    e.add_argument("--output", required=True)
    e.add_argument("--per-request-warmup", action="store_true")
    e.add_argument("--backend", choices=["offloading", "lmcache"], default="offloading")
    e.set_defaults(func=cmd_excel)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
