#!/usr/bin/env python3
"""
torch.profiler trace（*.trace.json.gz）→ 核心耗时分析 + 甘特图 + 自动诊断，和 nsys_report.py 同一套产物。
只依赖 Python 标准库。

做法：把各 rank 的 Chrome trace 转成 nsys 导出的 SQLite 表结构（kernel / memcpy / memset / CUDA API /
NVTX），再交给 nsys_report.analyze()，所以分析口径、目录结构、诊断规则和 nsys 完全一致。

输入：torch_profile_bench.sh 输出目录里的 traces/（每个 rank 一份），也可以直接给若干个 trace 文件。
  · vllm  ：<PREFIX>_dp0_pp0_tp<r>_..._rank<r>.<ts>.pt.trace.json.gz；*.async_llm.* 是前端进程，没有 kernel，自动跳过
  · sglang：<PREFIX>-<id>-TP-<r>[-EXTEND|-DECODE].trace.json.gz；同一 rank 的 EXTEND / DECODE 会合到一张卡上，
            merged trace（MERGE_PROFILES=1）和单 rank trace 重复，自动跳过

用法：
  python3 tools/torch_report.py OUT_DIR/traces                       # 自动模式，产物写到 OUT_DIR/report/
  python3 tools/torch_report.py OUT_DIR/traces --range-ms 900:1500 -o X_decode
  python3 tools/torch_report.py a.trace.json.gz b.trace.json.gz -o out

产物（-o 目录下）：
  <运行目录名>.sqlite            转换后的 SQLite（nsys 表结构，可直接写 SQL）；trace 没变时复用，--rebuild 强制重建
  diagnosis.md / diagnosis.json  自动诊断
  full/ steady/ decode/          分阶段 summary.md + timeline.svg + trace.json，含义同 nsys_report.py

口径差异：
  · torch trace 的时间单位是 us（浮点），转成 ns 整数；同一台机器上各 rank 共用一个时钟，可以直接对齐。
  · NVTX 表放的是 user_annotation（vLLM step 的 execute_context_*、CompiledFxGraph 等 record_function 区间），
    不放 aten::* 等 cpu_op；cpu_op 的汇总见 torch_profile_bench.sh 生成的 *.cpu_op_summary.csv。
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsys_report as nr  # noqa: E402

MEMCPY_KINDS = {v: k for k, v in nr.MEMCPY_KIND.items()}
CLOCK_SKEW_WARN_MS = 1000.0
# 与 nsys 导出的 ENUM_CUDA_MEM_KIND 取值一致；torch 的 memcpy 名字形如 "Memcpy HtoD (Pageable -> Device)"
MEM_KINDS = {"pageable": 0, "pinned": 1, "device": 2, "array": 3, "managed": 4, "unknown": 7}
MEM_KIND_RE = re.compile(r"\((\w+)\s*->\s*(\w+)\)")

SCHEMA = f"""
CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
CREATE TABLE {nr.KERNEL_T} (start INTEGER, "end" INTEGER, deviceId INTEGER, streamId INTEGER,
    shortName INTEGER, demangledName INTEGER, globalPid INTEGER, correlationId INTEGER);
CREATE TABLE {nr.MEMCPY_T} (start INTEGER, "end" INTEGER, deviceId INTEGER, streamId INTEGER,
    copyKind INTEGER, bytes INTEGER, srcKind INTEGER, dstKind INTEGER, correlationId INTEGER);
CREATE TABLE ENUM_CUDA_MEM_KIND (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
CREATE TABLE {nr.MEMSET_T} (start INTEGER, "end" INTEGER, deviceId INTEGER, streamId INTEGER, bytes INTEGER);
CREATE TABLE {nr.RUNTIME_T} (start INTEGER, "end" INTEGER, globalTid INTEGER, nameId INTEGER,
    correlationId INTEGER);
CREATE TABLE {nr.NVTX_T} (start INTEGER, "end" INTEGER, text TEXT, textId INTEGER, globalTid INTEGER,
    eventType INTEGER);
CREATE TABLE ThreadNames (nameId INTEGER, globalTid INTEGER);
CREATE TABLE PROCESSES (globalPid INTEGER, pid INTEGER, name TEXT);
CREATE TABLE TraceFiles (path TEXT, rank INTEGER, device INTEGER, kernels INTEGER,
    first_kernel_ns INTEGER, last_kernel_ns INTEGER);
"""


def short_name(name: str) -> str:
    """模仿 nsys 的 shortName：去掉返回类型、模板参数、参数列表和命名空间。"""
    s = name.replace("(anonymous namespace)", "anon")
    if s.startswith("void "):
        s = s[5:]
    depth, out = 0, []
    for ch in s:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(depth - 1, 0)
        elif depth == 0:
            if ch == "(":
                break
            out.append(ch)
    base = "".join(out).strip().rsplit("::", 1)[-1].strip()
    return base or name


def global_tid(pid: int, tid: int) -> int:
    return ((pid & 0xFFFFFF) << 24) | (tid & 0xFFFFFF)


_BIG_TIDS: dict[tuple[int, int], int] = {}


def cpu_tid(pid: int, tid: int) -> int:
    """nsys 的 globalTid 只给 tid 留 24 位；torch trace 里有的线程 id 是 pthread 句柄那种大数，换成紧凑编号。"""
    if 0 <= tid <= 0xFFFFFF:
        return global_tid(pid, tid)
    key = (pid, tid)
    if key not in _BIG_TIDS:
        _BIG_TIDS[key] = 0xFFFFFF - len(_BIG_TIDS)
    return global_tid(pid, _BIG_TIDS[key])


def find_traces(inputs: list[str]) -> list[str]:
    files = []
    for p in inputs:
        if os.path.isdir(p):
            files += glob.glob(os.path.join(p, "**", "*.json.gz"), recursive=True)
            files += glob.glob(os.path.join(p, "**", "*.json"), recursive=True)
        elif os.path.isfile(p):
            files.append(p)
        else:
            sys.exit(f"[ERR] 找不到 {p}")
    files = sorted({os.path.abspath(f) for f in files if "merged" not in os.path.basename(f).lower()})
    if not files:
        sys.exit(f"[ERR] {' '.join(inputs)} 下没有 *.trace.json(.gz)")
    return files


def load_trace(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {"traceEvents": data}


def rank_of(path: str, data: dict, fallback: int) -> int:
    rank = (data.get("distributedInfo") or {}).get("rank")
    if isinstance(rank, int):
        return rank
    m = re.search(r"TP-(\d+)|rank(\d+)", os.path.basename(path))
    return int(m[1] or m[2]) if m else fallback


class Builder:
    def __init__(self, path: str):
        if os.path.exists(path):
            os.remove(path)
        self.con = sqlite3.connect(path)
        self.con.executescript(SCHEMA)
        self.strings: dict[str, int] = {}
        self.spans: dict[int, list[tuple[int, int, str]]] = {}

    def sid(self, s: str) -> int:
        i = self.strings.get(s)
        if i is None:
            i = self.strings[s] = len(self.strings) + 1
        return i

    def add_file(self, path: str, idx: int) -> bool:
        data = load_trace(path)
        events = data.get("traceEvents") or []
        rank = rank_of(path, data, idx)
        name = os.path.basename(path)
        kernels, memcpy, memset, runtime, nvtx = [], [], [], [], []
        cpu_procs: dict[int, str] = {}
        cpu_threads: set[tuple[int, int]] = set()
        for e in events:
            ph, cat = e.get("ph"), e.get("cat")
            if ph == "M" and e.get("name") == "process_name" and isinstance(e.get("pid"), int):
                cpu_procs.setdefault(e["pid"], (e.get("args") or {}).get("name", ""))
                continue
            if ph != "X" or "dur" not in e:
                continue
            s = int(round(e["ts"] * 1000))
            t = s + int(round(e["dur"] * 1000))
            a = e.get("args") or {}
            if cat == "kernel":
                full = e.get("name", "")
                kernels.append((s, t, a.get("device", e.get("pid")), a.get("stream", e.get("tid")),
                                self.sid(short_name(full)), self.sid(full), None, a.get("correlation")))
            elif cat == "gpu_memcpy":
                kind = next((v for k, v in MEMCPY_KINDS.items() if k in e.get("name", "")), 0)
                mk = MEM_KIND_RE.search(e.get("name", ""))
                src_k, dst_k = ((MEM_KINDS.get(mk[1].lower(), 7), MEM_KINDS.get(mk[2].lower(), 7)) if mk
                                else (None, None))
                memcpy.append((s, t, a.get("device", e.get("pid")), a.get("stream", e.get("tid")),
                               kind, a.get("bytes", 0), src_k, dst_k, a.get("correlation")))
            elif cat == "gpu_memset":
                memset.append((s, t, a.get("device", e.get("pid")), a.get("stream", e.get("tid")),
                               a.get("bytes", 0)))
            elif cat in ("cuda_runtime", "cuda_driver") and isinstance(e.get("pid"), int):
                runtime.append((s, t, cpu_tid(e["pid"], e["tid"]), self.sid(e.get("name", "")),
                                a.get("correlation")))
                cpu_threads.add((e["pid"], e["tid"]))
            elif cat == "user_annotation" and isinstance(e.get("pid"), int):
                text = e.get("name", "")
                nvtx.append((s, t, None, self.sid(text), cpu_tid(e["pid"], e["tid"]), 59))
                cpu_threads.add((e["pid"], e["tid"]))
        del events, data

        if not kernels:
            print(f"  跳过 {name}：没有 GPU kernel（前端 / 纯 CPU 进程）")
            return False
        devs = {k[2] for k in kernels}
        first, last = min(k[0] for k in kernels), max(k[1] for k in kernels)
        for dev in devs:
            for f0, f1, other in self.spans.get(dev, []):
                if first < f1 and last > f0:
                    print(f"  跳过 {name}：GPU{dev} 的时间段和 {other} 重叠（重复 / 合并过的 trace）")
                    return False
        for dev in devs:
            self.spans.setdefault(dev, []).append((first, last, name))
        if cpu_threads:
            gpid = global_tid(min(p for p, _ in cpu_threads), 0)
            kernels = [k[:6] + (gpid,) + k[7:] for k in kernels]

        c = self.con
        c.executemany(f"INSERT INTO {nr.KERNEL_T} VALUES (?,?,?,?,?,?,?,?)", kernels)
        c.executemany(f"INSERT INTO {nr.MEMCPY_T} VALUES (?,?,?,?,?,?,?,?,?)", memcpy)
        c.executemany(f"INSERT INTO {nr.MEMSET_T} VALUES (?,?,?,?,?)", memset)
        c.executemany(f"INSERT INTO {nr.RUNTIME_T} VALUES (?,?,?,?,?)", runtime)
        c.executemany(f"INSERT INTO {nr.NVTX_T} VALUES (?,?,?,?,?,?)", nvtx)
        others = 0
        for pid, tid in sorted(cpu_threads):
            if pid == tid:
                label = f"rank{rank} main"
            else:
                others += 1
                label = f"rank{rank} 线程{others}"
            c.execute("INSERT INTO ThreadNames VALUES (?,?)", (self.sid(label), cpu_tid(pid, tid)))
        for pid in sorted({p for p, _ in cpu_threads}):
            c.execute("INSERT INTO PROCESSES VALUES (?,?,?)",
                      (global_tid(pid, 0), pid, f"rank{rank} {cpu_procs.get(pid, '')}".strip()))
        dev_list = sorted(devs)
        c.execute("INSERT INTO TraceFiles VALUES (?,?,?,?,?,?)",
                  (path, rank, dev_list[0] if len(dev_list) == 1 else -1, len(kernels), first, last))
        print(f"  rank{rank} GPU{','.join(map(str, dev_list))}：{len(kernels):,} kernel，"
              f"{len(runtime):,} CUDA API，{len(nvtx):,} annotation  ← {name}")
        return True

    def finish(self) -> None:
        self.con.executemany("INSERT INTO StringIds VALUES (?,?)", ((i, s) for s, i in self.strings.items()))
        self.con.executemany("INSERT INTO ENUM_CUDA_MEM_KIND VALUES (?,?,?)",
                             ((i, f"CUDA_MEMOPR_MEMORY_KIND_{k.upper()}", k) for k, i in MEM_KINDS.items()))
        for t in (nr.KERNEL_T, nr.MEMCPY_T, nr.MEMSET_T, nr.RUNTIME_T, nr.NVTX_T):
            self.con.execute(f"CREATE INDEX idx_{t}_start ON {t}(start)")
        self.con.commit()
        firsts = [r[0] for r in self.con.execute(
            "SELECT MIN(first_kernel_ns) FROM TraceFiles GROUP BY rank")]
        if firsts and (max(firsts) - min(firsts)) / 1e6 > CLOCK_SKEW_WARN_MS:
            print(f"[WARN] 各 rank 第一个 kernel 的时间相差 {(max(firsts) - min(firsts)) / 1e6:,.0f} ms："
                  f"可能是多机 trace，时钟没对齐，卡间对比（通信、卡间等待）不可信")
        self.con.close()


def build_sqlite(files: list[str], path: str) -> None:
    print(f"[convert] {len(files)} 个 trace → {path}")
    b = Builder(path)
    used = sum(b.add_file(f, i) for i, f in enumerate(files))
    if not used:
        b.con.close()
        os.remove(path)
        sys.exit("[ERR] 没有一份 trace 带 GPU kernel：检查 profiler 是否开了 CUDA activity")
    b.finish()


def up_to_date(sqlite_path: str, files: list[str]) -> bool:
    if not os.path.exists(sqlite_path):
        return False
    try:
        con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        recorded = {r[0] for r in con.execute("SELECT path FROM TraceFiles")}
        con.close()
    except sqlite3.Error:
        return False
    mtime = os.path.getmtime(sqlite_path)
    return recorded <= set(files) and all(os.path.getmtime(f) < mtime for f in files)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="torch.profiler trace → 分阶段报告（summary.md / timeline.svg / trace.json）+ 自动诊断")
    ap.add_argument("inputs", nargs="+", help="traces/ 目录，或若干个 *.trace.json(.gz)")
    ap.add_argument("-o", "--out-dir", help="输出目录，默认 traces/ 的上一级目录下的 report/")
    ap.add_argument("--rebuild", action="store_true", help="忽略已有的 .sqlite，重新转换")
    nr.add_report_args(ap)
    args = ap.parse_args()

    files = find_traces(args.inputs)
    first = args.inputs[0]
    base = os.path.dirname(os.path.abspath(first.rstrip("/"))) if os.path.isdir(first) else \
        os.path.dirname(os.path.dirname(os.path.abspath(first)))
    out_dir = args.out_dir or os.path.join(base, "report")
    os.makedirs(out_dir, exist_ok=True)
    sqlite_path = os.path.join(out_dir, f"{os.path.basename(base) or 'torch_trace'}.sqlite")
    if args.rebuild or not up_to_date(sqlite_path, files):
        build_sqlite(files, sqlite_path)
    else:
        print(f"[convert] 复用 {sqlite_path}（trace 没变；--rebuild 强制重建）")

    nr.PROFILER = "torch profiler"
    nr.PROFILE_CAVEAT = nr.TORCH_CAVEAT
    nr.analyze(args, nr.Db(sqlite_path), sqlite_path, out_dir)


if __name__ == "__main__":
    main()
