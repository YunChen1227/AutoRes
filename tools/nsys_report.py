#!/usr/bin/env python3
"""
nsys 报告（SQLite）→ 核心耗时分析 + 甘特图，给没有 Nsight Systems GUI 的机器用。
只依赖 Python 标准库，可直接在离线压测机上跑。

输入：nsys_profile_bench.sh 输出目录里的 <NAME>.sqlite（nsys stats 时自动导出）。
      只有 .nsys-rep 时先导出：nsys export --type sqlite --output X.sqlite X.nsys-rep

用法：
  python3 tools/nsys_report.py OUT_DIR/vllm_c16_i2048_o256.sqlite          # 自动模式（推荐）
  python3 tools/nsys_report.py X.sqlite --range-ms 3150:3590 -o X_decode   # 手动模式：只分析指定区间
  python3 tools/nsys_report.py X.sqlite --svg-start-ms 1200 --svg-ms 20 --gpus 0,1

自动模式（不给 --range-ms）产物，默认写到 sqlite 同目录的 <NAME>_report/：
  diagnosis.md / diagnosis.json  规则诊断结论 + 证据数字 + 分阶段对比
  full/     整个采集区间
  steady/   去掉冷启动（最后一次 > 2ms 的 kernel 懒加载 / JIT API 之后），有冷启动才生成
  decode/   冷启动之后最长的一段连续纯 decode step（vLLM NVTX），认得出才生成
手动模式只生成一个目录。每个阶段目录里：
  summary.md    各卡忙碌率 / 空泡分布 / 暴露通信 / kernel 分类占比 / Top kernel / Memcpy / CUDA API / NVTX
  timeline.svg  甘特图（矢量图）：浏览器直接打开，鼠标悬停色块看 kernel 名和耗时；可打印成 PDF
  trace.json    Chrome Trace 格式：拖进 https://ui.perfetto.dev 可交互缩放（在浏览器本地解析，不上传）

口径：
  · 时间都相对“第一个 kernel 开始”（≈ cudaProfilerStart 之后），单位 ms。
  · 忙碌率 = 该卡所有 stream 上 kernel 区间的并集 / 该卡首末 kernel 跨度；不含 memcpy。
  · 分类占比的分母是所有卡 kernel 耗时之和（多 stream 并行时各自计入）。
  · 暴露通信 = 通信 kernel 区间中没有被计算 kernel 覆盖的部分，即真正卡在关键路径上的通信。
  · kernel 分类靠名字正则（CATEGORIES），只是粗分；新 kernel 归不进去会落到“其他”，按需补规则。
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import sqlite3
import statistics
import sys
from array import array
from collections import defaultdict

KERNEL_T = "CUPTI_ACTIVITY_KIND_KERNEL"
MEMCPY_T = "CUPTI_ACTIVITY_KIND_MEMCPY"
MEMSET_T = "CUPTI_ACTIVITY_KIND_MEMSET"
RUNTIME_T = "CUPTI_ACTIVITY_KIND_RUNTIME"
NVTX_T = "NVTX_EVENTS"

COMM = "通信"
OTHER = "其他"
MEM = "Memcpy/Memset"
API = "CUDA API"
NVTX = "NVTX"
# 按顺序匹配，先命中先归类：通信放最前（避免 reduce_scatter 落进访存），grouped GEMM 归 MoE
CATEGORIES = [
    (COMM, r"nccl|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|cross_device|custom_ar"
           r"|one_shot|two_shot|deep_?ep|nvshmem|mnnvl|lamport", "#d62728"),
    ("Attention", r"flash|fmha|attention|attn|mla|flashinfer|paged|indexer|kda|delta_rule|gated_delta",
     "#1f77b4"),
    ("MoE", r"moe|expert|topk|top_k|grouped|routing|router|permute", "#9467bd"),
    ("GEMM", r"gemm|cutlass|cublas|nvjet|xmma|matmul|wgmma|splitk|sm90_|sm100_", "#2ca02c"),
    ("Norm", r"norm", "#8c564b"),
    ("RoPE", r"rotary|rope", "#e377c2"),
    ("量化", r"quant|fp8|fp4|e4m3|scale", "#bcbd22"),
    ("采样", r"sampl|softmax|argmax|argsort|sort|penalt|logit|multinomial", "#17becf"),
    ("访存/逐元素", r"elementwise|vectorized|copy|concat|cat_|index|gather|scatter|fill|reduce"
                 r"|cast|transpose|kv_cache|reshape|act_and_mul|silu|gelu|activation", "#7f7f7f"),
]
_CAT_RE = [(name, re.compile(pat)) for name, pat, _ in CATEGORIES]
COLORS = {name: color for name, _, color in CATEGORIES}
COLORS.update({OTHER: "#c7c7c7", MEM: "#ff7f0e", API: "#aec7e8", NVTX: "#ffbb78"})
CAT_ORDER = [name for name, _, _ in CATEGORIES] + [OTHER, MEM, API]

MEMCPY_KIND = {0: "Unknown", 1: "HtoD", 2: "DtoH", 3: "HtoA", 4: "AtoH", 5: "AtoA",
               6: "AtoD", 7: "DtoA", 8: "DtoD", 9: "HtoH", 10: "PtoP"}
GAP_BUCKETS = [(10_000, "<10us"), (100_000, "10-100us"), (1_000_000, "0.1-1ms"), (math.inf, ">1ms")]

# 报告标题 / 采集开销提示；torch_report.py 复用本模块时会改成 torch profiler 的口径
PROFILER = "nsys"
PROFILE_CAVEAT = (["--cuda-graph-trace=node 会把 graph 拆成单个 kernel 记录，kernel 和 API 耗时都偏大"],
                  ["看占比、相对变化和时间线形状；吞吐、延迟的绝对值以不开 profile 的 bench 为准"])


def categorize(*names: str) -> str:
    text = " ".join(n for n in names if n).lower()
    for name, rx in _CAT_RE:
        if rx.search(text):
            return name
    return OTHER


def split_tid(global_tid: int) -> tuple[int, int]:
    return (global_tid >> 24) & 0xFFFFFF, global_tid & 0xFFFFFF


def fmt_ms(ns: float) -> str:
    return f"{ns / 1e6:,.2f}"


def fmt_us(ns: float) -> str:
    return f"{ns / 1e3:,.1f}"


def pct(part: float, whole: float) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "-"


def md_name(name: str, limit: int = 100) -> str:
    name = name if len(name) <= limit else name[: limit - 1] + "…"
    return "`" + name.replace("|", "\\|").replace("`", "'") + "`"


class Db:
    def __init__(self, path: str):
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.tables = {r[0] for r in self.con.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        self._strings: dict[int, str] | None = None

    def has(self, table: str) -> bool:
        return table in self.tables

    def cols(self, table: str) -> set[str]:
        return {r[1] for r in self.con.execute(f"PRAGMA table_info({table})")}

    def q(self, sql: str, args: tuple = ()):
        return self.con.execute(sql, args)

    def s(self, sid) -> str:
        if self._strings is None:
            self._strings = dict(self.q("SELECT id, value FROM StringIds")) if self.has("StringIds") else {}
        if sid is None:
            return ""
        return self._strings.get(sid, str(sid))


class DevStat:
    """单卡 kernel 区间的流式统计（输入须按 start 升序）。"""

    def __init__(self, dev: int, first: int):
        self.dev = dev
        self.first = first
        self.last = first
        self.count = 0
        self.busy = 0
        self.gap_n = [0] * len(GAP_BUCKETS)
        self.gap_t = [0] * len(GAP_BUCKETS)
        self.comm = array("q")      # 通信 kernel 并集，扁平 [s0, e0, s1, e1, ...]
        self.compute = array("q")   # 非通信 kernel 并集
        self._cur: list[int] | None = None

    def add(self, s: int, e: int, is_comm: bool) -> None:
        self.count += 1
        self.last = max(self.last, e)
        cur = self._cur
        if cur is None:
            self._cur = [s, e]
        elif s <= cur[1]:
            cur[1] = max(cur[1], e)
        else:
            self.busy += cur[1] - cur[0]
            gap = s - cur[1]
            for i, (limit, _) in enumerate(GAP_BUCKETS):
                if gap < limit:
                    self.gap_n[i] += 1
                    self.gap_t[i] += gap
                    break
            self._cur = [s, e]
        _push(self.comm if is_comm else self.compute, s, e)

    def finish(self) -> None:
        if self._cur is not None:
            self.busy += self._cur[1] - self._cur[0]
            self._cur = None

    @property
    def span(self) -> int:
        return self.last - self.first

    @property
    def comm_time(self) -> int:
        return _union_len(self.comm)

    @property
    def exposed_comm(self) -> int:
        return self.comm_time - _overlap_len(self.comm, self.compute)


def _push(arr: array, s: int, e: int) -> None:
    if arr and s <= arr[-1]:
        if e > arr[-1]:
            arr[-1] = e
    else:
        arr.append(s)
        arr.append(e)


def _union_len(arr: array) -> int:
    return sum(arr[1::2]) - sum(arr[0::2])


def _overlap_len(a: array, b: array) -> int:
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i], b[j]), min(a[i + 1], b[j + 1])
        if hi > lo:
            total += hi - lo
        if a[i + 1] < b[j + 1]:
            i += 2
        else:
            j += 2
    return total


class Report:
    def __init__(self, db: Db, top: int, range_ms: tuple[float, float] | None):
        self.db = db
        self.top = top
        if not db.has(KERNEL_T):
            sys.exit(f"[ERR] SQLite 里没有 {KERNEL_T}：采集时没抓到 kernel（检查 --trace 是否含 cuda）")
        # 所有相对时间都以整份报告的第一个 kernel 为 0，--range-ms 和甘特图坐标共用这一基准
        self.t0 = db.q(f"SELECT MIN(start) FROM {KERNEL_T}").fetchone()[0]
        if self.t0 is None:
            sys.exit(f"[ERR] {KERNEL_T} 是空表")
        self.range_ms = range_ms
        self.rng = None if range_ms is None else (self.t0 + int(range_ms[0] * 1e6), self.t0 + int(range_ms[1] * 1e6))
        kcols = db.cols(KERNEL_T)
        self.k_short = "shortName" if "shortName" in kcols else "demangledName"
        self.k_dem = "demangledName" if "demangledName" in kcols else self.k_short
        self.catmap: dict[tuple, str] = {}
        self.name_stat: dict[tuple, list] = {}        # (sid, did) -> [count, total, max]
        self.dev_cat: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.cat_stat: dict[str, list] = defaultdict(lambda: [0, 0])
        self.devs: dict[int, DevStat] = {}
        self.thread_names: dict[int, str] = {}
        self.proc_names: dict[int, str] = {}

    def cond(self, alias: str = "") -> tuple[str, tuple]:
        """--range-ms 过滤条件（按事件开始时间），拼在 WHERE 1=1 后面。"""
        if self.rng is None:
            return "", ()
        col = f"{alias}.start" if alias else "start"
        return f" AND {col} >= ? AND {col} < ?", self.rng

    # ---------------- 汇总 ----------------
    def load(self) -> None:
        db = self.db
        where, args = self.cond()
        rows = db.q(f'SELECT deviceId, {self.k_short}, {self.k_dem}, COUNT(*), SUM("end" - start), '
                    f'MAX("end" - start) FROM {KERNEL_T} WHERE 1=1{where} '
                    f'GROUP BY deviceId, {self.k_short}, {self.k_dem}', args)
        for dev, sid, did, cnt, tot, mx in rows:
            key = (sid, did)
            cat = self.catmap.get(key)
            if cat is None:
                cat = self.catmap[key] = categorize(db.s(sid), db.s(did))
            st = self.name_stat.setdefault(key, [0, 0, 0])
            st[0] += cnt
            st[1] += tot
            st[2] = max(st[2], mx)
            self.dev_cat[dev][cat] += tot
            self.cat_stat[cat][0] += cnt
            self.cat_stat[cat][1] += tot

        cur = db.q(f'SELECT deviceId, start, "end", {self.k_short}, {self.k_dem} FROM {KERNEL_T} '
                   f'WHERE 1=1{where} ORDER BY deviceId, start', args)
        for dev, s, e, sid, did in cur:
            st = self.devs.get(dev)
            if st is None:
                st = self.devs[dev] = DevStat(dev, s)
            st.add(s, e, self.catmap[(sid, did)] == COMM)
        if not self.devs:
            sys.exit("[ERR] --range-ms 范围内没有 kernel")
        for st in self.devs.values():
            st.finish()
        # 分析区间：实际有 kernel 的首末时刻（不指定 --range-ms 时就是整个采集窗口）
        self.a = min(st.first for st in self.devs.values())
        self.b = max(st.last for st in self.devs.values())

        if db.has("ThreadNames"):
            for name_id, gtid in db.q("SELECT nameId, globalTid FROM ThreadNames"):
                self.thread_names[gtid] = db.s(name_id)
        if db.has("PROCESSES") and {"globalPid", "name"} <= db.cols("PROCESSES"):
            for gpid, name in db.q("SELECT globalPid, name FROM PROCESSES"):
                self.proc_names[split_tid(gpid)[0]] = os.path.basename(name or "")

    def memcpy_rows(self) -> list[tuple]:
        out = []
        where, args = self.cond()
        if self.db.has(MEMCPY_T):
            for dev, kind, cnt, tot, nbytes in self.db.q(
                    f'SELECT deviceId, copyKind, COUNT(*), SUM("end" - start), SUM(bytes) '
                    f'FROM {MEMCPY_T} WHERE 1=1{where} GROUP BY deviceId, copyKind', args):
                out.append((dev, "Memcpy " + MEMCPY_KIND.get(kind, str(kind)), cnt, tot, nbytes or 0))
        if self.db.has(MEMSET_T):
            for dev, cnt, tot, nbytes in self.db.q(
                    f'SELECT deviceId, COUNT(*), SUM("end" - start), SUM(bytes) FROM {MEMSET_T} '
                    f'WHERE 1=1{where} GROUP BY deviceId', args):
                out.append((dev, "Memset", cnt, tot, nbytes or 0))
        return sorted(out)

    def api_rows(self) -> list[tuple]:
        if not self.db.has(RUNTIME_T):
            return []
        agg: dict[str, list] = defaultdict(lambda: [0, 0, 0])
        where, args = self.cond()
        for name_id, cnt, tot, mx in self.db.q(
                f'SELECT nameId, COUNT(*), SUM("end" - start), MAX("end" - start) '
                f'FROM {RUNTIME_T} WHERE 1=1{where} GROUP BY nameId', args):
            a = agg[re.sub(r"_v\d+$", "", self.db.s(name_id))]
            a[0] += cnt
            a[1] += tot
            a[2] = max(a[2], mx)
        return sorted(((n, *v) for n, v in agg.items()), key=lambda r: -r[2])[: self.top]

    def nvtx_text_expr(self) -> tuple[str, str]:
        cols = self.db.cols(NVTX_T)
        if "textId" in cols and self.db.has("StringIds"):
            return "COALESCE(e.text, s.value)", "LEFT JOIN StringIds s ON s.id = e.textId"
        return "e.text", ""

    def nvtx_rows(self) -> list[tuple]:
        if not self.db.has(NVTX_T):
            return []
        text, join = self.nvtx_text_expr()
        where, args = self.cond("e")
        return self.db.q(
            f'SELECT {text} AS t, COUNT(*), SUM(e."end" - e.start), MAX(e."end" - e.start) '
            f'FROM {NVTX_T} e {join} WHERE e."end" IS NOT NULL AND e."end" > e.start{where} '
            f'GROUP BY t ORDER BY 3 DESC LIMIT ?', (*args, self.top)).fetchall()

    def step_rows(self, limit: int = 80) -> tuple[int | None, list[tuple]]:
        """一个 worker 线程上的 NVTX range，按时间排，用来认 step、挑稳态区间。
        优先选 vLLM step range（execute_*）最多的线程且只列 step（step 里嵌套的 range 不列），
        没有就选 NVTX range 最多的线程、列全部 range。limit=-1 不限条数。"""
        if not self.db.has(NVTX_T):
            return None, []
        where, args = self.cond("e")
        text, join = self.nvtx_text_expr()
        step_only = f" AND {text} LIKE 'execute_%'"
        row = self.db.q(f'SELECT e.globalTid FROM {NVTX_T} e {join} WHERE e."end" IS NOT NULL'
                        f'{step_only}{where} GROUP BY e.globalTid ORDER BY COUNT(*) DESC LIMIT 1', args).fetchone()
        if row is None:
            step_only = ""
            row = self.db.q(f'SELECT e.globalTid FROM {NVTX_T} e WHERE e."end" IS NOT NULL{where} '
                            f'GROUP BY e.globalTid ORDER BY COUNT(*) DESC LIMIT 1', args).fetchone()
        if row is None:
            return None, []
        rows = self.db.q(f'SELECT e.start, e."end", {text} FROM {NVTX_T} e {join} '
                         f'WHERE e.globalTid = ? AND e."end" IS NOT NULL{step_only}{where} '
                         f'ORDER BY e.start LIMIT ?', (row[0], *args, limit)).fetchall()
        return row[0], rows

    # ---------------- 时间窗内的明细（甘特图 / trace 用） ----------------
    def window(self, w0: int, w1: int, gpus: set[int] | None):
        db = self.db
        gpu_lanes: dict[tuple, list] = defaultdict(list)
        for dev, stream, s, e, sid, did in db.q(
                f'SELECT deviceId, streamId, start, "end", {self.k_short}, {self.k_dem} FROM {KERNEL_T} '
                f'WHERE start < ? AND "end" > ?', (w1, w0)):
            if gpus is None or dev in gpus:
                gpu_lanes[(dev, stream)].append((s, e, db.s(sid), self.catmap[(sid, did)]))
        if db.has(MEMCPY_T):
            for dev, stream, s, e, kind, nbytes in db.q(
                    f'SELECT deviceId, streamId, start, "end", copyKind, bytes FROM {MEMCPY_T} '
                    f'WHERE start < ? AND "end" > ?', (w1, w0)):
                if gpus is None or dev in gpus:
                    name = f"Memcpy {MEMCPY_KIND.get(kind, kind)} {nbytes or 0:,} B"
                    gpu_lanes[(dev, stream)].append((s, e, name, MEM))
        if db.has(MEMSET_T):
            for dev, stream, s, e, nbytes in db.q(
                    f'SELECT deviceId, streamId, start, "end", bytes FROM {MEMSET_T} '
                    f'WHERE start < ? AND "end" > ?', (w1, w0)):
                if gpus is None or dev in gpus:
                    gpu_lanes[(dev, stream)].append((s, e, f"Memset {nbytes or 0:,} B", MEM))

        cpu_lanes: dict[int, list] = defaultdict(list)
        if db.has(RUNTIME_T):
            for gtid, s, e, name_id in db.q(
                    f'SELECT globalTid, start, "end", nameId FROM {RUNTIME_T} WHERE start < ? AND "end" > ?',
                    (w1, w0)):
                cpu_lanes[gtid].append((s, e, re.sub(r"_v\d+$", "", db.s(name_id)), API))
        nvtx_lanes: dict[int, list] = defaultdict(list)
        if db.has(NVTX_T):
            text, join = self.nvtx_text_expr()
            for gtid, s, e, t in db.q(
                    f'SELECT e.globalTid, e.start, e."end", {text} FROM {NVTX_T} e {join} '
                    f'WHERE e."end" IS NOT NULL AND e.start < ? AND e."end" > ?', (w1, w0)):
                nvtx_lanes[gtid].append((s, e, t or "", NVTX))
        return gpu_lanes, cpu_lanes, nvtx_lanes

    def thread_label(self, gtid: int) -> str:
        pid, tid = split_tid(gtid)
        name = (self.thread_names.get(gtid) or self.proc_names.get(pid) or "thread")[:20]
        return f"CPU {name} {tid}" if tid == pid else f"CPU {name} {pid}:{tid}"

    def rel_ms(self, t: int) -> float:
        return (t - self.t0) / 1e6

    # ---------------- 结构化指标（自动诊断 / diagnosis.json 用） ----------------
    def slowest_comm(self, n: int = 5) -> list[dict]:
        sids = sorted({sid for (sid, _), cat in self.catmap.items() if cat == COMM})
        if not sids:
            return []
        avg: dict[int, list] = {}
        for (sid, _), (cnt, tot, _) in self.name_stat.items():
            if sid in sids:
                a = avg.setdefault(sid, [0, 0])
                a[0] += cnt
                a[1] += tot
        where, args = self.cond()
        rows = self.db.q(f'SELECT deviceId, start, "end" - start, {self.k_short} FROM {KERNEL_T} '
                         f'WHERE {self.k_short} IN ({",".join("?" * len(sids))}){where} ORDER BY 3 DESC LIMIT ?',
                         (*sids, *args, n)).fetchall()
        return [{"gpu": dev, "start_ms": round(self.rel_ms(s), 3), "dur_ms": round(d / 1e6, 3),
                 "avg_us": round(avg[sid][1] / avg[sid][0] / 1e3, 1), "name": self.db.s(sid)}
                for dev, s, d, sid in rows]

    def metrics(self) -> dict:
        devs = [self.devs[d] for d in sorted(self.devs)]
        n = len(devs)
        kernel_total = sum(v[1] for v in self.cat_stat.values()) or 1
        busy = [100 * d.busy / d.span for d in devs if d.span] or [0.0]
        exposed = [100 * d.exposed_comm / d.span for d in devs if d.span] or [0.0]
        comm = [d.comm_time / 1e6 for d in devs]
        idle = [(d.span - d.busy) / 1e6 for d in devs]
        ranked = sorted(self.name_stat.items(), key=lambda kv: -kv[1][1])[:5]
        return {
            "range_ms": [round(self.rel_ms(self.a), 1), round(self.rel_ms(self.b), 1)],
            "span_ms": round((self.b - self.a) / 1e6, 1),
            "gpus": n,
            "busy_pct": {"min": round(min(busy), 1), "max": round(max(busy), 1),
                         "avg": round(sum(busy) / len(busy), 1)},
            "exposed_comm_pct_avg": round(sum(exposed) / len(exposed), 1),
            "comm_ms": {"min": round(min(comm), 2), "max": round(max(comm), 2)},
            "idle_ms_per_gpu": round(sum(idle) / n, 2),
            "gap_ms_per_gpu": {label: round(sum(d.gap_t[i] for d in devs) / n / 1e6, 2)
                               for i, (_, label) in enumerate(GAP_BUCKETS)},
            "categories": [{"name": c, "pct": round(100 * v[1] / kernel_total, 1),
                            "ms_per_gpu": round(v[1] / n / 1e6, 2)}
                           for c, v in sorted(self.cat_stat.items(), key=lambda kv: -kv[1][1])],
            "top_kernels": [{"name": self.db.s(sid), "cat": self.catmap[(sid, did)],
                             "pct": round(100 * tot / kernel_total, 1), "count": cnt,
                             "avg_us": round(tot / cnt / 1e3, 1)}
                            for (sid, did), (cnt, tot, _) in ranked],
            "slowest_comm": self.slowest_comm(),
        }

    # ---------------- 输出 ----------------
    def write_summary(self, path: str, src: str, svg_info: str, has_trace: bool) -> None:
        devs = [self.devs[d] for d in sorted(self.devs)]
        kernel_total = sum(v[1] for v in self.cat_stat.values())
        cap = self.b - self.a
        scope = ("整个采集窗口（首个 kernel 开始 → 最后一个 kernel 结束）" if self.rng is None else
                 f"--range-ms {self.range_ms[0]:g}:{self.range_ms[1]:g} 内开始的事件")
        L = [f"# {PROFILER} 核心耗时分析：{os.path.basename(src)}", "",
             f"- 分析区间：{self.rel_ms(self.a):,.1f} – {self.rel_ms(self.b):,.1f} ms，共 {fmt_ms(cap)} ms"
             f"（{scope}；时间相对整份报告第一个 kernel）",
             f"- GPU 数：{len(devs)}，kernel 总数：{sum(d.count for d in devs):,}，"
             f"kernel 总耗时（各卡相加）：{fmt_ms(kernel_total)} ms", ""]

        busy = [d.busy / d.span for d in devs if d.span]
        exposed = [d.exposed_comm / d.span for d in devs if d.span]
        top_cats = sorted(self.cat_stat.items(), key=lambda kv: -kv[1][1])[:3]
        api = self.api_rows()
        graph_launch = next((r[1] for r in api if r[0].startswith("cudaGraphLaunch")), 0)
        L += ["## 结论速览", "",
              f"- 各卡 kernel 忙碌率 {min(busy):.1%} ~ {max(busy):.1%}；"
              f"其余时间 GPU 在空等（CPU 调度 / launch / 同步）。" if busy else "- 无有效 kernel 区间",
              "- 耗时最多的 kernel 类别：" + "，".join(
                  f"{c} {pct(v[1], kernel_total)}" for c, v in top_cats),
              f"- 暴露通信（没被计算覆盖、卡在关键路径上的通信）平均占分析区间 "
              f"{sum(exposed) / len(exposed):.1%}" if exposed else "",
              f"- 超过 1ms 的 GPU 空泡：{sum(d.gap_n[-1] for d in devs)} 次，"
              f"合计 {fmt_ms(sum(d.gap_t[-1] for d in devs))} ms（各卡相加）",
              f"- cudaGraphLaunch {graph_launch:,} 次" + ("（decode 走 CUDA graph）" if graph_launch else
                                                       "（未检测到 CUDA graph）"),
              ""]

        L += ["## 各卡概况", "",
              "| GPU | kernel 数 | 跨度 ms | 忙碌 ms | 忙碌率 | 通信 ms | 暴露通信 ms | 暴露通信占比 | 空泡 ms |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for d in devs:
            L.append(f"| {d.dev} | {d.count:,} | {fmt_ms(d.span)} | {fmt_ms(d.busy)} | {pct(d.busy, d.span)} | "
                     f"{fmt_ms(d.comm_time)} | {fmt_ms(d.exposed_comm)} | {pct(d.exposed_comm, d.span)} | "
                     f"{fmt_ms(d.span - d.busy)} |")
        L += ["", "### GPU 空泡分布（kernel 之间的空闲间隙，次数 / 合计 ms）", "",
              "| GPU | " + " | ".join(label for _, label in GAP_BUCKETS) + " |",
              "|---|" + "---:|" * len(GAP_BUCKETS)]
        for d in devs:
            L.append(f"| {d.dev} | " + " | ".join(
                f"{n:,} / {fmt_ms(t)}" for n, t in zip(d.gap_n, d.gap_t)) + " |")
        L += ["", "小空泡多 → launch / 调度开销（CPU 发 kernel 跟不上）；大空泡 → 同步、调度器、等请求或 Python 侧逻辑。", ""]

        L += ["## Kernel 分类占比", "",
              f"分母：所有卡 kernel 耗时之和 {fmt_ms(kernel_total)} ms。",
              "", "| 类别 | 总耗时 ms | 占比 | 单卡平均 ms | 次数 | 平均 us |", "|---|---:|---:|---:|---:|---:|"]
        for cat in sorted(self.cat_stat, key=lambda c: -self.cat_stat[c][1]):
            cnt, tot = self.cat_stat[cat]
            L.append(f"| {cat} | {fmt_ms(tot)} | {pct(tot, kernel_total)} | {fmt_ms(tot / len(devs))} | "
                     f"{cnt:,} | {fmt_us(tot / cnt)} |")
        cats = [c for c in CAT_ORDER if c in self.cat_stat]
        L += ["", "### 各卡分类耗时 ms", "", "| GPU | " + " | ".join(cats) + " |",
              "|---|" + "---:|" * len(cats)]
        for d in devs:
            L.append(f"| {d.dev} | " + " | ".join(fmt_ms(self.dev_cat[d.dev].get(c, 0)) for c in cats) + " |")

        L += ["", f"## Top {self.top} kernel（按总耗时，所有卡合计）", "",
              "| # | 类别 | 总耗时 ms | 占比 | 次数 | 平均 us | 最大 us | kernel |",
              "|---:|---|---:|---:|---:|---:|---:|---|"]
        ranked = sorted(self.name_stat.items(), key=lambda kv: -kv[1][1])[: self.top]
        for i, ((sid, did), (cnt, tot, mx)) in enumerate(ranked, 1):
            L.append(f"| {i} | {self.catmap[(sid, did)]} | {fmt_ms(tot)} | {pct(tot, kernel_total)} | {cnt:,} | "
                     f"{fmt_us(tot / cnt)} | {fmt_us(mx)} | {md_name(self.db.s(sid))} |")

        mem = self.memcpy_rows()
        if mem:
            L += ["", "## Memcpy / Memset", "", "| GPU | 类型 | 次数 | 总耗时 ms | 数据量 MB |",
                  "|---|---|---:|---:|---:|"]
            for dev, kind, cnt, tot, nbytes in mem:
                L.append(f"| {dev} | {kind} | {cnt:,} | {fmt_ms(tot)} | {nbytes / 2**20:,.1f} |")

        if api:
            L += ["", f"## CUDA API Top {self.top}（CPU 侧，所有线程合计）", "",
                  "| API | 次数 | 总耗时 ms | 平均 us | 最大 us |", "|---|---:|---:|---:|---:|"]
            for name, cnt, tot, mx in api:
                L.append(f"| {md_name(name)} | {cnt:,} | {fmt_ms(tot)} | {fmt_us(tot / cnt)} | {fmt_us(mx)} |")

        nv = self.nvtx_rows()
        if nv:
            L += ["", f"## NVTX Top {self.top}（CPU 侧 range）", "",
                  "| range | 次数 | 总耗时 ms | 平均 us | 最大 us |", "|---|---:|---:|---:|---:|"]
            for name, cnt, tot, mx in nv:
                L.append(f"| {md_name(name or '(空)')} | {cnt:,} | {fmt_ms(tot)} | {fmt_us(tot / cnt)} | {fmt_us(mx)} |")

        gtid, steps = self.step_rows()
        if steps:
            L += ["", f"## Step 列表（NVTX，线程 {self.thread_label(gtid)}，按时间，最多 80 条）", "",
                  "挑稳态区间用：开头几条通常带冷启动开销，耗时稳定之后的那段再用 `--range-ms 起点:终点` 重跑。"
                  "“距上一条”远大于“耗时”时，多出来的是 range 之外的 CPU 时间（调度 / 采样 / Python 逻辑）。", "",
                  "| 起点 ms | 耗时 ms | 距上一条 ms | range |", "|---:|---:|---:|---|"]
            prev = None
            for s, e, t in steps:
                delta = "" if prev is None else f"{(s - prev) / 1e6:,.2f}"
                L.append(f"| {self.rel_ms(s):,.1f} | {(e - s) / 1e6:,.2f} | {delta} | {md_name(t or '(空)')} |")
                prev = s

        L += ["", "## 甘特图", "", svg_info, "", "![timeline](timeline.svg)", ""]
        if has_trace:
            L += ["交互式时间线：打开 https://ui.perfetto.dev → Open trace file → 选 `trace.json`"
                  "（文件在浏览器本地解析，不会上传）。W/S 缩放，A/D 平移。", ""]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(line for line in L if line is not None))


def pick_window(rep: Report, start_ms: float | None, length_ms: float) -> tuple[int, int]:
    """起点相对整份报告第一个 kernel；不给起点时以分析区间里排在中间的那个 kernel 为中心
    （按时间取正中可能落进空白段，比如 sglang 分 EXTEND / DECODE 两段采集时中间的间隔）。"""
    length = int(length_ms * 1e6)
    if start_ms is None:
        where, args = rep.cond()
        n = rep.db.q(f"SELECT COUNT(*) FROM {KERNEL_T} WHERE 1=1{where}", args).fetchone()[0]
        mid = rep.db.q(f"SELECT start FROM {KERNEL_T} WHERE 1=1{where} ORDER BY start LIMIT 1 OFFSET ?",
                       (*args, n // 2)).fetchone()
        center = mid[0] if mid else (rep.a + rep.b) // 2
        w0 = min(max(center - length // 2, rep.a), max(rep.b - length, rep.a))
        return w0, min(w0 + length, rep.b)
    w0 = rep.t0 + int(start_ms * 1e6)
    return w0, w0 + length


def nice_step(span_ms: float, target: int = 10) -> float:
    raw = span_ms / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def render_svg(path: str, title: str, subtitle: str, t0: int, w0: int, w1: int,
               lanes: list[tuple[str, list]], width: int = 1800) -> int:
    left, right, top, lane_h, gap, bottom = 230, 20, 84, 16, 3, 44
    plot_w = width - left - right
    height = top + len(lanes) * (lane_h + gap) + bottom
    span = max(w1 - w0, 1)

    def px(t: int) -> float:
        return left + (min(max(t, w0), w1) - w0) / span * plot_w

    esc = html.escape
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, '
           f'sans-serif">',
           '<style>.lbl{font-size:11px;fill:#333}.tick{font-size:10px;fill:#555}</style>',
           f'<rect width="{width}" height="{height}" fill="#fff"/>',
           f'<text x="{left}" y="24" font-size="16" font-weight="bold">{esc(title)}</text>',
           f'<text x="{left}" y="44" font-size="12" fill="#555">{esc(subtitle)}</text>']

    used = {ev[3] for _, evs in lanes for ev in evs}
    x = left
    for cat in [c for c in CAT_ORDER + [NVTX] if c in used]:
        out.append(f'<rect x="{x}" y="56" width="12" height="12" fill="{COLORS[cat]}"/>'
                   f'<text x="{x + 16}" y="66" class="lbl">{esc(cat)}</text>')
        x += 30 + sum(12 if ord(ch) > 127 else 8 if ch.isupper() else 6.5 for ch in cat)

    span_ms = span / 1e6
    step = nice_step(span_ms)
    decimals = max(0, -math.floor(math.log10(step)))
    base_ms = (w0 - t0) / 1e6
    tick = math.ceil(base_ms / step) * step
    axis_y = top + len(lanes) * (lane_h + gap)
    while tick <= base_ms + span_ms + 1e-9:
        tx = left + (tick - base_ms) / span_ms * plot_w
        out.append(f'<line x1="{tx:.1f}" y1="{top - 4}" x2="{tx:.1f}" y2="{axis_y}" stroke="#e3e3e3"/>'
                   f'<text x="{tx:.1f}" y="{axis_y + 16}" class="tick" text-anchor="middle">'
                   f'{tick:.{decimals}f}</text>')
        tick += step
    out.append(f'<text x="{left + plot_w / 2}" y="{axis_y + 34}" class="tick" text-anchor="middle">'
               f'时间 ms（相对采集开始）</text>')

    n_rect = 0
    for i, (label, evs) in enumerate(lanes):
        y = top + i * (lane_h + gap)
        out.append(f'<text x="{left - 6}" y="{y + lane_h - 4}" class="lbl" text-anchor="end">{esc(label)}</text>'
                   f'<rect x="{left}" y="{y}" width="{plot_w}" height="{lane_h}" fill="#f5f5f5"/>')
        for s, e, name, cat in sorted(evs):
            x0 = px(s)
            w = max(px(e) - x0, 0.3)
            out.append(f'<rect x="{x0:.2f}" y="{y}" width="{w:.2f}" height="{lane_h}" fill="{COLORS[cat]}">'
                       f'<title>{esc(name)}\n{cat} | {(e - s) / 1e3:,.1f} us | '
                       f't={(s - t0) / 1e6:.3f} ms</title></rect>')
            n_rect += 1
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return n_rect


def pack_lanes(label: str, evs: list) -> list[tuple[str, list]]:
    """把一张卡所有 stream 的事件压进尽量少的行：互不重叠的放同一行，重叠（并发）的才另起一行。"""
    rows: list[list] = []
    ends: list[int] = []
    for ev in sorted(evs):
        for i, end in enumerate(ends):
            if ev[0] >= end:
                rows[i].append(ev)
                ends[i] = ev[1]
                break
        else:
            rows.append([ev])
            ends.append(ev[1])
    return [(label if i == 0 else f"{label} 并发{i + 1}", row) for i, row in enumerate(rows)]


def write_trace(path: str, rep: Report, gpu_lanes: dict, cpu_lanes: dict, nvtx_lanes: dict) -> int:
    t0 = rep.t0
    ev: list[dict] = []
    seen_pid: set[int] = set()

    def x_event(name, cat, s, e, pid, tid):
        ev.append({"name": name, "cat": cat, "ph": "X", "ts": (s - t0) / 1e3,
                   "dur": (e - s) / 1e3, "pid": pid, "tid": tid})

    for (dev, stream), items in sorted(gpu_lanes.items()):
        pid = 10_000_000 + dev
        if pid not in seen_pid:
            seen_pid.add(pid)
            ev.append({"name": "process_name", "ph": "M", "pid": pid, "args": {"name": f"GPU {dev}"}})
            ev.append({"name": "process_sort_index", "ph": "M", "pid": pid, "args": {"sort_index": dev}})
        ev.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": stream,
                   "args": {"name": f"stream {stream}"}})
        for s, e, name, cat in items:
            x_event(name, cat, s, e, pid, stream)

    for lanes, suffix, tid_off in ((cpu_lanes, "", 0), (nvtx_lanes, " NVTX", 1_000_000_000)):
        for gtid, items in lanes.items():
            pid, tid = split_tid(gtid)
            if pid not in seen_pid:
                seen_pid.add(pid)
                pname = rep.proc_names.get(pid) or "process"
                ev.append({"name": "process_name", "ph": "M", "pid": pid, "args": {"name": f"{pname} {pid}"}})
                ev.append({"name": "process_sort_index", "ph": "M", "pid": pid, "args": {"sort_index": 100 + pid}})
            ev.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid + tid_off,
                       "args": {"name": (rep.thread_names.get(gtid) or f"tid {tid}") + suffix}})
            for s, e, name, cat in items:
                x_event(name, cat, s, e, pid, tid + tid_off)

    with open(path, "w", encoding="utf-8") as f:
        json.dump({"traceEvents": ev, "displayTimeUnit": "ms"}, f, ensure_ascii=False, separators=(",", ":"))
    return sum(1 for e in ev if e["ph"] == "X")


# ---------------- 阶段识别（冷启动 / 稳态 / 纯 decode） ----------------
# 首次用到某个 kernel / 新 shape 时的懒加载、JIT：单次 > 2ms 就算冷启动
SLOW_LOAD_RE = re.compile(r"^(cuKernelSetAttribute|cuFuncSetAttribute|cudaFuncSetAttribute|cuLibraryLoad"
                          r"|cuModuleLoad|cuModuleGetFunction|cuLibraryGetKernel|cuKernelGetFunction)")
SLOW_LOAD_NS = 2_000_000
# vLLM 每个 step 的 NVTX：execute_context_<prefill 请求数>(<prefill token>)_generation_<decode 请求数>(...)
VLLM_STEP_RE = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
MIN_DECODE_STEPS = 5
MIN_STEADY_MS = 50.0


def detect_cold_start(rep: Report) -> dict | None:
    db = rep.db
    if not db.has(RUNTIME_T):
        return None
    hits = []
    for s, e, name_id in db.q(f'SELECT start, "end", nameId FROM {RUNTIME_T} WHERE "end" - start > ?',
                              (SLOW_LOAD_NS,)):
        name = re.sub(r"_v\d+$", "", db.s(name_id))
        if SLOW_LOAD_RE.match(name):
            hits.append((s, e, name))
    if not hits:
        return None
    end = max(e for _, e, _ in hits)
    return {"end_ms": round(rep.rel_ms(end), 1), "count": len(hits),
            "total_ms": round(sum(e - s for s, e, _ in hits) / 1e6, 1),
            "max_ms": round(max(e - s for s, e, _ in hits) / 1e6, 1),
            "apis": sorted({n for _, _, n in hits})}


def parse_steps(rep: Report) -> list[dict]:
    _, rows = rep.step_rows(limit=-1)
    steps = []
    for s, e, text in rows:
        m = VLLM_STEP_RE.search(text or "")
        if not m:
            continue
        ctx, ctx_tok, gen = int(m[1]), int(m[2]), int(m[3])
        steps.append({"start": s, "end": e, "ctx_reqs": ctx, "ctx_tokens": ctx_tok, "gen_reqs": gen,
                      "phase": "decode" if ctx == 0 else ("prefill" if gen == 0 else "mixed")})
    return steps


def find_decode_run(steps: list[dict], after: int) -> dict | None:
    """after 之后最长的一段连续纯 decode step；首尾明显偏慢（>2× 中位数）的 step 去掉。"""
    best: list[dict] = []
    cur: list[dict] = []
    for st in steps:
        if st["phase"] == "decode" and st["start"] >= after:
            cur.append(st)
            continue
        if len(cur) > len(best):
            best = cur
        cur = []
    if len(cur) > len(best):
        best = cur

    def dur(st):
        return st["end"] - st["start"]

    if len(best) < MIN_DECODE_STEPS:
        return None
    med = statistics.median(dur(st) for st in best)
    while best and dur(best[0]) > 2 * med:
        best = best[1:]
    while best and dur(best[-1]) > 2 * med:
        best = best[:-1]
    if len(best) < MIN_DECODE_STEPS:
        return None
    period = statistics.median(b["start"] - a["start"] for a, b in zip(best, best[1:]))
    return {"steps": best, "start": best[0]["start"], "end": best[-1]["start"] + period, "period": period,
            "nvtx_ns": statistics.median(dur(st) for st in best),
            "gen_reqs": statistics.median(st["gen_reqs"] for st in best)}


# ---------------- 单个阶段：汇总 + 甘特图 + trace ----------------
def run_phase(db: Db, args, src: str, out_dir: str, range_ms: tuple[float, float] | None,
              svg_start_ms: float | None, svg_ms: float,
              trace_start_ms: float | None, trace_ms: float) -> Report:
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    gpus = {int(g) for g in args.gpus.split(",")} if args.gpus else None
    rep = Report(db, args.top, range_ms)
    rep.load()
    print(f"[{os.path.basename(out_dir)}] {len(rep.devs)} 张卡，分析区间 "
          f"{rep.rel_ms(rep.a):,.1f} – {rep.rel_ms(rep.b):,.1f} ms")

    w0, w1 = pick_window(rep, svg_start_ms, svg_ms)
    gpu_lanes, cpu_lanes, _ = rep.window(w0, w1, gpus)
    if args.per_stream:
        lanes = [(f"GPU{dev} stream {stream}", evs) for (dev, stream), evs in sorted(gpu_lanes.items())]
    else:
        by_dev: dict[int, list] = defaultdict(list)
        for (dev, _), evs in gpu_lanes.items():
            by_dev[dev].extend(evs)
        lanes = [lane for dev in sorted(by_dev) for lane in pack_lanes(f"GPU{dev}", by_dev[dev])]
    busiest = sorted(cpu_lanes.items(), key=lambda kv: -sum(e - s for s, e, _, _ in kv[1]))[: args.cpu_lanes]
    lanes += [(rep.thread_label(gtid), evs) for gtid, evs in busiest]
    a_ms, b_ms = rep.rel_ms(w0), rep.rel_ms(w1)
    n_rect = render_svg(os.path.join(out_dir, "timeline.svg"), f"{PROFILER} 时间线：{stem}",
                        f"窗口 {a_ms:.3f} – {b_ms:.3f} ms（相对采集开始）｜鼠标悬停色块看 kernel 名和耗时",
                        rep.t0, w0, w1, lanes)
    print(f"  timeline.svg：{len(lanes)} 条泳道，{n_rect:,} 个色块")
    gpu_rule = "GPU 按 stream 分行" if args.per_stream else "每卡一行，kernel 时间上重叠时才多开“并发”行"
    svg_info = (f"窗口 {a_ms:.3f} – {b_ms:.3f} ms，共 {len(lanes)} 条泳道（{gpu_rule}；下方是 CUDA API "
                f"最忙的 CPU 线程）。换窗口：`--svg-start-ms <起点> --svg-ms <长度>`。")

    has_trace = trace_ms > 0
    if has_trace:
        t_w0, t_w1 = pick_window(rep, trace_start_ms, trace_ms)
        n_ev = write_trace(os.path.join(out_dir, "trace.json"), rep, *rep.window(t_w0, t_w1, gpus))
        print(f"  trace.json：{rep.rel_ms(t_w0):.1f} – {rep.rel_ms(t_w1):.1f} ms，{n_ev:,} 个事件")
    else:
        stale = os.path.join(out_dir, "trace.json")
        if os.path.exists(stale):
            os.remove(stale)

    rep.write_summary(os.path.join(out_dir, "summary.md"), src, svg_info, has_trace)
    return rep


# ---------------- 自动诊断 ----------------
def _finding(level: str, title: str, evidence: list[str], advice: list[str]) -> dict:
    return {"level": level, "title": title, "evidence": evidence, "advice": advice}


def _straggler(m: dict) -> tuple[bool, list[str]]:
    """卡间等待：各卡通信总时长差得多，或者某次通信远慢于该 kernel 的平均值。"""
    ev = []
    lo, hi = m["comm_ms"]["min"], m["comm_ms"]["max"]
    spread = (hi - lo) / hi if hi > 0 else 0.0
    if spread >= 0.30:
        ev.append(f"各卡通信 kernel 总时长 {lo:.1f} – {hi:.1f} ms（最多比最少多 {100 * spread:.0f}%）")
    slow = m["slowest_comm"][0] if m["slowest_comm"] else None
    if slow and slow["dur_ms"] >= 2.0 and slow["dur_ms"] * 1000 >= 20 * slow["avg_us"]:
        ev.append(f"最慢一次通信：GPU{slow['gpu']} 在 {slow['start_ms']:.1f} ms 处 {slow['dur_ms']:.2f} ms，"
                  f"该 kernel 平均只有 {slow['avg_us']:.1f} us（`{slow['name'][:60]}`）")
    return bool(ev), ev


def diagnose(phases: dict[str, dict], cold: dict | None, dec: dict | None, steps: list[dict]) -> list[dict]:
    full = phases["full"]
    main_name = "decode" if "decode" in phases else ("steady" if "steady" in phases else "full")
    m = phases[main_name]
    label = {"full": "全段", "steady": "稳态段", "decode": "纯 decode 段"}[main_name]
    out = []

    # R1 冷启动
    first_ms = (steps[0]["end"] - steps[0]["start"]) / 1e6 if steps else None
    dec_ms = dec["nvtx_ns"] / 1e6 if dec else None
    if cold:
        ev = [f"{cold['count']} 次慢加载 CUDA API（{'、'.join(cold['apis'])}，单次 > 2 ms），各线程合计 "
              f"{cold['total_ms']:.0f} ms，最长一次 {cold['max_ms']:.0f} ms，最后一次结束于 {cold['end_ms']:.0f} ms"]
        if "steady" in phases:
            ev.append(f"GPU 平均忙碌率：全段 {full['busy_pct']['avg']}% → 去掉冷启动后 "
                      f"{phases['steady']['busy_pct']['avg']}%")
        if first_ms and dec_ms:
            ev.append(f"第一个 step {first_ms:.1f} ms，稳态 decode step {dec_ms:.1f} ms")
        hit, s_ev = _straggler(full)
        if hit and not _straggler(m)[0]:
            ev += [f"（冷启动期间）{x}" for x in s_ev]
        severe = cold["total_ms"] >= 100 or (first_ms and dec_ms and first_ms >= 5 * dec_ms)
        out.append(_finding("问题" if severe else "信息", "采集区间混进了冷启动（首次加载 kernel / JIT）", ev, [
            "full/ 的忙碌率、空泡、通信数字被冷启动污染，结论以 steady/ 或 decode/ 为准",
            "下次采样加大预热：WARMUP_REQUESTS ≥ 2×CONCURRENCY，预热请求的输入长度与正式负载一致，"
            "让各种 batch 形状在开始采集前都跑过一次",
        ]))

    # R2 瓶颈归类
    busy = m["busy_pct"]["avg"]
    g = m["gap_ms_per_gpu"]
    small, large = g["<10us"] + g["10-100us"], g["0.1-1ms"] + g[">1ms"]
    cats = "、".join(f"{c['name']} {c['pct']}%" for c in m["categories"][:3])
    tk = m["top_kernels"][0] if m["top_kernels"] else None
    ev = [f"{label} GPU 平均忙碌率 {busy}%（{m['busy_pct']['min']} – {m['busy_pct']['max']}%），"
          f"每卡空闲 {m['idle_ms_per_gpu']:.1f} ms / {m['span_ms']:.1f} ms",
          f"空闲构成（每卡）：<100us 小空泡 {small:.1f} ms，≥100us 大空泡 {large:.1f} ms",
          f"kernel 时间占比前三：{cats}"]
    if tk:
        ev.append(f"最大的单个 kernel：`{tk['name'][:70]}`（{tk['cat']}）占 {tk['pct']}%，"
                  f"{tk['count']} 次，平均 {tk['avg_us']} us")
    if busy >= 90:
        out.append(_finding("信息", f"GPU-bound：{label} GPU 几乎一直在跑 kernel", ev, [
            "提速只能靠 kernel 本身：从 summary.md 的 Top kernel 往下看，最大那项用 ncu 判断是算力还是带宽受限",
        ]))
    elif busy < 75:
        if small >= large:
            out.append(_finding("问题", "GPU 空等，主要是 kernel 之间的小空泡（CPU 发射跟不上）", ev, [
                "确认 decode 走了 CUDA graph（CUDA API 表里有 cudaGraphLaunch）；batch 太小时 launch 开销占比会很高",
                "在 timeline.svg 里看空泡处 CPU 线程在调什么 API",
            ]))
        else:
            out.append(_finding("问题", "GPU 空等，主要是 ≥100us 的大空泡（同步 / 调度 / 等请求）", ev, [
                "看 timeline.svg / trace.json 里大空白前后的 CPU API：cudaStreamSynchronize、"
                "cudaEventSynchronize、cudaMemcpy DtoH 一般就是同步点",
                "并发不够时 GPU 也会等请求，对比 bench 的实际并发",
            ]))
    else:
        out.append(_finding("信息", f"GPU 较忙（{busy}%），仍有少量空闲", ev, []))

    # R3 暴露通信
    e = m["exposed_comm_pct_avg"]
    ev = [f"{label}的通信没被计算盖住的时间占每卡时长 {e}%"]
    if e >= 15:
        out.append(_finding("问题", "通信在关键路径上", ev, [
            "先排除卡间等待（下一条）；确实是通信本身慢再看并行切分（TP/EP）、通信算法（custom allreduce、"
            "allreduce 融合）和通信与计算的 overlap",
        ]))
    elif e >= 5:
        out.append(_finding("信息", "有一部分通信暴露在关键路径上", ev, []))
    else:
        out.append(_finding("信息", "通信基本被计算盖住", ev, []))

    # R4 卡间等待
    hit, ev = _straggler(m)
    if hit:
        out.append(_finding("问题", f"卡间等待：{label}的通信时长里有等慢卡的时间", ev, [
            "通信 kernel 时长 = 等别的卡到齐 + 真正传数据，快卡会在 allreduce 里等慢卡",
            "在 trace.json（Perfetto）里看同一次通信各卡的开始时间，谁最晚开始谁就是慢卡；"
            "常见原因：MoE 专家负载不均、某张卡多做了采样/调度、CPU 线程被抢占",
        ]))

    # R5 decode 步长与异步调度
    if dec:
        period_ms = dec["period"] / 1e6
        ratio = period_ms / dec_ms if dec_ms else 0
        tok_s = dec["gen_reqs"] / (period_ms / 1e3)
        d_busy = phases["decode"]["busy_pct"]["avg"]
        ev = [f"{len(dec['steps'])} 个连续纯 decode step，步长中位数 {period_ms:.2f} ms，"
              f"每步 {dec['gen_reqs']:.0f} 个请求 → 约 {tok_s:,.0f} tok/s（采集开销下）",
              f"execute_model 的 NVTX 时长中位数 {dec_ms:.2f} ms（步长的 {100 / ratio:.0f}%），"
              f"同期 GPU 忙碌率 {d_busy}%"]
        if ratio >= 1.5 and d_busy >= 90:
            out.append(_finding("信息", "decode 是异步调度：CPU 提交完就返回，GPU 一直在跑，CPU 不是瓶颈", ev, [
                "不能用 NVTX 时长或 CPU 空闲判断 decode 速度，decode 提速要看 GPU kernel",
            ]))
        elif ratio >= 1.5 and d_busy < 75:
            out.append(_finding("问题", "decode 步间 GPU 空等：CPU 侧（调度 / 采样 / 输出处理）跟不上", ev, [
                "看 timeline.svg 里两个 step 之间 CPU 线程在做什么；考虑开 async scheduling、减少每步的 Python 开销",
            ]))
        else:
            out.append(_finding("信息", "decode 步长", ev, []))

    # R6 采集开销
    out.append(_finding("信息", f"数字是在 {PROFILER} 采集下测的", *PROFILE_CAVEAT))
    return out


def phase_row(name: str, m: dict) -> str:
    cat = m["categories"][0] if m["categories"] else {"name": "-", "pct": 0}
    tk = m["top_kernels"][0]["name"] if m["top_kernels"] else "-"
    return (f"| [{name}]({name}/summary.md) | {m['range_ms'][0]:,.1f} – {m['range_ms'][1]:,.1f} | "
            f"{m['busy_pct']['avg']}% | {m['exposed_comm_pct_avg']}% | {m['idle_ms_per_gpu']:.1f} | "
            f"{cat['name']} {cat['pct']}% | {md_name(tk, 50)} |")


def write_diagnosis(out_dir: str, src: str, phases: dict[str, dict], cold: dict | None,
                    dec: dict | None, steps: list[dict], findings: list[dict]) -> None:
    counts = defaultdict(int)
    for st in steps:
        counts[st["phase"]] += 1
    data = {
        "source": os.path.abspath(src),
        "cold_start": cold,
        "steps": dict(counts),
        "decode_run": None if not dec else {
            "start_ms": round(dec["start_ms"], 1), "end_ms": round(dec["end_ms"], 1),
            "steps": len(dec["steps"]), "period_ms": round(dec["period"] / 1e6, 3),
            "nvtx_ms": round(dec["nvtx_ns"] / 1e6, 3), "gen_reqs": dec["gen_reqs"]},
        "phases": phases,
        "findings": findings,
    }
    with open(os.path.join(out_dir, "diagnosis.json"), "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    L = [f"# {PROFILER} 自动诊断：{os.path.basename(src)}", ""]
    L.append("## 结论")
    L.append("")
    for i, fd in enumerate(sorted(findings, key=lambda x: x["level"] != "问题"), 1):
        L.append(f"### {i}. 【{fd['level']}】{fd['title']}")
        L.append("")
        L += [f"- {x}" for x in fd["evidence"]]
        if fd["advice"]:
            L.append("")
            L += [f"> 建议：{x}" if j == 0 else f"> {x}" for j, x in enumerate(fd["advice"])]
        L.append("")
    L.append("## 分阶段对比")
    L.append("")
    L.append("| 阶段 | 区间 ms | GPU 忙碌率 | 暴露通信 | 每卡空闲 ms | 最大类别 | 最大 kernel |")
    L.append("|---|---|---|---|---|---|---|")
    for name, m in phases.items():
        L.append(phase_row(name, m))
    L.append("")
    L.append("- full：整个采集区间；steady：去掉冷启动（最后一次慢加载 API 之后）；"
             "decode：冷启动之后最长的一段连续纯 decode step")
    if steps:
        L.append(f"- vLLM step：" + "，".join(f"{k} {v} 个" for k, v in sorted(counts.items())))
    L.append("")
    shown = "decode" if "decode" in phases else ("steady" if "steady" in phases else "full")
    L.append(f"## 甘特图（{shown}）")
    L.append("")
    L.append(f"![timeline]({shown}/timeline.svg)")
    L.append("")
    L.append("各阶段目录里有 summary.md（完整表格）、timeline.svg、trace.json（拖进 https://ui.perfetto.dev 交互查看）。")
    with open(os.path.join(out_dir, "diagnosis.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def add_report_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--top", type=int, default=30, help="Top kernel / API / NVTX 条数")
    ap.add_argument("--range-ms", help="手动模式：只分析这段（相对第一个 kernel），如 3150:3590；"
                                       "不给就自动分 full / steady / decode 三段并出诊断")
    ap.add_argument("--gpus", help="甘特图只画这些卡，如 0,1（汇总始终含全部卡）")
    ap.add_argument("--svg-start-ms", type=float, help="SVG 窗口起点（相对采集开始），默认自动")
    ap.add_argument("--svg-ms", type=float, default=30.0, help="SVG 窗口长度 ms；越长色块越密，建议 1~3 个 step")
    ap.add_argument("--per-stream", action="store_true",
                    help="SVG 按真实 stream 分行；默认每卡一行，只有并发重叠才多开行（CUDA graph 会用几十个 stream）")
    ap.add_argument("--cpu-lanes", type=int, default=8, help="SVG 里画几条 CPU 线程（按窗口内 CUDA API 耗时取前 N）")
    ap.add_argument("--trace-start-ms", type=float, help="trace.json 窗口起点，默认自动")
    ap.add_argument("--trace-ms", type=float, default=1000.0, help="trace.json 窗口长度上限 ms；<=0 不生成")


def analyze(args, db: Db, src: str, out_dir: str) -> None:
    """自动模式：full / steady / decode 分阶段报告 + diagnosis；给了 --range-ms 就只出一个目录。"""
    os.makedirs(out_dir, exist_ok=True)
    if args.range_ms:
        try:
            lo, hi = (float(x) for x in args.range_ms.split(":"))
        except ValueError:
            sys.exit(f"[ERR] --range-ms 格式是 起点:终点（ms），收到 {args.range_ms}")
        if hi <= lo:
            sys.exit("[ERR] --range-ms 终点要大于起点")
        run_phase(db, args, src, out_dir, (lo, hi), args.svg_start_ms, args.svg_ms,
                  args.trace_start_ms, args.trace_ms)
        print(f"[done] {out_dir}/summary.md")
        return

    full = run_phase(db, args, src, os.path.join(out_dir, "full"), None, args.svg_start_ms, args.svg_ms,
                     args.trace_start_ms, args.trace_ms)
    phases = {"full": full.metrics()}
    a_ms, b_ms = full.rel_ms(full.a), full.rel_ms(full.b)

    cold = detect_cold_start(full)
    steps = parse_steps(full)
    cold_end = cold["end_ms"] if cold else a_ms
    dec = find_decode_run(steps, full.t0 + int(cold_end * 1e6))
    if cold:
        print(f"[cold] {cold['count']} 次慢加载 API，合计 {cold['total_ms']} ms，最后结束于 {cold['end_ms']} ms")

    if cold and cold_end - a_ms > 0.05 * (b_ms - a_ms) and b_ms - cold_end > MIN_STEADY_MS:
        steady = run_phase(db, args, src, os.path.join(out_dir, "steady"), (cold_end, b_ms),
                           args.svg_start_ms, args.svg_ms, args.trace_start_ms, 0 if dec else args.trace_ms)
        phases["steady"] = steady.metrics()

    if dec:
        d0, d1 = dec["start_ms"], dec["end_ms"] = full.rel_ms(dec["start"]), full.rel_ms(dec["end"])
        mid = dec["steps"][len(dec["steps"]) // 2]
        svg_ms = args.svg_ms if "--svg-ms" in sys.argv else 3 * dec["period"] / 1e6
        svg_start = args.svg_start_ms if args.svg_start_ms is not None else full.rel_ms(mid["start"])
        trace_ms = min(d1 - d0, args.trace_ms) if args.trace_ms > 0 else 0
        trace_start = args.trace_start_ms if args.trace_start_ms is not None else d0
        print(f"[decode] {len(dec['steps'])} 个连续纯 decode step，{d0:.1f} – {d1:.1f} ms，"
              f"步长 {dec['period'] / 1e6:.2f} ms")
        decode = run_phase(db, args, src, os.path.join(out_dir, "decode"), (d0, d1),
                           svg_start, svg_ms, trace_start, trace_ms)
        phases["decode"] = decode.metrics()

    findings = diagnose(phases, cold, dec, steps)
    write_diagnosis(out_dir, src, phases, cold, dec, steps, findings)
    for fd in findings:
        print(f"  【{fd['level']}】{fd['title']}")
    print(f"[done] {out_dir}/diagnosis.md")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="nsys SQLite → 分阶段报告（summary.md / timeline.svg / trace.json）+ 自动诊断（diagnosis.md/json）")
    ap.add_argument("sqlite", help="nsys 导出的 .sqlite")
    ap.add_argument("-o", "--out-dir", help="输出目录，默认 <sqlite 同目录>/<NAME>_report")
    add_report_args(ap)
    args = ap.parse_args()

    src = args.sqlite
    if src.endswith(".nsys-rep"):
        sys.exit(f"[ERR] 需要 SQLite。先导出：nsys export --type sqlite --output {src[:-9]}.sqlite {src}")
    if not os.path.isfile(src):
        sys.exit(f"[ERR] 找不到 {src}")
    stem = os.path.splitext(os.path.basename(src))[0]
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(src)), f"{stem}_report")
    print(f"[load] {src}")
    analyze(args, Db(src), src, out_dir)


if __name__ == "__main__":
    main()
