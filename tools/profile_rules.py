#!/usr/bin/env python3
"""
profile 诊断规则注册表（规则定义与阈值出处见 docs/profile-analysis-rules.md）。只依赖 Python 标准库。

nsys_report.py / torch_report.py 出报告时（nsys_report.diagnose）和 AutoRes 服务端 analyze_profile 跑的是同一份代码：
输入是 nsys 表结构的 SQLite（torch trace 由 torch_report.py 转成同样的表）+ 分阶段指标（Report.metrics()），
输出 findings 列表，每条 {"rule", "level", "title", "evidence", "advice", "data"}。

改了任何规则（条件、阈值、文案）都要升 RULES_VERSION：服务端按版本缓存分析结果，旧版本结果不会被覆盖。
"""
from __future__ import annotations

import os
import re
import statistics
import sys
from array import array
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsys_report as nr  # noqa: E402

RULES_VERSION = "2026.12.1"

PROBLEM = "问题"
INFO = "信息"

# ---------------- 阈值（出处见 docs/profile-analysis-rules.md 对应编号）----------------
KERNEL_WAIT_NS = 10_000            # B02：已发射 kernel 之间 ≤10us 的空闲算 kernel wait（HTA 是 30ns/stream，见文档）
STARVATION_NS = 500_000_000        # B03：Nsight Expert System GPU Starvation 默认 500ms
LOW_UTIL_CHUNKS = 100              # B04：主阶段等分块数
LOW_UTIL_MIN_CHUNK_NS = 1_000_000  # B04：每块至少 1ms
LOW_UTIL_PCT = 50.0                # B04：Nsight GPU Low Utilization 默认阈值
SMALL_COPY_BYTES = 4096            # D03
LAUNCH_SAMPLE = 200_000            # F02：launch delay 最多采样这么多个

LAUNCH_RE = re.compile(r"^(cudaLaunchKernel|cudaLaunchKernelExC|cudaLaunchCooperativeKernel|cuLaunchKernel"
                       r"|cuLaunchKernelEx|cuLaunchCooperativeKernel)$")
GRAPH_LAUNCH_RE = re.compile(r"^(cudaGraphLaunch|cuGraphLaunch)$")
SYNC_RE = re.compile(r"^(cudaDeviceSynchronize|cudaStreamSynchronize|cudaEventSynchronize|cuCtxSynchronize"
                     r"|cuStreamSynchronize|cuEventSynchronize)$")
SYNC_MEMCPY_RE = re.compile(r"^(cudaMemcpy|cudaMemcpy2D|cudaMemcpy3D|cudaMemcpyToSymbol|cudaMemcpyFromSymbol"
                            r"|cudaMemcpyPeer|cuMemcpy|cuMemcpyHtoD|cuMemcpyDtoH|cuMemcpyDtoD|cuMemcpy2D"
                            r"|cuMemcpy3D|cuMemcpyPeer)$")
SYNC_MEMSET_RE = re.compile(r"^(cudaMemset|cudaMemset2D|cudaMemset3D|cuMemsetD8|cuMemsetD16|cuMemsetD32"
                            r"|cuMemsetD2D8|cuMemsetD2D16|cuMemsetD2D32)$")
EAGER_FLAGS = ("--enforce-eager", "--disable-cuda-graph")
QUANT_DECLARED_RE = re.compile(r"fp8|w8a8|int8|int4|fp4|nvfp4|mxfp|awq|gptq|w4a", re.I)
QUANT_KERNEL_RE = re.compile(r"fp8|e4m3|e5m2|int8|i8|s8|w8a8|w4a|int4|fp4|nvfp4|mxfp|scaled_mm|deep_?gemm"
                             r"|marlin|awq|gptq|machete|qqq|cutlass_scaled", re.I)
HTOD, DTOH, DTOD = 1, 2, 8


def api_base(name: str) -> str:
    """cudaMemcpy_v3020 / cuMemsetD8_v2_ptds → cudaMemcpy / cuMemsetD8。"""
    name = re.sub(r"_(ptds|ptsz)$", "", name or "")
    return re.sub(r"(_v\d+)+$", "", name)


# ---------------- 上下文 ----------------
@dataclass
class Context:
    db: "nr.Db | None"
    phases: dict
    cold: dict | None = None
    dec: dict | None = None
    steps: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    profiler: str = "nsys"
    caveat: tuple = ((), ())
    errors: list = field(default_factory=list)
    _t0: int | None = None
    _cache: dict = field(default_factory=dict)

    @property
    def main(self) -> str:
        return "decode" if "decode" in self.phases else ("steady" if "steady" in self.phases else "full")

    @property
    def label(self) -> str:
        return {"full": "全段", "steady": "稳态段", "decode": "纯 decode 段"}[self.main]

    @property
    def m(self) -> dict:
        return self.phases[self.main]

    @property
    def t0(self) -> int:
        if self._t0 is None:
            self._t0 = self.db.q(f"SELECT MIN(start) FROM {nr.KERNEL_T}").fetchone()[0] or 0
        return self._t0

    def rng(self, phase: str | None = None) -> tuple[int, int] | None:
        """
        phase 的绝对时间范围（ns）；full 返回 None（不过滤）。
        与分阶段指标同一个窗口（Report 的 --range-ms，按事件开始时间过滤）：decode 是 step 窗口、
        steady 从冷启动结束算起，而不是 range_ms（那只是窗口内首末 kernel，会漏掉第一个 kernel 之前的 API）。
        """
        phase = phase or self.main
        if phase == "full":
            return None
        lo, hi = self.phases[phase]["range_ms"]
        if phase == "decode" and self.dec and "start_ms" in self.dec:
            lo, hi = self.dec["start_ms"], self.dec["end_ms"]
        elif phase == "steady" and self.cold:
            lo = self.cold["end_ms"]
        return self.t0 + int(lo * 1e6), self.t0 + int(hi * 1e6) + 1

    def span_ns(self, phase: str | None = None) -> int:
        return int(self.phases[phase or self.main]["span_ms"] * 1e6)

    def n_steps(self) -> int | None:
        """主阶段的 step 数；只有 decode 段认得出 step。"""
        if self.main == "decode" and self.dec:
            return len(self.dec["steps"])
        return None

    def cond(self, phase: str | None = None, alias: str = "") -> tuple[str, tuple]:
        r = self.rng(phase)
        if r is None:
            return "", ()
        col = f"{alias}.start" if alias else "start"
        return f" AND {col} >= ? AND {col} < ?", r

    def apis(self, phase: str | None = None) -> dict[str, list]:
        """该阶段 CUDA API：基础名 → [次数, 总耗时 ns]。"""
        key = ("apis", phase or self.main)
        if key not in self._cache:
            agg: dict[str, list] = defaultdict(lambda: [0, 0])
            if self.db.has(nr.RUNTIME_T):
                where, args = self.cond(phase)
                for nid, cnt, tot in self.db.q(f'SELECT nameId, COUNT(*), SUM("end" - start) FROM {nr.RUNTIME_T} '
                                               f'WHERE 1=1{where} GROUP BY nameId', args):
                    a = agg[api_base(self.db.s(nid))]
                    a[0] += cnt
                    a[1] += tot or 0
            self._cache[key] = dict(agg)
        return self._cache[key]

    def procs(self, phase: str | None = None) -> int:
        """该阶段发过 CUDA API 的进程数（TP8 = 8 个 worker）。"""
        key = ("procs", phase or self.main)
        if key not in self._cache:
            n = 0
            if self.db.has(nr.RUNTIME_T):
                where, args = self.cond(phase)
                n = self.db.q(f"SELECT COUNT(DISTINCT globalTid >> 24) FROM {nr.RUNTIME_T} WHERE 1=1{where}",
                              args).fetchone()[0] or 0
            self._cache[key] = max(n, 1)
        return self._cache[key]

    def kscan(self) -> "KernelScan":
        if "kscan" not in self._cache:
            self._cache["kscan"] = KernelScan(self).run()
        return self._cache["kscan"]

    def mscan(self) -> "MemcpyScan | None":
        if "mscan" not in self._cache:
            self._cache["mscan"] = MemcpyScan(self).run() if self.db.has(nr.MEMCPY_T) else None
        return self._cache["mscan"]


class KernelScan:
    """主阶段 kernel 一次流式扫描：并集 / 空闲拆分 / 饥饿 / 低利用块 / 各卡计算时长 / 发射统计。"""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.union: dict[int, array] = {}
        self.compute_ns: dict[int, int] = defaultdict(int)
        self.idle = {"host": 0, "kernel": 0, "other": 0}
        self.starve: list[tuple[int, int, int]] = []
        self.chunks: dict[int, list[float]] = {}
        self.chunk_ns = 0
        self.direct = self.short = self.graph_kernels = self.unmatched = 0
        self.delays: list[int] = []

    def _launch_map(self, rng) -> dict[tuple[int, int], tuple[int, int, bool]]:
        db = self.ctx.db
        if not db.has(nr.RUNTIME_T) or "correlationId" not in db.cols(nr.RUNTIME_T):
            return {}
        kinds = {}
        for nid, in db.q(f"SELECT DISTINCT nameId FROM {nr.RUNTIME_T}"):
            base = api_base(db.s(nid))
            if LAUNCH_RE.match(base):
                kinds[nid] = False
            elif GRAPH_LAUNCH_RE.match(base):
                kinds[nid] = True
        if not kinds:
            return {}
        where, args = "", ()
        if rng:  # 发射可能早于 kernel 很久（GPU 队列深），往前多取 2s
            where, args = ' AND start >= ? AND start < ?', (rng[0] - 2_000_000_000, rng[1])
        ids = ",".join(str(i) for i in kinds)
        out = {}
        for gtid, corr, s, e, nid in db.q(f'SELECT globalTid, correlationId, start, "end", nameId FROM {nr.RUNTIME_T} '
                                         f'WHERE nameId IN ({ids}) AND correlationId IS NOT NULL{where}', args):
            if gtid is not None:
                out[(gtid >> 24, corr)] = (s, e, kinds[nid])
        return out

    def run(self) -> "KernelScan":
        ctx, db = self.ctx, self.ctx.db
        rng = ctx.rng()
        a, b = rng if rng else (ctx.t0, ctx.t0 + int(ctx.phases["full"]["span_ms"] * 1e6) + 1)
        n_chunks = max(1, min(LOW_UTIL_CHUNKS, (b - a) // LOW_UTIL_MIN_CHUNK_NS))
        self.chunk_ns = (b - a) / n_chunks
        launches = self._launch_map(rng)
        kcols = db.cols(nr.KERNEL_T)
        k_short = "shortName" if "shortName" in kcols else "demangledName"
        k_dem = "demangledName" if "demangledName" in kcols else k_short
        corr_col = "correlationId" if "correlationId" in kcols else "NULL"
        pid_col = "globalPid" if "globalPid" in kcols else "NULL"
        catmap: dict[tuple, bool] = {}
        where, args = ctx.cond()
        cur_dev = None
        cs = ce = None
        bins: list[float] = []
        un = array("q")

        def add_busy(s0: int, e0: int) -> None:
            _push = nr._push
            _push(un, s0, e0)
            s0, e0 = max(s0, a), min(e0, b)
            while s0 < e0:
                i = min(int((s0 - a) / self.chunk_ns), n_chunks - 1)
                edge = min(e0, a + (i + 1) * self.chunk_ns)
                bins[i] += edge - s0
                s0 = edge if edge > s0 else e0

        def flush() -> None:
            if cur_dev is None:
                return
            if cs is not None:
                add_busy(cs, ce)
            self.union[cur_dev] = un
            self.chunks[cur_dev] = bins

        sample_every = 1
        seen_direct = 0
        for dev, s, e, sid, did, corr, gpid in db.q(
                f'SELECT deviceId, start, "end", {k_short}, {k_dem}, {corr_col}, {pid_col} FROM {nr.KERNEL_T} '
                f'WHERE 1=1{where} ORDER BY deviceId, start', args):
            if dev != cur_dev:
                flush()
                cur_dev, cs, ce = dev, None, None
                bins, un = [0.0] * n_chunks, array("q")
            key = (sid, did)
            is_comm = catmap.get(key)
            if is_comm is None:
                is_comm = catmap[key] = nr.categorize(db.s(sid), db.s(did)) == nr.COMM
            if not is_comm:
                self.compute_ns[dev] += e - s
            launch = launches.get((gpid >> 24, corr)) if gpid is not None and corr is not None else None
            if launch is None:
                self.unmatched += 1
            elif launch[2]:
                self.graph_kernels += 1
            else:
                self.direct += 1
                if e - s < launch[1] - launch[0]:
                    self.short += 1
                seen_direct += 1
                if seen_direct % sample_every == 0:
                    self.delays.append(s - launch[1])
                    if len(self.delays) >= LAUNCH_SAMPLE:
                        self.delays = self.delays[::2]
                        sample_every *= 2
            if cs is None:
                cs, ce = s, e
            elif s <= ce:
                ce = max(ce, e)
            else:
                gap = s - ce
                if launch is not None and launch[1] > ce:
                    self.idle["host"] += gap
                elif launch is not None and gap <= KERNEL_WAIT_NS:
                    self.idle["kernel"] += gap
                else:
                    self.idle["other"] += gap
                if gap > STARVATION_NS:
                    self.starve.append((dev, ce, s))
                add_busy(cs, ce)
                cs, ce = s, e
        flush()
        return self


class MemcpyScan:
    """主阶段 memcpy / memset 汇总。"""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.by_kind: dict[int, list] = defaultdict(lambda: [0, 0, 0])        # kind -> [次数, ns, bytes]
        self.by_dev_kind: dict[tuple, list] = defaultdict(lambda: [0, 0, 0])  # (dev, kind) -> 同上
        self.same_size: dict[tuple, list] = defaultdict(lambda: [0, 0])       # (dev, kind, bytes) -> [次数, ns]
        self.small = defaultdict(int)                                         # dev -> <4KB 次数
        self.pageable = [0, 0, 0]                                             # 次数, ns, bytes
        self.has_mem_kind = False
        self.hd_intervals: dict[int, array] = {}

    def _pageable_id(self) -> int:
        db = self.ctx.db
        if db.has("ENUM_CUDA_MEM_KIND"):
            row = db.q("SELECT id FROM ENUM_CUDA_MEM_KIND WHERE name LIKE '%PAGEABLE%' LIMIT 1").fetchone()
            if row:
                return row[0]
        return 0  # nsys 导出的枚举：0 = CUDA_MEMOPR_MEMORY_KIND_PAGEABLE

    def run(self) -> "MemcpyScan":
        db = self.ctx.db
        cols = db.cols(nr.MEMCPY_T)
        self.has_mem_kind = {"srcKind", "dstKind"} <= cols
        kind_cols = "srcKind, dstKind" if self.has_mem_kind else "NULL, NULL"
        pageable = self._pageable_id()
        where, args = self.ctx.cond()
        for dev, kind, nbytes, s, e, sk, dk in db.q(
                f'SELECT deviceId, copyKind, bytes, start, "end", {kind_cols} FROM {nr.MEMCPY_T} '
                f'WHERE 1=1{where} ORDER BY deviceId, start', args):
            nbytes = nbytes or 0
            d = e - s
            for agg in (self.by_kind[kind], self.by_dev_kind[(dev, kind)]):
                agg[0] += 1
                agg[1] += d
                agg[2] += nbytes
            ss = self.same_size[(dev, kind, nbytes)]
            ss[0] += 1
            ss[1] += d
            if nbytes < SMALL_COPY_BYTES:
                self.small[dev] += 1
            if kind in (HTOD, DTOH):
                nr._push(self.hd_intervals.setdefault(dev, array("q")), s, e)
                host_kind = sk if kind == HTOD else dk
                if self.has_mem_kind and host_kind == pageable:
                    self.pageable[0] += 1
                    self.pageable[1] += d
                    self.pageable[2] += nbytes
        return self


# ---------------- 注册表 ----------------
Rule = Callable[[Context], "dict | list[dict] | None"]
RULES: list[tuple[str, bool, Rule]] = []   # (编号, 是否需要 SQLite, 函数)


def rule(rid: str, needs_db: bool = False):
    def deco(fn: Rule) -> Rule:
        RULES.append((rid, needs_db, fn))
        return fn
    return deco


def finding(level: str, title: str, evidence: list[str], advice: list[str] | None = None,
            data: dict | None = None) -> dict:
    return {"level": level, "title": title, "evidence": evidence, "advice": advice or [], "data": data or {}}


def evaluate(ctx: Context) -> list[dict]:
    out = []
    for rid, needs_db, fn in RULES:
        if needs_db and ctx.db is None:
            continue
        try:
            res = fn(ctx)
        except Exception as e:  # noqa: BLE001 —— 单条规则出错不能让整份报告失败
            ctx.errors.append({"rule": rid, "error": f"{type(e).__name__}: {e}"})
            print(f"[WARN] 规则 {rid} 执行失败：{type(e).__name__}: {e}", file=sys.stderr)
            continue
        for fd in ([res] if isinstance(res, dict) else (res or [])):
            out.append({"rule": rid, **fd})
    return out


def _f(x: float, nd: int = 1) -> str:
    return f"{x:,.{nd}f}"


def _ms(ns: float) -> str:
    return f"{ns / 1e6:,.2f}"


def _per_step(ctx: Context, count: float, per_proc: bool = False) -> float | None:
    n = ctx.n_steps()
    if not n:
        return None
    return count / n / (ctx.procs() if per_proc else 1)


# ---------------- P 采集质量 ----------------
def straggler(m: dict) -> tuple[bool, list[str]]:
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


@rule("P01")
def cold_start(ctx: Context):
    cold, steps, dec, phases = ctx.cold, ctx.steps, ctx.dec, ctx.phases
    if not cold:
        return None
    first_ms = (steps[0]["end"] - steps[0]["start"]) / 1e6 if steps else None
    dec_ms = dec["nvtx_ns"] / 1e6 if dec else None
    ev = [f"{cold['count']} 次慢加载 CUDA API（{'、'.join(cold['apis'])}，单次 > 2 ms），各线程合计 "
          f"{cold['total_ms']:.0f} ms，最长一次 {cold['max_ms']:.0f} ms，最后一次结束于 {cold['end_ms']:.0f} ms"]
    if "steady" in phases:
        ev.append(f"GPU 平均忙碌率：全段 {phases['full']['busy_pct']['avg']}% → 去掉冷启动后 "
                  f"{phases['steady']['busy_pct']['avg']}%")
    if first_ms and dec_ms:
        ev.append(f"第一个 step {first_ms:.1f} ms，稳态 decode step {dec_ms:.1f} ms")
    hit, s_ev = straggler(phases["full"])
    if hit and not straggler(ctx.m)[0]:
        ev += [f"（冷启动期间）{x}" for x in s_ev]
    severe = cold["total_ms"] >= 100 or bool(first_ms and dec_ms and first_ms >= 5 * dec_ms)
    return finding(PROBLEM if severe else INFO, "采集区间混进了冷启动（首次加载 kernel / JIT）", ev, [
        "full/ 的忙碌率、空泡、通信数字被冷启动污染，结论以 steady/ 或 decode/ 为准",
        "下次采样加大预热：WARMUP_REQUESTS ≥ 2×CONCURRENCY，预热请求的输入长度与正式负载一致，"
        "让各种 batch 形状在开始采集前都跑过一次",
    ], {"total_ms": cold["total_ms"], "count": cold["count"], "first_step_ms": first_ms, "decode_step_ms": dec_ms})


@rule("P03")
def other_category(ctx: Context):
    other = next((c for c in ctx.m["categories"] if c["name"] == nr.OTHER), None)
    if not other or other["pct"] <= 15:
        return None
    names = [k["name"] for k in ctx.m["top_kernels"] if k["cat"] == nr.OTHER][:3]
    ev = [f"{ctx.label}有 {other['pct']}% 的 kernel 时间归不进任何类别（“其他”）"]
    if names:
        ev.append("Top kernel 里属于“其他”的：" + "、".join(f"`{n[:60]}`" for n in names))
    return finding(INFO, "kernel 分类覆盖不足，按类别的结论可能有偏差", ev, [
        "在 tools/nsys_report.py 的 CATEGORIES 里给这些 kernel 名补正则；或用 profile_sql 按完整名字查",
    ], {"other_pct": other["pct"]})


# ---------------- B GPU 空闲与气泡 ----------------
@rule("B01")
def busy(ctx: Context):
    m, label = ctx.m, ctx.label
    b = m["busy_pct"]["avg"]
    g = m["gap_ms_per_gpu"]
    small, large = g["<10us"] + g["10-100us"], g["0.1-1ms"] + g[">1ms"]
    cats = "、".join(f"{c['name']} {c['pct']}%" for c in m["categories"][:3])
    tk = m["top_kernels"][0] if m["top_kernels"] else None
    ev = [f"{label} GPU 平均忙碌率 {b}%（{m['busy_pct']['min']} – {m['busy_pct']['max']}%），"
          f"每卡空闲 {m['idle_ms_per_gpu']:.1f} ms / {m['span_ms']:.1f} ms",
          f"空闲构成（每卡）：<100us 小空泡 {small:.1f} ms，≥100us 大空泡 {large:.1f} ms",
          f"kernel 时间占比前三：{cats}"]
    if tk:
        ev.append(f"最大的单个 kernel：`{tk['name'][:70]}`（{tk['cat']}）占 {tk['pct']}%，"
                  f"{tk['count']} 次，平均 {tk['avg_us']} us")
    data = {"busy_pct": b, "small_gap_ms": round(small, 2), "large_gap_ms": round(large, 2)}
    if b >= 90:
        return finding(INFO, f"GPU-bound：{label} GPU 几乎一直在跑 kernel", ev, [
            "提速只能靠 kernel 本身：从 summary.md 的 Top kernel 往下看，最大那项用 ncu 判断是算力还是带宽受限",
        ], data)
    if b < 75:
        if small >= large:
            return finding(PROBLEM, "GPU 空等，主要是 kernel 之间的小空泡（CPU 发射跟不上）", ev, [
                "确认 decode 走了 CUDA graph（CUDA API 表里有 cudaGraphLaunch）；batch 太小时 launch 开销占比会很高",
                "在 timeline.svg 里看空泡处 CPU 线程在调什么 API",
            ], data)
        return finding(PROBLEM, "GPU 空等，主要是 ≥100us 的大空泡（同步 / 调度 / 等请求）", ev, [
            "看 timeline.svg / trace.json 里大空白前后的 CPU API：cudaStreamSynchronize、"
            "cudaEventSynchronize、cudaMemcpy DtoH 一般就是同步点",
            "并发不够时 GPU 也会等请求，对比 bench 的实际并发",
        ], data)
    return finding(INFO, f"GPU 较忙（{b}%），仍有少量空闲", ev, [], data)


@rule("B02", needs_db=True)
def idle_breakdown(ctx: Context):
    ks = ctx.kscan()
    idle = ks.idle
    total = sum(idle.values())
    span = ctx.span_ns() * max(len(ks.union), 1)
    if total <= 0 or span <= 0:
        return None
    share = {k: 100 * v / total for k, v in idle.items()}
    idle_pct = 100 * total / span
    ev = [f"{ctx.label}各卡空闲合计 {_ms(total)} ms（占各卡时长 {idle_pct:.1f}%），其中："
          f"host wait {share['host']:.0f}%（CPU 还没把下一个 kernel 发出来）、"
          f"kernel wait {share['kernel']:.0f}%（已发射，≤10us 的调度间隔）、"
          f"other wait {share['other']:.0f}%（已发射但在等 event / 其他 stream / 拷贝，或匹配不到发射记录）"]
    if ks.unmatched:
        ev.append(f"{ks.unmatched:,} 个 kernel 匹配不到发射 API（correlationId），其前面的空闲计入 other")
    data = {"idle_ms": round(total / 1e6, 2), "idle_pct": round(idle_pct, 1),
            "host_pct": round(share["host"], 1), "kernel_pct": round(share["kernel"], 1),
            "other_pct": round(share["other"], 1)}
    if share["host"] >= 50 and idle_pct >= 20:
        return finding(PROBLEM, "GPU 空闲主要在等 CPU 发射（host wait）", ev, [
            "CPU 侧是瓶颈：看 timeline 里空闲处 CPU 线程在做什么（Python 调度、采样、输出处理）",
            "decode 走 CUDA graph、开异步调度 / overlap scheduler、增大 batch 都能减少 host wait",
        ], data)
    return finding(INFO, "GPU 空闲拆分", ev, [], data)


@rule("B03", needs_db=True)
def starvation(ctx: Context):
    ks = ctx.kscan()
    if not ks.starve:
        return None
    worst = sorted(ks.starve, key=lambda x: x[1] - x[2])[:3]
    ev = [f"{len(ks.starve)} 段单卡空闲超过 {STARVATION_NS // 1_000_000} ms"]
    ev += [f"GPU{d} {(s - ctx.t0) / 1e6:,.1f} – {(e - ctx.t0) / 1e6:,.1f} ms，"
           f"空闲 {_ms(e - s)} ms" for d, s, e in worst]
    return finding(PROBLEM, "GPU 饥饿：出现超过 500ms 的整段空闲", ev, [
        "推理稳态不该出现：看该时间段 CPU 线程在做什么（调度器卡住、等请求、Python GC、权重 / KV 换入换出）",
        "如果是 bench 请求没跟上（并发不足 / 请求发完了），这段不代表 server 性能",
    ], {"count": len(ks.starve), "max_ms": round(max(e - s for _, s, e in ks.starve) / 1e6, 1)})


@rule("B04", needs_db=True)
def low_util(ctx: Context):
    ks = ctx.kscan()
    if not ks.chunks or ks.chunk_ns <= 0:
        return None
    rng = ctx.rng() or (ctx.t0, None)
    low_total, n_total, regions = 0, 0, []
    for dev, bins in ks.chunks.items():
        n_total += len(bins)
        run = []
        for i, busy_ns in enumerate(bins + [ks.chunk_ns]):
            if busy_ns < ks.chunk_ns * LOW_UTIL_PCT / 100 and i < len(bins):
                low_total += 1
                run.append((i, busy_ns))
            elif run:
                util = 100 * sum(x for _, x in run) / (len(run) * ks.chunk_ns)
                regions.append((len(run), dev, run[0][0], run[-1][0] + 1, util))
                run = []
    if not low_total:
        return None
    pct_low = 100 * low_total / n_total
    base_ms = (rng[0] - ctx.t0) / 1e6
    chunk_ms = ks.chunk_ns / 1e6
    ev = [f"{ctx.label}按 {chunk_ms:,.2f} ms 一块切分，{low_total} / {n_total} 块（{pct_low:.0f}%）kernel 时间占比 "
          f"< {LOW_UTIL_PCT:.0f}%"]
    for length, dev, i0, i1, util in sorted(regions, reverse=True)[:3]:
        ev.append(f"GPU{dev} {base_ms + i0 * chunk_ms:,.1f} – {base_ms + i1 * chunk_ms:,.1f} ms 平均利用率 {util:.0f}%")
    level = PROBLEM if pct_low >= 20 else INFO
    return finding(level, "存在低利用率时间段", ev, [
        "去 timeline / Perfetto 定位这几段，对照同时刻的 CPU API 和 NVTX 判断是同步、调度还是等请求",
    ] if level == PROBLEM else [], {"low_chunks": low_total, "chunks": n_total, "low_pct": round(pct_low, 1),
                                    "chunk_ms": round(chunk_ms, 3)})


@rule("B05")
def decode_async(ctx: Context):
    dec = ctx.dec
    if not dec or "decode" not in ctx.phases:
        return None
    dec_ms = dec["nvtx_ns"] / 1e6
    period_ms = dec["period"] / 1e6
    ratio = period_ms / dec_ms if dec_ms else 0
    tok_s = dec["gen_reqs"] / (period_ms / 1e3) if period_ms else 0
    d_busy = ctx.phases["decode"]["busy_pct"]["avg"]
    ev = [f"{len(dec['steps'])} 个连续纯 decode step，步长中位数 {period_ms:.2f} ms，"
          f"每步 {dec['gen_reqs']:.0f} 个请求 → 约 {tok_s:,.0f} tok/s（采集开销下）",
          f"execute_model 的 NVTX 时长中位数 {dec_ms:.2f} ms（步长的 {100 / ratio:.0f}%），"
          f"同期 GPU 忙碌率 {d_busy}%" if ratio else f"同期 GPU 忙碌率 {d_busy}%"]
    data = {"period_ms": round(period_ms, 3), "nvtx_ms": round(dec_ms, 3), "tok_s": round(tok_s)}
    if ratio >= 1.5 and d_busy >= 90:
        return finding(INFO, "decode 是异步调度：CPU 提交完就返回，GPU 一直在跑，CPU 不是瓶颈", ev, [
            "不能用 NVTX 时长或 CPU 空闲判断 decode 速度，decode 提速要看 GPU kernel",
        ], data)
    if ratio >= 1.5 and d_busy < 75:
        return finding(PROBLEM, "decode 步间 GPU 空等：CPU 侧（调度 / 采样 / 输出处理）跟不上", ev, [
            "看 timeline.svg 里两个 step 之间 CPU 线程在做什么；考虑开 async scheduling、减少每步的 Python 开销",
        ], data)
    return finding(INFO, "decode 步长", ev, [], data)


# ---------------- C 同步 ----------------
def _api_hits(ctx: Context, rx: re.Pattern) -> tuple[int, int, list[str]]:
    hits = {n: v for n, v in ctx.apis().items() if rx.match(n)}
    cnt = sum(v[0] for v in hits.values())
    tot = sum(v[1] for v in hits.values())
    names = [f"{n} {v[0]:,} 次 / {_ms(v[1])} ms" for n, v in sorted(hits.items(), key=lambda kv: -kv[1][0])]
    return cnt, tot, names


def _sync_rule(ctx: Context, rx: re.Pattern, what: str, problem_per_step: float, advice: list[str]):
    cnt, tot, names = _api_hits(ctx, rx)
    if not cnt:
        return None
    per = _per_step(ctx, cnt, per_proc=True)
    ev = [f"{ctx.label}{what}：" + "，".join(names)]
    if per is not None:
        ev.append(f"平均每个 decode step 每个进程 {per:.2f} 次（{ctx.n_steps()} 步 × {ctx.procs()} 个进程）")
    else:
        ev.append(f"共 {ctx.procs()} 个进程；没有识别出 decode step，按总量看")
    level = PROBLEM if per is not None and per > problem_per_step else INFO
    return finding(level, f"{what}{'偏多' if level == PROBLEM else ''}", ev, advice if level == PROBLEM else [],
                   {"count": cnt, "total_ms": round(tot / 1e6, 2), "per_step_per_proc": per and round(per, 2)})


@rule("C01", needs_db=True)
def sync_apis(ctx: Context):
    return _sync_rule(ctx, SYNC_RE, "阻塞 CPU 的同步 API", 2, [
        "vLLM / SGLang 每个 decode step 通常只需 1 次同步（把采样结果拿回 CPU）；多出来的多半是 .item() / .tolist() / "
        "torch.cuda.synchronize()，在 Perfetto 里点开同步 API 看调用栈（torch 需 WITH_STACK=1）",
        "开 async scheduling / overlap scheduler 能把这次同步藏到 GPU 计算后面",
    ])


@rule("C02", needs_db=True)
def sync_memcpy(ctx: Context):
    return _sync_rule(ctx, SYNC_MEMCPY_RE, "同步 memcpy（非 Async）", 0.999, [
        "同步拷贝会阻塞 CPU 直到拷贝完成：改成 cudaMemcpyAsync + pinned 内存，常见来源是 tensor.cpu() / .item()",
    ])


@rule("C03", needs_db=True)
def sync_memset(ctx: Context):
    return _sync_rule(ctx, SYNC_MEMSET_RE, "同步 memset（非 Async）", 0.999, [
        "改用 cudaMemsetAsync，或在 GPU 上用 fill kernel / torch.zero_() 代替",
    ])


@rule("C04", needs_db=True)
def pageable_memcpy(ctx: Context):
    ms = ctx.mscan()
    if not ms or not ms.has_mem_kind or not ms.pageable[0]:
        return None
    cnt, tot, nbytes = ms.pageable
    per = _per_step(ctx, cnt / max(len({d for d, _ in ms.by_dev_kind}), 1))
    ev = [f"{ctx.label}有 {cnt:,} 次 H2D / D2H 拷贝的 host 侧是 pageable 内存，合计 {_ms(tot)} ms、"
          f"{nbytes / 2**20:,.2f} MiB"]
    if per is not None:
        ev.append(f"平均每个 decode step 每卡 {per:.2f} 次")
    level = PROBLEM if (per is not None and per >= 1) or cnt >= 10 else INFO
    return finding(level, "拷贝用了 pageable 内存（Async 拷贝会退化成同步）", ev, [
        "host 侧张量用 pin_memory() 分配（或复用一块 pinned buffer），拷贝才能真正异步并和计算重叠",
    ], {"count": cnt, "total_ms": round(tot / 1e6, 3), "bytes": nbytes})


# ---------------- D 数据搬运 ----------------
@rule("D01", needs_db=True)
def bytes_per_step(ctx: Context):
    ms = ctx.mscan()
    n = ctx.n_steps()
    if not ms or not n:
        return None
    devs = {d for d, _ in ms.by_dev_kind} or {0}
    h2d = max((v[2] for (d, k), v in ms.by_dev_kind.items() if k == HTOD), default=0) / n
    d2h = max((v[2] for (d, k), v in ms.by_dev_kind.items() if k == DTOH), default=0) / n
    if not h2d and not d2h:
        return None
    ev = [f"纯 decode 段每步每卡（取最多的那张卡）：H2D {h2d / 2**10:,.1f} KiB、D2H {d2h / 2**10:,.1f} KiB"
          f"（{n} 步，{len(devs)} 张卡有拷贝）"]
    data = {"h2d_kib_per_step": round(h2d / 2**10, 1), "d2h_kib_per_step": round(d2h / 2**10, 1)}
    if h2d > 8 * 2**20 or d2h > 2**20:
        return finding(PROBLEM, "decode 每步搬运的数据量偏大", ev, [
            "decode 每步只需 token id / position / slot mapping / block table 增量，通常 KB 到百 KB 级",
            "大 H2D 多半是每步全量拷 block table 或输入张量（应只拷增量、或常驻 GPU）；"
            "大 D2H 多半是回传 logits / logprobs（只在请求需要时回传）",
        ], data)
    if h2d > 2**20:
        return finding(INFO, "decode 每步 H2D 超过 1 MiB，留意是否有全量拷贝", ev, [], data)
    return finding(INFO, "decode 每步搬运量正常", ev, [], data)


@rule("D02", needs_db=True)
def repeated_copies(ctx: Context):
    ms = ctx.mscan()
    if not ms:
        return None
    n = ctx.n_steps()
    need = 3 * n if n else 100
    groups = [(cnt, t, dev, kind, nbytes) for (dev, kind, nbytes), (cnt, t) in ms.same_size.items()
              if nbytes >= SMALL_COPY_BYTES and cnt >= need]
    if not groups:
        return None
    groups.sort(key=lambda g: -g[1])
    tot = sum(g[1] for g in groups)
    span = ctx.span_ns()
    ev = [f"{len(groups)} 组同卡、同方向、同字节数的拷贝反复出现（每组 ≥ {need} 次），合计 {_ms(tot)} ms"]
    for cnt, t, dev, kind, nbytes in groups[:3]:
        per = f"，每步 {cnt / n:.1f} 次" if n else ""
        ev.append(f"GPU{dev} {nr.MEMCPY_KIND.get(kind, kind)} {nbytes:,} B × {cnt:,} 次{per}，合计 {_ms(t)} ms")
    level = PROBLEM if span and tot / span >= 0.02 else INFO
    return finding(level, "同尺寸数据被反复拷贝", ev, [
        "同一份数据每步拷多次，通常可以合并成一次拷贝、或者在 GPU 上缓存复用",
        "用 profile_sql 查这些拷贝前后的 kernel / API（按 start 排序看上下文）确认来源",
    ], {"groups": len(groups), "total_ms": round(tot / 1e6, 3)})


@rule("D03", needs_db=True)
def small_copies(ctx: Context):
    ms = ctx.mscan()
    n = ctx.n_steps()
    if not ms or not ms.small or not n:
        return None
    dev, cnt = max(ms.small.items(), key=lambda kv: kv[1])
    per = cnt / n
    if per < 20:
        return None
    ev = [f"纯 decode 段 GPU{dev} 每步 {per:.1f} 次 < 4KB 的小拷贝（共 {cnt:,} 次 / {n} 步）"]
    return finding(PROBLEM if per >= 50 else INFO, "小拷贝过多", ev, [
        "每次拷贝都有 us 级固定开销和一次 CPU API 调用；把这些小张量合并到一块 pinned buffer 一次拷贝",
    ], {"per_step": round(per, 1)})


@rule("D04", needs_db=True)
def d2d_share(ctx: Context):
    ms = ctx.mscan()
    if not ms or DTOD not in ms.by_kind:
        return None
    devs = max(len(ctx.kscan().union), 1)
    span = ctx.span_ns() * devs
    cnt, t, nbytes = ms.by_kind[DTOD]
    share = 100 * t / span if span else 0
    if share < 2:
        return None
    ev = [f"{ctx.label} DtoD 拷贝 {cnt:,} 次、{nbytes / 2**20:,.1f} MiB，耗时占各卡时长 {share:.1f}%"]
    return finding(PROBLEM if share >= 5 else INFO, "设备内拷贝（DtoD）占比偏高", ev, [
        "多余的 .contiguous() / clone() / 切片后拷贝、KV cache 搬运都会产生 DtoD；能 in-place 的尽量 in-place",
    ], {"pct": round(share, 2), "count": cnt})


@rule("D05", needs_db=True)
def copy_overlap(ctx: Context):
    ms = ctx.mscan()
    if not ms or not ms.hd_intervals:
        return None
    ks = ctx.kscan()
    exposed = total = 0
    for dev, iv in ms.hd_intervals.items():
        t = nr._union_len(iv)
        total += t
        exposed += t - nr._overlap_len(iv, ks.union.get(dev, array("q")))
    span = ctx.span_ns() * max(len(ks.union), 1)
    share = 100 * exposed / span if span else 0
    if share < 3:
        return None
    ev = [f"{ctx.label} H2D / D2H 拷贝共 {_ms(total)} ms，其中 {_ms(exposed)} ms 没有任何 kernel 在同时跑"
          f"（占各卡时长 {share:.1f}%）"]
    return finding(PROBLEM, "拷贝没有和计算重叠", ev, [
        "拷贝放到独立 stream 并提前发起（pinned 内存 + non_blocking=True），或者减少拷贝量",
    ], {"exposed_pct": round(share, 2), "exposed_ms": round(exposed / 1e6, 3)})


# ---------------- E 通信与负载均衡 ----------------
@rule("E01")
def exposed_comm(ctx: Context):
    e = ctx.m["exposed_comm_pct_avg"]
    ev = [f"{ctx.label}的通信没被计算盖住的时间占每卡时长 {e}%"]
    if e >= 15:
        return finding(PROBLEM, "通信在关键路径上", ev, [
            "先排除卡间等待（E02）；确实是通信本身慢再看并行切分（TP/EP）、通信算法（custom allreduce、"
            "allreduce 融合）和通信与计算的 overlap",
        ], {"exposed_pct": e})
    if e >= 5:
        return finding(INFO, "有一部分通信暴露在关键路径上", ev, [], {"exposed_pct": e})
    return finding(INFO, "通信基本被计算盖住", ev, [], {"exposed_pct": e})


@rule("E02")
def straggler_rule(ctx: Context):
    hit, ev = straggler(ctx.m)
    if not hit:
        return None
    return finding(PROBLEM, f"卡间等待：{ctx.label}的通信时长里有等慢卡的时间", ev, [
        "通信 kernel 时长 = 等别的卡到齐 + 真正传数据，快卡会在 allreduce 里等慢卡",
        "在 trace.json（Perfetto）里看同一次通信各卡的开始时间，谁最晚开始谁就是慢卡；"
        "常见原因：MoE 专家负载不均、某张卡多做了采样/调度、CPU 线程被抢占",
    ])


@rule("E03", needs_db=True)
def compute_imbalance(ctx: Context):
    comp = ctx.kscan().compute_ns
    if len(comp) < 2:
        return None
    hi_dev = max(comp, key=comp.get)
    lo_dev = min(comp, key=comp.get)
    hi, lo = comp[hi_dev], comp[lo_dev]
    spread = 100 * (hi - lo) / hi if hi else 0
    if spread < 5:
        return None
    ev = [f"{ctx.label}各卡非通信 kernel 总时长：最多 GPU{hi_dev} {_ms(hi)} ms，最少 GPU{lo_dev} {_ms(lo)} ms"
          f"（差 {spread:.0f}%）"]
    return finding(PROBLEM if spread >= 10 else INFO, "各卡计算量不均", ev, [
        "TP 下各卡计算量应几乎相同；不均多见于 MoE / EP 专家负载不均、DP attention 各 rank batch 不同",
        "按卡看 MoE / Attention 类别耗时（rules_text T01），确认是哪类 kernel 拉开了差距",
    ], {"spread_pct": round(spread, 1), "max_gpu": hi_dev, "min_gpu": lo_dev})


# ---------------- F Kernel 与发射 ----------------
@rule("F01", needs_db=True)
def short_kernels(ctx: Context):
    ks = ctx.kscan()
    if not ks.direct:
        return None
    share = 100 * ks.short / ks.direct
    if share < 30:
        return None
    per = _per_step(ctx, ks.direct / max(len(ks.union), 1))
    ev = [f"{ctx.label}直接发射（非 CUDA graph）的 {ks.direct:,} 个 kernel 里，{share:.0f}% 在 GPU 上跑的时间比 CPU 发射它的 "
          f"API 还短"]
    if per is not None:
        ev.append(f"平均每步每卡直接发射 {per:,.0f} 个 kernel")
    level = PROBLEM if per is not None and per >= 100 else INFO
    return finding(level, "大量短 kernel：发射开销比计算本身还大", ev, [
        "走 CUDA graph（decode 默认应开启）或做 kernel 融合（torch.compile / 手写 fused kernel）",
    ], {"direct": ks.direct, "short_pct": round(share, 1), "per_step_per_gpu": per and round(per, 1)})


@rule("F02", needs_db=True)
def launch_delay(ctx: Context):
    ks = ctx.kscan()
    if len(ks.delays) < 20:
        return None
    d = sorted(ks.delays)
    med = statistics.median(d)
    p95 = d[int(0.95 * (len(d) - 1))]
    b = ctx.m["busy_pct"]["avg"]
    ev = [f"{ctx.label}直接发射 kernel 的发射延迟（GPU 开始 − 发射 API 结束）中位数 {med / 1e3:,.1f} us，"
          f"p95 {p95 / 1e3:,.1f} us（样本 {len(d):,}）；GPU 忙碌率 {b}%"]
    data = {"median_us": round(med / 1e3, 1), "p95_us": round(p95 / 1e3, 1)}
    if med < 50_000 and b < 75:
        return finding(PROBLEM, "GPU 在等 CPU 发射：kernel 一发出去就开始跑，前面没有排队的活", ev, [
            "CPU 发射是瓶颈：减少 kernel 数（CUDA graph / 融合）或减少每步 Python 开销",
        ], data)
    if med > 1_000_000 and b >= 75:
        return finding(INFO, "GPU 队列较深：CPU 领先 GPU 发射（GPU-bound 时的正常现象）", ev, [], data)
    if med > 1_000_000:
        return finding(INFO, "kernel 发出后要排很久，但 GPU 上 kernel 并不忙：在排队等拷贝 / 其他 stream / event", ev, [
            "对照 D04 / D05（拷贝）和 B02 的 other wait，看 kernel 前面排的是什么",
        ], data)
    return finding(INFO, "kernel 发射延迟", ev, [], data)


@rule("F03", needs_db=True)
def cuda_graph(ctx: Context):
    apis_main = ctx.apis()
    graph = sum(v[0] for n, v in apis_main.items() if GRAPH_LAUNCH_RE.match(n))
    direct = sum(v[0] for n, v in apis_main.items() if LAUNCH_RE.match(n))
    graph_full = sum(v[0] for n, v in ctx.apis("full").items() if GRAPH_LAUNCH_RE.match(n))
    cmd = (ctx.meta or {}).get("launch_cmd") or ""
    eager = next((f for f in EAGER_FLAGS if f in cmd), None)
    if graph or not direct:
        return finding(INFO, f"{ctx.label}走了 CUDA graph", [
            f"{ctx.label} cudaGraphLaunch {graph:,} 次，直接发射 kernel {direct:,} 次"],
            data={"graph_launch": graph, "direct_launch": direct})
    ev = [f"{ctx.label} cudaGraphLaunch 0 次，直接发射 kernel {direct:,} 次"]
    if graph_full:
        ev.append(f"全段有 {graph_full:,} 次 cudaGraphLaunch：graph 已 capture，但这一段没用上")
    if eager:
        return finding(INFO, f"没走 CUDA graph（启动命令带 {eager}，属预期）", ev,
                       ["decode 性能不代表线上配置；层级 NVTX 分析完之后记得去掉该参数再测"],
                       {"graph_launch": 0, "direct_launch": direct})
    return finding(PROBLEM, f"{ctx.label}没走 CUDA graph", ev, [
        "batch 超出 capture 范围会回退 eager：检查 sglang --cuda-graph-max-bs / vllm max_cudagraph_capture_size "
        "是否覆盖实际并发",
        "SGLang 的 extend / mixed batch 默认不走 graph，属正常；纯 decode 没走才是问题",
    ], {"graph_launch": 0, "direct_launch": direct, "graph_launch_full": graph_full})


def _declared_quant(meta: dict) -> str | None:
    params = meta.get("params") or {}
    for val in (params.get("quantization"), meta.get("model_dtype"), meta.get("model"),
                meta.get("launch_cmd")):
        if val and QUANT_DECLARED_RE.search(str(val)):
            return QUANT_DECLARED_RE.search(str(val)).group(0)
    return None


@rule("F04", needs_db=True)
def quant_check(ctx: Context):
    meta = ctx.meta or {}
    if not meta:
        return None
    db = ctx.db
    kcols = db.cols(nr.KERNEL_T)
    k_short = "shortName" if "shortName" in kcols else "demangledName"
    k_dem = "demangledName" if "demangledName" in kcols else k_short
    where, args = ctx.cond()
    gemm = quant = 0
    for sid, did, tot in db.q(f'SELECT {k_short}, {k_dem}, SUM("end" - start) FROM {nr.KERNEL_T} '
                              f'WHERE 1=1{where} GROUP BY {k_short}, {k_dem}', args):
        s_name, d_name = db.s(sid), db.s(did)
        if nr.categorize(s_name, d_name) not in ("GEMM", "MoE"):
            continue
        gemm += tot
        if QUANT_KERNEL_RE.search(f"{s_name} {d_name}"):
            quant += tot
    if not gemm:
        return None
    share = 100 * quant / gemm
    declared = _declared_quant(meta)
    ev = [f"{ctx.label} GEMM + MoE kernel 时间里，名字带量化标记（fp8 / int8 / scaled_mm / deep_gemm …）的占 {share:.0f}%",
          f"模型声明的量化：{declared or '无'}（来自 quantization / model_dtype / 模型名 / 启动命令）"]
    data = {"quant_gemm_pct": round(share, 1), "declared": declared}
    if declared and share < 30:
        return finding(PROBLEM, "声明了量化，但 GEMM 大部分没走量化 kernel", ev, [
            "确认量化真的生效：权重格式、--quantization 参数、kernel 是否支持当前 GPU（H20 = sm90）",
            "也可能只是 kernel 名看不出精度：用 profile_sql 按完整 demangledName 查 Top GEMM 确认",
        ], data)
    if not declared and share >= 30:
        return finding(INFO, "没声明量化，但 GEMM 走了量化 kernel", ev, [
            "核对 metadata 里的 quantization / model_dtype 是否漏填（会影响按精度对比）",
        ], data)
    return finding(INFO, "量化 kernel 与声明一致", ev, [], data)


# ---------------- P02 采集开销（放最后）----------------
@rule("P02")
def caveat(ctx: Context):
    ev, adv = ctx.caveat
    return finding(INFO, f"数字是在 {ctx.profiler} 采集下测的", list(ev), list(adv))


# ---------------- 服务端入口：从 SQLite 重建上下文 ----------------
def context_for(db: "nr.Db", profiler: str, meta: dict | None = None, phases: dict | None = None,
                top: int = 30) -> Context:
    """
    从 SQLite 重建诊断上下文（AutoRes 服务端按当前规则版本重跑时用）。
    phases 传入 diagnosis.json 里已有的分阶段指标可省去重算；不传就按 nsys_report.analyze 同样的方式现算。
    """
    rep = nr.Report(db, top, None)
    cold = nr.detect_cold_start(rep)
    steps = nr.parse_steps(rep)
    cold_end = cold["end_ms"] if cold else 0.0
    dec = nr.find_decode_run(steps, rep.t0 + int(cold_end * 1e6))
    if dec:
        dec["start_ms"], dec["end_ms"] = rep.rel_ms(dec["start"]), rep.rel_ms(dec["end"])
    if not phases:
        phases = nr.compute_phases(db, top, cold, dec)
    label = "torch profiler" if profiler == "torch" else "nsys"
    caveat_ = nr.TORCH_CAVEAT if profiler == "torch" else nr.NSYS_CAVEAT
    return Context(db=db, phases=phases, cold=cold, dec=dec, steps=steps, meta=meta or {},
                   profiler=label, caveat=caveat_, _t0=rep.t0)
