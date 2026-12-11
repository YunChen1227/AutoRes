"""
profile 服务层（design.md D29）：MCP 工具、chatbot 工具、HTTP 路由共用。

  list_profiles   按维度筛选 profile_runs（D20：同维度只留最新一次，不同框架版本各留一条）
  analyze_profile 按当前规则版本（tools/profile_rules.py RULES_VERSION）重跑诊断，结果缓存到
                  {profile.cache_dir}/{run_id}/{RULES_VERSION}/diagnosis.json；规则升级自动换目录
  show_profile    生成单文件 HTML（{profile.html_dir}/{run_id}_{RULES_VERSION}.html），有缓存直接用，返回链接
  profile_sql     在该 run 的 profile.sqlite 上只读执行一条 SELECT / WITH（预置 kernels / apis / memcpy … 视图）

profile 原件在 NAS（scanner.benchmark_root，API 只读挂载）；本模块只写缓存目录。
诊断逻辑在 tools/（nsys_report.py / profile_rules.py，GPU 机上出报告用的同一份代码），按文件路径加载。
"""
from __future__ import annotations

import contextlib
import functools
import importlib.util
import json
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
from collections import defaultdict

from autores.common.logging import get_logger
from autores.db import schema
from autores.scanner.parser import PROFILE_DIAGNOSIS, PROFILE_SQLITE

log = get_logger("profile")

_TOOLS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "tools",
)
RULES_TEXT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules_text.md")
_SQL_HEAD = re.compile(r"^\s*(select|with)\b", re.I)
_load_lock = threading.Lock()
_rules_mod = None


class ProfileError(Exception):
    """用户可读的失败原因（run 不存在、文件缺失、SQL 非法…）。"""


def rules():
    """按路径加载 tools/profile_rules.py（它会再 import 同目录的 nsys_report）。"""
    global _rules_mod
    if _rules_mod is not None:
        return _rules_mod
    with _load_lock:
        if _rules_mod is None:
            if _TOOLS_DIR not in sys.path:
                sys.path.insert(0, _TOOLS_DIR)
            spec = importlib.util.spec_from_file_location("profile_rules", os.path.join(_TOOLS_DIR, "profile_rules.py"))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"无法加载 profile 规则: {_TOOLS_DIR}/profile_rules.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules["profile_rules"] = mod
            spec.loader.exec_module(mod)
            _rules_mod = mod
    return _rules_mod


def rules_version() -> str:
    return rules().RULES_VERSION


def rules_text() -> str:
    with open(RULES_TEXT_PATH, encoding="utf-8") as f:
        return f.read()


def _write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def brief(doc: dict) -> dict:
    """列表 / 工具返回用的精简字段。"""
    params = doc.get("params") or {}
    return {
        "run_id": doc["run_id"],
        "run_timestamp": doc.get("run_timestamp"),
        "profiler": doc.get("profiler"),
        "model": doc.get("model"),
        "model_version": doc.get("model_version"),
        "framework": doc.get("framework"),
        "framework_version": doc.get("framework_version"),
        "gpu_type": doc.get("gpu_type"),
        "gpu_count": doc.get("gpu_count"),
        "tp": params.get("tp"),
        "ep_enabled": params.get("ep_enabled"),
        "quantization": params.get("quantization"),
        "concurrency": doc.get("concurrency"),
        "input_len": doc.get("input_len"),
        "output_len": doc.get("output_len"),
        "main_phase": doc.get("main_phase"),
        "busy_pct": doc.get("busy_pct"),
        "exposed_comm_pct": doc.get("exposed_comm_pct"),
        "decode_step_ms": doc.get("decode_step_ms"),
        "problem_count": doc.get("problem_count"),
        "rules_version": doc.get("rules_version"),
    }


class ProfileService:
    def __init__(self, db, cfg):
        self.db = db
        self.root = cfg.scanner.benchmark_root
        self.dir_pattern = re.compile(cfg.scanner.dir_pattern)
        self.cache_dir = cfg.profile.cache_dir
        self.html_dir = cfg.profile.html_dir
        self.row_limit = int(cfg.profile.sql_row_limit)
        self.sql_timeout = float(cfg.profile.sql_timeout_seconds)
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    # ── 查找 ──
    def list_profiles(self, filters: dict | None = None, limit: int = 20,
                      latest_only: bool = True, values_of: str | None = None) -> dict:
        try:
            if values_of:
                return {"ok": True, "dimension": values_of,
                        "values": self.db.profile_dimension_values(values_of)}
            docs = self.db.query_profile_runs(filters or {}, limit=limit, latest_only=latest_only)
        except ValueError as e:
            return {"ok": False, "error": str(e), "dimensions": list(schema.PROFILE_DIMENSIONS)}
        return {"ok": True, "count": len(docs), "latest_only": latest_only,
                "rules_version": rules_version(), "profiles": [brief(d) for d in docs]}

    def get(self, run_id: str) -> dict:
        if not run_id or not self.dir_pattern.match(run_id):
            raise ProfileError(f"run_id 格式不对（应为 YYYYMMDD_HHMMSS）: {run_id!r}")
        doc = self.db.get_profile_run(run_id)
        if doc is None:
            raise ProfileError(f"profile 不存在: {run_id}（用 list_profiles 查可用的 run_id）")
        return doc

    def run_dir(self, run_id: str) -> str:
        entry = self.db.ingest_log_entry(run_id)
        name = (entry or {}).get("source_dir") or run_id
        if os.path.sep in name or ".." in name or not self.dir_pattern.match(name):
            raise ProfileError(f"台账里的目录名非法: {name!r}")
        path = os.path.join(os.path.abspath(self.root), name)
        if not os.path.isdir(path):
            raise ProfileError(f"NAS 上找不到 profile 目录：{path}（API 容器需只读挂载 benchmark_root）")
        return path

    def sqlite_path(self, run_id: str) -> str:
        path = os.path.join(self.run_dir(run_id), PROFILE_SQLITE)
        if not os.path.isfile(path):
            raise ProfileError(f"缺少 {PROFILE_SQLITE}: {path}")
        return path

    def _meta(self, run_dir: str) -> dict:
        try:
            with open(os.path.join(run_dir, "metadata.json"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}

    def _stored_diag(self, run_dir: str) -> dict:
        try:
            with open(os.path.join(run_dir, PROFILE_DIAGNOSIS), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}

    # ── 诊断 ──
    def _cache_path(self, run_id: str) -> str:
        return os.path.join(self.cache_dir, run_id, rules_version(), "diagnosis.json")

    def diagnosis(self, run_id: str, refresh: bool = False) -> tuple[dict, bool]:
        """返回 (按当前规则版本的完整诊断, 是否命中缓存)。"""
        doc = self.get(run_id)
        path = self._cache_path(run_id)
        with self._locks[run_id]:
            if not refresh and os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    return json.load(f), True
            run_dir = self.run_dir(run_id)
            meta = self._meta(run_dir)
            stored = self._stored_diag(run_dir)
            pr = rules()
            t0 = time.time()
            con = pr.nr.Db(self.sqlite_path(run_id))
            try:
                ctx = pr.context_for(con, doc["profiler"], meta, stored.get("phases"))
                findings = pr.evaluate(ctx)
            except SystemExit as e:  # nsys_report 在空表等情况下 sys.exit
                raise ProfileError(f"分析失败：{e}") from e
            finally:
                con.con.close()
            dec = ctx.dec
            data = {
                "run_id": run_id,
                "rules_version": pr.RULES_VERSION,
                "profiler": doc["profiler"],
                "main_phase": ctx.main,
                "cold_start": ctx.cold,
                "decode_run": None if not dec else {
                    "start_ms": round(dec["start_ms"], 1), "end_ms": round(dec["end_ms"], 1),
                    "steps": len(dec["steps"]), "period_ms": round(dec["period"] / 1e6, 3),
                    "nvtx_ms": round(dec["nvtx_ns"] / 1e6, 3), "gen_reqs": dec["gen_reqs"]},
                "phases": ctx.phases,
                "findings": findings,
                "rule_errors": ctx.errors,
                "elapsed_s": round(time.time() - t0, 2),
            }
            _write_atomic(path, json.dumps(data, ensure_ascii=False, indent=2, default=str))
            log.info("profile 重跑诊断", extra={"fields": {"run_id": run_id, "rules": pr.RULES_VERSION,
                                                       "elapsed_s": data["elapsed_s"]}})
            return data, False

    def analyze_profile(self, run_id: str, refresh: bool = False, include_info: bool = True) -> dict:
        try:
            doc = self.get(run_id)
            diag, cached = self.diagnosis(run_id, refresh)
        except ProfileError as e:
            return {"ok": False, "error": str(e)}
        findings = diag["findings"]
        if not include_info:
            findings = [f for f in findings if f["level"] == "问题"]
        main = diag["phases"].get(diag["main_phase"], {})
        return {
            "ok": True,
            "run": brief(doc),
            "rules_version": diag["rules_version"],
            "cached": cached,
            "main_phase": diag["main_phase"],
            "main_metrics": {k: main.get(k) for k in ("range_ms", "span_ms", "gpus", "busy_pct",
                                                      "exposed_comm_pct_avg", "idle_ms_per_gpu",
                                                      "gap_ms_per_gpu", "categories")},
            "decode_run": diag["decode_run"],
            "problem_count": sum(1 for f in diag["findings"] if f["level"] == "问题"),
            "findings": findings,
            "rule_errors": diag.get("rule_errors") or [],
            "next": "深入分析按 rules_text（get_profile_rules）用 profile_sql 查 SQLite；规则定义见 docs/profile-analysis-rules.md",
        }

    # ── HTML ──
    def html_path(self, run_id: str) -> str:
        return os.path.join(self.html_dir, f"{run_id}_{rules_version()}.html")

    def ensure_html(self, run_id: str, refresh: bool = False) -> tuple[str, bool]:
        """返回 (HTML 文件路径, 是否命中缓存)。"""
        from autores.server.profile import html as html_mod

        path = self.html_path(run_id)
        if not refresh and os.path.isfile(path):
            return path, True
        doc = self.get(run_id)
        diag, _ = self.diagnosis(run_id, refresh)
        run_dir = self.run_dir(run_id)
        page = html_mod.render(doc, diag, run_dir, self._meta(run_dir))
        with self._locks[run_id]:
            _write_atomic(path, page)
        return path, False

    def show_profile(self, run_id: str, base_url: str = "", refresh: bool = False) -> dict:
        try:
            doc = self.get(run_id)
            _, cached = self.ensure_html(run_id, refresh)
        except ProfileError as e:
            return {"ok": False, "error": str(e)}
        b = brief(doc)
        return {
            "ok": True,
            "url": f"{base_url}/profiles/{run_id}/view",
            "cached": cached,
            "rules_version": rules_version(),
            "title": f"{b['model']} · {b['framework']} {b['framework_version']} · {b['gpu_type']}×{b['gpu_count']} · "
                     f"{b['profiler']} · c{b['concurrency']} in{b['input_len']} out{b['output_len']}",
            "run": b,
            "hint": "把 url 原样给用户，让用户点击在浏览器打开",
        }

    # ── 只读 SQL ──
    def _open_ro(self, run_id: str) -> tuple[sqlite3.Connection, dict]:
        path = self.sqlite_path(run_id)
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        pr = rules()
        nr = pr.nr
        con.create_function("category", 2, _category, deterministic=True)
        con.create_function("api_base", 1, pr.api_base, deterministic=True)
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}

        def cols(t):
            return {r[1] for r in con.execute(f"PRAGMA table_info({t})")}

        t0 = con.execute(f"SELECT MIN(start) FROM {nr.KERNEL_T}").fetchone()[0] or 0
        kc = cols(nr.KERNEL_T)
        k_short = "shortName" if "shortName" in kc else "demangledName"
        k_dem = "demangledName" if "demangledName" in kc else k_short
        corr = "k.correlationId" if "correlationId" in kc else "NULL"
        pid = "(k.globalPid >> 24)" if "globalPid" in kc else "NULL"
        views = [f"""CREATE TEMP VIEW kernels AS SELECT k.deviceId AS gpu, k.streamId AS stream,
            (k.start - {t0}) / 1e6 AS start_ms, (k."end" - {t0}) / 1e6 AS end_ms, (k."end" - k.start) / 1e3 AS dur_us,
            s.value AS name, d.value AS full_name, category(s.value, d.value) AS category, {corr} AS corr, {pid} AS pid
            FROM {nr.KERNEL_T} k LEFT JOIN StringIds s ON s.id = k.{k_short} LEFT JOIN StringIds d ON d.id = k.{k_dem}"""]
        if nr.RUNTIME_T in tables:
            rc = "r.correlationId" if "correlationId" in cols(nr.RUNTIME_T) else "NULL"
            views.append(f"""CREATE TEMP VIEW apis AS SELECT (r.start - {t0}) / 1e6 AS start_ms,
                (r."end" - {t0}) / 1e6 AS end_ms, (r."end" - r.start) / 1e3 AS dur_us, api_base(s.value) AS name,
                (r.globalTid >> 24) AS pid, (r.globalTid & 16777215) AS tid, {rc} AS corr
                FROM {nr.RUNTIME_T} r LEFT JOIN StringIds s ON s.id = r.nameId""")
        if nr.MEMCPY_T in tables:
            mk = "m.srcKind, m.dstKind" if {"srcKind", "dstKind"} <= cols(nr.MEMCPY_T) else "NULL, NULL"
            kinds = " ".join(f"WHEN {k} THEN '{v}'" for k, v in nr.MEMCPY_KIND.items())
            views.append(f"""CREATE TEMP VIEW memcpy AS SELECT m.deviceId AS gpu, m.streamId AS stream,
                CASE m.copyKind {kinds} ELSE CAST(m.copyKind AS TEXT) END AS kind, m.bytes AS bytes,
                (m.start - {t0}) / 1e6 AS start_ms, (m."end" - m.start) / 1e3 AS dur_us,
                {mk.split(", ")[0]} AS src_kind, {mk.split(", ")[1]} AS dst_kind FROM {nr.MEMCPY_T} m""")
        if nr.NVTX_T in tables:
            nc = cols(nr.NVTX_T)
            text = "COALESCE(e.text, s.value)" if "textId" in nc else "e.text"
            join = "LEFT JOIN StringIds s ON s.id = e.textId" if "textId" in nc else ""
            views.append(f"""CREATE TEMP VIEW nvtx AS SELECT (e.start - {t0}) / 1e6 AS start_ms,
                (e."end" - {t0}) / 1e6 AS end_ms, (e."end" - e.start) / 1e3 AS dur_us, {text} AS text,
                (e.globalTid >> 24) AS pid, (e.globalTid & 16777215) AS tid
                FROM {nr.NVTX_T} e {join} WHERE e."end" IS NOT NULL""")
        for v in views:
            con.execute(v)
        diag, _ = self.diagnosis(run_id)
        con.execute("CREATE TEMP TABLE phases (name TEXT, start_ms REAL, end_ms REAL)")
        win = {"full": None}
        for name, m in diag["phases"].items():
            lo, hi = m["range_ms"]
            if name == "decode" and diag.get("decode_run"):
                lo, hi = diag["decode_run"]["start_ms"], diag["decode_run"]["end_ms"]
            elif name == "steady" and diag.get("cold_start"):
                lo = diag["cold_start"]["end_ms"]
            win[name] = (lo, hi)
            con.execute("INSERT INTO phases VALUES (?,?,?)", (name, lo, hi))
        con.execute("CREATE TEMP TABLE steps (idx INTEGER, start_ms REAL, end_ms REAL, phase TEXT, "
                    "ctx_reqs INTEGER, ctx_tokens INTEGER, gen_reqs INTEGER)")
        rep = nr.Report(nr_db_from(con, nr), 1, None)
        for i, st in enumerate(nr.parse_steps(rep)):
            con.execute("INSERT INTO steps VALUES (?,?,?,?,?,?,?)",
                        (i, (st["start"] - t0) / 1e6, (st["end"] - t0) / 1e6, st["phase"],
                         st["ctx_reqs"], st["ctx_tokens"], st["gen_reqs"]))
        con.execute("PRAGMA query_only = ON")
        con.set_authorizer(_authorizer)
        return con, win

    def profile_sql(self, run_id: str, sql: str, limit: int | None = None) -> dict:
        sql = (sql or "").strip().rstrip(";").strip()
        if not _SQL_HEAD.match(_strip_comments(sql)):
            return {"ok": False, "error": "只允许单条 SELECT / WITH 查询"}
        cap = max(1, min(int(limit or self.row_limit), self.row_limit))
        try:
            self.get(run_id)
            con, _ = self._open_ro(run_id)
        except ProfileError as e:
            return {"ok": False, "error": str(e)}
        deadline = time.time() + self.sql_timeout
        con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10_000)
        t0 = time.time()
        try:
            cur = con.execute(sql)
            rows = cur.fetchmany(cap + 1)
            columns = [d[0] for d in cur.description or []]
        except sqlite3.OperationalError as e:
            msg = str(e)
            if "interrupted" in msg:
                msg = f"查询超过 {self.sql_timeout:g}s 被中止：先聚合、加时间窗口或 LIMIT"
            return {"ok": False, "error": msg}
        except (sqlite3.DatabaseError, sqlite3.Warning, sqlite3.ProgrammingError) as e:
            return {"ok": False, "error": str(e)}
        finally:
            con.close()
        truncated = len(rows) > cap
        rows = [[_cell(v) for v in r] for r in rows[:cap]]
        return {"ok": True, "columns": columns, "rows": rows, "row_count": len(rows), "truncated": truncated,
                "elapsed_ms": round((time.time() - t0) * 1000, 1)}


def nr_db_from(con: sqlite3.Connection, nr):
    """用已打开的连接构造 nsys_report.Db（不重复打开文件）。"""
    db = nr.Db.__new__(nr.Db)
    db.con = con
    db.tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    db._strings = None
    return db


@functools.lru_cache(maxsize=65536)
def _category(short: str | None, full: str | None) -> str:
    return rules().nr.categorize(short or "", full or "")


_DENY = {sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_INSERT,
         sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE, sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_DROP_TABLE,
         sqlite3.SQLITE_CREATE_TEMP_TABLE, sqlite3.SQLITE_CREATE_VIEW, sqlite3.SQLITE_CREATE_TEMP_VIEW,
         sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_TRANSACTION}


def _authorizer(action, arg1, arg2, dbname, source):
    if action in _DENY:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in ("load_extension", "readfile", "writefile"):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"--[^\n]*", " ", sql)


def _cell(v):
    if isinstance(v, bytes):
        return f"<{len(v)} bytes>"
    if isinstance(v, float):
        return round(v, 6)
    return v
