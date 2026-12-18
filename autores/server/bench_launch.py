"""压测启动子页面（/bench）：读 tools/vllm_sgl_benchs.sh 的配置区默认值，按表单生成参数并 nohup 启动。

脚本本身仍是真相源：默认值每次都从脚本配置区现读，页面只把与默认值不同的项作为
`--key value` 传进去，所以脚本单独使用（不传参）时行为完全不变。
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import threading
import time
from datetime import datetime

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS_DIR = os.path.join(_REPO_ROOT, "tools")
SCRIPT_NAME = "vllm_sgl_benchs.sh"
SCRIPT_PATH = os.path.join(TOOLS_DIR, SCRIPT_NAME)


class BenchLaunchError(Exception):
    """参数校验 / 启动失败，消息直接回显给前端。"""


class BenchBusyError(BenchLaunchError):
    """已有压测在跑；前端确认后带 force 重试。"""


# ── 字段定义 ──
#   var   : 脚本配置区变量名（数组项为脚本里的数组名）
#   flag  : 命令行参数名
#   type  : text | number | select | textarea | list
#   show  : 仅在其他字段取某值时显示 {var: [values]}
GROUPS = [
    {"id": "target", "title": "压测目标", "desc": "推理服务与压测工具可以是不同框架，共 4 种组合。"},
    {"id": "endpoint", "title": "服务入口", "desc": "bench / flush / metrics 共用的单一入口；PD 分离填 router 或 proxy。"},
    {"id": "matrix", "title": "压测矩阵", "desc": "循环顺序：前缀比例 → 并发 → 输入长度；已存在的结果文件会被跳过。"},
    {"id": "deploy", "title": "部署形态", "desc": "只影响 to_csv 落盘解析，压测本身始终只打上面的入口。"},
    {"id": "output", "title": "输出与落盘", "desc": "结果 JSON 写到 tools/<日志子目录>；跑完自动调用 to_csv.py 落盘到 NAS。"},
]

_FW = ["vllm", "sglang"]

FIELDS = [
    # 压测目标
    {"var": "SERVER_FRAMEWORK", "group": "target", "label": "服务框架", "type": "select", "options": _FW},
    {"var": "BENCH_FRAMEWORK", "group": "target", "label": "压测工具", "type": "select", "options": _FW},
    {"var": "MODEL", "group": "target", "label": "模型名", "type": "text",
     "help": "server 的 served-model-name"},
    {"var": "TOKENIZER", "group": "target", "label": "Tokenizer 路径", "type": "text",
     "help": "一般就是模型目录；config.json 默认从这里拼"},
    # 服务入口
    {"var": "ENDPOINT_MODE", "group": "endpoint", "label": "入口模式", "type": "select",
     "options": ["host_port", "url"]},
    {"var": "SERVER_HOST", "group": "endpoint", "label": "Host", "type": "text",
     "show": {"ENDPOINT_MODE": ["host_port"]}},
    {"var": "SERVER_PORT", "group": "endpoint", "label": "Port", "type": "number",
     "show": {"ENDPOINT_MODE": ["host_port"]}},
    {"var": "SERVER_URL", "group": "endpoint", "label": "Base URL", "type": "text", "wide": True,
     "show": {"ENDPOINT_MODE": ["url"]}, "placeholder": "https://gateway.example.com/v1/sglang"},
    {"var": "API_KEY", "group": "endpoint", "label": "API Key", "type": "text", "secret": True,
     "help": "留空表示无鉴权"},
    {"var": "INSTANCE_URLS", "group": "endpoint", "label": "实例直连 URL", "type": "list", "wide": True,
     "placeholder": "http://10.0.0.1:8000 http://10.0.0.2:8000",
     "help": "多实例时 metrics / flush 扇出到各实例求和；留空只打入口"},
    # 压测矩阵
    {"var": "PREFIX_RATES", "group": "matrix", "label": "共享前缀比例", "type": "list",
     "help": "每项 0~1（不含 1）"},
    {"var": "CONCURRENCY", "group": "matrix", "label": "并发数", "type": "list"},
    {"var": "INPUT_LENS", "group": "matrix", "label": "输入长度", "type": "list", "wide": True,
     "help": "所有并发统一使用"},
    {"var": "INPUT_LEN_MAP", "group": "matrix", "label": "按并发单独指定输入长度", "type": "textarea",
     "wide": True, "advanced": True, "placeholder": "1:8192 16384\n64:8192",
     "help": "每行一个「并发:长度列表」，优先于上面的统一输入长度"},
    {"var": "OUTPUT_LEN", "group": "matrix", "label": "输出长度", "type": "number"},
    {"var": "FLUSH_CACHE", "group": "matrix", "label": "每轮前清缓存", "type": "select",
     "options": ["1", "0"], "option_labels": {"1": "是（冷启动）", "0": "否"}},
    {"var": "WARMUP_REQUESTS", "group": "matrix", "label": "预热请求数", "type": "number",
     "help": "0 = 不预热"},
    {"var": "WARMUP_OUTPUT_LEN", "group": "matrix", "label": "预热输出长度", "type": "number",
     "advanced": True},
    # 部署形态
    {"var": "DEPLOYMENT_MODE", "group": "deploy", "label": "部署模式", "type": "select",
     "options": ["colocated", "pd_disagg"],
     "option_labels": {"colocated": "单机 / 分布式", "pd_disagg": "PD 分离"}},
    {"var": "INSTANCES", "group": "deploy", "label": "实例数", "type": "number",
     "show": {"DEPLOYMENT_MODE": ["colocated"]}, "help": "留空按 router --worker-urls 推，否则 1"},
    {"var": "PREFILL_INSTANCES", "group": "deploy", "label": "Prefill 实例数", "type": "number",
     "show": {"DEPLOYMENT_MODE": ["pd_disagg"]}},
    {"var": "DECODE_INSTANCES", "group": "deploy", "label": "Decode 实例数", "type": "number",
     "show": {"DEPLOYMENT_MODE": ["pd_disagg"]}},
    {"var": "LAUNCH_CMD", "group": "deploy", "label": "Server 启动命令", "type": "textarea", "wide": True,
     "show": {"DEPLOYMENT_MODE": ["colocated"]}},
    {"var": "PREFILL_CMD", "group": "deploy", "label": "Prefill 启动命令", "type": "textarea", "wide": True,
     "show": {"DEPLOYMENT_MODE": ["pd_disagg"]}},
    {"var": "DECODE_CMD", "group": "deploy", "label": "Decode 启动命令", "type": "textarea", "wide": True,
     "show": {"DEPLOYMENT_MODE": ["pd_disagg"]}},
    {"var": "ROUTER_CMD", "group": "deploy", "label": "Router / Proxy 命令", "type": "textarea",
     "wide": True, "help": "可选"},
    # 输出与落盘
    {"var": "LOG_SUBDIR", "group": "output", "label": "日志子目录", "type": "text"},
    {"var": "FILE_PREFIX", "group": "output", "label": "文件名前缀", "type": "text"},
    {"var": "RUN_TO_CSV", "group": "output", "label": "跑完自动落盘", "type": "select",
     "options": ["1", "0"], "option_labels": {"1": "是", "0": "否"}},
    {"var": "NAS_DIR", "group": "output", "label": "NAS 根目录", "type": "text",
     "show": {"RUN_TO_CSV": ["1"]}},
    {"var": "FRAMEWORK_VERSION", "group": "output", "label": "框架版本", "type": "text",
     "show": {"RUN_TO_CSV": ["1"]}},
    {"var": "GPU_TYPE", "group": "output", "label": "显卡型号", "type": "text",
     "show": {"RUN_TO_CSV": ["1"]}},
    {"var": "MODEL_PARAMS_B", "group": "output", "label": "参数量 (B)", "type": "text",
     "show": {"RUN_TO_CSV": ["1"]}, "help": "留空由 config.json 推导"},
    {"var": "MODEL_WEIGHT_GB", "group": "output", "label": "权重占用 (GiB)", "type": "text",
     "show": {"RUN_TO_CSV": ["1"]}, "advanced": True},
    {"var": "MODEL_DTYPE", "group": "output", "label": "权重精度", "type": "select",
     "options": ["", "bf16", "fp16", "fp8", "int8", "int4", "fp4"], "option_labels": {"": "自动推导"},
     "show": {"RUN_TO_CSV": ["1"]}, "advanced": True},
    {"var": "MODEL_CONFIG", "group": "output", "label": "config.json 路径", "type": "text", "wide": True,
     "show": {"RUN_TO_CSV": ["1"]}, "advanced": True, "help": "留空 = <Tokenizer>/config.json"},
    {"var": "BENCH_CMD", "group": "output", "label": "Bench 命令", "type": "text", "wide": True,
     "show": {"RUN_TO_CSV": ["1"]}, "advanced": True, "help": "仅 vllm bench 补 Input_Length 用"},
]

for _f in FIELDS:
    _f["flag"] = "--" + _f["var"].lower().replace("_", "-")
_FIELD_BY_VAR = {f["var"]: f for f in FIELDS}

# 脚本里的数组名 → 字段名（max_concurrency 在脚本里是小写）
_ARRAY_VARS = {"PREFIX_RATES": "PREFIX_RATES", "INSTANCE_URLS": "INSTANCE_URLS",
               "max_concurrency": "CONCURRENCY"}


# ── 解析脚本默认值 ──

def _config_block(text: str) -> str:
    end = text.find("# └")
    return text if end < 0 else text[:end]


def _scalar_default(block: str, var: str) -> str:
    m = re.search(
        rf"""^[ \t]*{var}=(?:"((?:[^"\\]|\\.)*)"|'([^']*)'|([^\s#]*))""",
        block, re.MULTILINE,
    )
    if not m:
        return ""
    if m.group(1) is not None:
        return re.sub(r'\\(["\\$`])', r"\1", m.group(1))
    if m.group(2) is not None:
        return m.group(2)
    return m.group(3) or ""


def _array_default(block: str, var: str) -> list[str]:
    m = re.search(rf"^[ \t]*declare -a {var}=\(([^)]*)\)", block, re.MULTILINE)
    return shlex.split(m.group(1), comments=True) if m else []


def _map_default(block: str) -> dict[str, str]:
    m = re.search(r"declare -A input_length_map=\((.*?)^\)", block, re.MULTILINE | re.DOTALL)
    if not m:
        return {}
    return {k: " ".join(v.split()) for k, v in re.findall(r'\[(\d+)\]="([^"]*)"', m.group(1))}


def script_defaults() -> dict[str, str]:
    """配置区默认值，统一成表单字符串（数组用空格拼）。"""
    with open(SCRIPT_PATH, encoding="utf-8") as f:
        block = _config_block(f.read())
    out: dict[str, str] = {}
    for f in FIELDS:
        if f["var"] not in ("PREFIX_RATES", "INSTANCE_URLS", "CONCURRENCY", "INPUT_LENS", "INPUT_LEN_MAP"):
            out[f["var"]] = _scalar_default(block, f["var"])
    for script_var, field_var in _ARRAY_VARS.items():
        out[field_var] = " ".join(_array_default(block, script_var))

    # 输入长度：参与压测的并发若全部同一组长度 → 统一输入长度；否则展开成按并发映射
    lens_map = _map_default(block)
    used = [lens_map.get(c, "") for c in out["CONCURRENCY"].split()]
    if used and len(set(used)) == 1 and used[0]:
        out["INPUT_LENS"], out["INPUT_LEN_MAP"] = used[0], ""
    else:
        out["INPUT_LENS"] = ""
        out["INPUT_LEN_MAP"] = "\n".join(
            f"{c}:{lens_map[c]}" for c in out["CONCURRENCY"].split() if lens_map.get(c))
    return out


# ── 参数归一化 / 校验 / 生成命令 ──

def _norm(field: dict, value) -> str:
    s = "" if value is None else str(value)
    if field["type"] == "list":
        return " ".join(s.replace(",", " ").split())
    if field["var"] == "INPUT_LEN_MAP":
        items = [ln.strip() for ln in re.split(r"[;\n]", s) if ln.strip()]
        return ";".join(" ".join(it.replace(",", " ").split()) for it in items)
    if field["type"] == "textarea":
        return s.strip()
    return s.strip()


_INT_RE = re.compile(r"^\d+$")
_NUM_RE = re.compile(r"^\d+(\.\d+)?$")
_SUBDIR_RE = re.compile(r"^[\w.-]+(/[\w.-]+)*$")


def _validate(v: dict[str, str]) -> None:
    for f in FIELDS:
        if f["type"] == "select" and v[f["var"]] not in f["options"]:
            raise BenchLaunchError(f"{f['label']} 只能是 {' / '.join(o or '空' for o in f['options'])}")
    for var in ("OUTPUT_LEN", "WARMUP_REQUESTS", "WARMUP_OUTPUT_LEN"):
        if not _INT_RE.match(v[var]):
            raise BenchLaunchError(f"{_FIELD_BY_VAR[var]['label']} 必须是非负整数")
    for var in ("INSTANCES", "PREFILL_INSTANCES", "DECODE_INSTANCES", "SERVER_PORT"):
        if v[var] and not _INT_RE.match(v[var]):
            raise BenchLaunchError(f"{_FIELD_BY_VAR[var]['label']} 必须是整数")
    for var in ("MODEL_PARAMS_B", "MODEL_WEIGHT_GB"):
        if v[var] and not _NUM_RE.match(v[var]):
            raise BenchLaunchError(f"{_FIELD_BY_VAR[var]['label']} 必须是数字")
    if not v["MODEL"]:
        raise BenchLaunchError("模型名不能为空")
    if v["ENDPOINT_MODE"] == "host_port" and not (v["SERVER_HOST"] and v["SERVER_PORT"]):
        raise BenchLaunchError("host_port 模式需填写 Host 与 Port")
    if v["ENDPOINT_MODE"] == "url" and not v["SERVER_URL"]:
        raise BenchLaunchError("url 模式需填写 Base URL")
    if v["DEPLOYMENT_MODE"] == "pd_disagg" and not (v["PREFILL_CMD"] and v["DECODE_CMD"]):
        raise BenchLaunchError("PD 分离需填写 Prefill / Decode 启动命令")

    rates = v["PREFIX_RATES"].split()
    if not rates:
        raise BenchLaunchError("共享前缀比例不能为空")
    for r in rates:
        if not _NUM_RE.match(r) or float(r) >= 1:
            raise BenchLaunchError(f"共享前缀比例每项必须在 [0,1) 内，当前={r}")
    conc = v["CONCURRENCY"].split()
    if not conc or not all(_INT_RE.match(c) and int(c) > 0 for c in conc):
        raise BenchLaunchError("并发数必须是正整数列表")
    if not all(_INT_RE.match(x) for x in v["INPUT_LENS"].split()):
        raise BenchLaunchError("输入长度必须是正整数列表")
    covered = set()
    if v["INPUT_LENS"]:
        covered.update(conc)
    for item in filter(None, v["INPUT_LEN_MAP"].split(";")):
        c, sep, lens = item.partition(":")
        c = c.strip()
        if not sep or not _INT_RE.match(c) or not lens.split() \
                or not all(_INT_RE.match(x) for x in lens.split()):
            raise BenchLaunchError(f"按并发指定输入长度格式应为「并发:长度列表」，当前={item}")
        covered.add(c)
    missing = [c for c in conc if c not in covered]
    if missing:
        raise BenchLaunchError(f"并发 {', '.join(missing)} 没有输入长度，请补上统一输入长度或单独指定")

    sub = v["LOG_SUBDIR"]
    if not sub or ".." in sub.split("/") or not _SUBDIR_RE.match(sub):
        raise BenchLaunchError("日志子目录只能是相对路径（字母数字 . _ - /），且不能含 ..")


def normalize(values: dict) -> dict[str, str]:
    """表单值 → 归一化字符串；未提交的字段取脚本默认值。"""
    defaults = script_defaults()
    return {f["var"]: _norm(f, values[f["var"]]) if f["var"] in values else _norm(f, defaults[f["var"]])
            for f in FIELDS}


def build_args(values: dict[str, str]) -> tuple[list[str], list[str]]:
    """只把与脚本默认值不同的项转成参数；返回 (argv, 被覆盖的变量名)。"""
    defaults = {k: _norm(_FIELD_BY_VAR[k], v) for k, v in script_defaults().items()}
    argv: list[str] = []
    changed: list[str] = []

    # 输入长度两项要一起比：脚本里是同一张 map，任一项变了都整体传
    lens_changed = (values["INPUT_LENS"] != defaults["INPUT_LENS"]
                    or values["INPUT_LEN_MAP"] != defaults["INPUT_LEN_MAP"]
                    or values["CONCURRENCY"] != defaults["CONCURRENCY"])
    for f in FIELDS:
        var = f["var"]
        if var in ("INPUT_LENS", "INPUT_LEN_MAP"):
            if lens_changed and values[var]:
                argv += [f["flag"], values[var]]
                changed.append(var)
            continue
        if values[var] != defaults[var]:
            argv += [f["flag"], values[var]]
            changed.append(var)
    return argv, changed


def shell_command(argv: list[str], log_name: str) -> str:
    """在 tools 目录下可直接粘贴执行的 nohup 命令。"""
    parts = ["nohup", "bash", SCRIPT_NAME] + argv
    return " ".join(shlex.quote(p) for p in parts) + f" > {shlex.quote(log_name)} 2>&1 &"


def count_rounds(v: dict[str, str]) -> int:
    conc = v["CONCURRENCY"].split()
    lens = {c: v["INPUT_LENS"].split() for c in conc} if v["INPUT_LENS"] else {}
    for item in filter(None, v["INPUT_LEN_MAP"].split(";")):
        c, _, ls = item.partition(":")
        lens[c.strip()] = ls.split()
    return len(v["PREFIX_RATES"].split()) * sum(len(lens.get(c, [])) for c in conc)


def preview(values: dict) -> dict:
    v = normalize(values)
    argv, changed = build_args(v)
    try:
        _validate(v)
        error = None
    except BenchLaunchError as e:
        error = str(e)
    log_name = f"{v['LOG_SUBDIR']}/nohup_<时间戳>.log"
    return {"command": shell_command(argv, log_name), "changed": changed,
            "rounds": count_rounds(v), "error": error}


# ── 任务管理（nohup 进程 + jobs.json 持久化）──

class JobStore:
    def __init__(self, data_dir: str):
        self.path = os.path.join(data_dir, "bench_jobs.json")
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def _load(self) -> list[dict]:
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _save(self, jobs: list[dict]) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(jobs[-100:], f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def _status(self, job: dict) -> tuple[str, int | None]:
        if job.get("status") in ("exited", "stopped"):
            return job["status"], job.get("returncode")
        proc = self._procs.get(job["id"])
        if proc is not None:
            rc = proc.poll()
            return ("running", None) if rc is None else ("exited", rc)
        # API 重启后子进程已被 init 接管：按 pid 存活 + cmdline 含脚本名判断，防 pid 复用
        try:
            with open(f"/proc/{job['pid']}/cmdline", "rb") as f:
                alive = SCRIPT_NAME.encode() in f.read()
        except OSError:
            alive = False
        return ("running", None) if alive else ("exited", None)

    def list(self) -> list[dict]:
        with self._lock:
            jobs = self._load()
            dirty = False
            for j in jobs:
                status, rc = self._status(j)
                if status != j.get("status") or rc != j.get("returncode"):
                    j["status"], j["returncode"] = status, rc
                    if status != "running" and not j.get("ended_at"):
                        j["ended_at"] = datetime.now().isoformat(timespec="seconds")
                    dirty = True
            if dirty:
                self._save(jobs)
        return list(reversed(jobs))

    def get(self, job_id: str) -> dict:
        for j in self.list():
            if j["id"] == job_id:
                return j
        raise BenchLaunchError(f"任务不存在：{job_id}")

    def running(self) -> list[dict]:
        return [j for j in self.list() if j["status"] == "running"]

    def launch(self, values: dict, force: bool = False) -> dict:
        if os.name != "posix":
            raise BenchLaunchError("当前服务不在 Linux 上运行，无法直接启动；请复制命令到压测机执行")
        v = normalize(values)
        _validate(v)
        busy = self.running()
        if busy and not force:
            raise BenchBusyError(f"已有 {len(busy)} 个压测任务在运行（{busy[0]['id']}），同时压测会互相干扰")
        argv, changed = build_args(v)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"{ts}_{secrets.token_hex(2)}"
        log_dir = os.path.join(TOOLS_DIR, v["LOG_SUBDIR"])
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"nohup_{ts}.log")

        with open(log_path, "ab") as logf:
            proc = subprocess.Popen(
                ["nohup", "bash", SCRIPT_PATH, *argv],
                cwd=TOOLS_DIR, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        job = {
            "id": job_id, "pid": proc.pid,
            "started_at": datetime.now().isoformat(timespec="seconds"), "ended_at": None,
            "status": "running", "returncode": None,
            "log_path": log_path,
            "command": shell_command(argv, os.path.relpath(log_path, TOOLS_DIR)),
            "changed": changed, "values": v,
            "summary": {
                "model": v["MODEL"], "server": v["SERVER_FRAMEWORK"], "bench": v["BENCH_FRAMEWORK"],
                "endpoint": (v["SERVER_URL"] if v["ENDPOINT_MODE"] == "url"
                             else f"{v['SERVER_HOST']}:{v['SERVER_PORT']}"),
                "rounds": count_rounds(v), "log_subdir": v["LOG_SUBDIR"],
            },
        }
        with self._lock:
            self._procs[job_id] = proc
            jobs = self._load()
            jobs.append(job)
            self._save(jobs)
        return job

    def stop(self, job_id: str) -> dict:
        job = self.get(job_id)
        if job["status"] != "running":
            raise BenchLaunchError("任务已结束")
        try:
            os.killpg(job["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError as e:
            raise BenchLaunchError(f"无权限停止进程 {job['pid']}：{e}") from e
        proc = self._procs.get(job_id)
        if proc is not None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(job["pid"], signal.SIGKILL)
        with self._lock:
            jobs = self._load()
            for j in jobs:
                if j["id"] == job_id:
                    j["status"], j["ended_at"] = "stopped", datetime.now().isoformat(timespec="seconds")
            self._save(jobs)
        return self.get(job_id)

    def log_tail(self, job_id: str, max_bytes: int = 64 * 1024) -> dict:
        job = self.get(job_id)
        path = job["log_path"]
        if not os.path.isfile(path):
            return {"text": "", "size": 0, "status": job["status"]}
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, size - max_bytes))
            raw = f.read().decode("utf-8", errors="replace")
        # 进度条用 \r 原地刷新，只保留每行最后一帧
        lines = [ln.rsplit("\r", 1)[-1] for ln in raw.split("\n")]
        if size > max_bytes:
            lines = lines[1:]
        return {"text": "\n".join(lines), "size": size, "status": job["status"],
                "updated_at": time.strftime("%H:%M:%S")}


def schema() -> dict:
    return {"groups": GROUPS, "fields": FIELDS, "defaults": script_defaults(),
            "script": os.path.relpath(SCRIPT_PATH, _REPO_ROOT).replace(os.sep, "/"),
            "can_launch": os.name == "posix"}
