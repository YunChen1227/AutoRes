"""
启动命令词法归一（stdlib only），供 to_csv / param_map_pd / param_map_kvshare 共用。

测试人员贴进来的命令往往不是一条"干净"的 server 命令，而是：
  - 外面包了一层壳：nohup bash -c "VAR=1 vllm serve ... '{\"k\":\"v\"}'" > p.log 2>&1 &
  - 经 shell 变量赋值后少了一层转义：bash -c "... '{"k":"v"}'"（内层双引号把外层截断）
  - 反斜杠续行、CRLF、前置环境变量、&& / ; / | 串联、重定向
  - JSON 取值被吃掉引号（{k:v}）、Python 字面量（{'k': True}）、带转义（{\"k\":\"v\"}）

split_cmd：命令 → 真正 server 命令的 token 列表（已剥壳、去重定向、去环境变量前缀）
loads_lenient：flag 的 JSON 类取值 → dict/list（尽量解析，失败返回 None）
"""
from __future__ import annotations

import ast
import json
import re
import shlex

# 套在 server 命令外面、本身不带业务参数的前缀命令（取值为其自身参数个数）
_WRAPPERS = {
    "nohup": 0, "exec": 0, "setsid": 0, "time": 0, "command": 0, "builtin": 0,
    "env": 0, "sudo": 0, "stdbuf": 0, "nice": 0, "ionice": 0, "chrt": 0,
    "timeout": 1, "taskset": 1,
}
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
_CTRL_OPS = {"&&", "||", ";", "|", "&", "|&"}
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_REDIRECT = re.compile(r"^(\d*|&)(>>?|<<?<?|>&|<&)(.*)$")

# bash -c "<body>"：body 结束于"后面紧跟重定向 / 控制符 / 行尾"的那个同种引号
_SHELL_C = re.compile(
    r"""(?:^|[\s;&|(])(?:\S*/)?(?:ba|z|da|k)?sh\s+(?:-[A-Za-z]+\s+)*-[A-Za-z]*c\s+"""
    r"""(?P<q>["'])(?P<body>.*?)(?<!\\)(?P=q)(?=\s*(?:\d*[<>]|&>|[|;&)]|$))""",
    re.S,
)


def _join_continuations(cmd: str) -> str:
    cmd = cmd.replace("\r\n", "\n").replace("\r", "\n")
    # 反斜杠续行（含末尾孤立的反斜杠）抹平，否则 shlex 报错退回 split，把 JSON 切碎
    return re.sub(r"\\[ \t]*(\n|$)", " ", cmd)


def _unescape_dq(body: str) -> str:
    """双引号串内 bash 只认 \\" \\\\ \\$ \\` 四种转义。"""
    return re.sub(r'\\(["\\$`])', r"\1", body)


def unwrap_shell(cmd: str) -> str:
    """剥掉 `bash -c "..."` / `sh -c '...'` 外壳（可嵌套），返回内层命令文本。"""
    for _ in range(4):
        m = _SHELL_C.search(cmd)
        if not m and '\\"' in cmd:
            # 直接从脚本里复制的 bash -c \"...\"：整体多了一层转义
            m = _SHELL_C.search(_unescape_dq(cmd))
            if m:
                cmd = _unescape_dq(cmd)
        if not m:
            break
        body = m.group("body")
        body = _unescape_dq(body) if m.group("q") == '"' else body.replace("'\\''", "'")
        cmd = body
    return cmd


def _shlex(cmd: str) -> list[str]:
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def _strip_redirects(tokens: list[str]) -> list[str]:
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        m = _REDIRECT.match(tok)
        # `<|end|>` 这类取值不是重定向
        if m and not re.search(r"[<>|]", m.group(3)):
            # `> p.log` 目标在下一个 token；`>p.log` / `2>&1` 目标已贴在一起
            i += 1 if m.group(3) else 2
            continue
        out.append(tok)
        i += 1
    return out


def _segments(tokens: list[str]) -> list[list[str]]:
    """按 && / || / ; / | / & 切成多段（含贴在末尾的 `cmd &` / `cmd;`）。"""
    segs: list[list[str]] = [[]]
    for tok in tokens:
        if tok in _CTRL_OPS:
            segs.append([])
            continue
        tail = ""
        while tok and tok[-1] in ";&" and not tok.endswith("\\;"):
            tail, tok = tok[-1] + tail, tok[:-1]
        if tok:
            segs[-1].append(tok)
        if tail:
            segs.append([])
    return [s for s in segs if s]


def _strip_prefix(tokens: list[str]) -> list[str]:
    """去掉前置环境变量（VAR=1）和 nohup / env / timeout 30 等包装命令。"""
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        if _ENV_ASSIGN.match(tok):
            i += 1
            continue
        base = tok.rsplit("/", 1)[-1]
        if base in _WRAPPERS:
            i += 1
            # 包装命令自身的 -x 选项与位置参数
            while i < n and tokens[i].startswith("-") and not tokens[i].startswith("--"):
                i += 1
            i += _WRAPPERS[base]
            continue
        break
    return tokens[i:]


def _flag_count(tokens: list[str]) -> int:
    return sum(1 for t in tokens if t.startswith("--"))


def split_cmd(cmd: str) -> list[str]:
    """
    启动命令 → server 命令的 token 列表。

    剥 bash -c 外壳 → shlex → 去重定向 → 按控制符分段取 flag 最多的一段
    → 去环境变量 / nohup 等前缀；token 级仍是 `bash -c <payload>` 时递归展开。
    """
    if not cmd or not str(cmd).strip():
        return []
    text = unwrap_shell(_join_continuations(str(cmd)))
    tokens = _strip_redirects(_shlex(text))
    segs = _segments(tokens) or [[]]
    best = max(segs, key=_flag_count)
    best = _strip_prefix(best)
    if (len(best) >= 3 and best[0].rsplit("/", 1)[-1] in _SHELLS
            and re.fullmatch(r"-[A-Za-z]*c", best[1])):
        return split_cmd(best[2])
    return best


# ════════════════════════════════════════════════════════════════════════
# JSON 类取值的宽松解析
# ════════════════════════════════════════════════════════════════════════
def _strip_outer_quotes(s: str) -> str:
    while len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1].strip()
    return s


def scalar(word: str):
    """无引号取值 → true/false/null/数字/原字符串。"""
    low = word.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none"):
        return None
    try:
        return int(word)
    except ValueError:
        pass
    try:
        return float(word)
    except ValueError:
        return word


class _Relaxed:
    """{k:v} / {'k':True} / {k=v} 这类"像 JSON"的写法：键值可不带引号，分隔可用 : 或 =。"""

    def __init__(self, s: str):
        self.s, self.i = s, 0

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\n":
            self.i += 1

    def value(self, stops: str):
        self.ws()
        if self.i >= len(self.s):
            raise ValueError("eof")
        c = self.s[self.i]
        if c == "{":
            return self.obj()
        if c == "[":
            return self.arr()
        if c in "'\"":
            return self.string(c)
        start = self.i
        while self.i < len(self.s) and self.s[self.i] not in stops:
            self.i += 1
        word = self.s[start:self.i].strip()
        if not word:
            raise ValueError("empty")
        return scalar(word)

    def string(self, q: str) -> str:
        self.i += 1
        buf = []
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == "\\" and self.i + 1 < len(self.s):
                buf.append(self.s[self.i + 1])
                self.i += 2
                continue
            if c == q:
                self.i += 1
                return "".join(buf)
            buf.append(c)
            self.i += 1
        raise ValueError("unterminated string")

    def obj(self) -> dict:
        self.i += 1
        out = {}
        while True:
            self.ws()
            if self.i < len(self.s) and self.s[self.i] == "}":
                self.i += 1
                return out
            key = self.value(":=,}")
            self.ws()
            if self.i >= len(self.s) or self.s[self.i] not in ":=":
                raise ValueError("expect ':'")
            self.i += 1
            out[str(key)] = self.value(",}")
            self.ws()
            if self.i < len(self.s) and self.s[self.i] == ",":
                self.i += 1
            elif self.i < len(self.s) and self.s[self.i] == "}":
                continue
            else:
                raise ValueError("expect ',' or '}'")

    def arr(self) -> list:
        self.i += 1
        out = []
        while True:
            self.ws()
            if self.i < len(self.s) and self.s[self.i] == "]":
                self.i += 1
                return out
            out.append(self.value(",]"))
            self.ws()
            if self.i < len(self.s) and self.s[self.i] == ",":
                self.i += 1
            elif self.i < len(self.s) and self.s[self.i] == "]":
                continue
            else:
                raise ValueError("expect ',' or ']'")

    def parse(self):
        v = self.value("")
        self.ws()
        if self.i != len(self.s):
            raise ValueError("trailing")
        return v


def loads_lenient(raw):
    """
    flag 的 JSON 类取值 → dict / list；解析不了返回 None。

    依次尝试：标准 JSON → 去一层 \\" 转义 → Python 字面量 → 宽松写法（键值无引号、: 或 =）。
    """
    if raw is None or raw is True:
        return None
    if isinstance(raw, (dict, list)):
        return raw
    s = _strip_outer_quotes(str(raw).strip())
    if not s or s[0] not in "{[":
        return None
    candidates = [s]
    if "\\" in s:
        candidates.append(s.replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\"))
    for cand in candidates:
        try:
            return json.loads(cand)
        except ValueError:
            pass
        try:
            v = ast.literal_eval(cand)
            if isinstance(v, (dict, list)):
                return v
        except (ValueError, SyntaxError):
            pass
        try:
            return _Relaxed(cand).parse()
        except ValueError:
            pass
    return None


def merge_json_flag(cfg: dict, name: str, flag: str, value) -> bool:
    """
    vllm 的 JSON 类 flag（--kv-transfer-config / --speculative-config 等）合并进 cfg；
    name 不是该 flag 返回 False。兼容 '<JSON>' / 宽松 JSON /
    点号写法 --speculative-config.method mtp / 下划线 flag 名 --speculative_config。
    整体取值解析不了时原文存 cfg["_raw"]。
    """
    if not name.startswith("--"):
        return False
    norm = "--" + name[2:].replace("_", "-")
    if norm == flag:
        obj = loads_lenient(value)
        if isinstance(obj, dict):
            cfg.update(obj)
        elif value is not True:
            cfg.setdefault("_raw", value)
        return True
    if norm.startswith(flag + "."):
        keys = norm[len(flag) + 1:].replace("-", "_").split(".")
        node = cfg
        for k in keys[:-1]:
            if not isinstance(node.get(k), dict):
                node[k] = {}
            node = node[k]
        obj = loads_lenient(value)
        if obj is None:
            obj = scalar(value) if isinstance(value, str) else value
        node[keys[-1]] = obj
        return True
    return False
