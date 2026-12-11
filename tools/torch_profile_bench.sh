#!/bin/bash
# ============================================================================
# torch.profiler 采样脚本（H20 本机一键跑；RUN_TO_NAS=1 时落盘 NAS，由 Scanner 入库 profile_runs）
#
# ★ 一个脚本走完全流程，直接在 H20 机器上执行：
#   1. 按配置拉起 sglang / vllm server（带 torch profiler 开关）
#   2. 等 /health 通 → 预热（不进 trace）
#   3. POST /start_profile → 跑一轮 bench → POST /stop_profile（或按步数自动停）
#   4. 等 trace 落盘 → 汇总 kernel / cpu op 耗时 CSV
#   5. 关掉 server
#   6. tools/torch_report.py 自动分析（AUTO_REPORT=1）→ report/ + <NAME>_report.tgz
#   7. RUN_TO_NAS=1：tools/profile_to_nas.py 把 report/ + SQLite + metadata.json 写进 NAS 时间戳目录
#      （和 bench 报告同一个根目录、同一套命名；不落原始 trace），Scanner 自动入库
#   只打「一个点」（单一并发 × 输入长度）：profile 文件很大，扫矩阵没意义。
#   profiling 开销会显著拉低吞吐，bench 结果 JSON 只作参考，不要拿来对比性能。
#
# ★ 产物（官方文档：https://docs.pytorch.org/docs/stable/profiler.html），都在 OUT_DIR 下
#   <NAME>_report.tgz                report/（不含 .sqlite）+ bench 结果打包（几十 MB 以内），拷回本地解压看 report/diagnosis.md
#   report/diagnosis.md|json         自动诊断：冷启动 / 瓶颈归类 / 暴露通信 / 卡间等待 / decode 步长，带证据数字
#   report/{full,steady,decode}/     分阶段 summary.md + timeline.svg（流水图）+ trace.json（Perfetto），同 nsys_report.py
#   report/<目录名>.sqlite           各 rank trace 合并成的 SQLite（nsys 表结构），可直接写 SQL
#   traces/                          server 写 trace 的目录（每个 rank 一份）
#     sglang: <PREFIX>-<profile_id>-TP-<rank>[-EXTEND|-DECODE].trace.json.gz
#               · PROFILE_BY_STAGE=1 时 prefill（EXTEND）和 decode（DECODE）各一份
#               · MERGE_PROFILES=1 时 rank0 额外合并出一份跨 rank 的 merged trace
#               · SGLANG_ACTIVITIES 含 MEM 时额外 *-memory.pickle（https://pytorch.org/memory_viz 打开）
#     vllm  : <PREFIX>_dp0_pp0_tp<rank>_pcp0_dcp0_ep0_rank<rank>.<时间戳>.pt.trace.json.gz   worker（CPU+CUDA）
#             <host>_<pid>.async_llm.<时间戳>.pt.trace.json.gz                                API server 前端（仅 CPU）
#             <PREFIX>_dp0_..._rank<rank>.profiler_out.txt   key_averages().table()，按 GPU 耗时排序
#   <trace 名>.kernel_summary.csv    GPU kernel 按总耗时排序（count / total / avg / max / 占比）
#   <trace 名>.cpu_op_summary.csv    CPU 侧 aten op 按总耗时排序
#   server.log / bench.log / bench.json（BENCH_FRAMEWORK=vllm）或 bench.jsonl（BENCH_FRAMEWORK=sglang）
#   *.trace.json.gz 用 https://ui.perfetto.dev 或 chrome://tracing 打开看时间线。
# ============================================================================

# ┌──────────────────────── 配置区（改这里，不再传参）────────────────────────┐
# 被采样的 server（由本脚本拉起）： auto | sglang | vllm；也可用环境变量覆盖
#   auto = 按当前镜像装了哪个自动选；两个都装了会报错，需显式指定
SERVER_FRAMEWORK="${SERVER_FRAMEWORK:-auto}"
# 压测工具框架（只用来打负载）： auto | sglang | vllm；auto = 跟 SERVER_FRAMEWORK 一致
BENCH_FRAMEWORK="${BENCH_FRAMEWORK:-auto}"

MODEL_PATH="/mnt/pvc/pvc-sfe-platform-id10001749-vol633083-prd/llm_model/DeepSeek-V4-Flash-w8a8-mtp"
MODEL="deepseek_v4"           # served-model-name
TOKENIZER="$MODEL_PATH"
SERVER_PORT=30000
TP_SIZE=8                     # sglang 传 --tp-size，vllm 传 --tensor-parallel-size
# 除模型路径 / 端口 / served-model-name / TP / profiler 开关外的 server 参数（照搬生产启动命令），
# 两个框架参数名不通用，按框架分开写，只有当前 SERVER_FRAMEWORK 对应的那组生效
declare -a SGLANG_EXTRA_ARGS=()
# 例：declare -a SGLANG_EXTRA_ARGS=(--mem-fraction-static 0.85 --context-length 32768)
declare -a VLLM_EXTRA_ARGS=()
# 例：declare -a VLLM_EXTRA_ARGS=(--enable-expert-parallel --max-model-len 32768 --gpu-memory-utilization 0.8)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

API_KEY=""
ADMIN_API_KEY=""              # sglang 新版 /start_profile 必须带 admin key；留空自动生成

# ── 采样负载：只打一个点 ──
CONCURRENCY=16
INPUT_LEN=2048
OUTPUT_LEN=256
PROMPTS=32
# 预热放在 /start_profile 之前，不进 trace。要让 prefill / decode 各种 batch 形状都在采集前跑过
# （否则首次 kernel 懒加载 / JIT 会混进 trace），至少 2×CONCURRENCY 条、输入长度与正式负载一致
WARMUP_REQUESTS=$((CONCURRENCY * 2))
WARMUP_OUTPUT_LEN=32

# ── profiler 参数 ──
PROFILE_PREFIX="autores"      # trace 文件名前缀（仅字母数字和 ._-）
# 只采 N 个 forward step（engine iteration）后自动停；留空 = 覆盖整轮 bench。
#   整轮 bench 的 trace 动辄几 GB、Perfetto 打不开，强烈建议设个小值。
PROFILE_STEPS=20
RECORD_SHAPES=1               # 记录算子输入 shape
WITH_STACK=0                  # 记录 Python 调用栈（文件会大很多）
# sglang 专属
PROFILE_BY_STAGE=1            # 1=prefill / decode 各出一份 trace（需 PROFILE_STEPS）
declare -a SGLANG_ACTIVITIES=("CPU" "GPU")   # 可加 "MEM"（显存快照 .pickle）
MERGE_PROFILES=0              # 1=rank0 额外合并所有 rank 的 trace

TOP_N=25                      # 汇总时终端打印的 kernel 条数
# 采完自动跑 tools/torch_report.py：分阶段报告 + 流水图 + 自动诊断，并打包成 <NAME>_report.tgz 方便拷回
AUTO_REPORT=1

# ── 落盘入库（需 AUTO_REPORT=1）：report/ + SQLite + metadata.json → NAS，不落原始 trace ──
RUN_TO_NAS="${RUN_TO_NAS:-0}"
NAS_DIR="/mnt/nas/benchmark_root"   # = Scanner 的 benchmark_root
GPU_TYPE=""                   # tools/gpu_types.json 里的型号；留空按 nvidia-smi 显存判 H20-96G / H20-141G
MODEL_VERSION=""
FRAMEWORK_VERSION=""          # 留空读本机 pip 包版本
MODEL_CONFIG="${MODEL_PATH}/config.json"   # 推导 dtype / 参数量 / context_length 等，和 bench 入库口径一致

SERVER_READY_TIMEOUT=1800     # 等 server 起来的秒数（大模型加载 + 编译较慢）
PROFILE_WAIT_SEC=300          # 等 trace 文件落盘的最长时间（多卡 gzip 导出较慢）

# └────────────────────────────────────────────────────────────────────────┘

set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 只查包在不在，不真正 import（import vllm / sglang 要拉起 torch，很慢）
has_py_pkg() {
    python3 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('$1') else 1)" 2>/dev/null
}
if [[ "$SERVER_FRAMEWORK" == "auto" ]]; then
    has_py_pkg sglang && HAS_SGLANG=1 || HAS_SGLANG=0
    has_py_pkg vllm && HAS_VLLM=1 || HAS_VLLM=0
    if (( HAS_SGLANG && HAS_VLLM )); then
        echo "[ERR] 当前镜像 sglang 和 vllm 都装了，请指定：SERVER_FRAMEWORK=sglang|vllm bash $0" >&2
        exit 1
    elif (( HAS_SGLANG )); then
        SERVER_FRAMEWORK="sglang"
    elif (( HAS_VLLM )); then
        SERVER_FRAMEWORK="vllm"
    else
        echo "[ERR] 当前镜像里 sglang 和 vllm 都没装" >&2
        exit 1
    fi
    echo "[auto] SERVER_FRAMEWORK=$SERVER_FRAMEWORK"
fi
[[ "$BENCH_FRAMEWORK" == "auto" ]] && BENCH_FRAMEWORK="$SERVER_FRAMEWORK"
for fw in "$SERVER_FRAMEWORK" "$BENCH_FRAMEWORK"; do
    [[ "$fw" == "sglang" || "$fw" == "vllm" ]] || { echo "[ERR] 框架只能是 auto|sglang|vllm（当前：$fw）" >&2; exit 1; }
    has_py_pkg "$fw" || { echo "[ERR] 当前镜像没有安装 $fw" >&2; exit 1; }
done

NAME="${SERVER_FRAMEWORK}_c${CONCURRENCY}_i${INPUT_LEN}_o${OUTPUT_LEN}"
OUT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profile_torch_${NAME}_$(date +%Y%m%d_%H%M%S)"
BASE_URL="http://127.0.0.1:${SERVER_PORT}"
TRACE_DIR="${OUT_DIR}/traces"

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -n "$GPU_NAME" ]] || { echo "[ERR] nvidia-smi 不可用，本脚本需在 H20 机器上执行" >&2; exit 1; }
[[ "$GPU_NAME" == *H20* ]] || echo "[WARN] 当前 GPU 是 '$GPU_NAME'，不是 H20（脚本仍会继续）"
if [[ -z "$GPU_TYPE" && "$GPU_NAME" == *H20* ]]; then
    GPU_MEM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
    (( ${GPU_MEM_MIB%.*} > 120000 )) && GPU_TYPE="H20-141G" || GPU_TYPE="H20-96G"
fi
if [[ "$RUN_TO_NAS" == "1" ]]; then
    (( AUTO_REPORT )) || { echo "[ERR] RUN_TO_NAS=1 需要 AUTO_REPORT=1（入库读 report/diagnosis.json）" >&2; exit 1; }
    [[ -n "$GPU_TYPE" ]] || { echo "[ERR] RUN_TO_NAS=1 需要设置 GPU_TYPE（tools/gpu_types.json 里的型号）" >&2; exit 1; }
    [[ -d "$NAS_DIR" && -w "$NAS_DIR" ]] || { echo "[ERR] NAS_DIR=$NAS_DIR 不存在或不可写" >&2; exit 1; }
fi
if curl -s -o /dev/null --max-time 2 "${BASE_URL}/health"; then
    echo "[ERR] ${BASE_URL} 已有服务在跑；本脚本要自己拉起 server，请换 SERVER_PORT 或先停掉旧服务" >&2
    exit 1
fi
if [[ "$PROFILE_BY_STAGE" == "1" && "$SERVER_FRAMEWORK" == "sglang" && -z "$PROFILE_STEPS" ]]; then
    echo "[ERR] PROFILE_BY_STAGE=1 需要设置 PROFILE_STEPS（sglang 按阶段计数自动停）" >&2
    exit 1
fi
mkdir -p "$TRACE_DIR"

if [[ "$SERVER_FRAMEWORK" == "sglang" && -z "$ADMIN_API_KEY" ]]; then
    ADMIN_API_KEY="autores-$(date +%s)-$RANDOM"
fi
[[ -n "$API_KEY" ]] && export OPENAI_API_KEY="$API_KEY"
PROFILE_AUTH=()
if [[ -n "$ADMIN_API_KEY" ]]; then
    PROFILE_AUTH=(-H "Authorization: Bearer ${ADMIN_API_KEY}")
elif [[ -n "$API_KEY" ]]; then
    PROFILE_AUTH=(-H "Authorization: Bearer ${API_KEY}")
fi

# ---- server 启动命令 ----
#   sglang: trace 目录由 /start_profile 的 output_dir 指定，SGLANG_TORCH_PROFILER_DIR 兜底
#   vllm  : --profiler-config 不带的话 /start_profile 路由根本不注册（404）；
#           shape / stack 等开关也只能在启动时给（vllm/config/profiler.py）
if [[ "$SERVER_FRAMEWORK" == "vllm" ]]; then
    VLLM_PROFILER_CONFIG="$(python3 -c '
import json, sys
d, shapes, stack = sys.argv[1:4]
print(json.dumps({"profiler": "torch", "torch_profiler_dir": d,
                  "torch_profiler_record_shapes": shapes == "1",
                  "torch_profiler_with_stack": stack == "1"}))
' "$TRACE_DIR" "$RECORD_SHAPES" "$WITH_STACK")"
    SERVER_CMD=(vllm serve "$MODEL_PATH" --served-model-name "$MODEL"
                --host 127.0.0.1 --port "$SERVER_PORT"
                --profiler-config "$VLLM_PROFILER_CONFIG"
                --tensor-parallel-size "$TP_SIZE")
    [[ -n "$API_KEY" ]] && SERVER_CMD+=(--api-key "$API_KEY")
    SERVER_CMD+=("${VLLM_EXTRA_ARGS[@]}")
else
    export SGLANG_TORCH_PROFILER_DIR="$TRACE_DIR"
    SERVER_CMD=(python3 -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name "$MODEL"
                --host 127.0.0.1 --port "$SERVER_PORT"
                --admin-api-key "$ADMIN_API_KEY"
                --tp-size "$TP_SIZE")
    [[ -n "$API_KEY" ]] && SERVER_CMD+=(--api-key "$API_KEY")
    SERVER_CMD+=("${SGLANG_EXTRA_ARGS[@]}")
fi

echo "================= torch profile 配置 ================="
echo "  GPU              = $GPU_NAME  (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "  SERVER / BENCH   = $SERVER_FRAMEWORK / $BENCH_FRAMEWORK"
echo "  负载             = concurrency=$CONCURRENCY input=$INPUT_LEN output=$OUTPUT_LEN prompts=$PROMPTS"
echo "  PROFILE_STEPS    = ${PROFILE_STEPS:-<空，覆盖整轮 bench>}"
echo "  OUT_DIR          = $OUT_DIR"
echo "  启动命令         = ${SERVER_CMD[*]}"
echo "======================================================"

# setsid 让 server 自成进程组，结束时整组 kill，TP worker 不会残留占卡
setsid "${SERVER_CMD[@]}" >"${OUT_DIR}/server.log" 2>&1 &
SERVER_PID=$!

stop_server() {
    kill -0 "$SERVER_PID" 2>/dev/null || return 0
    echo "[server] 关闭 server（pgid=$SERVER_PID）"
    kill -TERM -- "-$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 60); do
        kill -0 "$SERVER_PID" 2>/dev/null || return 0
        sleep 1
    done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null
}
trap 'stop_server; exit 130' INT TERM

# ---- 等 server 就绪 ----
echo "[server] 等待 ${BASE_URL}/health（日志：${OUT_DIR}/server.log）"
deadline=$(( $(date +%s) + SERVER_READY_TIMEOUT ))
until curl -sf -o /dev/null --max-time 5 "${BASE_URL}/health"; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[ERR] server 已退出，最后 40 行日志：" >&2
        tail -n 40 "${OUT_DIR}/server.log" >&2
        exit 1
    fi
    if (( $(date +%s) > deadline )); then
        echo "[ERR] ${SERVER_READY_TIMEOUT}s 内 server 未就绪" >&2
        stop_server; exit 1
    fi
    sleep 10
done
echo "[server] 就绪"

# ---- 预热（/start_profile 之前，不进 trace）----
if (( WARMUP_REQUESTS > 0 )); then
    echo "[warmup] ${WARMUP_REQUESTS} 条（input≈${INPUT_LEN} token，max_tokens=${WARMUP_OUTPUT_LEN}）"
    python3 - "$BASE_URL" "$MODEL" "$INPUT_LEN" "$WARMUP_OUTPUT_LEN" \
             "$WARMUP_REQUESTS" "$CONCURRENCY" "${API_KEY}" <<'PYEOF'
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

base_url, model, input_len, out_len, n, conc, api_key = sys.argv[1:8]
input_len, out_len, n, conc = int(input_len), int(out_len), int(n), int(conc)
body = json.dumps({
    "model": model,
    "prompt": " ".join(["hi"] * max(input_len, 1)),
    "max_tokens": out_len,
    "temperature": 0.0,
    "ignore_eos": True,
}).encode()
headers = {"Content-Type": "application/json"}
if api_key:
    headers["Authorization"] = "Bearer " + api_key
url = base_url.rstrip("/") + "/v1/completions"


def fire(_):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers), timeout=3600) as r:
            r.read()
        return True
    except Exception as exc:
        print(f"[WARN] warmup 请求失败: {exc}")
        return False


with ThreadPoolExecutor(max_workers=max(min(conc, n), 1)) as pool:
    print(f"[warmup] 成功 {sum(pool.map(fire, range(n)))}/{n}")
PYEOF
fi

# ---- /start_profile ----
#   sglang: ProfileReq（sglang/srt/managers/io_struct.py）
#   vllm  : StartProfileRequest（vllm/entrypoints/serve/profile/api_router.py）
START_BODY="$(python3 - "$SERVER_FRAMEWORK" "$TRACE_DIR" "$PROFILE_PREFIX" "$PROFILE_STEPS" \
             "$PROFILE_BY_STAGE" "$MERGE_PROFILES" "$RECORD_SHAPES" "$WITH_STACK" \
             "${SGLANG_ACTIVITIES[@]}" <<'PYEOF'
import json
import sys

fw, out_dir, prefix, steps, by_stage, merge, shapes, stack = sys.argv[1:9]
activities = sys.argv[9:]
steps = int(steps) if steps else None
if fw == "sglang":
    body = {
        "output_dir": out_dir,
        "activities": activities,
        "profile_prefix": prefix or None,
        "record_shapes": shapes == "1",
        "with_stack": stack == "1",
        "merge_profiles": merge == "1",
        "profile_by_stage": by_stage == "1",
        "num_steps": steps,
    }
else:
    body = {"profile_prefix": prefix or None, "max_iterations": steps}
print(json.dumps({k: v for k, v in body.items() if v is not None}))
PYEOF
)"

profile_call() {
    curl -s -o "${OUT_DIR}/$1.resp" -w '%{http_code}' "${PROFILE_AUTH[@]}" \
        -H "Content-Type: application/json" -X POST "${BASE_URL}/$1" -d "$2"
}

echo "[profile] POST /start_profile  body=$START_BODY"
PROFILE_T0=$(date +%s)
code="$(profile_call start_profile "$START_BODY")"
if [[ "$code" != "200" ]]; then
    echo "[ERR] /start_profile 返回 HTTP $code: $(head -c 500 "${OUT_DIR}/start_profile.resp" 2>/dev/null)" >&2
    stop_server; exit 1
fi

# ---- 跑 bench ----
# 四种 server × bench 组合统一打 /v1/completions、定长输入输出、忽略 EOS，trace 里的负载才可比：
#   chat 接口会套 chat template，实际输入长度不再是 INPUT_LEN；
#   vllm bench 默认不忽略 EOS（sglang bench 默认忽略），不加 --ignore-eos 输出长度对不上；
#   --random-range-ratio 两边语义相反：vllm 是 [len·(1-r), len·(1+r)]，sglang 是 [len·r, len]，定长分别取 0 和 1。
if [[ "$BENCH_FRAMEWORK" == "vllm" ]]; then
    vllm bench serve --backend openai --host 127.0.0.1 --port "$SERVER_PORT" \
        --model "$MODEL" --tokenizer "$TOKENIZER" \
        --dataset-name random \
        --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" --random-range-ratio 0 \
        --ignore-eos \
        --max-concurrency "$CONCURRENCY" --num-prompts "$PROMPTS" \
        --save-result --result-dir "$OUT_DIR" --result-filename bench.json \
        2>&1 | tee "${OUT_DIR}/bench.log"
else
    SGL_BACKEND="sglang-oai"
    [[ "$SERVER_FRAMEWORK" == "vllm" ]] && SGL_BACKEND="vllm"
    python3 -m sglang.benchmark.serving --backend "$SGL_BACKEND" --host 127.0.0.1 --port "$SERVER_PORT" \
        --model "$MODEL" --tokenizer "$TOKENIZER" \
        --dataset-name random-ids \
        --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" --random-range-ratio 1 \
        --max-concurrency "$CONCURRENCY" --num-prompts "$PROMPTS" \
        --warmup-requests 0 \
        --output-file "${OUT_DIR}/bench.jsonl" \
        2>&1 | tee "${OUT_DIR}/bench.log"
fi

# ---- /stop_profile ----
# sglang 设了 num_steps 会自动停，再调 /stop_profile 会因 "not in progress" 报 500，故跳过；
# vllm 达到 max_iterations 后 worker 自停，但 API 层 session 仍挂着，必须调一次 stop 才能复位。
if [[ "$SERVER_FRAMEWORK" == "sglang" && -n "$PROFILE_STEPS" ]]; then
    echo "[profile] sglang 已按 num_steps=$PROFILE_STEPS 自动停止，跳过 /stop_profile"
else
    echo "[profile] POST /stop_profile（导出 trace，多卡时可能要几十秒）"
    code="$(profile_call stop_profile '{}')"
    [[ "$code" == "200" ]] || echo "[WARN] /stop_profile 返回 HTTP $code: $(head -c 500 "${OUT_DIR}/stop_profile.resp" 2>/dev/null)"
fi

# ---- 等 trace 落盘并汇总（落盘完再关 server，否则 rank 还没写完就被 kill）----
echo "[profile] 等待 trace 落盘（最多 ${PROFILE_WAIT_SEC}s）..."
python3 - "$TRACE_DIR" "$PROFILE_T0" "$PROFILE_WAIT_SEC" "$OUT_DIR" "$TOP_N" <<'PYEOF'
import collections
import csv
import glob
import gzip
import json
import os
import sys
import time

prof_dir, t0, wait_sec, out_dir, top_n = sys.argv[1:6]
t0, wait_sec, top_n = float(t0), int(wait_sec), int(top_n)


def new_traces():
    files = glob.glob(os.path.join(prof_dir, "**", "*.json*"), recursive=True)
    return sorted(f for f in files if os.path.getmtime(f) >= t0)


# 文件数量和大小连续两次不变才算写完（gzip 是边写边增长的）
deadline, last = time.time() + wait_sec, None
while time.time() < deadline:
    cur = [(f, os.path.getsize(f)) for f in new_traces()]
    if cur and cur == last:
        break
    last = cur
    time.sleep(5)
traces = new_traces()
if not traces:
    print(f"[WARN] {wait_sec}s 内 {prof_dir} 下没有新 trace，检查 server.log 里的 'Profiling done' / 'Profiler stopped'")
    sys.exit(0)

print("\n================= 生成的 trace =================")
for f in sorted(glob.glob(os.path.join(prof_dir, "**", "*"), recursive=True)):
    if os.path.isfile(f):
        print(f"  {os.path.getsize(f) / 2**20:9.1f} MiB  {f}")


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("traceEvents", data) if isinstance(data, dict) else data


def summarize(events, cat):
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for ev in events:
        if ev.get("ph") == "X" and ev.get("cat") == cat:
            a = agg[ev.get("name", "?")]
            dur = float(ev.get("dur", 0))
            a[0] += 1
            a[1] += dur
            a[2] = max(a[2], dur)
    total = sum(v[1] for v in agg.values()) or 1.0
    rows = sorted(agg.items(), key=lambda kv: kv[1][1], reverse=True)
    return [(n, c, t, t / c, m, t / total * 100) for n, (c, t, m) in rows], total


header = ["name", "count", "total_us", "avg_us", "max_us", "pct"]
for path in traces:
    try:
        events = load(path)
    except Exception as exc:
        print(f"[WARN] 解析 {path} 失败: {exc}")
        continue
    stem = os.path.basename(path).split(".json")[0]
    for cat, suffix in (("kernel", "kernel_summary"), ("cpu_op", "cpu_op_summary")):
        rows, total = summarize(events, cat)
        if not rows:
            continue
        out = os.path.join(out_dir, f"{stem}.{suffix}.csv")
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows((n, c, round(t, 1), round(a, 2), round(m, 1), round(p, 2)) for n, c, t, a, m, p in rows)
        if cat == "kernel":
            print(f"\n── {os.path.basename(path)}  GPU kernel 总耗时 {total / 1e3:.1f} ms，Top {top_n} ──")
            print(f"{'pct':>6} {'total_ms':>10} {'count':>7} {'avg_us':>9}  name")
            for n, c, t, a, _, p in rows[:top_n]:
                print(f"{p:6.2f} {t / 1e3:10.2f} {c:7d} {a:9.1f}  {n[:110]}")
        print(f"[OK] {out}")
PYEOF

stop_server
trap - INT TERM

BUNDLE="${OUT_DIR}/${NAME}_report.tgz"
if (( AUTO_REPORT )); then
    echo -e "\n── 自动分析（tools/torch_report.py）──"
    if python3 "${SCRIPT_DIR}/torch_report.py" "$TRACE_DIR" -o "${OUT_DIR}/report"; then
        tar czf "$BUNDLE" -C "$OUT_DIR" --exclude='*.sqlite' report \
            $(cd "$OUT_DIR" && ls bench.json bench.jsonl bench.log 2>/dev/null)
    else
        echo "[WARN] torch_report.py 失败；可手动重跑：python3 ${SCRIPT_DIR}/torch_report.py $TRACE_DIR"
    fi
fi

NAS_RUN_DIR=""
if [[ "$RUN_TO_NAS" == "1" ]]; then
    if [[ -f "${OUT_DIR}/report/diagnosis.json" ]]; then
        echo -e "\n── 落盘 NAS（tools/profile_to_nas.py）──"
        TO_NAS_ARGS=(--profiler torch --out-dir "$OUT_DIR" --nas-dir "$NAS_DIR"
                     --framework "$SERVER_FRAMEWORK" --bench-framework "$BENCH_FRAMEWORK"
                     --framework-version "$FRAMEWORK_VERSION" --gpu-type "$GPU_TYPE"
                     --model "$MODEL" --model-version "$MODEL_VERSION"
                     --concurrency "$CONCURRENCY" --input-len "$INPUT_LEN" --output-len "$OUTPUT_LEN"
                     --prompts "$PROMPTS" --warmup-requests "$WARMUP_REQUESTS"
                     --options "{\"record_shapes\": $RECORD_SHAPES, \"with_stack\": $WITH_STACK, \"profile_by_stage\": $PROFILE_BY_STAGE, \"activities\": \"${SGLANG_ACTIVITIES[*]}\"}")
        [[ -n "$PROFILE_STEPS" ]] && TO_NAS_ARGS+=(--profile-steps "$PROFILE_STEPS")
        [[ -f "$MODEL_CONFIG" ]] && TO_NAS_ARGS+=(--model-config "$MODEL_CONFIG")
        TO_NAS_LOG="${OUT_DIR}/to_nas.log"
        if python3 "${SCRIPT_DIR}/profile_to_nas.py" "${TO_NAS_ARGS[@]}" -- "${SERVER_CMD[@]}" | tee "$TO_NAS_LOG"; then
            NAS_RUN_DIR="$(sed -n 's/^\[OK\] profile 落盘完成：\(.*\)（.*$/\1/p' "$TO_NAS_LOG")"
        else
            echo "[WARN] 落盘失败；修好后可手动重跑：python3 ${SCRIPT_DIR}/profile_to_nas.py ${TO_NAS_ARGS[*]} -- ${SERVER_CMD[*]}"
        fi
    else
        echo "[WARN] 没有 report/diagnosis.json，跳过落盘 NAS"
    fi
fi

echo -e "\n[done] 结果目录：$OUT_DIR"
if [[ -f "$BUNDLE" ]]; then
    echo "       诊断：${OUT_DIR}/report/diagnosis.md"
    echo "       拷回本地看（含诊断 / 分阶段 summary / 流水图 SVG / Perfetto trace）：${BUNDLE}"
fi
if [[ -n "$NAS_RUN_DIR" ]]; then
    echo "       已落盘：${NAS_RUN_DIR}（Scanner 下一轮入库，run_id=$(basename "$NAS_RUN_DIR")）"
fi
