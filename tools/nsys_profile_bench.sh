#!/bin/bash
# ============================================================================
# Nsight Systems 采样脚本（H20 本机一键跑；RUN_TO_NAS=1 时落盘 NAS，由 Scanner 入库 profile_runs）
#
# ★ 一个脚本走完全流程，直接在 H20 机器上执行：
#   nsys 必须是 server 的父进程才能抓到 CUDA / NVTX / OS runtime，所以本脚本
#   在 nsys 底下拉起 server → 开始 profile → 跑 bench → 结束 profile → 出报告。
#   一次只采一个负载点，跑完 server 会被 nsys 关掉（capture-range-end=stop-shutdown）。
#
# ★ 流程（官方文档：https://docs.nvidia.com/nsight-systems/UserGuide/index.html）
#   1. nsys profile --capture-range=cudaProfilerApi ... <server 启动命令> &
#        server 起来时 nsys 只挂着不采集，CUDA graph capture / 加载权重都不进报告
#   2. 等 /health 通 → 预热（不采）
#   3. POST /start_profile → server 内调 cudaProfilerStart() → nsys 开始采集
#        sglang: activities=["CUDA_PROFILER"]（只有 base GPU 那个 rank 调 start/stop）
#        vllm  : server 带 --profiler-config.profiler cuda，所有 worker 调 start/stop
#   4. 跑一轮 bench
#   5. POST /stop_profile（或 PROFILE_STEPS 到了自动停）→ cudaProfilerStop()
#        → nsys 结束采集、关 server、写 .nsys-rep
#   6. nsys stats 导出 CSV 汇总 + SQLite
#   7. tools/nsys_report.py 自动分析（AUTO_REPORT=1）→ report/ + <NAME>_report.tgz
#   8. RUN_TO_NAS=1：tools/profile_to_nas.py 把 report/ + SQLite + metadata.json 写进 NAS 时间戳目录
#      （和 bench 报告同一个根目录、同一套命名），Scanner 自动入库，MCP / chatbot 可查看和分析
#
# ★ 产物（都在 OUT_DIR 下）
#   <NAME>_report.tgz               report/ + bench 结果打包（几 MB），拷回本地解压看 report/diagnosis.md
#   report/diagnosis.md|json        自动诊断：冷启动 / 瓶颈归类 / 暴露通信 / 卡间等待 / decode 步长，带证据数字
#   report/{full,steady,decode}/    分阶段 summary.md + timeline.svg（甘特图）+ trace.json（Perfetto）
#   <NAME>.nsys-rep                 完整时间线报告 → 有 GUI 时用 Nsight Systems 打开
#                                   （CPU 线程 / CUDA API / kernel / memcpy / NVTX / NCCL 都在一条时间轴上）
#   <NAME>.sqlite                   nsys stats 自动导出的 SQLite，nsys_report.py 的输入，也可直接写 SQL 分析
#   <NAME>_cuda_gpu_kern_sum.csv    GPU kernel 汇总：Time% / Total / Instances / Avg / Med / Min / Max / StdDev / Name
#   <NAME>_cuda_api_sum.csv         CUDA API 汇总（cudaLaunchKernel / cudaGraphLaunch / cudaMemcpyAsync ...）
#   <NAME>_cuda_gpu_mem_time_sum.csv  GPU memcpy / memset 按耗时汇总（H2D / D2H / D2D）
#   <NAME>_cuda_gpu_mem_size_sum.csv  GPU memcpy / memset 按数据量汇总
#   <NAME>_nvtx_sum.csv             NVTX range 汇总（CPU 侧耗时；开 NVTX_LAYERWISE 后能看到每层）
#   <NAME>_nvtx_gpu_proj_sum.csv    NVTX range 投影到 GPU 上的耗时（每层在 GPU 上真正花了多久）
#   <NAME>_osrt_sum.csv             OS runtime 汇总（pthread 锁 / poll / read / write ...）
#   server.log / bench.log / bench.json(l)   server 输出、bench 输出（bench 数字带采集开销，仅参考）
#
# ★ 前置条件
#   · 本机装了 nsys（`nsys --version`；H20 是 Hopper，建议 2024.x 及以上）。
#   · sglang 新版 /start_profile 必须带 admin key：ADMIN_API_KEY 留空时脚本自动生成一个并传给 server。
# ============================================================================

# ┌──────────── 配置区（改这里；SERVER_FRAMEWORK / BENCH_FRAMEWORK 也可用环境变量覆盖）────────────┐
# 被采样的 server（由本脚本在 nsys 下拉起）： auto | sglang | vllm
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
ADMIN_API_KEY=""              # sglang 专用；留空自动生成

# ── 采样负载：只打一个点 ──
CONCURRENCY=16
INPUT_LEN=2048
OUTPUT_LEN=256
PROMPTS=32
# 预热要让 prefill / decode 各种 batch 形状都在采集前跑过（否则首次 kernel 懒加载 / JIT 会混进报告），
# 至少 2×CONCURRENCY 条、输入长度与正式负载一致
WARMUP_REQUESTS=$((CONCURRENCY * 2))
WARMUP_OUTPUT_LEN=32

# ── nsys 参数 ──
NSYS_BIN="nsys"
NSYS_TRACE="cuda,nvtx,osrt"   # 多机多卡想看通信可加 ,cublas,cudnn；ucx/nccl 依 nsys 版本而定
# CUDA graph 粒度：node=图内每个 kernel 单独可见（开销大，但 decode 走 CUDA graph 时不开就只看到一整块 graph）
#                  graph=整张图一个块（开销小）
NSYS_CUDA_GRAPH_TRACE="node"
NSYS_SAMPLE="none"            # CPU 采样：none | process-tree（开了报告会大很多）
# 其它 nsys profile 参数。H20 可加 (--gpu-metrics-devices=all) 采 SM 占用 / 显存带宽 / NVLink 吞吐
#   时间线（需 root 或 NVreg_RestrictProfilingToAdminUsers=0）
NSYS_EXTRA_ARGS=()
# 层级 NVTX：sglang --enable-layerwise-nvtx-marker / vllm --enable-layerwise-nvtx-tracing。
#   注意：CUDA graph 回放的 kernel 不会带 NVTX，想看每层耗时通常要同时关掉 CUDA graph
#   （sglang --disable-cuda-graph / vllm --enforce-eager），但这样 decode 性能就不代表线上了。
NVTX_LAYERWISE=0
# 采 N 个 forward step 后自动停（sglang num_steps / vllm max_iterations）；留空 = 覆盖整轮 bench
PROFILE_STEPS=50
declare -a NSYS_STATS_REPORTS=(cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum
                               cuda_gpu_mem_size_sum nvtx_sum nvtx_gpu_proj_sum osrt_sum)
TOP_N=25
# 采完自动跑 tools/nsys_report.py：分阶段报告 + 甘特图 + 自动诊断，并打包成 <NAME>_report.tgz 方便拷回
AUTO_REPORT=1

# ── 落盘入库（需 AUTO_REPORT=1）：report/ + SQLite + metadata.json → NAS，不落 .nsys-rep ──
RUN_TO_NAS="${RUN_TO_NAS:-0}"
NAS_DIR="/mnt/nas/benchmark_root"   # = Scanner 的 benchmark_root
GPU_TYPE=""                   # tools/gpu_types.json 里的型号；留空按 nvidia-smi 显存判 H20-96G / H20-141G
MODEL_VERSION=""
FRAMEWORK_VERSION=""          # 留空读本机 pip 包版本
MODEL_CONFIG="${MODEL_PATH}/config.json"   # 推导 dtype / 参数量 / context_length 等，和 bench 入库口径一致

SERVER_READY_TIMEOUT=1800     # 等 server 起来的秒数（大模型加载 + 编译较慢）
REPORT_WAIT_TIMEOUT=1800      # 等 nsys 写完报告的秒数

OUT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profile_nsys_$(date +%Y%m%d_%H%M%S)"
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
BASE_URL="http://127.0.0.1:${SERVER_PORT}"
REPORT="${OUT_DIR}/${NAME}.nsys-rep"

command -v "$NSYS_BIN" >/dev/null 2>&1 || { echo "[ERR] 找不到 nsys（NSYS_BIN=$NSYS_BIN）" >&2; exit 1; }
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
    echo "[ERR] ${BASE_URL} 已有服务在跑；本脚本要自己在 nsys 下拉起 server，请换 SERVER_PORT" >&2
    exit 1
fi
mkdir -p "$OUT_DIR"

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
if [[ "$SERVER_FRAMEWORK" == "vllm" ]]; then
    # fork 出来的 worker 在 nsys 下可能抓不全，vllm 官方建议 spawn
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    SERVER_CMD=(vllm serve "$MODEL_PATH" --served-model-name "$MODEL"
                --host 127.0.0.1 --port "$SERVER_PORT"
                --profiler-config.profiler cuda
                --tensor-parallel-size "$TP_SIZE")
    [[ "$NVTX_LAYERWISE" == "1" ]] && SERVER_CMD+=(--enable-layerwise-nvtx-tracing)
    [[ -n "$API_KEY" ]] && SERVER_CMD+=(--api-key "$API_KEY")
    SERVER_CMD+=("${VLLM_EXTRA_ARGS[@]}")
else
    SERVER_CMD=(python3 -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name "$MODEL"
                --host 127.0.0.1 --port "$SERVER_PORT"
                --admin-api-key "$ADMIN_API_KEY"
                --tp-size "$TP_SIZE")
    [[ "$NVTX_LAYERWISE" == "1" ]] && SERVER_CMD+=(--enable-layerwise-nvtx-marker)
    [[ -n "$API_KEY" ]] && SERVER_CMD+=(--api-key "$API_KEY")
    SERVER_CMD+=("${SGLANG_EXTRA_ARGS[@]}")
fi

NSYS_CMD=("$NSYS_BIN" profile
          --trace="$NSYS_TRACE"
          --trace-fork-before-exec=true
          --cuda-graph-trace="$NSYS_CUDA_GRAPH_TRACE"
          --sample="$NSYS_SAMPLE"
          --capture-range=cudaProfilerApi
          --capture-range-end=stop-shutdown
          --output="${REPORT%.nsys-rep}"
          --force-overwrite=true
          "${NSYS_EXTRA_ARGS[@]}")

echo "================= nsys profile 配置 ================="
echo "  GPU              = $GPU_NAME  (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "  SERVER / BENCH   = $SERVER_FRAMEWORK / $BENCH_FRAMEWORK"
echo "  负载             = concurrency=$CONCURRENCY input=$INPUT_LEN output=$OUTPUT_LEN prompts=$PROMPTS"
echo "  PROFILE_STEPS    = ${PROFILE_STEPS:-<空，覆盖整轮 bench>}"
echo "  nsys             = $($NSYS_BIN --version 2>/dev/null | head -1)"
echo "  OUT_DIR          = $OUT_DIR"
echo "  启动命令         = ${NSYS_CMD[*]} \\"
echo "                       ${SERVER_CMD[*]}"
echo "======================================================"

# setsid 让 nsys + server 自成进程组，异常退出时整组 kill，TP worker 不会残留占卡
setsid "${NSYS_CMD[@]}" "${SERVER_CMD[@]}" >"${OUT_DIR}/server.log" 2>&1 &
NSYS_PID=$!
BENCH_PID=""

# 正常路径由 nsys 自己关 server；这里只处理中断 / 超时：先 INT 让 nsys 尽量落盘，再整组清掉
cleanup() {
    [[ -n "$BENCH_PID" ]] && kill "$BENCH_PID" 2>/dev/null
    kill -0 "$NSYS_PID" 2>/dev/null || return 0
    echo "[cleanup] 结束 nsys 及 server（pgid=$NSYS_PID）"
    kill -INT "$NSYS_PID" 2>/dev/null
    for _ in $(seq 1 120); do
        kill -0 "$NSYS_PID" 2>/dev/null || break
        sleep 1
    done
    kill -KILL -- "-$NSYS_PID" 2>/dev/null
}
trap 'cleanup; exit 130' INT TERM

# ---- 等 server 就绪 ----
echo "[server] 等待 ${BASE_URL}/health（日志：${OUT_DIR}/server.log）"
deadline=$(( $(date +%s) + SERVER_READY_TIMEOUT ))
until curl -sf -o /dev/null --max-time 5 "${BASE_URL}/health"; do
    if ! kill -0 "$NSYS_PID" 2>/dev/null; then
        echo "[ERR] server / nsys 已退出，最后 40 行日志：" >&2
        tail -n 40 "${OUT_DIR}/server.log" >&2
        exit 1
    fi
    if (( $(date +%s) > deadline )); then
        echo "[ERR] ${SERVER_READY_TIMEOUT}s 内 server 未就绪" >&2
        cleanup; exit 1
    fi
    sleep 10
done
echo "[server] 就绪"

# ---- 预热（cudaProfilerStart 之前，不进报告）----
if (( WARMUP_REQUESTS > 0 )); then
    echo "[warmup] ${WARMUP_REQUESTS} 条"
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

# ---- 开始采集 ----
if [[ "$SERVER_FRAMEWORK" == "sglang" ]]; then
    START_BODY='{"activities": ["CUDA_PROFILER"]'
    [[ -n "$PROFILE_STEPS" ]] && START_BODY+=", \"num_steps\": ${PROFILE_STEPS}"
    START_BODY+='}'
else
    START_BODY='{'
    [[ -n "$PROFILE_STEPS" ]] && START_BODY+="\"max_iterations\": ${PROFILE_STEPS}"
    START_BODY+='}'
fi
echo "[profile] POST /start_profile  body=$START_BODY"
code=$(curl -s -o "${OUT_DIR}/start_profile.resp" -w '%{http_code}' "${PROFILE_AUTH[@]}" \
       -H "Content-Type: application/json" -X POST "${BASE_URL}/start_profile" -d "$START_BODY")
if [[ "$code" != "200" ]]; then
    echo "[ERR] /start_profile 返回 HTTP $code: $(head -c 500 "${OUT_DIR}/start_profile.resp")" >&2
    cleanup; exit 1
fi

# ---- 跑 bench（后台跑：PROFILE_STEPS 到了 nsys 会直接关 server，bench 剩余请求会报错，属正常）----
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
        >"${OUT_DIR}/bench.log" 2>&1 &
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
        >"${OUT_DIR}/bench.log" 2>&1 &
fi
BENCH_PID=$!
echo "[bench] 已启动（pid=$BENCH_PID，日志：${OUT_DIR}/bench.log）"

# bench 先跑完 → 主动 stop；nsys 先退出（步数到了）→ 杀掉 bench
while kill -0 "$BENCH_PID" 2>/dev/null && kill -0 "$NSYS_PID" 2>/dev/null; do
    sleep 2
done
if kill -0 "$NSYS_PID" 2>/dev/null; then
    echo "[bench] 完成"
    BENCH_PID=""
    echo "[profile] POST /stop_profile"
    curl -s -o "${OUT_DIR}/stop_profile.resp" "${PROFILE_AUTH[@]}" -X POST "${BASE_URL}/stop_profile" >/dev/null
else
    echo "[bench] PROFILE_STEPS=${PROFILE_STEPS} 已采满，nsys 已关闭 server，终止 bench"
    kill "$BENCH_PID" 2>/dev/null
    BENCH_PID=""
fi

# ---- 等 nsys 写完报告 ----
echo "[nsys] 等待报告生成（大报告可能要几分钟）..."
deadline=$(( $(date +%s) + REPORT_WAIT_TIMEOUT ))
while kill -0 "$NSYS_PID" 2>/dev/null; do
    if (( $(date +%s) > deadline )); then
        echo "[ERR] ${REPORT_WAIT_TIMEOUT}s 内 nsys 未退出，手动检查 ${OUT_DIR}/server.log" >&2
        cleanup; exit 1
    fi
    sleep 5
done
trap - INT TERM
# nsys 退出后 server 的孤儿 worker（极少见）一并清掉，避免占卡
kill -KILL -- "-$NSYS_PID" 2>/dev/null

if [[ ! -f "$REPORT" ]]; then
    # 极少数情况下只留下中间文件 .qdstrm，需用同版本 nsys import 转换
    QDSTRM="$(ls "${OUT_DIR}"/*.qdstrm 2>/dev/null | head -1)"
    if [[ -n "$QDSTRM" ]]; then
        echo "[nsys] 只找到 $QDSTRM，尝试 nsys import"
        "$NSYS_BIN" import --input-file "$QDSTRM" --output-file "$REPORT" --force-overwrite=true
    fi
fi
if [[ ! -f "$REPORT" ]]; then
    echo "[ERR] 没有生成 $REPORT。常见原因：/start_profile 没真正触发 cudaProfilerStart" >&2
    echo "      （sglang 未识别 CUDA_PROFILER / vllm 未带 --profiler-config.profiler cuda），见 server.log" >&2
    exit 1
fi

# ---- nsys stats：导出 SQLite + 每个报告一份 CSV ----
echo "[nsys] nsys stats → CSV"
STATS_ARGS=()
for r in "${NSYS_STATS_REPORTS[@]}"; do STATS_ARGS+=(--report "$r"); done
"$NSYS_BIN" stats "${STATS_ARGS[@]}" --format csv --output "${OUT_DIR}/${NAME}" \
    --force-export=true "$REPORT" >"${OUT_DIR}/nsys_stats.log" 2>&1 \
    || echo "[WARN] nsys stats 有报告失败（某类事件没采到时属正常），见 ${OUT_DIR}/nsys_stats.log"

KERN_CSV="${OUT_DIR}/${NAME}_cuda_gpu_kern_sum.csv"
if [[ -f "$KERN_CSV" ]]; then
    echo -e "\n── GPU kernel Top ${TOP_N}（${KERN_CSV}）──"
    python3 - "$KERN_CSV" "$TOP_N" <<'PYEOF'
import csv
import sys

path, top_n = sys.argv[1], int(sys.argv[2])
with open(path, newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
print(f"{'Time%':>6} {'Total(ms)':>10} {'Count':>8} {'Avg(us)':>9}  Name")
for r in rows[:top_n]:
    print(f"{float(r['Time (%)']):6.2f} {float(r['Total Time (ns)']) / 1e6:10.2f} "
          f"{int(r['Instances']):8d} {float(r['Avg (ns)']) / 1e3:9.1f}  {r['Name'][:110]}")
PYEOF
fi

SQLITE="${REPORT%.nsys-rep}.sqlite"
BUNDLE="${OUT_DIR}/${NAME}_report.tgz"
if (( AUTO_REPORT )); then
    if [[ ! -f "$SQLITE" ]]; then
        echo "[nsys] nsys stats 没导出 SQLite，补导：nsys export --type sqlite"
        "$NSYS_BIN" export --type sqlite --force-overwrite=true --output "$SQLITE" "$REPORT" \
            >>"${OUT_DIR}/nsys_stats.log" 2>&1 || echo "[WARN] 导出 SQLite 失败，见 ${OUT_DIR}/nsys_stats.log"
    fi
    if [[ -f "$SQLITE" ]]; then
        echo -e "\n── 自动分析（tools/nsys_report.py）──"
        if python3 "${SCRIPT_DIR}/nsys_report.py" "$SQLITE" -o "${OUT_DIR}/report"; then
            tar czf "$BUNDLE" -C "$OUT_DIR" report $(cd "$OUT_DIR" && ls bench.json bench.jsonl bench.log 2>/dev/null)
        else
            echo "[WARN] nsys_report.py 失败；可手动重跑：python3 ${SCRIPT_DIR}/nsys_report.py $SQLITE"
        fi
    fi
fi

NAS_RUN_DIR=""
if [[ "$RUN_TO_NAS" == "1" ]]; then
    if [[ -f "${OUT_DIR}/report/diagnosis.json" ]]; then
        echo -e "\n── 落盘 NAS（tools/profile_to_nas.py）──"
        TO_NAS_ARGS=(--profiler nsys --out-dir "$OUT_DIR" --sqlite "$SQLITE" --nas-dir "$NAS_DIR"
                     --framework "$SERVER_FRAMEWORK" --bench-framework "$BENCH_FRAMEWORK"
                     --framework-version "$FRAMEWORK_VERSION" --gpu-type "$GPU_TYPE"
                     --model "$MODEL" --model-version "$MODEL_VERSION"
                     --concurrency "$CONCURRENCY" --input-len "$INPUT_LEN" --output-len "$OUTPUT_LEN"
                     --prompts "$PROMPTS" --warmup-requests "$WARMUP_REQUESTS"
                     --options "{\"trace\": \"$NSYS_TRACE\", \"cuda_graph_trace\": \"$NSYS_CUDA_GRAPH_TRACE\", \"sample\": \"$NSYS_SAMPLE\", \"nvtx_layerwise\": $NVTX_LAYERWISE}")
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

echo -e "\n================= 生成的文件 ================="
ls -lh "$OUT_DIR"
if [[ -f "$BUNDLE" ]]; then
    echo -e "\n[done] 诊断：${OUT_DIR}/report/diagnosis.md"
    echo "       拷回本地看（几 MB，含诊断 / 分阶段 summary / 甘特图 SVG / Perfetto trace）：${BUNDLE}"
else
    echo -e "\n[done] 把 ${SQLITE} 拷回本地后跑 python3 tools/nsys_report.py 出报告；有 GUI 可直接打开 ${REPORT}"
fi
if [[ -n "$NAS_RUN_DIR" ]]; then
    echo "       已落盘：${NAS_RUN_DIR}（Scanner 下一轮入库，run_id=$(basename "$NAS_RUN_DIR")）"
fi
