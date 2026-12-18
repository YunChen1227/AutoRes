#!/bin/bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# ============================================================================
# 压测脚本：sglang / vllm 通用，额外尝试抓取
#   1) KV cache hit rate（两框架强制对齐，跨框架可比，统一 0-100 百分比）
#   2) spec decoding 接受率/接受长度（两框架颗粒度不同，不对齐，跨框架不可比）
#   3) warmup 预热（两框架强制对齐：bench 原生 warmup 一律关掉，改由脚本自己发）
#
# ★ 两个 framework 是分开的，一共 4 种组合：
#     SERVER_FRAMEWORK  推理服务本身的框架  → 决定 flush 端点、/metrics、/server_info
#     BENCH_FRAMEWORK   压测工具的框架       → 决定跑哪个 bench、产出 JSON 的字段结构
#   （sglang bench 能打 vllm server，vllm bench 也能打 sglang server，故二者可不同）
#
# ★ 关键：指标"来源"看 SERVER，指标"落到 JSON 的 key"看 BENCH（因为 to_csv 按
#   bench 框架解析 JSON）。to_csv 的 --framework 必须传 BENCH_FRAMEWORK！
#
# ────────────────────────── 4 种组合行为矩阵 ──────────────────────────
# server | bench  | flush端点          | KV hit rate                       | spec
# -------|--------|--------------------|-----------------------------------|--------------------
# sglang | sglang | /flush_cache       | bench --cache-report(原生,精确)    | 原生 accept_length
# sglang | vllm   | /flush_cache       | N/A(sglang只有瞬时gauge,不硬凑)    | N/A(在/server_info里)
# vllm   | sglang | /reset_prefix_cache| 抓 vllm 计数器delta→注入嵌套cache  | 抓 vllm 计数器delta→注入
# vllm   | vllm   | /reset_prefix_cache| 抓 vllm 计数器delta→注入kv_cache   | 原生 spec_decode_*
# ----------------------------------------------------------------------
#   · KV：server=vllm 用 /metrics 计数器 delta（精确，与 bench 无关）；
#         server=sglang 只能靠 sglang bench 的 --cache-report，换 vllm bench 就拿不到。
#   · spec：同样只看 SERVER。server=vllm 时 accept rate/length 都在 /metrics 的
#         spec_decode_* 计数器里，bench=sglang 也能抓（与 vllm bench 同源同公式，
#         写的是 vllm 自己的计数器，不存在跨框架误贴标签）；server=sglang 时
#         accept_length 只在 /server_info，换 vllm bench 就拿不到。
#   · 抓不到的指标一律留空 / N/A，绝不阻断压测。
# ============================================================================

# ┌──────────── 配置区（默认值；均可用命令行参数覆盖，见 --help）────────────┐
SERVER_FRAMEWORK="vllm"     # 推理服务框架： sglang | vllm
BENCH_FRAMEWORK="sglang"      # 压测工具框架： sglang | vllm

# ── 部署模式：colocated=单机/分布式；pd_disagg=PD 分离 ──
#   PD 分离时 bench / flush / KV 均只打单一入口（router 或 proxy 的 base url），
#   与 sglang/vllm 官方 bench 一致；PREFILL_CMD/DECODE_CMD 仅用于 to_csv 落盘解析。
DEPLOYMENT_MODE="colocated"   # colocated | pd_disagg
# PD 分离必填（各是一条完整 server 启动命令，需含角色标识）：
#   sglang: --disaggregation-mode prefill|decode
#   vllm  : --kv-transfer-config '{"kv_role":"kv_producer|kv_consumer", ...}'
PREFILL_CMD=""
DECODE_CMD=""
PREFILL_INSTANCES=1           # PD：prefill 实例台数（总卡数 = 单实例卡数 × 台数）
DECODE_INSTANCES=1            # PD：decode 实例台数
# 可选：router/proxy 命令（--policy/--prefill-policy/--decode-policy/--worker-urls）。
#   PD 与「单机/分布式多实例」都可填；多实例时 to_csv 会按 --worker-urls 个数推实例数。
ROUTER_CMD=""

# ── 多实例集群 / 共享 KV 池（colocated 下 router 后面挂 N 个相同实例，如 Mooncake 共享缓存）──
#   bench 仍只打 router（BASE_URL），CSV 里的并发 / 吞吐是集群总量；
#   总卡数 = LAUNCH_CMD 的单实例卡数 × INSTANCES，机器数由报告层按卡数折算。
INSTANCES=""                  # 留空 = 按 ROUTER_CMD 的 --worker-urls 个数推，再没有为 1
# 各实例的直连 base url（不是 router）。router 的 /metrics 没有引擎计数器，
#   KV / spec 指标抓取与 flush 会扇出到这里的每个实例后求和；留空则只打 BASE_URL（单实例行为）。
#   例：INSTANCE_URLS=("http://11.225.66.164:8000" "http://11.225.66.160:8000")
declare -a INSTANCE_URLS=()

# ── 压测入口（单一 base url，与 sglang/vllm bench 一致）──
#   host_port —— 等价于 http://SERVER_HOST:SERVER_PORT（bench 传 --host/--port）
#   url       —— 完整 base url（bench 传 --base-url；PD 填 router/proxy 地址）
ENDPOINT_MODE="host_port"    # host_port | url
SERVER_HOST="11.225.64.141"
SERVER_PORT="10000"
SERVER_URL=""                # url 模式示例：https://gateway.example.com/v1/sglang

# Token 认证（可选）：sglang/vllm bench 读 OPENAI_API_KEY → Authorization: Bearer …
# 脚本会在压测 / flush / metrics 抓取前 export；留空表示无鉴权
API_KEY=""

MODEL="DeepSeek-V4.1-Flash-1214"
TOKENIZER="/mnt/data/nas/DeepSeek-V4.1-Flash-1214"

OUTPUT_LEN=1024
FLUSH_CACHE=1                 # 1=每轮压测前清 server 缓存（会把 KV hit rate 压到冷启动）

# ── 预热请求数（两框架强制对齐，跨框架可比）──
#   0 = 不预热。两个 bench 的原生 warmup 都显式关掉：vllm --num-warmups 原生默认就是 0，
#       sglang --warmup-requests 原生默认是 1，不显式传 0 会偷偷多打一条。
#   >0 = 由脚本自己发 N 条预热请求，bench 侧仍然传 0，以绕开两框架的实现差异：
#       · 原生 warmup 输出长度不同：sglang 截到 32 token，vllm 用完整 OUTPUT_LEN（差 ~32 倍）
#       · 原生 warmup 并发不同：sglang 一次性全发，vllm 受 --max-concurrency 限流
#       · 「预热后清缓存」只有 sglang 有（--flush-cache），vllm bench 没有对应开关
#       · server=vllm 时 KV hit rate 靠 /metrics 计数器 delta，原生 warmup 会混进 delta；
#         而 sglang --cache-report 只统计正式请求，两者口径天然不一致
#   脚本自管预热后，4 种组合的预热强度、清缓存时机、KV 采样基线完全一致。
WARMUP_REQUESTS=0
WARMUP_OUTPUT_LEN=32          # 预热请求输出长度（对齐 sglang 原生 warmup 的 32 token 上限）

# ── 共享前缀比例数组（0~1，行键维度 Prefix_Rate，写入 metrics / _autores_dims）──
#   作为最外层循环：prefix_rate → concurrency → input_len。
#   每轮真实前缀长度 = round(INPUT_LEN * PREFIX_RATE)，正文长度 = INPUT_LEN - 前缀，
#   保证两框架的「总输入 = INPUT_LEN」一致，可横向比较。
#   PREFIX_RATE=0 → 无前缀（vllm: --random-prefix-len 0；sglang: 沿用 random-ids）。
#   PREFIX_RATE>0 → vllm 用 random 数据集的 --random-prefix-len；
#                   sglang random 数据集无前缀参数，改用 generated-shared-prefix
#                   （--gsp-num-groups 1 单一全局前缀，逆向映射逼近 vllm，强行可比）。
declare -a PREFIX_RATES=(0.0 0.3 0.5 0.8)

LOG_SUBDIR="logs_20261217_dsv41"
FILE_PREFIX="dsv4_"     # 输出文件名前缀

# ── 压测结束后自动落盘（调用 to_csv.py）配置 ──
#   RUN_TO_CSV=1 时，全部压测跑完自动整理成 result.csv + metadata.json 落到 NAS_DIR。
#   flush_cache 直接用上面的 FLUSH_CACHE，无需再传；server/bench 框架用上面两个变量。
RUN_TO_CSV=1
NAS_DIR="/mnt/nas/benchmark_root"          # to_csv 落盘根目录（其下建时间戳目录）
FRAMEWORK_VERSION="0.33.0"                   # server 框架版本 → test_runs.framework_version
GPU_TYPE="H20-141G"                        # 显卡型号 → test_runs.gpu_type（需在 gpu_memory_presets 内）
# 启动命令里含 JSON（带双引号），必须整体用单引号包住，否则 bash 会把 JSON 里的引号吃掉
LAUNCH_CMD='vllm serve /mnt/data/nas/DeepSeek-V4.1-Flash-1214 --host 0.0.0.0 --port 9000 --served-model-name DeepSeek-V4.1-Flash-1214 --tokenizer-mode deepseek_v41 --engram-config {"cpu_offload":true} --mm-encoder-tp-mode data --tensor-parallel-size 8 --enable-expert-parallel --gpu-memory-utilization 0.8 --max-model-len 327680 --max-num-seqs 16 --max-num-batched-tokens 4096 --enable-scale-out --enable-auto-tool-choice --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-prompt-tokens-details --enable-force-include-usage --enable-per-request-metrics --enable-server-load-tracking --kv-cache-metrics --kv-cache-metrics-sample 0.01 --per-request-spec-decode-metrics summary --speculative-config {"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true} --kv-events-config {"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5600"} --kv-transfer-config {"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"cache_prefix":"dsv41-flash-1214"}}'   # server 启动命令 → test_runs.launch_cmd
# 以下三项**正常都留空**：参数量 / 权重占用 / 权重精度全部由模型 config.json 推导
# （量化 checkpoint 会正确识别成 fp8/int4 等）。填了以填的为准，与推导值不符时 to_csv 会告警。
MODEL_PARAMS_B="510"                           # 参数量，单位 B（7B 模型填 7.62）→ test_runs.model_params_b
MODEL_WEIGHT_GB=""                          # 权重实际占用，单位 GiB → test_runs.model_weight_gb
MODEL_DTYPE=""                              # 权重精度：bf16|fp16|fp8|int8|int4|fp4 → test_runs.model_dtype
# 模型 config.json 路径。**留空即自动取 "$TOKENIZER/config.json"**——随机数据集压测
# 必须给 bench 传 --tokenizer，而它就是模型目录，config.json 直接拼出来即可，不必配第二遍。
# 只有 tokenizer 目录与模型目录不是同一个（单独存放的 tokenizer）时才需要显式指定。
# 这个文件决定 context_length / dtype / quantization / max-num-batched-tokens 这些
# 启动命令里通常不写、由 vllm/sglang 运行时推导的参数，以及上面三项元信息。
MODEL_CONFIG=""                             # 例：/models/GLM-4.5/config.json
# vllm bench 场景 to_csv 需从 bench 命令补 Input_Length（sglang bench 无需）。
# 注意：本脚本每轮 input-len 都不同，单一 --bench-cmd 无法覆盖全部，vllm bench 下
# Input_Length 可能落 N/A —— 这是 to_csv 对 vllm bench 的既有限制，与本次改动无关。
BENCH_CMD=""

# 并发数
declare -a max_concurrency=(1 2 4 8 16 24 32 48 64)
# 并发数 → 输入长度列表
declare -A input_length_map=(
    [1]="8192 16384 32768 65536 81920 102400"
    [2]="8192 16384 32768 65536 81920 102400"
    [4]="8192 16384 32768 65536 81920 102400"
    [8]="8192 16384 32768 65536 81920 102400"
    [16]="8192 16384 32768 65536 81920 102400"
    [24]="8192 16384 32768 65536 81920 102400"
    [32]="8192 16384 32768 65536 81920 102400"
    [48]="8192 16384 32768 65536 81920 102400"
    [64]="8192 16384 32768 65536 81920 102400"
    [128]="8192 16384 32768 65536 81920 102400"
    [192]="8192 16384 32768 65536 81920 102400"
    [256]="8192 16384 32768 65536 81920 102400"
    [328]="8192 16384 32768 65536 81920 102400"
    [512]="8192 16384 32768 65536 81920 102400"
)
# └────────────────────────────────────────────────────────────────────────┘

# ── 命令行传参（可选）：不传的项沿用上面配置区的默认值 ──
#   用法：bash vllm_sgl_benchs.sh [--key value | --key=value] ...
#   key 为配置区变量名的小写连字符形式（SERVER_HOST → --server-host）。
#   传空串即显式清空：--api-key ""。
#   数组项用空格或逗号分隔：--prefix-rates "0 0.5"、--concurrency 1,2,4。
#   --input-lens     "8192 16384"            所有并发统一用这组输入长度
#   --input-len-map  "1:8192 16384;64:8192"  按并发单独指定（优先于 --input-lens）
_SCALAR_OPTS=(
    SERVER_FRAMEWORK BENCH_FRAMEWORK DEPLOYMENT_MODE PREFILL_CMD DECODE_CMD
    PREFILL_INSTANCES DECODE_INSTANCES ROUTER_CMD INSTANCES ENDPOINT_MODE SERVER_HOST
    SERVER_PORT SERVER_URL API_KEY MODEL TOKENIZER OUTPUT_LEN FLUSH_CACHE WARMUP_REQUESTS
    WARMUP_OUTPUT_LEN LOG_SUBDIR FILE_PREFIX RUN_TO_CSV NAS_DIR FRAMEWORK_VERSION GPU_TYPE
    LAUNCH_CMD MODEL_PARAMS_B MODEL_WEIGHT_GB MODEL_DTYPE MODEL_CONFIG BENCH_CMD
)
_ARRAY_OPTS=(PREFIX_RATES INSTANCE_URLS CONCURRENCY INPUT_LENS INPUT_LEN_MAP)

_usage() {
    echo "用法: bash $(basename "${BASH_SOURCE[0]}") [--key value | --key=value] ..."
    echo "不传的参数使用脚本配置区的默认值。可用 key："
    local k
    for k in "${_SCALAR_OPTS[@]}" "${_ARRAY_OPTS[@]}"; do
        k="${k,,}"; printf '  --%s\n' "${k//_/-}"
    done
}

_is_scalar_opt() {
    local k
    for k in "${_SCALAR_OPTS[@]}"; do [[ "$k" == "$1" ]] && return 0; done
    return 1
}

_CLI_INPUT_LENS=""
_CLI_INPUT_LEN_MAP=""
while (( $# > 0 )); do
    case "$1" in
        -h|--help) _usage; exit 0 ;;
        --*=*) _k="${1%%=*}"; _v="${1#*=}"; shift ;;
        --*)
            if (( $# < 2 )); then
                echo "[ERR] 参数 $1 缺少取值" >&2; exit 1
            fi
            _k="$1"; _v="$2"; shift 2 ;;
        *) echo "[ERR] 无法识别的参数: $1（--help 查看用法）" >&2; exit 1 ;;
    esac
    _k="${_k#--}"; _k="${_k//-/_}"; _k="${_k^^}"
    case "$_k" in
        PREFIX_RATES)  read -r -a PREFIX_RATES <<<"${_v//,/ }" ;;
        INSTANCE_URLS) read -r -a INSTANCE_URLS <<<"${_v//,/ }" ;;
        CONCURRENCY)   read -r -a max_concurrency <<<"${_v//,/ }" ;;
        INPUT_LENS)    _CLI_INPUT_LENS="${_v//,/ }" ;;
        INPUT_LEN_MAP) _CLI_INPUT_LEN_MAP="$_v" ;;
        *)
            if ! _is_scalar_opt "$_k"; then
                echo "[ERR] 未知参数 --${_k,,}（--help 查看用法）" >&2; exit 1
            fi
            printf -v "$_k" '%s' "$_v" ;;
    esac
done

# 输入长度覆盖：先按 --input-lens 给每个并发统一赋值，再用 --input-len-map 逐项覆盖
if [[ -n "${_CLI_INPUT_LENS// /}" ]]; then
    input_length_map=()
    for _c in "${max_concurrency[@]}"; do input_length_map[$_c]="$_CLI_INPUT_LENS"; done
fi
if [[ -n "${_CLI_INPUT_LEN_MAP// /}" ]]; then
    IFS=';' read -r -a _map_items <<<"$_CLI_INPUT_LEN_MAP"
    for _item in "${_map_items[@]}"; do
        [[ -z "${_item// /}" ]] && continue
        if [[ "$_item" != *:* ]]; then
            echo "[ERR] --input-len-map 每项格式为 并发:长度列表，当前=$_item" >&2; exit 1
        fi
        _c="${_item%%:*}"; _c="${_c// /}"
        _lens="${_item#*:}"; _lens="${_lens//,/ }"
        input_length_map[$_c]="$_lens"
    done
fi
for _c in "${max_concurrency[@]}"; do
    if [[ -z "${input_length_map[$_c]// /}" ]]; then
        echo "[WARN] 并发 $_c 没有配置输入长度，该并发将被跳过（用 --input-lens / --input-len-map 补上）" >&2
    fi
done

# ── 解析压测入口 & 鉴权（sglang/vllm bench 与 curl admin 共用）──
if [[ "$ENDPOINT_MODE" != "host_port" && "$ENDPOINT_MODE" != "url" ]]; then
    echo "[ERR] ENDPOINT_MODE 只能是 host_port | url，当前=$ENDPOINT_MODE" >&2
    exit 1
fi
if [[ "$ENDPOINT_MODE" == "url" ]]; then
    if [[ -z "$SERVER_URL" ]]; then
        echo "[ERR] ENDPOINT_MODE=url 需配置 SERVER_URL（完整 base url）" >&2
        exit 1
    fi
    BASE_URL="${SERVER_URL%/}"
else
    if [[ -z "$SERVER_HOST" || -z "$SERVER_PORT" ]]; then
        echo "[ERR] ENDPOINT_MODE=host_port 需配置 SERVER_HOST 与 SERVER_PORT" >&2
        exit 1
    fi
    BASE_URL="http://${SERVER_HOST}:${SERVER_PORT}"
fi

CURL_AUTH=()
if [[ -n "$API_KEY" ]]; then
    export OPENAI_API_KEY="$API_KEY"
    export API_KEY="$API_KEY"
    CURL_AUTH=(-H "Authorization: Bearer ${API_KEY}")
fi

# vllm / sglang bench 的 endpoint 参数（host_port 与 url 二选一，禁止同时传）
_vllm_endpoint_args() {
    if [[ "$ENDPOINT_MODE" == "url" ]]; then
        printf '%s\n' --base-url "$BASE_URL"
    else
        printf '%s\n' --host "$SERVER_HOST" --port "$SERVER_PORT"
    fi
}

_sglang_endpoint_args() {
    if [[ "$ENDPOINT_MODE" == "url" ]]; then
        printf '%s\n' --base-url "$BASE_URL"
    else
        printf '%s\n' --host "$SERVER_HOST" --port "$SERVER_PORT"
    fi
}

BASE_LOG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/${LOG_SUBDIR}"
mkdir -p "$BASE_LOG_DIR"

# ── 部署模式校验（PD 分离必须给出 prefill/decode 启动命令，供 to_csv 拆列入库）──
if [[ "$DEPLOYMENT_MODE" != "colocated" && "$DEPLOYMENT_MODE" != "pd_disagg" ]]; then
    echo "[ERR] DEPLOYMENT_MODE 只能是 colocated | pd_disagg，当前=$DEPLOYMENT_MODE" >&2
    exit 1
fi
if [[ "$DEPLOYMENT_MODE" == "pd_disagg" ]]; then
    if [[ -z "$PREFILL_CMD" || -z "$DECODE_CMD" ]]; then
        echo "[ERR] DEPLOYMENT_MODE=pd_disagg 需配置 PREFILL_CMD 与 DECODE_CMD" >&2
        exit 1
    fi
fi

# ── 共享前缀比例数组校验（每个 rate ∈ [0,1)）──
if (( ${#PREFIX_RATES[@]} == 0 )); then
    echo "[ERR] PREFIX_RATES 不能为空" >&2
    exit 1
fi
for _pr in "${PREFIX_RATES[@]}"; do
    if ! awk -v r="$_pr" 'BEGIN{exit !(r+0==r && r>=0 && r<1)}' </dev/null 2>/dev/null; then
        echo "[ERR] PREFIX_RATES 每项必须是 [0,1) 之间的数字，当前=$_pr" >&2
        exit 1
    fi
done

# ── 预热参数校验 ──
if ! [[ "$WARMUP_REQUESTS" =~ ^[0-9]+$ ]]; then
    echo "[ERR] WARMUP_REQUESTS 必须是非负整数，当前=$WARMUP_REQUESTS" >&2
    exit 1
fi
if ! [[ "$WARMUP_OUTPUT_LEN" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERR] WARMUP_OUTPUT_LEN 必须是正整数，当前=$WARMUP_OUTPUT_LEN" >&2
    exit 1
fi

# ── 依据组合预解析各指标的采集策略（只算一次）──
#   CAPTURE_KV  : none | sglang_native | scrape_vllm
#   CAPTURE_SPEC: none | native | scrape_vllm
if [[ "$SERVER_FRAMEWORK" == "vllm" ]]; then
    CAPTURE_KV="scrape_vllm"
elif [[ "$BENCH_FRAMEWORK" == "sglang" ]]; then
    CAPTURE_KV="sglang_native"     # server=sglang & bench=sglang
else
    CAPTURE_KV="none"              # server=sglang & bench=vllm
fi
# spec 的「来源」看 SERVER，和 KV 同理（旧版按 server==bench 判断，把
# server=vllm & bench=sglang 这个完全可采的组合误关成 none）：
#   server=vllm & bench=vllm    → vllm bench serve 原生抓 /metrics 并写进 JSON
#   server=vllm & bench=sglang  → 脚本自己抓 /metrics 的 spec_decode_* delta。
#                                 与 bench 原生同源同公式，是 vllm 自己的计数器，
#                                 不存在「把 sglang 的 accept_length 误贴成 vllm
#                                 的 accept_rate」那类跨框架错位问题。
#   server=sglang & bench=sglang→ sglang bench 原生读 /server_info 的
#                                 avg_spec_accept_length
#   server=sglang & bench=vllm  → 拿不到：vllm bench 只认 vllm 的 /metrics，
#                                 sglang 的 accept_length 在 /server_info 里
if [[ "$SERVER_FRAMEWORK" == "vllm" ]]; then
    if [[ "$BENCH_FRAMEWORK" == "vllm" ]]; then
        CAPTURE_SPEC="native"
    else
        CAPTURE_SPEC="scrape_vllm"
    fi
elif [[ "$BENCH_FRAMEWORK" == "sglang" ]]; then
    CAPTURE_SPEC="native"          # server=sglang & bench=sglang
else
    CAPTURE_SPEC="none"            # server=sglang & bench=vllm
fi

# sglang bench 打不同 server 用不同 backend
if [[ "$SERVER_FRAMEWORK" == "sglang" ]]; then
    SGLANG_BENCH_BACKEND="sglang-oai-chat"
else
    SGLANG_BENCH_BACKEND="vllm"
fi

# ── 探测 bench 是否支持关闭原生 warmup ──
#   预热统一由脚本负责，bench 侧一律传 0。老版本 bench 不认这个参数，硬传会直接报错退出，
#   故先探一次；探不到就只告警（sglang 会退回原生默认的 1 条预热，两框架不再严格对齐）。
if [[ "$BENCH_FRAMEWORK" == "vllm" ]]; then
    BENCH_WARMUP_FLAG="--num-warmups"
    BENCH_WARMUP_HELP="$(vllm bench serve --help 2>/dev/null)"
else
    BENCH_WARMUP_FLAG="--warmup-requests"
    BENCH_WARMUP_HELP="$(python3 -m sglang.bench_serving --help 2>/dev/null)"
fi
WARMUP_OFF=()
if grep -q -- "$BENCH_WARMUP_FLAG" <<<"$BENCH_WARMUP_HELP"; then
    BENCH_WARMUP_FLAG_OK=1
    WARMUP_OFF=("$BENCH_WARMUP_FLAG" 0)
else
    BENCH_WARMUP_FLAG_OK=0
fi

echo "================= 压测配置 ================="
echo "  SERVER_FRAMEWORK = $SERVER_FRAMEWORK"
echo "  BENCH_FRAMEWORK  = $BENCH_FRAMEWORK"
echo "  DEPLOYMENT_MODE  = $DEPLOYMENT_MODE"
if [[ "$DEPLOYMENT_MODE" == "pd_disagg" ]]; then
    echo "  PD 实例台数      = prefill ${PREFILL_INSTANCES} / decode ${DECODE_INSTANCES}"
else
    echo "  INSTANCES        = ${INSTANCES:-<空，按 ROUTER_CMD --worker-urls 推，否则 1>}"
fi
if (( ${#INSTANCE_URLS[@]} > 0 )); then
    echo "  INSTANCE_URLS    = ${INSTANCE_URLS[*]}  (metrics / flush 扇出到各实例)"
else
    echo "  INSTANCE_URLS    = <空>  (metrics / flush 只打 BASE_URL)"
fi
echo "  ENDPOINT_MODE    = $ENDPOINT_MODE"
if [[ "$ENDPOINT_MODE" == "url" ]]; then
    echo "  BASE_URL         = $BASE_URL"
else
    echo "  BASE_URL         = $BASE_URL  (host_port: ${SERVER_HOST}:${SERVER_PORT})"
fi
[[ -n "$API_KEY" ]] && echo "  API_KEY          = (已配置，bench/flush/metrics 带 Bearer)"
echo "  KV 采集策略      = $CAPTURE_KV"
echo "  spec 采集策略    = $CAPTURE_SPEC"
echo "  FLUSH_CACHE      = $FLUSH_CACHE"
if (( WARMUP_REQUESTS > 0 )); then
    echo "  WARMUP_REQUESTS  = $WARMUP_REQUESTS  (脚本自管，输出 ${WARMUP_OUTPUT_LEN} token；bench 原生 warmup 关闭)"
else
    echo "  WARMUP_REQUESTS  = 0  (不预热)"
fi
echo "  MODEL            = $MODEL"
echo "  OUTPUT_LEN       = $OUTPUT_LEN"
echo "  PREFIX_RATES     = ${PREFIX_RATES[*]}  (最外层循环；>0 时 sglang→GSP / vllm→random-prefix-len)"
echo "  CONCURRENCY      = ${max_concurrency[*]}"
for _c in "${max_concurrency[@]}"; do
    echo "    并发 ${_c} → 输入长度: ${input_length_map[$_c]:-<无，跳过>}"
done
echo "  LOG_DIR          = $BASE_LOG_DIR"
echo "  ⚠ 落盘请执行: to_csv.py --benchmark-kind text --framework $BENCH_FRAMEWORK ..."
if [[ "$BENCH_WARMUP_FLAG_OK" == "0" ]]; then
    if [[ "$BENCH_FRAMEWORK" == "sglang" ]]; then
        echo "  ⚠ 当前 sglang bench 不认 $BENCH_WARMUP_FLAG，原生那 1 条预热关不掉 → 实际预热=${WARMUP_REQUESTS}+1，与 vllm 不对齐"
    else
        echo "  ⚠ 当前 vllm bench 不认 $BENCH_WARMUP_FLAG（老版本无此参数，原生默认即 0 预热，不影响对齐）"
    fi
fi
[[ "$CAPTURE_KV" == "none" ]] && echo "  ⚠ 该组合无法可靠获取 KV hit rate（sglang server 请改用 sglang bench + --cache-report）"
[[ "$CAPTURE_SPEC" == "none" ]] && echo "  ⚠ server=sglang & bench=vllm：accept_length 在 sglang 的 /server_info 里，vllm bench 读不到 → spec 本轮 N/A"
echo "============================================"

# ---- 工具函数（flush / metrics 打引擎实例：INSTANCE_URLS 非空则扇出，否则只打 BASE_URL）----

# 引擎实例 base url 列表（每行一个）
_engine_urls() {
    if (( ${#INSTANCE_URLS[@]} > 0 )); then
        local u
        for u in "${INSTANCE_URLS[@]}"; do printf '%s\n' "${u%/}"; done
    else
        printf '%s\n' "$BASE_URL"
    fi
}

# 清空 server 缓存（逐实例）：
#   vllm  : POST /reset_prefix_cache?reset_external=true
#           （vllm/entrypoints/serve/dev/cache/api_router.py；reset_external 同时清
#            KV connector 侧的外部缓存，如 MooncakeStore / LMCache；需 VLLM_SERVER_DEV_MODE=1）
#   sglang: POST /flush_cache；开了 HiCache L3 时再 POST /hicache/storage-backend/clear
#           （sglang/srt/entrypoints/http_server.py；未配存储后端时返回 400，静默忽略）
#   共享池（Mooncake 等）是多实例共用的，任一实例清一次即可，逐实例清是为了同时清掉各自的 L1/L2。
flush_server_cache() {
    [[ "$FLUSH_CACHE" == "1" ]] || return 0
    local u
    while IFS= read -r u; do
        if [[ "$SERVER_FRAMEWORK" == "vllm" ]]; then
            curl -sf "${CURL_AUTH[@]}" -X POST "${u}/reset_prefix_cache?reset_external=true" >/dev/null 2>&1 \
                || echo "[WARN] ${u} reset_prefix_cache 失败（vllm server 需 VLLM_SERVER_DEV_MODE=1）"
        else
            curl -sf "${CURL_AUTH[@]}" -X POST "${u}/flush_cache?timeout=60" >/dev/null 2>&1 \
                || echo "[WARN] ${u} flush_cache 失败"
            curl -sf "${CURL_AUTH[@]}" -X POST "${u}/hicache/storage-backend/clear" >/dev/null 2>&1 || true
        fi
    done < <(_engine_urls)
}

# 预热：脚本自己发 WARMUP_REQUESTS 条请求，两框架走同一条 OpenAI 兼容路径
# (/v1/chat/completions)，保证 4 种组合的预热强度一致。预热完再清一次缓存（受
# FLUSH_CACHE 控制），之后调用方才去采 KV 基线，故预热流量不会混进 KV hit rate。
#   $1=本轮输入长度  $2=本轮并发
run_warmup() {
    local input_len="$1" conc="$2"
    (( WARMUP_REQUESTS > 0 )) || return 0
    echo "[warmup] ${WARMUP_REQUESTS} 条（input≈${input_len} token，max_tokens=${WARMUP_OUTPUT_LEN}，并发≤${conc}）"
    python3 - "$BASE_URL" "$MODEL" "$input_len" "$WARMUP_OUTPUT_LEN" \
             "$WARMUP_REQUESTS" "$conc" "${API_KEY}" <<'PYEOF'
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

base_url, model, input_len, out_len, n, conc, api_key = sys.argv[1:8]
input_len, out_len, n, conc = int(input_len), int(out_len), int(n), int(conc)

# 近似 input_len 个 token 的填充文本：预热只为打热 kernel / CUDA graph / 权重，
# 不追求与数据集逐 token 一致（真正计量的请求由 bench 负责）。
prompt = " ".join(["hi"] * max(input_len, 1))
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": out_len,
    "temperature": 0.0,
    "stream": False,
}).encode()
headers = {"Content-Type": "application/json"}
if api_key:
    headers["Authorization"] = "Bearer " + api_key
url = base_url.rstrip("/") + "/v1/chat/completions"


def fire(_):
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            resp.read()
        return True
    except Exception as exc:
        print(f"[WARN] warmup 请求失败: {exc}")
        return False


with ThreadPoolExecutor(max_workers=max(min(conc, n), 1)) as pool:
    ok = sum(pool.map(fire, range(n)))
print(f"[warmup] 成功 {ok}/{n}")
PYEOF
    # 预热后再清一次：FLUSH_CACHE=1 时保证正式压测仍是冷启动。sglang bench 的
    # --flush-cache 就是这个语义，vllm bench 没有对应开关，故统一由脚本兜底。
    flush_server_cache
}

# 逐实例抓 /metrics 拼成一个流（多实例时各实例计数器直接相加 = 集群总量）。
#   某个实例抓不到时 stderr 告警，并输出一行 "__AUTORES_SCRAPE_FAIL__" 让调用方整轮放弃，
#   避免只加了部分实例导致 delta 失真。
_scrape_all_metrics() {
    local u body
    while IFS= read -r u; do
        if body="$(curl -sf "${CURL_AUTH[@]}" "${u}/metrics" 2>/dev/null)"; then
            printf '%s\n' "$body"
        else
            echo "[WARN] 抓取 ${u}/metrics 失败" >&2
            echo "__AUTORES_SCRAPE_FAIL__"
        fi
    done < <(_engine_urls)
}

# 抓 vllm prefix cache 累计计数（所有实例求和）：输出 "queries hits ext_hits has_ext"（抓不到输出空串）
#   ext_hits = vllm:external_prefix_cache_hits（KV connector 侧命中，如 MooncakeStore / LMCache；
#   vllm/v1/metrics/loggers.py）。has_ext=0 表示 server 没配 KV connector，/metrics 里没有该计数器。
#   口径（vllm/v1/metrics/loggers.py 的 prompt_tokens_cached_by_source 文档）：
#     总命中 = prefix_cache_hits + external_prefix_cache_hits，分母都是 prefix_cache_queries。
#   ⚠ 这里必须用 awk（或先落变量再喂给 python），不能写成
#       curl ... | python3 - <<'PYEOF'
#     因为 heredoc 是对 fd 0 的重定向，会覆盖管道：python3 - 把 heredoc 当程序体
#     整篇读到 EOF，之后 sys.stdin 已经空了，curl 的 /metrics 输出永远读不到，
#     函数恒返回空串 → 上层恒报 "未取到 prefix cache metrics"。
#   /metrics 不在 vllm 的鉴权前缀（/v1,/v2,/inference,/cohere）内，带不带 Bearer 都能读。
scrape_vllm_prefix_cache() {
    _scrape_all_metrics | awk '
        $0 == "__AUTORES_SCRAPE_FAIL__" { failed = 1; next }
        /^[[:space:]]*#/ { next }
        NF < 2 { next }
        {
            name = $1
            sub(/\{.*$/, "", name)     # 去掉 {model_name="...",engine="0"} 标签
            if (name == "vllm:prefix_cache_queries_total" || name == "vllm:prefix_cache_queries") {
                q += $NF; found = 1
            } else if (name == "vllm:prefix_cache_hits_total" || name == "vllm:prefix_cache_hits") {
                h += $NF; found = 1
            } else if (name == "vllm:external_prefix_cache_hits_total" || name == "vllm:external_prefix_cache_hits") {
                eh += $NF; has_ext = 1
            }
        }
        END { if (found && !failed) printf "%.0f %.0f %.0f %d\n", q, h, eh, has_ext }
    '
}

# 抓 vllm spec decode 累计计数（所有实例求和）：输出 "drafts draft_tokens accepted"
#   （抓不到 / server 未开投机解码则输出空串——SpecDecodingProm 在
#     speculative_config 为空时直接 early-return，/metrics 里连 spec_decode_* 都没有）
#   与 vllm bench serve 的 fetch_spec_decode_metrics 同源（都读 /metrics 的
#   spec_decode_* 计数器），所以 server=vllm 时不管 bench 是谁，拿到的都是真值。
#   ⚠ 必须精确名匹配：spec_decode_num_accepted_tokens_per_pos_total 要排除，
#     否则会被重复计进 accepted（vllm 自己用的是子串匹配 + 判断顺序来规避）。
#   ⚠ 同样别用 `curl | python3 - <<'PYEOF'`，见 scrape_vllm_prefix_cache 的说明。
scrape_vllm_spec_decode() {
    _scrape_all_metrics | awk '
        $0 == "__AUTORES_SCRAPE_FAIL__" { failed = 1; next }
        /^[[:space:]]*#/ { next }
        NF < 2 { next }
        {
            name = $1
            sub(/\{.*$/, "", name)
            if (name == "vllm:spec_decode_num_drafts_total" || name == "vllm:spec_decode_num_drafts") {
                d += $NF; found = 1
            } else if (name == "vllm:spec_decode_num_draft_tokens_total" || name == "vllm:spec_decode_num_draft_tokens") {
                t += $NF; found = 1
            } else if (name == "vllm:spec_decode_num_accepted_tokens_total" || name == "vllm:spec_decode_num_accepted_tokens") {
                a += $NF; found = 1
            }
        }
        END { if (found && !failed) printf "%.0f %.0f %.0f\n", d, t, a }
    '
}

# 把 spec 指标注入结果 JSON 顶层。key 与 vllm bench serve 原生写的完全一致，
# 这样 to_csv 无论 bench 框架是谁都能按同一套 key 解析。
#   $1=json 文件  $2=accept rate(0-100)  $3=accept length  $4=drafts  $5=draft_tokens  $6=accepted
inject_spec_metrics() {
    local jf="$1"
    [[ -f "$jf" ]] || { echo "[WARN] 结果文件不存在，跳过 spec 注入: $jf"; return 0; }
    python3 - "$jf" "$2" "$3" "$4" "$5" "$6" <<'PYEOF'
import sys, json
jf = sys.argv[1]
rate, length = float(sys.argv[2]), float(sys.argv[3])
drafts, dtoks, acc = (int(float(x)) for x in sys.argv[4:7])
try:
    with open(jf, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception as e:
    print(f"[WARN] 读取 {jf} 失败: {e}"); sys.exit(0)
# 与 vllm/benchmarks/serve.py 一致：rate 是 0-100 的百分比，length 含 bonus token
data["spec_decode_acceptance_rate"] = round(rate, 2)
data["spec_decode_acceptance_length"] = round(length, 4)
data["spec_decode_num_drafts"] = drafts
data["spec_decode_draft_tokens"] = dtoks
data["spec_decode_accepted_tokens"] = acc
with open(jf, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"[OK] spec accept rate={round(rate, 2)}% / accept length={round(length, 2)} 已注入")
PYEOF
}

# 把 KV hit rate 注入结果 JSON。
#   $1=json 文件  $2=总命中百分比(0-100)  $3=bench 框架（决定写哪个 key）
#   $4=共享池命中百分比(0-100，可空：server 未配 KV connector 时不写)
#   bench=sglang → 嵌套 cache_report.cache_hit_rate_pct / cache_report.shared_hit_rate_pct
#   bench=vllm   → 顶层 kv_cache_hit_rate / kv_shared_hit_rate
inject_kv_hit_rate() {
    local jf="$1" pct="$2" bench_fw="$3" shared="${4:-}"
    [[ -f "$jf" ]] || { echo "[WARN] 结果文件不存在，跳过 KV 注入: $jf"; return 0; }
    python3 - "$jf" "$pct" "$bench_fw" "$shared" <<'PYEOF'
import sys, json
jf, pct, bench_fw, shared = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
try:
    with open(jf, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception as e:
    print(f"[WARN] 读取 {jf} 失败: {e}"); sys.exit(0)
val = round(pct, 2)
sval = round(float(shared), 2) if shared != "" else None
if bench_fw == "sglang":
    cr = data.get("cache_report")
    if not isinstance(cr, dict):
        cr = {}
    cr["cache_hit_rate_pct"] = val
    if sval is not None:
        cr["shared_hit_rate_pct"] = sval
    data["cache_report"] = cr
else:
    data["kv_cache_hit_rate"] = val
    if sval is not None:
        data["kv_shared_hit_rate"] = sval
with open(jf, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
extra = f" / 共享池命中={sval}%" if sval is not None else ""
print(f"[OK] KV hit rate={val}%{extra} 已注入（key 按 bench={bench_fw}）")
PYEOF
}

# 对 vllm server 抓 KV：压测前后各一次，算 delta 注入（$1=json 文件）
#   KV_Cache_Hit_Rate  = (Δprefix_cache_hits + Δexternal_prefix_cache_hits) / Δprefix_cache_queries
#   KV_Shared_Hit_Rate = Δexternal_prefix_cache_hits / Δprefix_cache_queries
#     （external 命中 = KV connector 侧命中；本地 CPU offload connector 也计在 external 里，
#      所以共享语义以入库的 kv_shared_backend 为准）
capture_kv_from_vllm_server() {
    local jf="$1"
    if [[ -z "$PC_BEFORE" ]]; then
        echo "[WARN] 未取到压测前 vllm prefix cache metrics，跳过 KV（不强求）"; return 0
    fi
    local pc_after; pc_after="$(scrape_vllm_prefix_cache)"
    if [[ -z "$pc_after" ]]; then
        echo "[WARN] 未取到压测后 vllm prefix cache metrics，跳过 KV（不强求）"; return 0
    fi
    local q0 h0 e0 x0 q1 h1 e1 x1
    read -r q0 h0 e0 x0 <<<"$PC_BEFORE"
    read -r q1 h1 e1 x1 <<<"$pc_after"
    local dq dh de
    dq=$(awk -v a="$q1" -v b="$q0" 'BEGIN{printf "%.0f", a-b}')
    dh=$(awk -v a="$h1" -v b="$h0" 'BEGIN{printf "%.0f", a-b}')
    de=$(awk -v a="$e1" -v b="$e0" 'BEGIN{printf "%.0f", a-b}')
    if awk -v q="$dq" 'BEGIN{exit !(q>0)}'; then
        local pct shared=""
        pct=$(awk -v h="$dh" -v e="$de" -v q="$dq" 'BEGIN{printf "%.6f", (h+e)/q*100}')
        if [[ "$x1" == "1" ]]; then
            shared=$(awk -v e="$de" -v q="$dq" 'BEGIN{printf "%.6f", e/q*100}')
        fi
        inject_kv_hit_rate "$jf" "$pct" "$BENCH_FRAMEWORK" "$shared"
    else
        echo "[WARN] prefix_cache queries delta<=0（queries: $q0→$q1），跳过 KV hit rate（不强求）"
        echo "       常见原因：vllm server 启动带了 --no-enable-prefix-caching，或该模型不支持 prefix caching"
    fi
}

# 对 vllm server 抓 spec：压测前后各一次，算 delta 注入（$1=json 文件）
#   accept rate   = Δaccepted / Δdraft_tokens × 100
#   accept length = 1 + Δaccepted / Δdrafts   （含 bonus token，与 vllm 惯例一致）
capture_spec_from_vllm_server() {
    local jf="$1"
    if [[ -z "$SPEC_BEFORE" ]]; then
        echo "[WARN] 未取到压测前 vllm spec_decode metrics，跳过 spec（不强求）"
        echo "       常见原因：server 启动未带 --speculative-config，/metrics 里没有 spec_decode_*"
        return 0
    fi
    local spec_after; spec_after="$(scrape_vllm_spec_decode)"
    if [[ -z "$spec_after" ]]; then
        echo "[WARN] 未取到压测后 vllm spec_decode metrics，跳过 spec（不强求）"; return 0
    fi
    local d0 t0 a0 d1 t1 a1
    read -r d0 t0 a0 <<<"$SPEC_BEFORE"
    read -r d1 t1 a1 <<<"$spec_after"
    local dd=$((d1 - d0)) dt=$((t1 - t0)) da=$((a1 - a0))
    if (( dd <= 0 || dt <= 0 )); then
        echo "[WARN] spec_decode delta<=0（drafts: $d0→$d1，draft_tokens: $t0→$t1），跳过 spec（不强求）"
        echo "       常见原因：投机解码未真正生效，或本轮请求未走 spec 路径"
        return 0
    fi
    local rate len
    rate=$(awk -v a="$da" -v t="$dt" 'BEGIN{printf "%.6f", a / t * 100}')
    len=$(awk -v a="$da" -v d="$dd" 'BEGIN{printf "%.6f", 1 + a / d}')
    inject_spec_metrics "$jf" "$rate" "$len" "$dd" "$dt" "$da"
}

# ---- 主循环：prefix_rate → concurrency → input_len ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INJECT_DIMS="${SCRIPT_DIR}/inject_dims.py"

for PREFIX_RATE in "${PREFIX_RATES[@]}"; do
    for CONCURRENCY in "${max_concurrency[@]}"; do
      INPUT_LENGTHS=(${input_length_map[$CONCURRENCY]})
      for INPUT_LEN in "${INPUT_LENGTHS[@]}"; do
        # 请求条数按并发分档（不再用 concurrency*5）
        if (( CONCURRENCY < 10 )); then
            PROMPTS=50
        elif (( CONCURRENCY < 50 )); then
            PROMPTS=100
        elif (( CONCURRENCY < 100 )); then
            PROMPTS=200
        else
            PROMPTS=300
        fi
        # 文件名带 rate，避免不同 prefix 互相覆盖
        RATE_TAG=$(awk -v r="$PREFIX_RATE" 'BEGIN{printf "%.4g", r+0}')
        OUTPUT_FILE="${BASE_LOG_DIR}/${FILE_PREFIX}_${CONCURRENCY}_${INPUT_LEN}_${OUTPUT_LEN}_${PROMPTS}_pr${RATE_TAG}.json"
        if [[ -f "$OUTPUT_FILE" ]]; then
            echo "Skipping: $OUTPUT_FILE already exists."
            continue
        fi
        # 共享前缀：真实前缀长度 = round(INPUT_LEN * PREFIX_RATE)，正文 = INPUT_LEN - 前缀，
        # 保证两框架「总输入 = INPUT_LEN」一致可比。REMAIN 至少留 1，避免正文为 0。
        if awk -v r="$PREFIX_RATE" 'BEGIN{exit !(r>0)}' </dev/null 2>/dev/null; then
            HAS_PREFIX=1
            PREFIX_LEN=$(awk -v i="$INPUT_LEN" -v r="$PREFIX_RATE" 'BEGIN{printf "%d", (i*r)+0.5}')
            REMAIN=$((INPUT_LEN - PREFIX_LEN))
            if (( REMAIN < 1 )); then REMAIN=1; PREFIX_LEN=$((INPUT_LEN - 1)); fi
        else
            HAS_PREFIX=0
            PREFIX_LEN=0
            REMAIN=$INPUT_LEN
        fi

        echo -e "\n\n********************start********************"
        echo "[server=$SERVER_FRAMEWORK bench=$BENCH_FRAMEWORK] input_length=$INPUT_LEN, concurrency=$CONCURRENCY, prompts=$PROMPTS, prefix_len=$PREFIX_LEN(rate=$PREFIX_RATE)"
        echo "Output file: $OUTPUT_FILE"

        # 压测前清缓存（可选，端点按 server 选）
        flush_server_cache

        # 预热（可选）：脚本自管，跑在 KV 基线采样之前，预热流量不进 KV delta
        run_warmup "$INPUT_LEN" "$CONCURRENCY"

        # KV：server=vllm 时压测前先抓一次基线计数
        PC_BEFORE=""
        if [[ "$CAPTURE_KV" == "scrape_vllm" ]]; then
            PC_BEFORE="$(scrape_vllm_prefix_cache)"
        fi
        # spec：server=vllm & bench≠vllm 时同样先抓基线（bench=vllm 由 bench 原生负责）
        SPEC_BEFORE=""
        if [[ "$CAPTURE_SPEC" == "scrape_vllm" ]]; then
            SPEC_BEFORE="$(scrape_vllm_spec_decode)"
        fi

        # ── 跑 bench（命令按 BENCH_FRAMEWORK；backend 按 SERVER_FRAMEWORK）──
        if [[ "$BENCH_FRAMEWORK" == "vllm" ]]; then
            # vllm bench serve：spec_decode_* 仅在 server=vllm 时由 bench 原生写入 JSON
            mapfile -t _VLLM_EP < <(_vllm_endpoint_args)
            vllm bench serve \
                --backend openai \
                "${_VLLM_EP[@]}" \
                --tokenizer "$TOKENIZER" \
                --model "$MODEL" \
                --dataset-name random \
                --max-concurrency "$CONCURRENCY" \
                --num-prompts "$PROMPTS" \
                --random-prefix-len "$PREFIX_LEN" \
                --random-input-len "$REMAIN" \
                --random-output-len "$OUTPUT_LEN" \
                --save-result \
                --result-dir "$BASE_LOG_DIR" \
                --result-filename "$(basename "$OUTPUT_FILE")" \
                --percentile-metrics ttft,tpot,e2el,itl \
                --metric-percentiles 90,95,99 \
                "${WARMUP_OFF[@]}"
        else
            # sglang bench：backend=sglang-oai-chat 打 sglang server / backend=vllm 打 vllm server
            #   --cache-report 仅在 server=sglang 时加（原生 KV，且只支持 sglang 后端）
            #   accept_length 仅在 backend 含 sglang（即 server=sglang）时由 bench 自动查 /server_info
            #   --output-details：写入 errors/output_lens，供 to_csv 派生 Failed 计数（不入库明细）
            #   --warmup-requests 0（WARMUP_OFF）：关掉原生默认的 1 条预热，预热改由 run_warmup 统管
            SGL_EXTRA=()
            [[ "$CAPTURE_KV" == "sglang_native" ]] && SGL_EXTRA+=(--cache-report)
            mapfile -t _SGL_EP < <(_sglang_endpoint_args)
            # 数据集选择：
            #   无前缀 → random-ids（原有行为）
            #   有前缀 → generated-shared-prefix（sglang random 无前缀参数）。
            #     逆向映射逼近 vllm 的单一全局前缀：num-groups=1（全体共享同一前缀）、
            #     prompts-per-group=PROMPTS（总请求数=PROMPTS，GSP 忽略 --num-prompts）、
            #     gsp-system-prompt-len=前缀、gsp-question-len=正文，总输入≈INPUT_LEN。
            #     另传 --random-input-len INPUT_LEN：GSP 不用它生成数据，但 bench 会把它
            #     原样回显进结果 JSON 的 random_input_len（= Input_Length 列），保证落盘正确。
            if [[ "$HAS_PREFIX" == "1" ]]; then
                SGL_DATASET_ARGS=(
                    --dataset-name generated-shared-prefix
                    --gsp-num-groups 1
                    --gsp-prompts-per-group "$PROMPTS"
                    --gsp-system-prompt-len "$PREFIX_LEN"
                    --gsp-question-len "$REMAIN"
                    --gsp-output-len "$OUTPUT_LEN"
                    --gsp-range-ratio 1
                    --random-input-len "$INPUT_LEN"
                    --random-output-len "$OUTPUT_LEN"
                )
            else
                SGL_DATASET_ARGS=(
                    --dataset-name random-ids
                    --random-input-len "$INPUT_LEN"
                    --random-output-len "$OUTPUT_LEN"
                    --random-range-ratio 1
                )
            fi
            python3 -m sglang.bench_serving --backend "$SGLANG_BENCH_BACKEND" \
                "${_SGL_EP[@]}" \
                "${SGL_DATASET_ARGS[@]}" \
                --max-concurrency "$CONCURRENCY" \
                --num-prompts "$PROMPTS" \
                --tokenizer "$TOKENIZER" \
                --output-file "$OUTPUT_FILE" \
                --output-details \
                "${WARMUP_OFF[@]}" \
                "${SGL_EXTRA[@]}" \
                --model "$MODEL"
        fi

        # ── 压测后：KV / spec 采集（CAPTURE_*=native 时已由原生 bench 写入）──
        if [[ "$CAPTURE_KV" == "scrape_vllm" ]]; then
            capture_kv_from_vllm_server "$OUTPUT_FILE"
        fi
        if [[ "$CAPTURE_SPEC" == "scrape_vllm" ]]; then
            capture_spec_from_vllm_server "$OUTPUT_FILE"
        fi

        # 注入行键维度（供 to_csv 优先读 _autores_dims）
        if [[ -f "$OUTPUT_FILE" ]]; then
            python3 "$INJECT_DIMS" "$OUTPUT_FILE" --kind text \
                --random-input-len "$INPUT_LEN" --prefix-rate "$PREFIX_RATE" \
                || echo "[WARN] inject_dims 失败（不阻断）"
        fi

        echo "********************end********************"
        sleep 10
      done
    done
done
echo -e "\n\n>>>>>>>>>>>>>>>>end-end-end>>>>>>>>>>>>>>>>"

# ── 全部压测跑完，自动落盘（to_csv.py）──
#   server / bench 框架相互独立，均显式传入；flush_cache 直接由 FLUSH_CACHE 派生，
#   与压测时的实际行为保持一致（做完压测必须调用一次，作为入库的区分维度）。
if [[ "$RUN_TO_CSV" == "1" ]]; then
    if [[ "$FLUSH_CACHE" == "1" ]]; then
        BENCH_FLUSH_CACHE="true"
    else
        BENCH_FLUSH_CACHE="false"
    fi
    TO_CSV="${SCRIPT_DIR}/to_csv.py"
    echo -e "\n[to_csv] 落盘：kind=text server=$SERVER_FRAMEWORK bench=$BENCH_FRAMEWORK flush_cache=$BENCH_FLUSH_CACHE prefix_rates=${PREFIX_RATES[*]} deployment=$DEPLOYMENT_MODE"
    # 通用参数；启动命令按部署模式追加（colocated=--launch-cmd；pd_disagg=--prefill/decode/router-cmd）
    TO_CSV_ARGS=(
        --benchmark-kind text
        --framework "$SERVER_FRAMEWORK"
        --bench-framework "$BENCH_FRAMEWORK"
        --bench-flush-cache "$BENCH_FLUSH_CACHE"
        --framework-version "$FRAMEWORK_VERSION"
        --input-dir "$BASE_LOG_DIR"
        --nas-dir "$NAS_DIR"
        --gpu-type "$GPU_TYPE"
        --model "$MODEL"
        --bench-cmd "$BENCH_CMD"
        --deployment-mode "$DEPLOYMENT_MODE"
    )
    [[ -n "$MODEL_PARAMS_B" ]]  && TO_CSV_ARGS+=(--model-params-b "$MODEL_PARAMS_B")
    [[ -n "$MODEL_WEIGHT_GB" ]] && TO_CSV_ARGS+=(--model-weight-gb "$MODEL_WEIGHT_GB")
    [[ -n "$MODEL_DTYPE" ]]     && TO_CSV_ARGS+=(--model-dtype "$MODEL_DTYPE")
    # MODEL_CONFIG 留空就按 TOKENIZER 拼：随机数据集压测必须传 --tokenizer，而它就是模型目录。
    RESOLVED_MODEL_CONFIG="$MODEL_CONFIG"
    if [[ -z "$RESOLVED_MODEL_CONFIG" && -n "$TOKENIZER" ]]; then
        RESOLVED_MODEL_CONFIG="${TOKENIZER%/}/config.json"
        echo "[to_csv] MODEL_CONFIG 未配置，按 TOKENIZER 推出：$RESOLVED_MODEL_CONFIG"
    fi
    if [[ -f "$RESOLVED_MODEL_CONFIG" ]]; then
        TO_CSV_ARGS+=(--model-config "$RESOLVED_MODEL_CONFIG")
    else
        # 没有 config，参数量就推不出来，而它是必须有值的一列 → to_csv 会直接失败。
        echo "[WARN] 找不到模型 config.json：${RESOLVED_MODEL_CONFIG:-<未配置且 TOKENIZER 为空>}"
        echo "       context_length / dtype / quantization 等列将留空；"
        echo "       且除非设置 MODEL_PARAMS_B，to_csv 会因无法确定参数量而失败。"
    fi
    if [[ "$DEPLOYMENT_MODE" == "pd_disagg" ]]; then
        TO_CSV_ARGS+=(--prefill-cmd "$PREFILL_CMD" --decode-cmd "$DECODE_CMD"
                      --prefill-instances "$PREFILL_INSTANCES" --decode-instances "$DECODE_INSTANCES")
    else
        TO_CSV_ARGS+=(--launch-cmd "$LAUNCH_CMD")
        [[ -n "$INSTANCES" ]] && TO_CSV_ARGS+=(--instances "$INSTANCES")
    fi
    [[ -n "$ROUTER_CMD" ]] && TO_CSV_ARGS+=(--router-cmd "$ROUTER_CMD")
    python3 "$TO_CSV" "${TO_CSV_ARGS[@]}" \
        || echo "[WARN] to_csv.py 落盘失败，请检查参数（可手动重跑，日志已在 $BASE_LOG_DIR）"
fi
