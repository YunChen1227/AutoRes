#!/bin/bash
# ============================================================================
# 压测脚本（开源数据集版 · 第一版只做 ShareGPT）：sglang / vllm 通用
#
# 与随机数据集版 vllm_sgl_benchs.sh 的关系：
#   · flush / warmup / KV / spec 采集 / to_csv 落盘逻辑完全复用，行为一致
#   · 差异只在「数据从哪来」：随机版由 INPUT_LEN × PREFIX_RATE 合成，本版读
#     ShareGPT 真实对话，输入长度是数据集给的、不可指定 → 少了 2 个循环维度
#
# ★ 两个 framework 是分开的，一共 4 种组合（同随机版）：
#     SERVER_FRAMEWORK  推理服务本身的框架  → 决定 flush 端点、/metrics、/server_info
#     BENCH_FRAMEWORK   压测工具的框架       → 决定跑哪个 bench、产出 JSON 的字段结构
#   指标"来源"看 SERVER，指标"落到 JSON 的 key"看 BENCH。to_csv 的 --framework
#   必须传 BENCH_FRAMEWORK。
#
# ─────────────── ShareGPT 在两框架的实现差异（决定了本脚本的取舍）───────────────
#                      | vllm bench serve                | sglang.bench_serving
#   -------------------|---------------------------------|---------------------------------
#   数据集下载          | ✗ 只读本地文件，无下载逻辑       | ✓ --dataset-path 留空时从 HF 拉
#                      |   (datasets.py: "TODO add       |   (SHAREGPT_REPO_ID)
#                      |    support for downloading")    |
#   过短样本过滤        | prompt<4 或 output<4 丢弃        | prompt<2 或 output<2 丢弃
#   过长样本过滤        | **硬编码** prompt≤1024 且        | --sharegpt-context-len
#                      | prompt+output≤2048，无参数可调   |   (默认 None = 不过滤)
#   chat template      | ✗ ShareGPTDataset 不接           | ✓ --apply-chat-template
#                      |   skip_chat_template，永远发原文 |
#   prompt 后缀        | ✗ 无                             | ✓ --prompt-suffix
#   样本不足时补齐      | 默认 oversample（重复采样），     | ✗ 无此行为，直接少发
#                      | --no-oversample 可关             |
#   洗牌               | random.seed(--seed) + shuffle，   | random.shuffle（吃全局 --seed），
#                      | --disable-shuffle 可关           | 不可关
#
#   ⇒ 本脚本为「跨框架可比」做的三件事：
#     1) SHAREGPT_PATH 强制必填，两框架读同一个本地文件（vllm 没得选，sglang 跟随）
#     2) SHAREGPT_CONTEXT_LEN 自动推成 min(1024+output_len, 2048)，让 sglang 的
#        长度过滤与 vllm 那两条硬编码等价 —— 推导见下方 derive_context_len 注释
#     3) 默认 REQUEST_API=completions：vllm 侧 ShareGPT 不套 chat template，
#        sglang 侧也就不能套（否则输入 token 数天生多一截，且会把 KV hit rate
#        的分母搞歪 —— 就是 sglang bench 打 sglang server 出现 hit>100% 的成因）
#
# ★ 数据集版的固有取舍（与随机版不同，务必知情）：
#   · 输入长度不可控 → Input_Length 这一行键维度失去意义，统一注入
#     SHAREGPT_INPUT_LEN_TAG（默认 0 = 变长）占位，真实长度统计写进
#     _autores_dataset 供追溯。**别拿本版的 Input_Length 去和随机版对齐比较。**
#   · 共享前缀不可控 → Prefix_Rate 固定注入 0.0（无人工前缀，与随机版 0.0 同义）。
#     ShareGPT 各条对话互不相同，KV hit rate 天然接近 0（只有 chat template /
#     BOS 那几个 token 能命中），这是预期结果，不是没开 prefix caching。
#   · 每轮 num_prompts 不同 → 采样到的样本集不同 → 平均输入长度逐行浮动，
#     跨 run 比较请只看同一 Concurrency 行。
# ============================================================================

# ┌──────────────────────── 配置区（改这里，不再传参）────────────────────────┐
SERVER_FRAMEWORK="sglang"     # 推理服务框架： sglang | vllm
BENCH_FRAMEWORK="sglang"      # 压测工具框架： sglang | vllm

# ── 部署模式：colocated=单机/分布式；pd_disagg=PD 分离 ──
DEPLOYMENT_MODE="colocated"   # colocated | pd_disagg
PREFILL_CMD=""
DECODE_CMD=""
ROUTER_CMD=""

# ── 压测入口（单一 base url，与 sglang/vllm bench 一致）──
ENDPOINT_MODE="host_port"    # host_port | url
SERVER_HOST="30.205.160.45"
SERVER_PORT="18000"
SERVER_URL=""                # url 模式示例：https://gateway.example.com/v1/sglang

# Token 认证（可选）：留空表示无鉴权
API_KEY=""

MODEL="deepseek_v4"
TOKENIZER="/mnt/pvc/pvc-sfe-platform-id10001749-vol633083-prd/llm_model/DeepSeek-V4-Flash-w8a8-mtp"

# ── ShareGPT 数据集配置 ─────────────────────────────────────────────────────
# 数据集本地路径（**必填**）。vllm bench 只认本地文件、不会自己下载，所以两框架
# 都显式指到同一个文件，保证采样池完全一致。
#   下载：huggingface-cli download anon8231489123/ShareGPT_Vicuna_unfiltered \
#           ShareGPT_V3_unfiltered_cleaned_split.json --repo-type dataset --local-dir .
SHAREGPT_PATH="/mnt/pvc/datasets/ShareGPT_V3_unfiltered_cleaned_split.json"

# 固定输出长度（两框架同名参数 --sharegpt-output-len，语义一致）。
#   填数字 → 忽略数据集里的 assistant 回复长度，所有请求都跑这么多 token，
#            解码阶段负载可控、跨 run 可比 → **推荐**。
#   留空   → 用数据集真实回复长度（更贴近线上，但每条都不同，且 vllm 那条
#            prompt≤1024 的硬编码过滤无法在 sglang 侧复现，可比性下降）。
#   注意：必须 >=4（sglang 要求 >=4；vllm 的 min_len 也是 4）且 <2044，
#         否则 vllm 的 prompt+output<=2048 会把整个数据集过滤空，跑出 0 条请求。
SHAREGPT_OUTPUT_LEN=1024

# sglang 侧的长度过滤上限（--sharegpt-context-len）。留空=自动推导成与 vllm
# 硬编码等价的值，正常不要手填；手填后两框架的样本池就不再一致。
SHAREGPT_CONTEXT_LEN=""

# 请求走哪个 API —— 决定 chat template 套不套，直接影响输入 token 数与 KV 口径。
#   completions → /v1/completions，prompt 原文直发，两框架 token 数严格一致 → **推荐**
#   chat        → /v1/chat/completions，由 server 套模板（更贴近线上），但
#                 sglang bench 统计的是套模板**前**的 token 数，会导致
#                 cache_hit_rate 分母偏小、算出 >100% 的命中率
REQUEST_API="completions"     # completions | chat

# 样本不足 num_prompts 时是否禁止重复采样（仅 vllm 有此开关）。
#   1 = 传 --no-oversample。**建议保持 1**：重复采样会制造出假的 KV 命中。
#   ShareGPT 有效样本 5w+，正常并发档位下根本用不到 oversample，留 1 无副作用。
NO_OVERSAMPLE=1

# 关闭洗牌（仅 vllm 有此开关）：1 = 传 --disable-shuffle，按文件原序取前 N 条。
#   sglang 无对应开关（恒洗牌），所以开了它反而让两框架样本池不同 → 默认 0。
DISABLE_SHUFFLE=0

# 随机种子（两框架都有 --seed，控制洗牌）。同 seed + 同 num_prompts 下，
# 各自框架内部可复现；但两框架洗牌实现不同，样本集**不保证**逐条相同。
SEED=42

# 仅 sglang 生效的两个参数：设了就等于主动放弃与 vllm 的对齐，脚本会告警。
APPLY_CHAT_TEMPLATE=0        # 1 = sglang bench 客户端侧套 chat template
PROMPT_SUFFIX=""             # 追加到 user prompt 末尾的后缀

# Input_Length 列的占位值（ShareGPT 输入长度不可控，只是个标签，不参与压测）。
#   0 = 变长。想在报表里换个好看的标签可以改，但别填成某个真实长度，会误导。
SHAREGPT_INPUT_LEN_TAG=0
# ───────────────────────────────────────────────────────────────────────────

FLUSH_CACHE=0                 # 1=每轮压测前清 server 缓存（会把 KV hit rate 压到冷启动）

# ── 预热请求数（两框架强制对齐，跨框架可比）──
#   语义同随机版：bench 原生 warmup 一律关掉，改由脚本自己发，保证 4 种组合一致。
WARMUP_REQUESTS=0
WARMUP_OUTPUT_LEN=32          # 预热请求输出长度（对齐 sglang 原生 warmup 的 32 token 上限）
WARMUP_INPUT_LEN=512          # 预热请求输入长度（数据集版没有 INPUT_LEN 可用，单独给）

LOG_SUBDIR="logs_910b_cjb_dsv4flashint8_8_sharegpt"
FILE_PREFIX="dsv4_sharegpt"   # 输出文件名前缀

# ── 压测结束后自动落盘（调用 to_csv.py）配置 ──
RUN_TO_CSV=1
NAS_DIR="/mnt/nas/benchmark_root"          # to_csv 落盘根目录（其下建时间戳目录）
FRAMEWORK_VERSION="0.4.6"                   # server 框架版本 → test_runs.framework_version
GPU_TYPE="910B4-64G"                        # 显卡型号 → test_runs.gpu_type
LAUNCH_CMD="python -m sglang.launch_server --tp-size 8"   # server 启动命令
MODEL_PARAMS_B=""                           # 正常留空，由 config.json 推导
MODEL_WEIGHT_GB=""
MODEL_DTYPE=""
MODEL_CONFIG=""                             # 留空即自动取 "$TOKENIZER/config.json"
BENCH_CMD=""                                # 本版已注入 _autores_dims，无需靠它补维度

# 并发数（数据集版的**唯一**循环维度）
declare -a max_concurrency=(8 16 32 64 128 256 512)
# └────────────────────────────────────────────────────────────────────────┘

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

# ── ShareGPT 参数校验 ──
if [[ -z "$SHAREGPT_PATH" ]]; then
    echo "[ERR] SHAREGPT_PATH 必填：vllm bench 不会自己下载 ShareGPT（只读本地文件），" >&2
    echo "      且两框架必须读同一个文件才可比。下载方式：" >&2
    echo "      huggingface-cli download anon8231489123/ShareGPT_Vicuna_unfiltered \\" >&2
    echo "        ShareGPT_V3_unfiltered_cleaned_split.json --repo-type dataset --local-dir ." >&2
    exit 1
fi
if [[ ! -f "$SHAREGPT_PATH" ]]; then
    echo "[ERR] ShareGPT 数据集文件不存在：$SHAREGPT_PATH" >&2
    exit 1
fi

if [[ "$REQUEST_API" != "completions" && "$REQUEST_API" != "chat" ]]; then
    echo "[ERR] REQUEST_API 只能是 completions | chat，当前=$REQUEST_API" >&2
    exit 1
fi

# 固定输出长度校验：vllm 的 is_valid_sequence 是 prompt>=4 且 prompt+output<=2048，
# output 一旦 >=2045 就没有任何 prompt 能同时满足 → 采样结果为空，bench 跑 0 条请求。
if [[ -n "$SHAREGPT_OUTPUT_LEN" ]]; then
    if ! [[ "$SHAREGPT_OUTPUT_LEN" =~ ^[0-9]+$ ]]; then
        echo "[ERR] SHAREGPT_OUTPUT_LEN 必须是整数或留空，当前=$SHAREGPT_OUTPUT_LEN" >&2
        exit 1
    fi
    if (( SHAREGPT_OUTPUT_LEN < 4 )); then
        echo "[ERR] SHAREGPT_OUTPUT_LEN 必须 >=4（sglang 直接 raise，vllm min_len 也是 4），当前=$SHAREGPT_OUTPUT_LEN" >&2
        exit 1
    fi
    if (( SHAREGPT_OUTPUT_LEN > 2044 )); then
        echo "[ERR] SHAREGPT_OUTPUT_LEN=$SHAREGPT_OUTPUT_LEN 过大：vllm 硬编码 prompt+output<=2048，" >&2
        echo "      会把整个数据集过滤空、跑出 0 条请求。ShareGPT 请控制在 <=2044（推荐 512~1024）；" >&2
        echo "      想压长输出请改用随机数据集版 vllm_sgl_benchs.sh。" >&2
        exit 1
    fi
fi

# sglang 的 --sharegpt-context-len 自动推导，使其与 vllm 那两条硬编码等价：
#   vllm 过滤：prompt<=1024 且 prompt+output<=2048
#           ⇒ prompt <= min(1024, 2048-output)
#   sglang 过滤：prompt+output<=context_len ⇒ prompt <= context_len-output
#   两边相等 ⇒ context_len = min(1024, 2048-output) + output = min(1024+output, 2048)
if [[ -z "$SHAREGPT_CONTEXT_LEN" ]]; then
    if [[ -n "$SHAREGPT_OUTPUT_LEN" ]]; then
        SHAREGPT_CONTEXT_LEN=$(( 1024 + SHAREGPT_OUTPUT_LEN ))
        (( SHAREGPT_CONTEXT_LEN > 2048 )) && SHAREGPT_CONTEXT_LEN=2048
    else
        # 输出长度跟数据集走，只能对齐 prompt+output<=2048 这条；vllm 另有
        # prompt<=1024，sglang 无参数可表达 → 该模式下样本池会略有差异。
        SHAREGPT_CONTEXT_LEN=2048
    fi
    CONTEXT_LEN_AUTO=1
else
    CONTEXT_LEN_AUTO=0
fi

if ! [[ "$WARMUP_REQUESTS" =~ ^[0-9]+$ ]]; then
    echo "[ERR] WARMUP_REQUESTS 必须是非负整数，当前=$WARMUP_REQUESTS" >&2
    exit 1
fi
if ! [[ "$WARMUP_OUTPUT_LEN" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERR] WARMUP_OUTPUT_LEN 必须是正整数，当前=$WARMUP_OUTPUT_LEN" >&2
    exit 1
fi

# ── 依据组合预解析各指标的采集策略（只算一次，语义同随机版）──
#   CAPTURE_KV  : none | sglang_native | scrape_vllm
#   CAPTURE_SPEC: none | native | scrape_vllm
if [[ "$SERVER_FRAMEWORK" == "vllm" ]]; then
    CAPTURE_KV="scrape_vllm"
elif [[ "$BENCH_FRAMEWORK" == "sglang" ]]; then
    CAPTURE_KV="sglang_native"     # server=sglang & bench=sglang
else
    CAPTURE_KV="none"              # server=sglang & bench=vllm
fi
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

# sglang bench 的 backend：既要区分打谁的 server，也要跟 REQUEST_API 对齐。
#   sglang server：sglang-oai(/v1/completions) | sglang-oai-chat(/v1/chat/completions)
#                  两者都支持 --cache-report，且都因 backend 名含 "sglang" 而能读
#                  /server_info 的 avg_spec_accept_length，功能上不打折。
#   vllm server  ：vllm(/v1/completions)       | vllm-chat(/v1/chat/completions)
if [[ "$SERVER_FRAMEWORK" == "sglang" ]]; then
    if [[ "$REQUEST_API" == "chat" ]]; then
        SGLANG_BENCH_BACKEND="sglang-oai-chat"
    else
        SGLANG_BENCH_BACKEND="sglang-oai"
    fi
else
    if [[ "$REQUEST_API" == "chat" ]]; then
        SGLANG_BENCH_BACKEND="vllm-chat"
    else
        SGLANG_BENCH_BACKEND="vllm"
    fi
fi
# vllm bench 的 backend / endpoint
if [[ "$REQUEST_API" == "chat" ]]; then
    VLLM_BENCH_BACKEND="openai-chat"
    VLLM_BENCH_ENDPOINT="/v1/chat/completions"
else
    VLLM_BENCH_BACKEND="openai"
    VLLM_BENCH_ENDPOINT="/v1/completions"
fi

# ── 探测 bench 是否支持关闭原生 warmup（同随机版）──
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

OUT_LEN_DESC="${SHAREGPT_OUTPUT_LEN:-数据集原始回复长度}"
echo "================= 压测配置（ShareGPT）================="
echo "  SERVER_FRAMEWORK = $SERVER_FRAMEWORK"
echo "  BENCH_FRAMEWORK  = $BENCH_FRAMEWORK"
echo "  DEPLOYMENT_MODE  = $DEPLOYMENT_MODE"
echo "  ENDPOINT_MODE    = $ENDPOINT_MODE"
if [[ "$ENDPOINT_MODE" == "url" ]]; then
    echo "  BASE_URL         = $BASE_URL"
else
    echo "  BASE_URL         = $BASE_URL  (host_port: ${SERVER_HOST}:${SERVER_PORT})"
fi
[[ -n "$API_KEY" ]] && echo "  API_KEY          = (已配置，bench/flush/metrics 带 Bearer)"
echo "  DATASET          = sharegpt  ($SHAREGPT_PATH)"
echo "  REQUEST_API      = $REQUEST_API  (vllm: $VLLM_BENCH_BACKEND $VLLM_BENCH_ENDPOINT / sglang: $SGLANG_BENCH_BACKEND)"
echo "  输出长度         = $OUT_LEN_DESC"
if [[ "$CONTEXT_LEN_AUTO" == "1" ]]; then
    echo "  sglang 长度过滤  = --sharegpt-context-len $SHAREGPT_CONTEXT_LEN  (自动推导，等价 vllm 的 prompt<=1024 && prompt+out<=2048)"
else
    echo "  sglang 长度过滤  = --sharegpt-context-len $SHAREGPT_CONTEXT_LEN  (手动指定)"
fi
echo "  SEED             = $SEED   NO_OVERSAMPLE=$NO_OVERSAMPLE   DISABLE_SHUFFLE=$DISABLE_SHUFFLE"
echo "  KV 采集策略      = $CAPTURE_KV"
echo "  spec 采集策略    = $CAPTURE_SPEC"
echo "  FLUSH_CACHE      = $FLUSH_CACHE"
if (( WARMUP_REQUESTS > 0 )); then
    echo "  WARMUP_REQUESTS  = $WARMUP_REQUESTS  (脚本自管，输入≈${WARMUP_INPUT_LEN} / 输出 ${WARMUP_OUTPUT_LEN} token；bench 原生 warmup 关闭)"
else
    echo "  WARMUP_REQUESTS  = 0  (不预热)"
fi
echo "  循环维度         = 仅 concurrency: ${max_concurrency[*]}"
echo "  Input_Length 列  = $SHAREGPT_INPUT_LEN_TAG (占位；真实长度分布见 _autores_dataset)"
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
if [[ "$REQUEST_API" == "chat" && "$CAPTURE_KV" == "sglang_native" ]]; then
    echo "  ⚠ REQUEST_API=chat + sglang 原生 KV：bench 统计的是套 chat template 之前的 prompt token 数，"
    echo "     而 server 报的 cached_tokens 是套模板之后的 → cache_hit_rate 分母偏小，可能算出 >100%。"
    echo "     要干净的 KV 口径请用 REQUEST_API=completions。"
fi
if [[ "$APPLY_CHAT_TEMPLATE" == "1" || -n "$PROMPT_SUFFIX" ]]; then
    echo "  ⚠ APPLY_CHAT_TEMPLATE / PROMPT_SUFFIX 只有 sglang bench 有，vllm 的 ShareGPT 实现无法对应 →"
    echo "     开了之后本次结果只能和同样配置的 sglang run 比，不可与 vllm run 横向比较。"
    [[ "$BENCH_FRAMEWORK" == "vllm" ]] && echo "     当前 BENCH_FRAMEWORK=vllm，这两项会被直接忽略。"
fi
if [[ -z "$SHAREGPT_OUTPUT_LEN" ]]; then
    echo "  ⚠ 输出长度跟数据集走：vllm 另有 prompt<=1024 的硬编码过滤，sglang 无参数可表达 →"
    echo "     两框架样本池会有差异。要严格可比请把 SHAREGPT_OUTPUT_LEN 填成具体数值。"
fi
if [[ "$DISABLE_SHUFFLE" == "1" ]]; then
    echo "  ⚠ DISABLE_SHUFFLE=1 只有 vllm 有，sglang 恒洗牌 → 两框架样本池必然不同，跨框架不可比。"
fi
echo "======================================================="

# ---- 工具函数（flush / metrics 均只打 BASE_URL，与官方 bench 一致）----

# 清空 server 缓存（sglang: /flush_cache；vllm: /reset_prefix_cache）
flush_server_cache() {
    [[ "$FLUSH_CACHE" == "1" ]] || return 0
    if [[ "$SERVER_FRAMEWORK" == "vllm" ]]; then
        curl -s "${CURL_AUTH[@]}" -X POST "${BASE_URL}/reset_prefix_cache" >/dev/null 2>&1 \
            || echo "[WARN] reset_prefix_cache 失败（vllm server 需 VLLM_SERVER_DEV_MODE=1）"
    else
        curl -s "${CURL_AUTH[@]}" -X POST "${BASE_URL}/flush_cache?timeout=60" >/dev/null 2>&1 \
            || echo "[WARN] flush_cache 失败"
    fi
}

# 预热：脚本自己发 WARMUP_REQUESTS 条请求，两框架走同一条 OpenAI 兼容路径
# (/v1/chat/completions)，保证 4 种组合的预热强度一致。预热完再清一次缓存（受
# FLUSH_CACHE 控制），之后调用方才去采 KV 基线，故预热流量不会混进 KV hit rate。
#   $1=本轮并发（输入长度用 WARMUP_INPUT_LEN，数据集版没有可用的 INPUT_LEN）
run_warmup() {
    local conc="$1"
    (( WARMUP_REQUESTS > 0 )) || return 0
    echo "[warmup] ${WARMUP_REQUESTS} 条（input≈${WARMUP_INPUT_LEN} token，max_tokens=${WARMUP_OUTPUT_LEN}，并发≤${conc}）"
    python3 - "$BASE_URL" "$MODEL" "$WARMUP_INPUT_LEN" "$WARMUP_OUTPUT_LEN" \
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
    # 预热后再清一次：FLUSH_CACHE=1 时保证正式压测仍是冷启动。
    flush_server_cache
}

# 抓 BASE_URL 的 vllm prefix cache 累计计数：输出 "queries hits"（抓不到输出空串）
#   ⚠ 这里必须用 awk（或先落变量再喂给 python），不能写成
#       curl ... | python3 - <<'PYEOF'
#     因为 heredoc 是对 fd 0 的重定向，会覆盖管道：python3 - 把 heredoc 当程序体
#     整篇读到 EOF，之后 sys.stdin 已经空了，curl 的 /metrics 输出永远读不到，
#     函数恒返回空串 → 上层恒报 "未取到 prefix cache metrics"。
#   /metrics 不在 vllm 的鉴权前缀（/v1,/v2,/inference,/cohere）内，带不带 Bearer 都能读。
scrape_vllm_prefix_cache() {
    curl -s "${CURL_AUTH[@]}" "${BASE_URL}/metrics" 2>/dev/null | awk '
        /^[[:space:]]*#/ { next }
        NF < 2 { next }
        {
            name = $1
            sub(/\{.*$/, "", name)     # 去掉 {model_name="...",engine="0"} 标签
            if (name == "vllm:prefix_cache_queries_total" || name == "vllm:prefix_cache_queries") {
                q += $NF; found = 1
            } else if (name == "vllm:prefix_cache_hits_total" || name == "vllm:prefix_cache_hits") {
                h += $NF; found = 1
            }
        }
        END { if (found) printf "%.0f %.0f\n", q, h }
    '
}

# 抓 BASE_URL 的 vllm spec decode 累计计数：输出 "drafts draft_tokens accepted"
#   （抓不到 / server 未开投机解码则输出空串——SpecDecodingProm 在
#     speculative_config 为空时直接 early-return，/metrics 里连 spec_decode_* 都没有）
#   ⚠ 必须精确名匹配：spec_decode_num_accepted_tokens_per_pos_total 要排除，
#     否则会被重复计进 accepted。
scrape_vllm_spec_decode() {
    curl -s "${CURL_AUTH[@]}" "${BASE_URL}/metrics" 2>/dev/null | awk '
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
        END { if (found) printf "%.0f %.0f %.0f\n", d, t, a }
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
#   $1=json 文件  $2=百分比(0-100)  $3=bench 框架（决定写哪个 key）
inject_kv_hit_rate() {
    local jf="$1" pct="$2" bench_fw="$3"
    [[ -f "$jf" ]] || { echo "[WARN] 结果文件不存在，跳过 KV 注入: $jf"; return 0; }
    python3 - "$jf" "$pct" "$bench_fw" <<'PYEOF'
import sys, json
jf, pct, bench_fw = sys.argv[1], float(sys.argv[2]), sys.argv[3]
try:
    with open(jf, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception as e:
    print(f"[WARN] 读取 {jf} 失败: {e}"); sys.exit(0)
val = round(pct, 2)
if bench_fw == "sglang":
    cr = data.get("cache_report")
    if not isinstance(cr, dict):
        cr = {}
    cr["cache_hit_rate_pct"] = val
    data["cache_report"] = cr
else:
    data["kv_cache_hit_rate"] = val
with open(jf, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"[OK] KV hit rate={val}% 已注入（key 按 bench={bench_fw}）")
PYEOF
}

# 对 vllm server 抓 KV：压测前后各一次，算 delta 注入（$1=json 文件）
capture_kv_from_vllm_server() {
    local jf="$1"
    if [[ -z "$PC_BEFORE" ]]; then
        echo "[WARN] 未取到压测前 vllm prefix cache metrics，跳过 KV（不强求）"; return 0
    fi
    local pc_after; pc_after="$(scrape_vllm_prefix_cache)"
    if [[ -z "$pc_after" ]]; then
        echo "[WARN] 未取到压测后 vllm prefix cache metrics，跳过 KV（不强求）"; return 0
    fi
    local q0 h0 q1 h1 dq dh
    q0=$(echo "$PC_BEFORE" | awk '{print $1}'); h0=$(echo "$PC_BEFORE" | awk '{print $2}')
    q1=$(echo "$pc_after"  | awk '{print $1}'); h1=$(echo "$pc_after"  | awk '{print $2}')
    dq=$(python3 -c "print($q1-$q0)"); dh=$(python3 -c "print($h1-$h0)")
    if python3 -c "import sys; sys.exit(0 if $dq>0 else 1)"; then
        local pct; pct=$(python3 -c "print($dh/$dq*100.0)")
        inject_kv_hit_rate "$jf" "$pct" "$BENCH_FRAMEWORK"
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

# 把数据集配置 + 实测输入长度分布写进结果 JSON 的 _autores_dataset（非行键、非入库列，
# 纯追溯用）。ShareGPT 的输入长度由数据集决定，Input_Length 列只是占位，真实分布
# 必须留痕，否则事后无从判断两次 run 的负载是否可比。
#   $1=json 文件
inject_dataset_meta() {
    local jf="$1"
    [[ -f "$jf" ]] || { echo "[WARN] 结果文件不存在，跳过 dataset meta 注入: $jf"; return 0; }
    python3 - "$jf" "$SHAREGPT_PATH" "$SHAREGPT_OUTPUT_LEN" "$SHAREGPT_CONTEXT_LEN" \
             "$REQUEST_API" "$APPLY_CHAT_TEMPLATE" "$PROMPT_SUFFIX" \
             "$NO_OVERSAMPLE" "$DISABLE_SHUFFLE" "$SEED" "$BENCH_FRAMEWORK" <<'PYEOF'
import sys, json, statistics
(jf, ds_path, out_len, ctx_len, request_api, apply_tpl,
 prompt_suffix, no_oversample, disable_shuffle, seed, bench_fw) = sys.argv[1:12]
try:
    with open(jf, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception as e:
    print(f"[WARN] 读取 {jf} 失败: {e}"); sys.exit(0)

meta = {
    "dataset_name": "sharegpt",
    "dataset_path": ds_path,
    "sharegpt_output_len": int(out_len) if out_len else None,
    "sharegpt_context_len": int(ctx_len) if ctx_len else None,
    "request_api": request_api,
    "seed": int(seed),
    # 下面几项按 bench 框架标注是否真的生效，避免事后误读
    "apply_chat_template": (apply_tpl == "1") if bench_fw == "sglang" else None,
    "prompt_suffix": (prompt_suffix or None) if bench_fw == "sglang" else None,
    "no_oversample": (no_oversample == "1") if bench_fw == "vllm" else None,
    "disable_shuffle": (disable_shuffle == "1") if bench_fw == "vllm" else None,
}

# 实测输入长度分布：两框架都写 input_lens（sglang 需 --output-details，脚本已传）
lens = [int(x) for x in (data.get("input_lens") or []) if x is not None]
if lens:
    meta["input_len_count"] = len(lens)
    meta["input_len_mean"] = round(statistics.fmean(lens), 2)
    meta["input_len_p50"] = int(statistics.median(lens))
    meta["input_len_min"] = min(lens)
    meta["input_len_max"] = max(lens)

data["_autores_dataset"] = meta
with open(jf, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
if lens:
    print(f"[OK] dataset meta 已注入（实测输入 {len(lens)} 条，"
          f"mean={meta['input_len_mean']} p50={meta['input_len_p50']} "
          f"min={meta['input_len_min']} max={meta['input_len_max']} token）")
else:
    print("[OK] dataset meta 已注入（结果里没有 input_lens，未能统计输入长度分布）")
PYEOF
}

# ---- 主循环：只 sweep concurrency（ShareGPT 的输入长度 / 共享前缀都不可指定）----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INJECT_DIMS="${SCRIPT_DIR}/inject_dims.py"

for CONCURRENCY in "${max_concurrency[@]}"; do
    # 请求条数按并发分档（与随机版同一套档位，便于横向对照）
    if (( CONCURRENCY < 10 )); then
        PROMPTS=50
    elif (( CONCURRENCY < 50 )); then
        PROMPTS=100
    elif (( CONCURRENCY < 100 )); then
        PROMPTS=200
    else
        PROMPTS=300
    fi

    OUT_TAG="${SHAREGPT_OUTPUT_LEN:-nat}"    # nat = native，用数据集原始回复长度
    OUTPUT_FILE="${BASE_LOG_DIR}/${FILE_PREFIX}_sharegpt_c${CONCURRENCY}_o${OUT_TAG}_n${PROMPTS}_${REQUEST_API}.json"
    if [[ -f "$OUTPUT_FILE" ]]; then
        echo "Skipping: $OUTPUT_FILE already exists."
        continue
    fi

    echo -e "\n\n********************start********************"
    echo "[server=$SERVER_FRAMEWORK bench=$BENCH_FRAMEWORK] dataset=sharegpt, concurrency=$CONCURRENCY, prompts=$PROMPTS, output_len=$OUT_LEN_DESC, api=$REQUEST_API"
    echo "Output file: $OUTPUT_FILE"

    # 压测前清缓存（可选，端点按 server 选）
    flush_server_cache

    # 预热（可选）：脚本自管，跑在 KV 基线采样之前，预热流量不进 KV delta
    run_warmup "$CONCURRENCY"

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

    # ── 跑 bench（命令按 BENCH_FRAMEWORK；backend 按 SERVER_FRAMEWORK + REQUEST_API）──
    if [[ "$BENCH_FRAMEWORK" == "vllm" ]]; then
        # vllm bench serve：spec_decode_* 仅在 server=vllm 时由 bench 原生写入 JSON
        #   --sharegpt-output-len 不传就用数据集原始回复长度
        #   --no-oversample：样本不足时不重复采样（重复会制造假的 KV 命中）
        VLLM_DS_ARGS=(--dataset-name sharegpt --dataset-path "$SHAREGPT_PATH")
        [[ -n "$SHAREGPT_OUTPUT_LEN" ]] && VLLM_DS_ARGS+=(--sharegpt-output-len "$SHAREGPT_OUTPUT_LEN")
        [[ "$NO_OVERSAMPLE" == "1" ]]   && VLLM_DS_ARGS+=(--no-oversample)
        [[ "$DISABLE_SHUFFLE" == "1" ]] && VLLM_DS_ARGS+=(--disable-shuffle)
        mapfile -t _VLLM_EP < <(_vllm_endpoint_args)
        vllm bench serve \
            --backend "$VLLM_BENCH_BACKEND" \
            --endpoint "$VLLM_BENCH_ENDPOINT" \
            "${_VLLM_EP[@]}" \
            --tokenizer "$TOKENIZER" \
            --model "$MODEL" \
            "${VLLM_DS_ARGS[@]}" \
            --max-concurrency "$CONCURRENCY" \
            --num-prompts "$PROMPTS" \
            --seed "$SEED" \
            --save-result \
            --result-dir "$BASE_LOG_DIR" \
            --result-filename "$(basename "$OUTPUT_FILE")" \
            --percentile-metrics ttft,tpot,e2el,itl \
            --metric-percentiles 90,95,99 \
            "${WARMUP_OFF[@]}"
    else
        # sglang bench：backend 已按 server + REQUEST_API 解析好
        #   --cache-report 仅在 server=sglang 时加（原生 KV，且只支持 sglang 后端）
        #   accept_length 仅在 backend 名含 sglang（即 server=sglang）时由 bench 自动查 /server_info
        #   --output-details：写入 input_lens/errors/output_lens，供 to_csv 派生 Failed
        #                     计数、供 inject_dataset_meta 统计真实输入长度分布
        #   --warmup-requests 0（WARMUP_OFF）：关掉原生默认的 1 条预热，预热改由 run_warmup 统管
        SGL_EXTRA=()
        [[ "$CAPTURE_KV" == "sglang_native" ]] && SGL_EXTRA+=(--cache-report)
        SGL_DATASET_ARGS=(
            --dataset-name sharegpt
            --dataset-path "$SHAREGPT_PATH"
            --sharegpt-context-len "$SHAREGPT_CONTEXT_LEN"
        )
        [[ -n "$SHAREGPT_OUTPUT_LEN" ]] && SGL_DATASET_ARGS+=(--sharegpt-output-len "$SHAREGPT_OUTPUT_LEN")
        [[ "$APPLY_CHAT_TEMPLATE" == "1" ]] && SGL_DATASET_ARGS+=(--apply-chat-template)
        [[ -n "$PROMPT_SUFFIX" ]] && SGL_DATASET_ARGS+=(--prompt-suffix "$PROMPT_SUFFIX")
        mapfile -t _SGL_EP < <(_sglang_endpoint_args)
        python3 -m sglang.bench_serving --backend "$SGLANG_BENCH_BACKEND" \
            "${_SGL_EP[@]}" \
            "${SGL_DATASET_ARGS[@]}" \
            --max-concurrency "$CONCURRENCY" \
            --num-prompts "$PROMPTS" \
            --tokenizer "$TOKENIZER" \
            --seed "$SEED" \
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
    #   ⚠ Input_Length 这一注入是**必须的**，不是可选优化：sglang bench 会把
    #     --random-input-len 的默认值（1024）无条件回显进结果 JSON 的
    #     random_input_len，而 to_csv 正是按这个 key 取 Input_Length。不覆盖就会
    #     把一个压根没用上的 1024 当成真实输入长度落库。
    #   Prefix_Rate 固定 0.0：ShareGPT 无人工共享前缀，与随机版 PREFIX_RATE=0.0 同义。
    if [[ -f "$OUTPUT_FILE" ]]; then
        python3 "$INJECT_DIMS" "$OUTPUT_FILE" --kind text \
            --random-input-len "$SHAREGPT_INPUT_LEN_TAG" --prefix-rate 0.0 \
            || echo "[WARN] inject_dims 失败（不阻断）"
        inject_dataset_meta "$OUTPUT_FILE"
    fi

    echo "********************end********************"
    sleep 10
done
echo -e "\n\n>>>>>>>>>>>>>>>>end-end-end>>>>>>>>>>>>>>>>"

# ── 全部压测跑完，自动落盘（to_csv.py）──
if [[ "$RUN_TO_CSV" == "1" ]]; then
    if [[ "$FLUSH_CACHE" == "1" ]]; then
        BENCH_FLUSH_CACHE="true"
    else
        BENCH_FLUSH_CACHE="false"
    fi
    TO_CSV="${SCRIPT_DIR}/to_csv.py"
    echo -e "\n[to_csv] 落盘：kind=text server=$SERVER_FRAMEWORK bench=$BENCH_FRAMEWORK flush_cache=$BENCH_FLUSH_CACHE dataset=sharegpt deployment=$DEPLOYMENT_MODE"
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
    # MODEL_CONFIG 留空就按 TOKENIZER 拼：bench 必须传 --tokenizer，而它就是模型目录。
    RESOLVED_MODEL_CONFIG="$MODEL_CONFIG"
    if [[ -z "$RESOLVED_MODEL_CONFIG" && -n "$TOKENIZER" ]]; then
        RESOLVED_MODEL_CONFIG="${TOKENIZER%/}/config.json"
        echo "[to_csv] MODEL_CONFIG 未配置，按 TOKENIZER 推出：$RESOLVED_MODEL_CONFIG"
    fi
    if [[ -f "$RESOLVED_MODEL_CONFIG" ]]; then
        TO_CSV_ARGS+=(--model-config "$RESOLVED_MODEL_CONFIG")
    else
        echo "[WARN] 找不到模型 config.json：${RESOLVED_MODEL_CONFIG:-<未配置且 TOKENIZER 为空>}"
        echo "       context_length / dtype / quantization 等列将留空；"
        echo "       且除非设置 MODEL_PARAMS_B，to_csv 会因无法确定参数量而失败。"
    fi
    if [[ "$DEPLOYMENT_MODE" == "pd_disagg" ]]; then
        TO_CSV_ARGS+=(--prefill-cmd "$PREFILL_CMD" --decode-cmd "$DECODE_CMD")
        [[ -n "$ROUTER_CMD" ]] && TO_CSV_ARGS+=(--router-cmd "$ROUTER_CMD")
    else
        TO_CSV_ARGS+=(--launch-cmd "$LAUNCH_CMD")
    fi
    python3 "$TO_CSV" "${TO_CSV_ARGS[@]}" \
        || echo "[WARN] to_csv.py 落盘失败，请检查参数（可手动重跑，日志已在 $BASE_LOG_DIR）"
fi
