#!/bin/bash
# ============================================================================
# vLLM KV 缓存分层命中压测脚本（支持两种部署，配置区 CACHE_BACKEND 选择）
# ----------------------------------------------------------------------------
# 目标：不仅测 TTFT，还要知道 KV 具体从哪一层来。
#
#   CACHE_BACKEND=offloading（当前线上）：vLLM 自带 OffloadingConnector + TieringOffloadingSpec
#     · GPU = 显卡 prefix cache；CPU = cpu_bytes_to_use 那一层；SSD = secondary_tiers 的文件层
#     · 分层数据来自 vLLM /metrics 的 vllm:prompt_tokens_cached_by_source，按轮统计，不能按条拆
#     · 不需要 LMCache server、OTel collector
#
#   CACHE_BACKEND=lmcache：vLLM + LMCache（multiprocess 模式）
#     · L1 = LMCache CPU 内存；L2 = L1 之外的 adapter（本地 SSD / NAS / 远端，不单指 SSD）
#     · 每条请求的 L1/L2 拆分来自 LMCache tracing（见下文）；GPU 层同样按轮从 vLLM /metrics 统计
#
# 压测流程（和旧脚本完全不同），按 (长度 × prefix_rate) 组合逐个进行：
#   ① 生成：只生成当前组合所需的预热 prompt（JSONL）。
#   ② 预热：把这组 prompt 全部打一遍，把 KV 写进 L1/L2。
#           条数按官方口径“20K × 1000 条可写到 SSD 那一层”换算：
#             N ≈ 20480×1000 / (长度 × (1 − prefix_rate))，按 100 四舍五入
#           （同一组合内共享前缀只存一份，所以按“非共享 token 总量”对齐）。
#   ③ 压测：按并发 1/2/4/8/16 分类，每档重复 REPEATS 次；每次从【②已经发过的预热 prompt】
#           里取一段本组合内还没在压测中用过的（逐 token 与预热相同 → 能命中已写入的 KV）。
#   ④ 清理：删掉该组合的 JSONL，再进入下一个组合。
#           生成是确定性的（固定 seed），中断后重跑会生成同样的 prompt，已完成的轮次自动跳过。
#   ⑤ 清缓存：offloading 模式调 /reset_prefix_cache?reset_external=true，清显卡 + CPU 层；
#           lmcache 模式清显卡（/reset_prefix_cache）+ LMCache L1 内存（/cache/clear）；
#           填了 L2_SSD_DIR 时再删除 SSD 缓存目录下的文件（两种模式都是）；下一组从干净状态开始。
#
# 为什么用 custom 数据集而不是 --dataset-name random：
#   random 数据集的 prompt 依赖 --num-prompts（rng 一次抽 num_prompts 个 offset），
#   预热 5000 条、压测 50 条生成的是两批完全不同的 prompt，根本命中不了。
#   所以每个组合先用 vLLM 自带 RandomDataset 生成预热 prompt 存成 JSONL，预热和压测都从它取。
#
# （仅 lmcache 模式）每条请求的 L1/L2 拆分怎么拿到：
#   LMCache MP server 开 --enable-tracing 后，每个请求有一个 mp.lookup_prefetch span
#   （来自 MP_LOOKUP_PREFETCH_END），属性里有 session_id(=vLLM request_id)、
#   requested_tokens / hit_tokens / l1_hit_tokens / l2_hit_tokens。
#   本脚本给每条请求设 x-request-id = <tag>__q<序号>，vLLM 把它带进内部 request_id，
#   Excel 汇总时据此把 span 和 bench 的每条请求（TTFT）对上。
#
# 依赖：vllm（bench + RandomDataset）、python3、curl；Excel 需要 openpyxl（没有就出 CSV）。
# ============================================================================
#
# ┌──────────── 服务端启动示例 A：CACHE_BACKEND=offloading（本脚本不负责启动）────────────┐
#
# 只需在原启动命令前加 VLLM_SERVER_DEV_MODE=1（否则没有 /reset_prefix_cache，清不了缓存），
# 其余参数不用改；vllm:prompt_tokens_cached_by_source 默认就会上报（不要加 --disable-log-stats）。
#
#   VLLM_SERVER_DEV_MODE=1 \
#   vllm serve --model /model --served-model-name Qwen3.8-27B-FP8 --host 0.0.0.0 --port 18004 \
#     --tensor-parallel-size 1 --max-model-len 200000 --max-num-seqs 512 \
#     --max-num-batched-tokens 8192 --gpu-memory-utilization 0.90 \
#     --enable-prefix-caching --dtype auto --trust-remote-code \
#     --default-chat-template-kwargs '{"enable_thinking":false}' --mamba-cache-mode align \
#     --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both",
#       "kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec",
#         "cpu_bytes_to_use":107374182400,"eviction_policy":"lru","offload_prompt_only":true,
#         "secondary_tiers":[{"type":"AI90FSLRUTier","module_path":"ai190_fs_lru_tier",
#           "root_dir":"/lmcache/cache/vllm_offload_v106","n_read_threads":32,"n_write_threads":16,
#           "max_bytes":429496729600,"eviction_trigger_watermark":0.90,
#           "eviction_target_watermark":0.75,"min_free_bytes":0}]}}' \
#     ...（其余参数保持原样）
#
# 验证：curl -s localhost:18004/metrics | grep prompt_tokens_cached_by_source
#       curl -X POST 'localhost:18004/reset_prefix_cache?reset_external=true'   # 应返回 {"success":true}
#
# └────────────────────────────────────────────────────────────────────────────┘
#
# ┌──────────── 服务端启动示例 B：CACHE_BACKEND=lmcache（本脚本不负责启动）────────────┐
#
# ── 0) OTel Collector：接收 LMCache 的 OTLP，trace 落成 JSONL，metrics 暴露到 :8889 ──
#   mkdir -p /data/lmcache_traces
#   docker run -d --name lmc-otelcol --network host \
#     -v $PWD/lmcache_tier_otelcol.yaml:/etc/otelcol.yaml:ro \
#     -v /data/lmcache_traces:/lmcache_traces \
#     otel/opentelemetry-collector-contrib:latest --config=/etc/otelcol.yaml
#
# ── 1) LMCache MP server：tracing 必须同时开下面两个 flag，缺一个都拿不到 span ──
#   --enable-tracing        注册 tracing subscriber（默认关）
#   --otlp-endpoint URL     span 只能经 OTLP 推出去，没有本地兜底；不设会直接启动报错
#   OTEL_BSP_*              OTel SDK 的 BatchSpanProcessor 参数：默认队列只有 2048，
#                           高并发/预热时会丢 span，调大
#   use_odirect=true        L2 读写绕过 OS page cache，否则“L2 命中”可能其实是从内存页缓存读的
#
#   OTEL_SERVICE_NAME=lmcache \
#   OTEL_BSP_MAX_QUEUE_SIZE=262144 \
#   OTEL_BSP_MAX_EXPORT_BATCH_SIZE=4096 \
#   OTEL_BSP_SCHEDULE_DELAY=1000 \
#   lmcache server \
#     --host 0.0.0.0 --port 6555 --http-port 8080 \
#     --chunk-size 256 \
#     --l1-size-gb 200 --eviction-policy LRU \
#     --l2-adapter '{"type":"fs","base_path":"/mnt/nvme/lmcache_l2","use_odirect":true}' \
#     --l2-store-policy default --l2-prefetch-policy default \
#     --enable-tracing \
#     --otlp-endpoint http://127.0.0.1:4317
#   # L1 大小要和官方客服给“20K×1000 条到 SSD”时假设的一致，否则预热条数要按比例调 BASE_NUM。
#   # 开了 --otlp-endpoint 后，LMCache 的 metrics 也改为推给 collector（:8889），不再自己开 :9090。
#
# ── 2) vLLM serve：用 LMCacheMPConnector 连上面的 server ──
#   vllm serve /path/to/model \
#     --served-model-name my-model \
#     --port 8000 \
#     --tensor-parallel-size 8 \
#     --max-model-len 66560 \
#     --kv-transfer-config '{
#       "kv_connector": "LMCacheMPConnector",
#       "kv_role": "kv_both",
#       "kv_load_failure_policy": "recompute",
#       "kv_connector_extra_config": {
#         "lmcache.mp.host": "tcp://127.0.0.1",
#         "lmcache.mp.port": 6555
#       }
#     }'
#   # 可选：--no-enable-prefix-caching 关掉显卡 prefix cache，所有命中都走 LMCache，
#   #       L1/L2 拆分最干净；保留则 GPU 命中看 Excel 里的 vllm_gpu_hit_* 列。
#   # 必须：vLLM 启动前 export VLLM_SERVER_DEV_MODE=1，否则没有 /reset_prefix_cache，
#   #       每组跑完清显卡缓存（CLEAR_AFTER_CELL）和 RESET_GPU_PREFIX_CACHE 都会失败。
#   # max-model-len 要 ≥ 65536 + OUTPUT_LEN（64k 那档）。
# └────────────────────────────────────────────────────────────────────────────┘

# ┌──────────────────────────── 配置区（改这里）────────────────────────────┐
CACHE_BACKEND="offloading"                # offloading=vLLM 自带 OffloadingConnector（当前线上）| lmcache

BASE_URL="http://127.0.0.1:18004"         # vLLM 地址（直连，不要经过会改写 x-request-id 的网关）
MODEL="Qwen3.8-27B-FP8"                   # 与 --served-model-name 一致
TOKENIZER="/model"                        # 模型目录（含 tokenizer），压测机上的路径
TOKENIZER_MODE="auto"
TRUST_REMOTE_CODE=1
API_KEY=""                                # 可选 Bearer（留空=无鉴权）

# ── 以下三项只在 CACHE_BACKEND=lmcache 时使用 ──
LMCACHE_METRICS_URL="http://127.0.0.1:8889/metrics"    # collector 的 prometheus exporter（留空=不抓）
TRACE_GLOB="/data/lmcache_traces/traces*.jsonl"         # collector file exporter 写出的 trace
LMCACHE_HTTP_URL="http://127.0.0.1:8080"                # lmcache server 的 --http-port（清 L1 用）

# ── 长度 × prefix_rate（4k/8k/16k/20k/32k/64k 都按 1K=1024）──
declare -a LENGTHS=(4096 8192 16384 20480 32768 65536)
declare -a PREFIX_RATES=(0 0.5 0.8)

# ── 预热条数换算口径：BASE_LEN × BASE_NUM 个“非共享 token”可以写到 SSD 那一层 ──
BASE_LEN=20480
BASE_NUM=1000
WARMUP_CONC=16                            # 预热并发（只为写 KV，越快越好）

# ── 阶段 2：按并发分类，每档重复多次 ──
declare -a CONCURRENCIES=(1 2 4 8 16)
REPEATS=3
BENCH_PROMPTS_PER_SLOT=10                 # 每轮请求数 = max(并发 × 本值, 下限)
BENCH_PROMPTS_MIN=50

OUTPUT_LEN=8                              # 只关心首 token
SEED=12345

KEEP_DATASET=0                            # 1=组合跑完后保留预热 JSONL（默认删掉省磁盘）

# ── 每个组合跑完后清缓存，让下一组从干净状态开始 ──
CLEAR_AFTER_CELL=1                        # 1=清显卡 + 内存层（offloading：CPU 层；lmcache：LMCache L1）
CLEAR_RETRIES=10                          # vLLM 有 block 被占用时 reset 会失败，重试次数（间隔 3s）
L2_SSD_DIR=""                             # SSD 缓存目录：
                                          #   offloading 模式填 secondary_tiers 的 root_dir，例如
                                          #     "/lmcache/cache/vllm_offload_v106"
                                          #   lmcache 模式填 --l2-adapter 的 base_path
                                          # 填了：每组清缓存时删除该目录下的所有文件（目录本身保留）
                                          # 留空：不清 SSD；下一组 prompt 不同，旧数据不会被误命中，只占容量
                                          # 只删本机目录：压测脚本要和 vLLM 在同一台机器/容器里
RESET_GPU_PREFIX_CACHE=0                  # 1=阶段 2 每轮前清 vLLM 显卡 prefix cache（需 VLLM_SERVER_DEV_MODE=1）
METRICS_SETTLE_SEC=""                     # 每轮结束后等多久再抓 metrics；留空=自动
                                          #   （offloading 3s；lmcache 15s，等 LMCache 推 metrics/span，周期 10s）
SLEEP_BETWEEN=2

LOG_SUBDIR="logs_kv_tier"
EXCEL_OUT="kv_tier_bench.xlsx"
# └──────────────────────────────────────────────────────────────────────────┘

set -u
case "$CACHE_BACKEND" in
    offloading) : "${METRICS_SETTLE_SEC:=3}" ;;
    lmcache)    : "${METRICS_SETTLE_SEC:=15}" ;;
    *) echo "[ERR] CACHE_BACKEND 只能是 offloading 或 lmcache：$CACHE_BACKEND" >&2; exit 1 ;;
esac
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="${SCRIPT_DIR}/lmcache_tier_tools.py"
BASE_LOG_DIR="${SCRIPT_DIR}/${LOG_SUBDIR}"
DATA_DIR="${BASE_LOG_DIR}/datasets"
METRICS_DIR="${BASE_LOG_DIR}/metrics"
mkdir -p "$DATA_DIR" "$METRICS_DIR"

# 同一个日志目录复用同一个 RUN_ID，断点续跑时 tag 不变；只能含 [A-Za-z0-9_.]
if [[ -f "${BASE_LOG_DIR}/.run_id" ]]; then
    RUN_ID="$(cat "${BASE_LOG_DIR}/.run_id")"
else
    RUN_ID="t$(date +%Y%m%d%H%M%S)"
    echo "$RUN_ID" > "${BASE_LOG_DIR}/.run_id"
fi

CURL_AUTH=()
if [[ -n "$API_KEY" ]]; then
    export OPENAI_API_KEY="$API_KEY"
    CURL_AUTH=(-H "Authorization: Bearer ${API_KEY}")
fi
TRC_FLAG=()
[[ "$TRUST_REMOTE_CODE" == "1" ]] && TRC_FLAG=(--trust-remote-code)

# ── 工具：预热条数 = BASE_LEN×BASE_NUM / (L×(1−r))，按 100 四舍五入，至少 100 ──
calc_warm_n() {
    awk -v L="$1" -v r="$2" -v bl="$BASE_LEN" -v bn="$BASE_NUM" 'BEGIN{
        n = bl * bn / (L * (1 - r)); n = int(n / 100 + 0.5) * 100
        if (n < 100) n = 100; printf "%d", n }'
}
calc_prefix_len() { awk -v L="$1" -v r="$2" 'BEGIN{printf "%d", L * r + 0.5}'; }
rate_tag()        { awk -v r="$1" 'BEGIN{printf "%.4g", r + 0}'; }
cell_seed()       { awk -v s="$SEED" -v L="$1" -v r="$2" 'BEGIN{printf "%d", s + L + int(r * 1000 + 0.5)}'; }
bench_n() {
    local c="$1" warm_n="$2" n=$(( $1 * BENCH_PROMPTS_PER_SLOT ))
    (( n < BENCH_PROMPTS_MIN )) && n=$BENCH_PROMPTS_MIN
    (( n > warm_n )) && n=$warm_n
    echo "$n"
}
dataset_path() { echo "${DATA_DIR}/warm_L$1_r$(rate_tag "$2").jsonl"; }
now_ts()       { python3 -c 'import time; print(f"{time.time():.3f}")'; }

# ── 工具：清缓存（重试到 success=true）──
#   offloading：/reset_prefix_cache?reset_external=true → 显卡 + CPU 层（vLLM 有意不清文件层）
#   lmcache：   /reset_prefix_cache → 显卡；再 /cache/clear → LMCache L1
#   两种模式：L2_SSD_DIR 非空时删除 SSD 目录下的文件（放在 reset 之后，reset 会先等在途读写完成）
clear_caches() {
    local i resp ok=0 url="${BASE_URL%/}/reset_prefix_cache" what="显卡 prefix cache"
    if [[ "$CACHE_BACKEND" == "offloading" ]]; then
        url="${url}?reset_external=true"; what="显卡 prefix cache + CPU offload 层"
    fi
    for (( i = 1; i <= CLEAR_RETRIES; i++ )); do
        resp=$(curl -s ${CURL_AUTH[@]+"${CURL_AUTH[@]}"} -X POST "$url" 2>/dev/null)
        if [[ "$resp" == *'"success":true'* || "$resp" == *'"success": true'* ]]; then
            ok=1; break
        fi
        echo "[clear] vLLM reset_prefix_cache 未成功（${resp:-无响应}），${i}/${CLEAR_RETRIES}，3s 后重试"
        sleep 3
    done
    if (( ok )); then
        echo "[clear] vLLM ${what} 已清空"
    else
        echo "[WARN] vLLM reset_prefix_cache 一直失败（检查 VLLM_SERVER_DEV_MODE=1、是否还有请求在跑）"
    fi

    if [[ "$CACHE_BACKEND" == "lmcache" ]]; then
        resp=$(curl -s -X POST "${LMCACHE_HTTP_URL%/}/cache/clear" \
            -H "Content-Type: application/json" -d '{"tier":"l1","force":false}' 2>/dev/null)
        if [[ "$resp" == *'"status":"ok"'* || "$resp" == *'"status": "ok"'* ]]; then
            echo "[clear] LMCache L1 内存已清空"
        else
            echo "[WARN] LMCache /cache/clear 失败（${resp:-无响应}），检查 LMCACHE_HTTP_URL"
        fi
    fi

    [[ -n "$L2_SSD_DIR" ]] && clear_ssd_dir "$L2_SSD_DIR"
    return 0
}

# ── 工具：删除 SSD 缓存目录下的所有文件（目录本身保留），带路径安全检查 ──
clear_ssd_dir() {
    local dir="${1%/}"
    if [[ "$dir" != /* ]]; then
        echo "[WARN] L2_SSD_DIR 必须是绝对路径，跳过：$1"; return 1
    fi
    case "$dir" in
        ""|/|/bin|/boot|/dev|/etc|/home|/lib|/lib64|/opt|/proc|/root|/sbin|/sys|/tmp|/usr|/var|/mnt|/data)
            echo "[WARN] L2_SSD_DIR 指向系统目录或挂载根目录，拒绝删除：$1"; return 1 ;;
    esac
    if [[ ! -d "$dir" ]]; then
        echo "[WARN] L2_SSD_DIR 不存在或不是目录，跳过：$dir"; return 1
    fi
    local before_n before_sz
    before_n=$(find "$dir" -mindepth 1 -type f 2>/dev/null | wc -l | tr -d ' ')
    before_sz=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    if find "$dir" -mindepth 1 -delete 2>/dev/null; then
        echo "[clear] SSD 缓存已清空：$dir（删除 ${before_n} 个文件，约 ${before_sz}）"
    else
        echo "[WARN] 清空 $dir 时部分文件删除失败（检查权限，或缓存服务是否正在写入）"
    fi
}

scrape() {
    local extra=()
    [[ "$CACHE_BACKEND" == "lmcache" && -n "$LMCACHE_METRICS_URL" ]] && extra=(--url "$LMCACHE_METRICS_URL")
    python3 "$TOOLS" scrape --url "${BASE_URL%/}/metrics" ${extra[@]+"${extra[@]}"} \
        --api-key "$API_KEY" --out "$1"
}

# ── 工具：跑一轮 vllm bench serve（custom 数据集，逐条带 x-request-id=<tag>__q<i>）──
# $1=phase $2=dataset $3=num_prompts $4=concurrency $5=tag $6=result_name
# $7=rep $8=length $9=prefix_rate $10=prefix_len $11=idx_file(可空)
run_one() {
    local phase="$1" ds="$2" n="$3" conc="$4" tag="$5" name="$6"
    local rep="$7" L="$8" r="$9" plen="${10}" idx_file="${11:-}"
    local result="${BASE_LOG_DIR}/${name}"
    if [[ -f "$result" ]]; then
        echo "[skip] 已存在: ${name}"
        return 0
    fi
    echo -e "\n---- [${phase}] L=${L} r=${r} conc=${conc} rep=${rep} n=${n} tag=${tag} ----"

    if [[ "$phase" == "bench" && "$RESET_GPU_PREFIX_CACHE" == "1" ]]; then
        curl -s ${CURL_AUTH[@]+"${CURL_AUTH[@]}"} -X POST "${BASE_URL%/}/reset_prefix_cache" >/dev/null 2>&1 \
            || echo "[WARN] reset_prefix_cache 失败（需 VLLM_SERVER_DEV_MODE=1）"
        sleep 1
    fi

    local before="${METRICS_DIR}/${name%.json}.before.json"
    local after="${METRICS_DIR}/${name%.json}.after.json"
    scrape "$before"
    local t0; t0=$(now_ts)

    local args=(
        --backend openai
        --base-url "${BASE_URL%/}"
        --endpoint /v1/completions
        --model "$MODEL"
        --tokenizer "$TOKENIZER"
        --tokenizer-mode "$TOKENIZER_MODE"
        ${TRC_FLAG[@]+"${TRC_FLAG[@]}"}
        --dataset-name custom
        --dataset-path "$ds"
        --custom-output-len "$OUTPUT_LEN"
        --skip-chat-template
        --disable-shuffle
        --num-prompts "$n"
        --max-concurrency "$conc"
        --request-id-prefix "${tag}__q"
        --ignore-eos
        --seed "$SEED"
        --save-result
        --save-detailed
        --result-dir "$BASE_LOG_DIR"
        --result-filename "$name"
        --percentile-metrics ttft,tpot,e2el,itl
        --metric-percentiles 50,90,99
    )
    vllm bench serve "${args[@]}" --num-warmups 0 2>/dev/null || vllm bench serve "${args[@]}"

    local t1; t1=$(now_ts)
    sleep "$METRICS_SETTLE_SEC"
    scrape "$after"

    local dims
    dims=$(printf '{"phase":"%s","tag":"%s","run_id":"%s","concurrency":%d,"rep":%d,"input_len":%d,"prefix_rate":%s,"prefix_len":%d,"num_prompts":%d,"dataset":"%s","idx_file":"%s","t_start":%s,"t_end":%s}' \
        "$phase" "$tag" "$RUN_ID" "$conc" "$rep" "$L" "$r" "$plen" "$n" "$ds" "$idx_file" "$t0" "$t1")
    python3 "$TOOLS" inject --result "$result" --dims "$dims" --before "$before" --after "$after"
}

# ── 打印预热计划 ──
echo "================= KV 缓存分层命中压测 ================="
echo "  CACHE_BACKEND   = $CACHE_BACKEND"
echo "  BASE_URL        = $BASE_URL   MODEL = $MODEL"
echo "  RUN_ID          = $RUN_ID   KEEP_DATASET = $KEEP_DATASET"
if [[ "$CACHE_BACKEND" == "lmcache" ]]; then
    echo "  LMCache metrics = ${LMCACHE_METRICS_URL:-（不抓）}"
    echo "  TRACE_GLOB      = $TRACE_GLOB"
fi
echo "  清缓存          = CLEAR_AFTER_CELL=$CLEAR_AFTER_CELL   SSD 目录 = ${L2_SSD_DIR:-（未填写，不清 SSD）}"
echo "  CONCURRENCIES   = ${CONCURRENCIES[*]}   REPEATS = $REPEATS"
echo "  预热口径        = ${BASE_LEN} × ${BASE_NUM}，按 100 四舍五入"
printf "  %-8s" "len\\rate"; for r in "${PREFIX_RATES[@]}"; do printf "%10s" "$r"; done; echo
TOTAL_WARM=0
for L in "${LENGTHS[@]}"; do
    printf "  %-8s" "$L"
    for r in "${PREFIX_RATES[@]}"; do
        n=$(calc_warm_n "$L" "$r"); TOTAL_WARM=$((TOTAL_WARM + n))
        printf "%10s" "$n"
    done
    echo
done
echo "  预热总请求数    = $TOTAL_WARM"
echo "  日志目录        = $BASE_LOG_DIR"
echo "========================================================"

# ── 预检：分层指标是否上报、清缓存接口是否可用（缺 VLLM_SERVER_DEV_MODE=1 时这里就会停）──
if ! curl -s ${CURL_AUTH[@]+"${CURL_AUTH[@]}"} "${BASE_URL%/}/metrics" | grep -q '^vllm:prompt_tokens_cached_by_source'; then
    echo "[WARN] ${BASE_URL%/}/metrics 里没有 vllm:prompt_tokens_cached_by_source，Excel 的分层列会为空"
    echo "       （检查服务地址；vLLM 版本是否太旧；是否加了 --disable-log-stats）"
fi
if [[ "$CLEAR_AFTER_CELL" == "1" ]]; then
    code=$(curl -s -o /dev/null -w '%{http_code}' ${CURL_AUTH[@]+"${CURL_AUTH[@]}"} -X POST "${BASE_URL%/}/reset_prefix_cache")
    if [[ "$code" == "404" ]]; then
        echo "[ERR] ${BASE_URL%/}/reset_prefix_cache 返回 404：vLLM 启动时没有设置 VLLM_SERVER_DEV_MODE=1。" >&2
        echo "      请加上后重启服务，或把 CLEAR_AFTER_CELL 设为 0（不清缓存）再跑。" >&2
        exit 1
    fi
    echo "[preflight] 开跑前先清一次缓存，保证第一组也从空白状态开始"
    clear_caches
fi

# ── 某组合的所有结果文件是否都已存在（断点续跑时整组跳过，连数据都不用生成）──
cell_done() {
    local L="$1" RT; RT=$(rate_tag "$2")
    [[ -f "${BASE_LOG_DIR}/warmup_L${L}_r${RT}.json" ]] || return 1
    local C rep
    for C in "${CONCURRENCIES[@]}"; do
        for (( rep = 1; rep <= REPEATS; rep++ )); do
            [[ -f "${BASE_LOG_DIR}/bench_c${C}_rep${rep}_L${L}_r${RT}.json" ]] || return 1
        done
    done
    return 0
}

# ── 主循环：每个 (长度, prefix_rate) 组合：生成 → 预热 → 按并发压测 → 删数据 ──
for L in "${LENGTHS[@]}"; do
  for r in "${PREFIX_RATES[@]}"; do
    RT=$(rate_tag "$r")
    WARM_N=$(calc_warm_n "$L" "$r")
    PLEN=$(calc_prefix_len "$L" "$r")
    DS="$(dataset_path "$L" "$r")"
    echo -e "\n\n==================== 组合 L=${L} prefix_rate=${r}（预热 ${WARM_N} 条）===================="

    if cell_done "$L" "$r"; then
        echo "[skip] 该组合的预热和全部并发轮次都已完成"
        continue
    fi

    # ① 只生成本组合的预热 prompt（已生成且参数一致会跳过）
    python3 "$TOOLS" gen --tokenizer "$TOKENIZER" --tokenizer-mode "$TOKENIZER_MODE" ${TRC_FLAG[@]+"${TRC_FLAG[@]}"} \
        --length "$L" --prefix-len "$PLEN" --num "$WARM_N" --seed "$(cell_seed "$L" "$r")" \
        --output-len "$OUTPUT_LEN" --out "$DS" \
        || { echo "[ERR] 生成 L=$L r=$r 失败" >&2; exit 1; }

    # ② 预热：本组合全部 prompt 打一遍
    run_one warmup "$DS" "$WARM_N" "$WARMUP_CONC" \
        "${RUN_ID}_wu_L${L}_r${RT}" "warmup_L${L}_r${RT}.json" 0 "$L" "$r" "$PLEN"
    sleep "$SLEEP_BETWEEN"

    # ③ 按并发分类压测：每轮都从 ② 的预热 prompt 里抽，按固定随机排列依次取不重叠的一段
    #   offset = Σ(排在前面的并发档的请求数 × REPEATS) + (rep−1) × 本档请求数
    for ci in "${!CONCURRENCIES[@]}"; do
        C="${CONCURRENCIES[$ci]}"
        N=$(bench_n "$C" "$WARM_N")
        for (( rep = 1; rep <= REPEATS; rep++ )); do
            OFFSET=0
            for (( j = 0; j < ci; j++ )); do
                OFFSET=$(( OFFSET + $(bench_n "${CONCURRENCIES[$j]}" "$WARM_N") * REPEATS ))
            done
            OFFSET=$(( OFFSET + (rep - 1) * N ))

            NAME="bench_c${C}_rep${rep}_L${L}_r${RT}"
            SUB="${DATA_DIR}/${NAME}.jsonl"
            if [[ ! -f "${BASE_LOG_DIR}/${NAME}.json" ]]; then
                python3 "$TOOLS" subset --src "$DS" --n "$N" \
                    --perm-seed "$(cell_seed "$L" "$r")" --offset "$OFFSET" --out "$SUB" \
                    || { echo "[WARN] 取子集失败，跳过 $NAME"; continue; }
            fi
            run_one bench "$SUB" "$N" "$C" "${RUN_ID}_c${C}_rep${rep}_L${L}_r${RT}" "${NAME}.json" \
                "$rep" "$L" "$r" "$PLEN" "${SUB}.idx.json"
            rm -f "$SUB"
            sleep "$SLEEP_BETWEEN"
        done
    done

    # ④ 清理本组合数据（.idx.json 保留，Excel 要用它标注每条在预热中的序号）
    if [[ "$KEEP_DATASET" != "1" ]]; then
        rm -f "$DS" "${DS}.meta.json"
        echo "[clean] 已删除 $(basename "$DS")"
    fi

    # ⑤ 清缓存：显卡 + 内存层（offloading：CPU 层；lmcache：LMCache L1），L2_SSD_DIR 非空时再清 SSD 目录
    if [[ "$CLEAR_AFTER_CELL" == "1" ]]; then
        sleep "$SLEEP_BETWEEN"
        clear_caches
    fi
  done
done

echo -e "\n\n>>>>>>>>>> 压测完成，汇总 Excel >>>>>>>>>>"
EXCEL_ARGS=(--input-dir "$BASE_LOG_DIR" --backend "$CACHE_BACKEND" --output "${BASE_LOG_DIR}/${EXCEL_OUT}")
if [[ "$CACHE_BACKEND" == "lmcache" ]]; then
    sleep "$METRICS_SETTLE_SEC"
    EXCEL_ARGS+=(--trace "$TRACE_GLOB")
fi
python3 "$TOOLS" excel "${EXCEL_ARGS[@]}" \
    || echo "[WARN] Excel 汇总失败（JSON 在 $BASE_LOG_DIR，可手动重跑：python3 $TOOLS excel ${EXCEL_ARGS[*]}）"
