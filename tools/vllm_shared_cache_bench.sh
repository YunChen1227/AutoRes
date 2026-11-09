#!/bin/bash
# ============================================================================
# vLLM 分布式共享 KV 缓存（distributed shared KV cache）专项压测脚本
# ----------------------------------------------------------------------------
# 目标：验证“跨实例共享前缀缓存”是否生效，即——
#   1) 先把一条（带共享前缀的）请求打到【第 1 个服务】，它冷算 prefix 并把 KV
#      写入共享池（LMCache / Mooncake / vLLM KV-offloading 的 CPU/远端池）；
#   2) 随后把【完全相同】的请求依次打到【其余 N-1 个服务】，它们本地是冷的，
#      但能从共享池把 prefix 的 KV 拉回来，省掉重算 → TTFT 应显著低于第 1 个；
#   3) 对比各服务 TTFT，并抓每个服务的 prefix_cache hit rate 作为命中旁证。
#
# ★ 这套方法与业界公开实验一致（已联网核对）：
#   · LMCache P2P：10k context，冷实例 TTFT 2.028s → 读对端缓存实例 0.490s（~4x）
#   · 27B 共享池：128k 输入 31.7s → 0.605s；256k 92s → 0.790s（arXiv 2609.15021）
#   · vLLM×Mooncake：命中率 1.7%→92%，P50 TTFT 降 46x
#   关键前提：请求必须【直连每个服务的 URL】（不要经过会把流量重路由的 LB），
#   且 8 个服务要用【同一个随机种子 SEED】→ 生成的 prompt 逐 token 相同，
#   才能在共享池里命中同一份 KV。
#
# ★ 服务端前置条件（本脚本不负责，属于部署）：各 vLLM 实例必须已接入同一个
#   共享/分布式 KV 池，例如：
#     --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1", ...}'  （LMCache）
#     或 MooncakeStoreConnector / OffloadingConnector(--kv-offloading-size N)。
#   若各实例互相隔离（无共享池），svc2..N 不会命中，TTFT 不会变快——那恰好也是
#   本脚本能帮你证伪的结论。
# ============================================================================

# ┌──────────────────────────── 配置区（改这里）────────────────────────────┐
# ── 8 个服务的 base url（第 1 个=主/冷启动，其余=应命中共享池的对端）──
#   直连每个实例，禁止填统一 LB/router 地址（会把共享缓存测试打穿）。
declare -a SERVICE_URLS=(
    "http://30.205.160.45:18000"   # svc1  ← 冷启动基准（先打它）
    "http://30.205.160.46:18000"   # svc2
    "http://30.205.160.47:18000"   # svc3
    "http://30.205.160.48:18000"   # svc4
    "http://30.205.160.49:18000"   # svc5
    "http://30.205.160.50:18000"   # svc6
    "http://30.205.160.51:18000"   # svc7
    "http://30.205.160.52:18000"   # svc8
)

MODEL="Qwen3.8-27B-FP8"
TOKENIZER="/path/to/Qwen3.8-27B-FP8"   # 模型目录（含 config.json / tokenizer）

API_KEY=""                     # 可选 Bearer（留空=无鉴权），对所有服务统一生效

# ── 共享前缀比例（0~1，作为最外层维度；每轮 prefix_len=round(INPUT_LEN*rate)）──
#   注意：8 个服务用同一 SEED → prompt 逐 token 相同，svc2..N 对【整条序列】都可能命中；
#   prefix_rate 主要用于扫描“显式共享前缀块”的大小/占比。
declare -a PREFIX_RATES=(0.25 0.5 0.75 0.9)

# ── 负载计划：输入长度 → 并发（随输入增大而降并发，近似等 token 批量 ~128K）──
#   8K=8192 16K=16384 32K=32768 64K=65536 128K=131072 160K=163840
declare -a LOAD_PLAN=(
    "8192:16"
    "16384:8"
    "32768:4"
    "65536:2"
    "131072:1"
    "163840:1"
)

OUTPUT_LEN=8                   # TTFT 测试只关心首 token，输出短即可
PROMPTS_PER_CONC=1             # 每个 (input,conc) 的请求数 = 并发 × 本值（≥下限）
PROMPTS_MIN=2                  # 请求数下限

SEED=12345                     # ★ 所有服务必须同一 SEED，否则 prompt 不同→不命中

FLUSH_BEFORE_SVC1=1            # 1=每个组合在打 svc1 前，对所有服务 reset_prefix_cache
                               #   （让 svc1 真正冷启动；需服务端 VLLM_SERVER_DEV_MODE=1）
SLEEP_AFTER_SVC1=5             # svc1 跑完→svc2 开始前的等待（给共享池异步落盘留时间）
SLEEP_BETWEEN=2               # 其余服务之间的间隔

CAPTURE_KV=1                   # 1=每个服务压测前后抓 /metrics 的 prefix_cache 计数，算命中率

LOG_SUBDIR="logs_shared_cache_qwen3_27b"
EXCEL_OUT="shared_cache_ttft.xlsx"   # 汇总 Excel（落在 LOG_SUBDIR 下）
# └──────────────────────────────────────────────────────────────────────────┘

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_LOG_DIR="${SCRIPT_DIR}/${LOG_SUBDIR}"
mkdir -p "$BASE_LOG_DIR"

NUM_SVC=${#SERVICE_URLS[@]}
if (( NUM_SVC < 2 )); then
    echo "[ERR] SERVICE_URLS 至少要 2 个（1 冷 + ≥1 对端）" >&2
    exit 1
fi

CURL_AUTH=()
if [[ -n "$API_KEY" ]]; then
    export OPENAI_API_KEY="$API_KEY"
    CURL_AUTH=(-H "Authorization: Bearer ${API_KEY}")
fi

echo "================= 分布式共享缓存压测配置 ================="
echo "  服务数         = $NUM_SVC （svc1=冷启动基准）"
for i in "${!SERVICE_URLS[@]}"; do
    printf "    svc%-2d        = %s\n" "$((i+1))" "${SERVICE_URLS[$i]}"
done
echo "  MODEL          = $MODEL"
echo "  PREFIX_RATES   = ${PREFIX_RATES[*]}"
echo "  LOAD_PLAN      = ${LOAD_PLAN[*]}  (input:concurrency)"
echo "  OUTPUT_LEN     = $OUTPUT_LEN  SEED = $SEED"
echo "  FLUSH_BEFORE   = $FLUSH_BEFORE_SVC1  CAPTURE_KV = $CAPTURE_KV"
[[ -n "$API_KEY" ]] && echo "  API_KEY        = (已配置)"
echo "  日志目录       = $BASE_LOG_DIR"
echo "========================================================="

# ── 工具：对某个服务清 prefix cache ──
flush_one() {
    local url="${1%/}"
    curl -s "${CURL_AUTH[@]}" -X POST "${url}/reset_prefix_cache" >/dev/null 2>&1 \
        || echo "[WARN] ${url} reset_prefix_cache 失败（需 VLLM_SERVER_DEV_MODE=1，或共享池不支持清除）"
}

# ── 工具：抓某服务 /metrics 的 prefix cache 累计计数，输出 "queries hits"（抓不到=空）──
scrape_pc() {
    local url="${1%/}"
    curl -s "${CURL_AUTH[@]}" "${url}/metrics" 2>/dev/null | awk '
        /^[[:space:]]*#/ { next }
        NF < 2 { next }
        {
            name = $1; sub(/\{.*$/, "", name)
            if (name == "vllm:prefix_cache_queries_total" || name == "vllm:prefix_cache_queries") { q += $NF; f=1 }
            else if (name == "vllm:prefix_cache_hits_total" || name == "vllm:prefix_cache_hits") { h += $NF; f=1 }
        }
        END { if (f) printf "%.0f %.0f\n", q, h }'
}

# ── 工具：把本轮 KV 命中率 + 维度注入结果 JSON（供 Excel 汇总解析）──
inject_meta() {
    # $1=json  $2=svc_idx  $3=prefix_rate  $4=input_len  $5=conc  $6=kv_pct(可空)
    local jf="$1"
    [[ -f "$jf" ]] || { echo "[WARN] 结果文件缺失，跳过注入: $jf"; return 0; }
    python3 - "$jf" "$2" "$3" "$4" "$5" "${6:-}" <<'PYEOF'
import sys, json
jf, svc, pr, inlen, conc, kv = sys.argv[1:7]
try:
    with open(jf, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception as e:
    print(f"[WARN] 读取 {jf} 失败: {e}"); sys.exit(0)
dims = {
    "svc_index": int(svc),
    "prefix_rate": float(pr),
    "input_len": int(inlen),
    "concurrency": int(conc),
}
if kv != "":
    dims["prefix_cache_hit_rate"] = round(float(kv), 2)
data["_shared_cache_dims"] = dims
with open(jf, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"[OK] 注入维度 svc{svc} pr={pr} in={inlen} c={conc} kv={kv or 'N/A'}")
PYEOF
}

# ---- 主循环：prefix_rate → (input_len,concurrency) → 各服务 ----
for PREFIX_RATE in "${PREFIX_RATES[@]}"; do
  for ITEM in "${LOAD_PLAN[@]}"; do
    INPUT_LEN="${ITEM%%:*}"
    CONCURRENCY="${ITEM##*:}"

    # 请求数：并发 × 倍数，且不低于下限
    PROMPTS=$((CONCURRENCY * PROMPTS_PER_CONC))
    (( PROMPTS < PROMPTS_MIN )) && PROMPTS=$PROMPTS_MIN

    # 共享前缀长度 / 正文长度
    PREFIX_LEN=$(awk -v i="$INPUT_LEN" -v r="$PREFIX_RATE" 'BEGIN{printf "%d",(i*r)+0.5}')
    REMAIN=$((INPUT_LEN - PREFIX_LEN))
    (( REMAIN < 1 )) && { REMAIN=1; PREFIX_LEN=$((INPUT_LEN - 1)); }

    RATE_TAG=$(awk -v r="$PREFIX_RATE" 'BEGIN{printf "%.4g", r+0}')

    echo -e "\n\n==================== 新组合 ===================="
    echo "[combo] prefix_rate=$PREFIX_RATE input_len=$INPUT_LEN concurrency=$CONCURRENCY prompts=$PROMPTS prefix_len=$PREFIX_LEN"

    # 让 svc1 真正冷启动：对所有服务清 prefix cache（含对端本地缓存）
    if [[ "$FLUSH_BEFORE_SVC1" == "1" ]]; then
        echo "[flush] reset_prefix_cache → 所有服务"
        for url in "${SERVICE_URLS[@]}"; do flush_one "$url"; done
        sleep 2
    fi

    for i in "${!SERVICE_URLS[@]}"; do
        SVC_IDX=$((i + 1))
        URL="${SERVICE_URLS[$i]%/}"
        OUTPUT_FILE="${BASE_LOG_DIR}/svc${SVC_IDX}_pr${RATE_TAG}_in${INPUT_LEN}_c${CONCURRENCY}.json"
        if [[ -f "$OUTPUT_FILE" ]]; then
            echo "[skip] 已存在: $(basename "$OUTPUT_FILE")"
            continue
        fi

        echo -e "\n---- svc${SVC_IDX} @ ${URL} ----"

        # KV 基线
        PC_BEFORE=""
        [[ "$CAPTURE_KV" == "1" ]] && PC_BEFORE="$(scrape_pc "$URL")"

        # 跑 vllm bench serve（所有服务同 SEED → prompt 逐 token 相同，才能跨实例命中）
        vllm bench serve \
            --backend openai \
            --base-url "$URL" \
            --endpoint /v1/completions \
            --tokenizer "$TOKENIZER" \
            --model "$MODEL" \
            --dataset-name random \
            --seed "$SEED" \
            --max-concurrency "$CONCURRENCY" \
            --num-prompts "$PROMPTS" \
            --random-prefix-len "$PREFIX_LEN" \
            --random-input-len "$REMAIN" \
            --random-output-len "$OUTPUT_LEN" \
            --ignore-eos \
            --save-result \
            --result-dir "$BASE_LOG_DIR" \
            --result-filename "$(basename "$OUTPUT_FILE")" \
            --percentile-metrics ttft,tpot,e2el,itl \
            --metric-percentiles 50,90,99 \
            --num-warmups 0 2>/dev/null \
        || vllm bench serve \
            --backend openai \
            --base-url "$URL" \
            --endpoint /v1/completions \
            --tokenizer "$TOKENIZER" \
            --model "$MODEL" \
            --dataset-name random \
            --seed "$SEED" \
            --max-concurrency "$CONCURRENCY" \
            --num-prompts "$PROMPTS" \
            --random-prefix-len "$PREFIX_LEN" \
            --random-input-len "$REMAIN" \
            --random-output-len "$OUTPUT_LEN" \
            --ignore-eos \
            --save-result \
            --result-dir "$BASE_LOG_DIR" \
            --result-filename "$(basename "$OUTPUT_FILE")" \
            --percentile-metrics ttft,tpot,e2el,itl \
            --metric-percentiles 50,90,99

        # KV 命中率 = Δhits / Δqueries × 100
        KV_PCT=""
        if [[ "$CAPTURE_KV" == "1" && -n "$PC_BEFORE" ]]; then
            PC_AFTER="$(scrape_pc "$URL")"
            if [[ -n "$PC_AFTER" ]]; then
                KV_PCT=$(awk -v b="$PC_BEFORE" -v a="$PC_AFTER" '
                    BEGIN{ split(b,B," "); split(a,A," ");
                           dq=A[1]-B[1]; dh=A[2]-B[2];
                           if (dq>0) printf "%.4f", dh/dq*100 }')
            fi
        fi

        inject_meta "$OUTPUT_FILE" "$SVC_IDX" "$PREFIX_RATE" "$INPUT_LEN" "$CONCURRENCY" "$KV_PCT"

        # svc1 跑完要等共享池异步落盘；其余服务之间小憩
        if (( SVC_IDX == 1 )); then
            echo "[wait] svc1 完成，等待 ${SLEEP_AFTER_SVC1}s 让 KV 落到共享池…"
            sleep "$SLEEP_AFTER_SVC1"
        else
            sleep "$SLEEP_BETWEEN"
        fi
    done
  done
done

echo -e "\n\n>>>>>>>>>> 压测完成，开始汇总 Excel >>>>>>>>>>"
python3 "${SCRIPT_DIR}/shared_cache_to_excel.py" \
    --input-dir "$BASE_LOG_DIR" \
    --output "${BASE_LOG_DIR}/${EXCEL_OUT}" \
    --num-svc "$NUM_SVC" \
    || echo "[WARN] Excel 汇总失败（JSON 仍在 $BASE_LOG_DIR，可手动重跑 shared_cache_to_excel.py）"
