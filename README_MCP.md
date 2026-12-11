# AutoRes MCP Server

把 AutoRes chatbot 的现有能力（盘点、维度查询、命中预检、生成 Excel 对比报告）
封装为标准 **MCP（Model Context Protocol）** 工具，通过 **Streamable HTTP** 传输
挂载在主服务的 **`/mcp`** 路径下。

这样任意 MCP 客户端（Cursor、Claude Desktop、自研 Agent、SDK 脚本等）都能直接调用
这些工具，**不经过内置 LLM**——由外部模型/客户端来编排对话，AutoRes 只提供确定性的数据与报告工具。

> 工具实现与 chatbot 后端（`autores/server/agent/tools.py`、`report/pipeline.py`）
> 复用同一套函数与语义，两处逻辑不会漂移。

---

## 1. 端点

| 项 | 值 |
|----|----|
| 传输协议 | MCP Streamable HTTP（无状态 / stateless） |
| URL | `http://<host>:<port>/mcp` （默认 `http://127.0.0.1:8080/mcp`） |
| 与 chatbot 关系 | 同一个 FastAPI 进程，共用数据库、报告注册表与下载端点 |

MCP 随主服务一起启动，**无需单独进程**。启动方式与原来完全一致：

```bash
# 裸机
bash scripts/start.sh
# 或直接
python -m uvicorn autores.server.main:app --host 0.0.0.0 --port 8080

# Docker Compose
docker compose up -d
```

启动日志出现 `API 启动完成（含 MCP /mcp）` 即表示 MCP 已就绪。

依赖已加入 `requirements.txt`（`mcp>=1.9`），首次部署请重新安装依赖：

```bash
pip install -r requirements.txt
```

---

## 2. 提供的工具

| 工具 | 作用 | 主要参数 |
|------|------|----------|
| `list_dimensions` | 列出所有可用于筛选/对比的维度名（其他工具的 `dimension` / `filters` 键必须取自此列表） | 无 |
| `summarize_reports` | 按 **显卡 × 模型** 盘点库内测试记录数量 | `filters?` |
| `list_dimension_values` | 列出某维度在库内的**真实取值**及各值计数（把口语如 `4090` 对齐到真实值） | `dimension`，`filters?` |
| `count_matching_runs` | 生成报告前**预检**一组条件命中多少条记录（1~20 条会附带明细） | `filters`，`exclude?` |
| `analyze_saturation` | 分析**性能饱和点**（hardware wall）：按 `input_length` 给出墙并发、推荐运行点、瓶颈与置信度（JSON + Markdown） | `filters?`，`exclude?`，`run_id?`，`slo_*?`，`include_points?`，`max_runs?` |
| `generate_comparison_report` | 生成 **Excel 对比报告**，返回下载链接与摘要 | `compare_on`，`filters?`，`compare_values?`，`exclude?`，`metrics?`，`metric_filters?`，`normalize_gpu_scale?` |
| `gpu_type_list` | 列出全部显卡型号（含 `in_use`） | 无 |
| `gpu_type_get` | 按型号名取单条明细 | `name` |
| `gpu_type_create` | **新增**型号（固定指令；需 `confirm=true` 才落盘） | `name`，`memory_gib`，`vendor`（必填，可自定义 slug），`cards_per_machine?`，`released?`，`note?`，`confirm?` |
| `gpu_type_update` | **修改**型号（不可改名；需 `confirm=true`） | `name`，可改字段…，`confirm?` |
| `gpu_type_delete` | **删除**型号（有引用则拒绝；需 `confirm=true`） | `name`，`confirm?` |
| `list_profiles` | 列出 nsys / torch **profile** 记录（与压测记录分表；默认同维度只留最新）；`values_of` 时只列该维度真实取值 | `filters?`，`values_of?`，`limit?`，`latest_only?` |
| `profile_dimensions` | profile 可用于 `filters` / `values_of` 的维度名 | 无 |
| `show_profile` | 生成（有缓存直接用）profile 的单文件 HTML，返回**可点击的链接** | `run_id`，`refresh?` |
| `analyze_profile` | 按当前规则版本做确定性诊断：返回 findings（规则 id / 问题·信息 / 证据 / 建议）+ 主阶段指标 | `run_id`，`include_info?`，`refresh?` |
| `get_profile_rules` | 文本规则 T01–T05 + `profile_sql` 视图说明与 SQL 模板 | 无 |
| `profile_sql` | 在该 profile 的 SQLite 上**只读**执行一条 SELECT / WITH | `run_id`，`sql`，`limit?` |
| `health` | 健康检查（数据库连通性） | 无 |

> **删除测试记录不在 MCP 范围**：错误上传的 CSV / 启动命令，只能在 Web 页面
> （`/runs` 或上传成功面板）删除；MCP **不提供且不会提供** `delete_run` 一类工具
> （会动磁盘原始产物，不可由 LLM 自主调用）。这与上面的 `gpu_type_delete` 不同——
> 后者只改 `gpu_types.json` 配置条目，且有 `confirm` 两段式。

> **显卡写操作两段式**：`gpu_type_create` / `update` / `delete` 默认 `confirm=false`，只返回
> `{ok:false, requires_confirm:true, preview:{before,after}}`，**不改文件**；确认后再用相同参数
> 并设 `confirm=true` 落盘。这是「固定指令」而非「语义随便改」的防护——内置 chat Agent
> （`agent/tools.py`）**根本不注册**这些工具，只有 MCP 客户端能显式调用。

### 推荐调用流程

1. `list_dimension_values` —— 把用户口语对齐到库内真实值（如 `4090` → `NVIDIA RTX 4090`）；
2. `count_matching_runs` —— 预检命中数量：0 条则提示无数据，过多则加约束或排除取值；
3. 按任务分支：
   - **饱和点 / 推荐并发 / 性能墙** → `analyze_saturation`（返回 `markdown` + `runs` + `caveats`，无需 Excel）；
   - **横向对比报告** → `generate_comparison_report`，把返回的 `download_url` 交给用户下载。

profile（nsys / torch）走另一条线，和上面的压测记录互不影响：

1. `list_profiles` 找 `run_id`（口语对齐用 `values_of`，例如 `values_of="model"`）；
2. **看报告** → `show_profile`，把返回的 `url` 交给用户点击（服务端生成并缓存 HTML，不会在客户端开浏览器）；
3. **判断合不合理** → `analyze_profile`，按 findings 回答，先「问题」后「信息」，每条引用证据里的数字；
4. **规则覆盖不到的**（MoE 专家不均、attention 是否贴近带宽上限、重复 kernel 序列、跨 run 对比、是否该上 ncu）
   → `get_profile_rules` 后用 `profile_sql` 查证。

规则定义与阈值来源见 `docs/profile-analysis-rules.md`；profile 由 GPU 机上的采样脚本
`RUN_TO_NAS=1` 落盘 NAS、scanner 入库，**不支持上传**（`.cursor/skills/nsys-profiling/SKILL.md`）。

### `analyze_profile` 返回示例

```json
{
  "ok": true,
  "run": {"run_id": "20261211_101500", "profiler": "nsys", "model": "Qwen3-8B", "framework": "vllm", "...": "..."},
  "rules_version": "2026.12.1",
  "cached": true,
  "main_phase": "decode",
  "main_metrics": {"busy_pct": {"min": 61.2, "max": 63.0, "avg": 62.1}, "exposed_comm_pct_avg": 4.3, "...": "..."},
  "decode_run": {"steps": 120, "period_ms": 21.4, "gen_reqs": 16},
  "problem_count": 2,
  "findings": [
    {"rule": "B01", "level": "问题", "title": "GPU 空等，主要是 kernel 之间的小空泡（CPU 发射跟不上）", "evidence": ["..."], "advice": ["..."], "data": {}},
    {"rule": "P02", "level": "信息", "title": "数字是在 nsys 采集下测的", "evidence": ["..."], "advice": ["..."]}
  ],
  "rule_errors": []
}
```

- 诊断结果缓存在 `profile.cache_dir/{run_id}/{rules_version}/`，`tools/profile_rules.py` 的 `RULES_VERSION`
  一升级就自动重算；HTML 缓存同理（文件名带规则版本）。
- `show_profile` 返回 `{ok, url, cached, rules_version, title, run}`，`url` 与下载链接同样用 `public_base_url` 拼绝对地址。
- `profile_sql` 返回 `{ok, columns, rows, row_count, truncated, elapsed_ms}`；写语句 / 多语句 / PRAGMA / ATTACH
  一律 `ok:false`，超时（`profile.sql_timeout_seconds`）和行数（`profile.sql_row_limit`）有上限。

### `analyze_saturation` 返回示例

```json
{
  "ok": true,
  "n_runs": 1,
  "settings": {"plateau_gain": 0.1, "latency_factor": 2.0, "headroom": 0.8, "slo": {}},
  "runs": [{"run_id": "...", "by_input_length": [{"input_length": 8192, "wall_c": 16, "recommended_c": 8, "bottleneck": "decode_bound", "confidence": "medium"}]}],
  "markdown": "# Hardware Wall 分析结果\n...",
  "caveats": []
}
```

命中过多（默认 >5 条）时返回 `{"ok": false, "reason": "命中 N 条…", "n_matched": N}`，请加约束后重试。

### `generate_comparison_report` 返回示例

```json
{
  "ok": true,
  "download_url": "http://127.0.0.1:8080/api/download/05ff9278fb264fb28057c04b63e9d702",
  "filename": "对比报告_framework_20260819_153948.xlsx",
  "summary": {
    "num_runs": 4,
    "num_metric_rows": 795,
    "columns": ["vllm"],
    "notes": { "multi_framework": false, "multi_version": true }
  }
}
```

- `download_url` 是**绝对地址**，可直接下载。链接由现有 `/api/download/{token}` 端点提供，
  带 TTL（`config.yaml` 的 `report.ttl_minutes`，默认 120 分钟），过期自动清理。
- 命中 0 条时返回 `{"ok": false, "reason": "命中 0 条记录，未生成报告"}`；
  QuerySpec 非法时返回 `{"ok": false, "error": "..."}`。

---

## 3. 客户端接入

### 3.1 Cursor

编辑 `~/.cursor/mcp.json`（或项目内 `.cursor/mcp.json`），加入：

```json
{
  "mcpServers": {
    "autores": {
      "url": "http://127.0.0.1:8080/mcp"
    }
  }
}
```

保存后在 Cursor 的 MCP 设置里应能看到 `autores` 及其工具（含显卡管理五个固定指令）。

### 3.2 Claude Desktop / 其他仅支持 stdio 的客户端

部分客户端只支持 stdio，需用 `mcp-remote` 把 HTTP 端点桥接为 stdio：

```json
{
  "mcpServers": {
    "autores": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "http://127.0.0.1:8080/mcp"]
    }
  }
}
```

### 3.3 Python SDK

```python
import asyncio
from mcp import Client   # pip install "mcp>=1.9"

async def main():
    async with Client("http://127.0.0.1:8080/mcp") as client:
        tools = await client.list_tools()
        print([t.name for t in tools.tools])

        # 先看有哪些显卡取值
        r = await client.call_tool("list_dimension_values", {"dimension": "gpu_type"})
        print(r.content[0].text)

        # 预检
        r = await client.call_tool("count_matching_runs",
                                   {"filters": {"gpu_type": "H20-141G"}})
        print(r.content[0].text)

        # 生成报告
        r = await client.call_tool("generate_comparison_report",
                                   {"compare_on": "framework",
                                    "filters": {"gpu_type": "H20-141G"}})
        print(r.content[0].text)

asyncio.run(main())
```

> 结果同时在 `r.content[0].text`（JSON 文本）与 `r.structured_content`（结构化，取决于客户端版本）中可读。

### 3.4 curl 快速自检

Streamable HTTP 是 JSON-RPC，客户端须声明可接受两种响应类型。列出工具：

```bash
curl -s http://127.0.0.1:8080/mcp \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

> 手写 JSON-RPC 需自行处理 initialize 握手，日常调试建议直接用上面的 Python SDK 或
> `npx @modelcontextprotocol/inspector` 图形化调试器连 `http://127.0.0.1:8080/mcp`。

---

## 4. 配置说明

MCP 复用主服务的 `config.yaml`，无需额外配置。与下载链接相关的新增项：

```yaml
server:
  host: "0.0.0.0"
  port: 8080
  # MCP 工具返回报告下载链接的前缀（绝对地址）。
  # 留空 = 按 host:port 自动推导（0.0.0.0 → 127.0.0.1）。
  # 反代 / 容器 / 公网访问场景请填对外可达地址：
  # public_base_url: "https://autores.example.com"
  public_base_url: ""
  # 经代理域名访问 MCP 时的 Host 白名单（配 public_base_url 时会自动加入其域名）
  # mcp_allowed_hosts:
  #   - "model-download.example.com:*"
  # mcp_disable_host_check: false   # 内网调试可设 true 完全关闭 Host 校验
```

也可用环境变量覆盖：`AUTORES_SERVER_PUBLIC_BASE_URL=https://autores.example.com`。

> 若客户端与服务不在同一台机器，务必设置 `public_base_url`（或确保 host 对外可达），
> 否则返回的下载链接会指向 `127.0.0.1` 而无法访问。

**代理域名访问 MCP：** 服务 `host` 为 `0.0.0.0` 时默认已关闭 Host 校验，一般无需额外配置。
若仍见 `421 Misdirected Request` / `Invalid Host header`，在 `config.yaml` 中配置：

```yaml
server:
  public_base_url: "http://你的代理域名"   # 推荐：同时修正报告下载链接
  # 或显式白名单：
  mcp_allowed_hosts:
    - "你的代理域名:*"
```

---

## 5. 常见问题

| 现象 | 排查 |
|------|------|
| 客户端连不上 `/mcp` | 确认服务已启动且日志含 `含 MCP /mcp`；确认端口、防火墙；URL 结尾是 `/mcp` |
| `421 Misdirected Request` / `Invalid Host header` | MCP SDK 拒绝了代理域名的 Host 头。`host=0.0.0.0` 部署后重启服务通常已修复；否则在 `config.yaml` 配 `public_base_url` 或 `mcp_allowed_hosts`（见 §4） |
| `406 Not Acceptable` | 请求头缺 `Accept: application/json, text/event-stream`（用 SDK 则无需手动加） |
| 下载链接打不开 | 链接指向 `127.0.0.1` 但客户端在别的机器 → 配置 `server.public_base_url`；或报告已过期（超过 `report.ttl_minutes`）重新生成 |
| `ModuleNotFoundError: mcp` | 重新 `pip install -r requirements.txt` |
| 报告生成返回 `ok:false, reason: 命中 0 条` | 先用 `list_dimension_values` + `count_matching_runs` 确认条件能命中记录 |
| `list_profiles` 为空 | 采样脚本是否用了 `RUN_TO_NAS=1`（并且 `AUTO_REPORT=1`）；scanner 日志里该目录是否入库失败（缺 `profile.sqlite` / `report/diagnosis.json`） |
| `show_profile` / `analyze_profile` 报 NAS 上找不到目录 | API 容器需只读挂载 `scanner.benchmark_root`（`docker-compose.yml` 已配） |

---

## 6. 实现位置（便于维护）

| 文件 | 说明 |
|------|------|
| `autores/server/mcp_server.py` | MCP 工具定义与装配（`build_mcp_server`），闭包复用后端函数 |
| `autores/server/main.py` | 构建 MCP app，`app.mount("/mcp", ...)`，并在 lifespan 内运行 MCP 会话管理器 |
| `autores/config.py` | 新增 `ServerConfig.public_base_url` |
| `requirements.txt` | 新增 `mcp>=1.9` |
| `autores/server/profile/service.py` | profile 工具实现（诊断缓存 / HTML 缓存 / 只读 SQL），MCP 与 chat agent 共用 |
| `autores/server/profile/html.py` | profile 单文件 HTML |
| `autores/server/profile/rules_text.md` | 文本规则 T01–T05 与 SQL 模板（`get_profile_rules` 原样返回） |
| `tools/profile_rules.py` | 代码规则（GPU 机出报告和服务端重算共用） |
