"""
MCP server（挂载在主应用 /mcp 路径下）。

把 chatbot 现有的确定性能力封装为标准 MCP 工具，供任意 MCP 客户端
（Cursor / Claude Desktop / 自研 Agent 等）通过 Streamable HTTP 直接调用，
无需经过内置 LLM。工具实现完全复用 chatbot 后端：

  - list_dimensions        : 列出所有可用于筛选/对比的维度名（枚举参考）
  - summarize_reports      : 按显卡×模型盘点库内测试记录数量
  - list_dimension_values  : 列出某维度在库内的真实取值及计数（口语→真实值对齐）
  - count_matching_runs    : 提交前预检一组条件命中多少条记录
  - analyze_saturation     : 性能饱和点 / hardware wall 分析（JSON + Markdown）
  - generate_comparison_report : 生成 Excel 对比报告，返回下载链接
  - list_profiles / profile_dimensions / show_profile / analyze_profile / get_profile_rules / profile_sql
                           : nsys / torch profile 查找、HTML 链接、规则诊断、只读 SQL（D29）
  - health                 : 健康检查（DB 连通性）

设计上刻意与 Agent function-calling 工具（agent/tools.py）保持同一套语义与
实现函数，避免两处逻辑漂移。
"""
from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from autores.common.logging import get_logger
from autores.config import Config
from autores.db import schema
from autores.server import gpu_types as gpu_types_mod
from autores.server.agent import tools as agent_tools
from autores.server.gpu_types import GpuTypeError
from autores.server.report.pipeline import generate_report

log = get_logger("mcp")

_INSTRUCTIONS = (
    "AutoRes 性能测试工具集。用于查询 sglang / vllm / vllm-ascend 的压测记录、"
    "分析性能饱和点，并生成 Excel 对比报告。典型流程：\n"
    "1) 用 list_dimension_values 把用户口语（如 '4090'）对齐到库内真实值；\n"
    "2) 用 count_matching_runs 预检命中数量，0 条则提示无数据、过多则加约束；\n"
    "3a) 查饱和点 / 推荐并发 / 性能墙 → 调用 analyze_saturation（无需生成 Excel）；\n"
    "3b) 横向对比 → 用 generate_comparison_report 生成报告并返回下载链接。\n"
    "\n"
    "部署形态维度：instances（colocated 多实例台数，gpu_count 已是集群总卡数）、"
    "kv_shared_backend（跨实例共享 KV 池后端，如 mooncake / lmcache，null=不共享）、"
    "router_policy。多实例 vs 单实例对比保持 normalize_gpu_scale=true；"
    "共享 vs 不共享用 compare_on=kv_shared_backend，并固定 instances / prefix_rate / flush。"
    "指标 KV_Shared_Hit_Rate(%) 为共享池命中率。\n"
    "\n"
    "显卡型号管理（配置变更，非压测查询）：\n"
    "- 只读：gpu_type_list / gpu_type_get；\n"
    "- 写入：gpu_type_create / gpu_type_update / gpu_type_delete，"
    "必须先以 confirm=false 拿到 preview，确认后再用 confirm=true 落盘；\n"
    "- 有库内引用的型号不能删；型号名不可改。\n"
    "\n"
    "nsys / torch profile（与压测记录分表，GPU 机 RUN_TO_NAS=1 落盘后由 scanner 入库，不支持上传）：\n"
    "1) list_profiles 找 run_id（口语对齐用 values_of）；\n"
    "2) 用户要看报告 → show_profile，把返回的 url 给用户点击打开；\n"
    "3) 用户要判断合不合理 / 瓶颈在哪 → analyze_profile，按 findings 的规则 id、证据和建议回答，"
    "先讲「问题」再讲「信息」，引用具体数字；\n"
    "4) 规则覆盖不到的（MoE 专家不均、attention 是否合理、重复 kernel 序列、跨 run 对比、是否该上 ncu）"
    "→ get_profile_rules 后用 profile_sql 查证，结论要附 SQL 结果里的数字。"
)


def _base_url(cfg: Config) -> str:
    """报告下载链接前缀（绝对地址）。"""
    if cfg.server.public_base_url:
        return cfg.server.public_base_url.rstrip("/")
    host = cfg.server.host
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    return f"http://{host}:{cfg.server.port}"


def _host_pattern(host: str) -> str:
    """Host 白名单项：无端口则补 :*（任意端口）。"""
    host = host.strip()
    if not host:
        return host
    if host.endswith(":*") or (host.startswith("[") and "]:" in host):
        return host
    if host.count(":") == 1 and not host.startswith("["):
        return host  # 已带端口，如 example.com:8080
    return f"{host}:*"


def build_mcp_transport_security(cfg: Config) -> TransportSecuritySettings | None:
    """MCP Streamable HTTP 的 Host/Origin 校验策略。

    MCP SDK 在 host=127.0.0.1 时会默认只放行 localhost，经代理域名访问会 421。
    策略：
      - mcp_disable_host_check=true → 完全关闭
      - 配置了 mcp_allowed_hosts 或 public_base_url → 启用白名单（含 localhost）
      - server.host 为 0.0.0.0/:: 且无上述配置 → 关闭（K8s/反代常见场景）
      - 其余 → None，走 SDK 默认 localhost 保护
    """
    srv = cfg.server
    if srv.mcp_disable_host_check:
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)

    hosts: list[str] = list(srv.mcp_allowed_hosts)
    if srv.public_base_url:
        hostname = urlparse(srv.public_base_url).hostname
        if hostname and hostname not in hosts:
            hosts.append(hostname)

    if hosts:
        patterns = sorted({_host_pattern(h) for h in hosts if h.strip()})
        patterns.extend(["127.0.0.1:*", "localhost:*", "[::1]:*"])
        allowed = sorted(set(patterns))
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed,
        )

    if srv.host in ("0.0.0.0", "::"):
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)

    return None


def build_mcp_server(db, cfg: Config, reports, profiles=None) -> MCPServer:
    """装配 MCPServer 实例，工具以闭包捕获 db / 配置 / 报告注册表 / profile 服务。"""
    mcp = MCPServer(name="autores", instructions=_INSTRUCTIONS)
    base_url = _base_url(cfg)

    @mcp.tool()
    def list_dimensions(benchmark_kind: str = "text") -> dict:
        """列出 run 级维度与当前 kind 的 metric 行键。

        benchmark_kind: text|vlm，默认 text。
        返回 {run_dimensions, metric_dimensions, benchmark_kind}。
        filters/compare_on 只能用 run_dimensions；行键只能进 metric_filters。"""
        kind = schema.resolve_kind(benchmark_kind).name
        return {
            "benchmark_kind": kind,
            "run_dimensions": list(schema.ALL_DIMENSIONS),
            "metric_dimensions": list(schema.metric_dims(kind)),
        }

    @mcp.tool()
    def summarize_reports(
        filters: dict[str, Any] | None = None,
        benchmark_kind: str = "text",
    ) -> dict:
        """按显卡×模型盘点库内测试记录（报告）数量。

        用于回答"现在有多少报告""每张卡每个模型各有多少"这类盘点问题；
        忽略框架版本、启动参数等细节，只按 gpu_type + model 归并计数。

        filters: 可选，额外维度等值约束以缩小盘点范围。
        benchmark_kind: text|vlm，默认 text。"""
        return agent_tools.summarize_reports(db, filters, benchmark_kind)

    @mcp.tool()
    def list_dimension_values(
        dimension: str,
        filters: dict[str, Any] | None = None,
        benchmark_kind: str = "text",
    ) -> dict:
        """列出数据库中某个维度的所有真实取值及各值的记录数。

        在把用户口语（如 '4090'）对齐到库内真实值（如 'NVIDIA RTX 4090'）之前，
        必须先用本工具确认库内实际有哪些值；也用于向用户列出候选做澄清。

        dimension: 维度名（取自 list_dimensions 的 run_dimensions）。
        filters: 可选，其他维度的等值约束以缩小统计范围。
        benchmark_kind: text|vlm，默认 text。"""
        return agent_tools.list_dimension_values(
            db, dimension, filters, benchmark_kind)

    @mcp.tool()
    def count_matching_runs(
        filters: dict[str, Any],
        exclude: dict[str, Any] | None = None,
        benchmark_kind: str = "text",
    ) -> dict:
        """统计满足一组维度条件的测试记录数量（生成报告前应先预检）。

        命中 0 条→告知用户没有该数据；数量过多→提示加约束或排除某些取值。
        命中 1~20 条时会附带各条记录的关键信息。

        filters: 维度等值条件，值可为数组（表示多选）。
        exclude: 可选，排除项，键为维度名、值为要排除的取值数组。
        benchmark_kind: text|vlm，默认 text。"""
        return agent_tools.count_matching_runs(
            db, filters, exclude, benchmark_kind)

    @mcp.tool()
    def analyze_saturation(
        filters: dict[str, Any] | None = None,
        exclude: dict[str, Any] | None = None,
        run_id: str | None = None,
        slo_ttft_p99: float | None = None,
        slo_tpot_mean: float | None = None,
        slo_itl_p95: float | None = None,
        slo_e2e_p99: float | None = None,
        plateau_gain: float | None = None,
        latency_factor: float | None = None,
        headroom: float | None = None,
        include_points: bool = False,
        max_runs: int | None = None,
        benchmark_kind: str = "text",
    ) -> dict:
        """分析性能饱和点（hardware wall）：按场景条件给出墙并发、推荐运行点、
        瓶颈归因与置信度。查饱和点 / 推荐并发时用本工具，无需生成 Excel。

        filters: 维度等值条件（键取自 list_dimensions），值可为数组。
        exclude: 可选，排除项。
        run_id: 可选，精确指定一条 run。
        slo_*: 可选，延迟 SLO 上限（ms）。
        plateau_gain / latency_factor / headroom: 可选，检测器阈值。
        include_points: 默认 false；true 时附带逐并发点明细（上下文更大）。
        max_runs: 最多分析几条，默认 5；超出则返回需加约束的提示。
        benchmark_kind: text|vlm，默认 text。

        多实例 run 的 concurrency / 吞吐是 router 入口的集群总量，runs 里另带
        instances / kv_shared_backend / router_policy / mean_shared_hit_rate，
        各场景带 wall_c_per_instance（≈ 集群 wall ÷ instances）。

        返回：{ok, n_runs, settings, runs, markdown, caveats} 或 {ok:false, ...}。"""
        args: dict[str, Any] = {
            "filters": filters,
            "exclude": exclude,
            "run_id": run_id,
            "slo_ttft_p99": slo_ttft_p99,
            "slo_tpot_mean": slo_tpot_mean,
            "slo_itl_p95": slo_itl_p95,
            "slo_e2e_p99": slo_e2e_p99,
            "include_points": include_points,
            "benchmark_kind": benchmark_kind,
        }
        if plateau_gain is not None:
            args["plateau_gain"] = plateau_gain
        if latency_factor is not None:
            args["latency_factor"] = latency_factor
        if headroom is not None:
            args["headroom"] = headroom
        if max_runs is not None:
            args["max_runs"] = max_runs
        return agent_tools.analyze_saturation(db, args)

    @mcp.tool()
    def generate_comparison_report(
        compare_on: str,
        filters: dict[str, Any] | None = None,
        compare_values: list[Any] | None = None,
        exclude: dict[str, Any] | None = None,
        metrics: list[str] | None = None,
        metric_filters: dict[str, Any] | None = None,
        normalize_gpu_scale: bool = True,
        benchmark_kind: str = "text",
    ) -> dict:
        """生成 Excel 对比报告，返回下载链接与结果摘要。

        提交前建议先用 count_matching_runs 预检、并消除维度歧义。

        compare_on: 对比轴——在哪个维度上横向比较（run 级，不能是行键）；
            多实例用 instances，共享 vs 不共享 KV 池用 kv_shared_backend。
        filters: 约束项——其余维度保持一致的等值条件（值可为数组）。
        compare_values: 可选，对比轴上的目标取值；缺省=该轴下所有匹配值。
        exclude: 可选，排除项，键为维度、值为要剔除的取值数组。
        metrics: 可选，要对比的指标列名；缺省=全部指标。
        metric_filters: 可选，按行键（如 input_length / concurrency）进一步筛选。
        normalize_gpu_scale: 可选，默认 true。按机器数做弱扩展归一：机器数 =
            总卡数 ÷ 该型号每机卡数（可为 0.5/0.25 等小数），归一到组内最大机器数，
            吞吐×机器数比、并发同比对齐、延迟不变；需看原始值时设 false。
            多实例 run 的 gpu_count 已是单实例卡数 × instances。
        benchmark_kind: text|vlm，默认 text。

        返回：{ok, download_url, filename, summary} 或 {ok: false, error/reason}。"""
        spec_dict = {
            "compare_on": compare_on,
            "filters": filters or {},
            "compare_values": compare_values,
            "exclude": exclude or {},
            "metrics": metrics,
            "metric_filters": metric_filters or {},
            "normalize_gpu_scale": normalize_gpu_scale,
            "benchmark_kind": benchmark_kind,
        }
        spec, err = agent_tools.validate_query_spec(spec_dict)
        if err:
            return {"ok": False, "error": f"QuerySpec 非法: {err}"}

        result = generate_report(db, spec, cfg.report.output_dir)
        if result.empty:
            return {"ok": False, "reason": "命中 0 条记录，未生成报告"}

        download_path, filename = reports.register(result.file_path)
        log.info("MCP 生成报告", extra={"fields": {
            "filename": filename, "num_runs": result.num_runs}})
        return {
            "ok": True,
            "download_url": f"{base_url}{download_path}",
            "filename": filename,
            "summary": {
                "num_runs": result.num_runs,
                "num_metric_rows": result.num_metric_rows,
                "columns": result.column_labels,
                "notes": result.notes,
                "benchmark_kind": benchmark_kind,
            },
        }

    # ── nsys / torch profile（D29；实现与 chat agent 共用 agent_tools.call_profile_tool）──

    @mcp.tool()
    def list_profiles(
        filters: dict[str, Any] | None = None,
        values_of: str | None = None,
        limit: int = 20,
        latest_only: bool = True,
    ) -> dict:
        """列出库内 nsys / torch profile 记录（与压测记录分表，不分 text/vlm）。

        filters: 维度等值条件（值可为数组），维度见 profile_dimensions；
            含 model / framework / framework_version / gpu_type / tp / ep_enabled / quantization /
            profiler / concurrency / input_len / output_len 等。
        values_of: 只返回该维度在库内的真实取值及计数（口语 → 真实值对齐）。
        latest_only: 默认 true，同维度只留最新一次（不同框架版本各留一条）。"""
        return agent_tools.call_profile_tool(profiles, "list_profiles", {
            "filters": filters, "values_of": values_of, "limit": limit, "latest_only": latest_only})

    @mcp.tool()
    def profile_dimensions() -> dict:
        """profile 可用于 filters / values_of 的维度名。"""
        return {"dimensions": list(schema.PROFILE_DIMENSIONS)}

    @mcp.tool()
    def show_profile(run_id: str, refresh: bool = False) -> dict:
        """生成（有缓存直接用）一份 profile 的单文件 HTML 报告，返回可点击的 url。

        HTML 含元信息、诊断结论、分阶段指标、kernel 分类 / Top kernel、主阶段甘特图和 trace.json 下载。
        把 url 原样交给用户点击打开。refresh=true 忽略缓存重新生成。"""
        return agent_tools.call_profile_tool(
            profiles, "show_profile", {"run_id": run_id, "refresh": refresh}, base_url=base_url)

    @mcp.tool()
    def analyze_profile(run_id: str, include_info: bool = True, refresh: bool = False) -> dict:
        """按当前规则版本对一份 profile 做确定性诊断（docs/profile-analysis-rules.md，结果缓存）。

        返回 findings：每条含 rule（规则 id）、level（问题 / 信息）、title、evidence、advice、data，
        外加主阶段指标（忙碌率、暴露通信、空泡分布、kernel 分类）与 decode step 信息。
        代码规则覆盖不到的问题先调 get_profile_rules，再用 profile_sql 查证。"""
        return agent_tools.call_profile_tool(profiles, "analyze_profile", {
            "run_id": run_id, "include_info": include_info, "refresh": refresh})

    @mcp.tool()
    def get_profile_rules() -> dict:
        """profile 文本规则（T01-T05：MoE 不均、attention 合理性、重复 kernel 序列、跨 run 对比、ncu 指引）
        以及 profile_sql 的视图 / 列说明和 SQL 模板。深入分析前调一次。"""
        return agent_tools.call_profile_tool(profiles, "get_profile_rules", {})

    @mcp.tool()
    def profile_sql(run_id: str, sql: str, limit: int | None = None) -> dict:
        """在一份 profile 的 SQLite 上只读执行一条 SELECT / WITH。

        视图：kernels / apis / memcpy / nvtx / phases / steps（列见 get_profile_rules），
        函数 category(name, full_name)；时间单位 ms，相对第一个 kernel。
        写语句、多语句、PRAGMA、ATTACH 一律拒绝；超时与行数有上限（truncated=true 表示被截断）。"""
        return agent_tools.call_profile_tool(
            profiles, "profile_sql", {"run_id": run_id, "sql": sql, "limit": limit})

    @mcp.tool()
    def health() -> dict:
        """健康检查：返回服务状态与数据库连通性。"""
        try:
            db.ping()
            return {"status": "ok", "db": "ok"}
        except Exception as e:  # noqa: BLE001
            return {"status": "degraded", "db": f"error: {e}"}

    # ── 显卡型号管理（固定指令；写操作需 confirm=true）──
    # 刻意不挂到内置 chat agent（agent/tools.py），避免对话里的 LLM 语义化乱改。

    @mcp.tool()
    def gpu_type_list() -> dict:
        """列出全部显卡型号（含 in_use 引用数与 vendor 预设）。只读。"""
        try:
            return {
                "ok": True,
                "gpu_types": gpu_types_mod.list_types(db),
                "vendors": gpu_types_mod.vendor_presets(),
                "vendor_presets": gpu_types_mod.vendor_presets(),
                "used_vendors": gpu_types_mod.used_vendors(),
            }
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}

    @mcp.tool()
    def gpu_type_get(name: str) -> dict:
        """按型号名取单条明细（含 in_use）。只读。"""
        try:
            item = gpu_types_mod.get_type(db, name)
            if item is None:
                return {"ok": False, "error": f"型号不存在: {name}"}
            return {"ok": True, "gpu_type": item}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}

    @mcp.tool()
    def gpu_type_create(
        name: str,
        memory_gib: float,
        vendor: str,
        cards_per_machine: int = 8,
        released: bool = True,
        note: str = "",
        confirm: bool = False,
    ) -> dict:
        """新增显卡型号。固定指令：confirm=false 只返回 preview，不落盘；
        confirm=true 才写入 tools/gpu_types.json。"""
        try:
            if not confirm:
                preview = gpu_types_mod.preview_create(
                    name=name,
                    memory_gib=memory_gib,
                    cards_per_machine=cards_per_machine,
                    vendor=vendor,
                    released=released,
                    note=note,
                )
                return {
                    "ok": False,
                    "requires_confirm": True,
                    "preview": {"before": None, "after": preview},
                    "hint": "确认无误后以相同参数再次调用并设 confirm=true",
                }
            item = gpu_types_mod.create_type(
                db,
                name=name,
                memory_gib=memory_gib,
                cards_per_machine=cards_per_machine,
                vendor=vendor,
                released=released,
                note=note,
            )
            log.info("MCP 新增显卡型号", extra={"fields": {"name": item["name"]}})
            return {"ok": True, "gpu_type": item}
        except GpuTypeError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}

    @mcp.tool()
    def gpu_type_update(
        name: str,
        memory_gib: float | None = None,
        cards_per_machine: int | None = None,
        vendor: str | None = None,
        released: bool | None = None,
        note: str | None = None,
        confirm: bool = False,
    ) -> dict:
        """修改显卡型号（不可改 name）。confirm=false 只返回 before/after preview；
        confirm=true 才落盘。"""
        try:
            kwargs = {
                "memory_gib": memory_gib,
                "cards_per_machine": cards_per_machine,
                "vendor": vendor,
                "released": released,
                "note": note,
            }
            # 去掉未传字段，避免把 None 当成要清空
            kwargs = {k: v for k, v in kwargs.items() if v is not None}
            if not confirm:
                before, after = gpu_types_mod.preview_update(name, **kwargs)
                return {
                    "ok": False,
                    "requires_confirm": True,
                    "preview": {"before": before, "after": after},
                    "hint": "确认无误后以相同参数再次调用并设 confirm=true",
                }
            item = gpu_types_mod.update_type(db, name, **kwargs)
            log.info("MCP 更新显卡型号", extra={"fields": {"name": name}})
            return {"ok": True, "gpu_type": item}
        except GpuTypeError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}

    @mcp.tool()
    def gpu_type_delete(name: str, confirm: bool = False) -> dict:
        """删除显卡型号。有库内引用时拒绝。confirm=false 只返回 preview；
        confirm=true 才落盘。"""
        try:
            if not confirm:
                preview = gpu_types_mod.preview_delete(db, name)
                return {
                    "ok": False,
                    "requires_confirm": True,
                    "preview": {"before": preview.get("before"), "after": None,
                                "in_use": preview.get("in_use", 0)},
                    "hint": "确认无误后以相同参数再次调用并设 confirm=true",
                }
            result = gpu_types_mod.delete_type(db, name)
            log.info("MCP 删除显卡型号", extra={"fields": {"name": name}})
            return result
        except GpuTypeError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}

    return mcp
