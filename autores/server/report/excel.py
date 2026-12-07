"""
Excel 渲染（design.md §7.4 步骤 4-5）。纯数据对比表，无图表、无结论。

版式（矩阵式宽表）：
  - 行 = kind 对应的全部 metric 行键组合，按首维 Input_Length 分块
  - 列 = 每个指标一个"列组"，组内 = 对比轴各取值 + 两两差异列（≥2 个取值时）
  - 双层表头：第 1 行为指标名（跨列合并），第 2 行为对比轴取值 / "A vs B"
  - 每个 Input_Length 块结束后插入一行块汇总：该块内各差异列的均值
"""
from __future__ import annotations

import os
import re
from datetime import datetime

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from autores.db import schema
from autores.server.report import hardware

_HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
_HEADER_FONT = Font(bold=True, color="FFFFFF")
_TITLE_FONT = Font(bold=True, size=12)
_DIM_FILL = PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid")
_DELTA_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
_DELTA_POS_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
_DELTA_NEG_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
_CENTER = Alignment(horizontal="center", vertical="center")
_THIN = Side(style="thin", color="BFBFBF")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)

# 差异列的数字格式：带符号的百分比
_DELTA_FORMAT = "0.00%"


def _constraints_text(constraints: dict) -> str:
    # 维度名 -> 中文展示
    label_map = {
        "model": "模型", "model_version": "模型版本",
        "model_params_b": "参数量(B)", "model_weight_gb": "权重占用(GiB)",
        "model_dtype": "权重精度",
        "framework": "框架", "framework_version": "框架版本",
        "gpu_type": "显卡", "tp": "TP", "dp": "DP", "pp": "PP",
        "ep": "EP", "cp": "CP", "kv_cache_dtype": "KV Cache Dtype",
        "hicache_enabled": "HiCache", "flexkv_enabled": "FlexKV",
        "torch_compile": "TorchCompile", "quantization": "量化",
        "attention_backend": "Attention后端",
        "bench_framework": "bench框架", "bench_flush_cache": "flush cache",
        "deployment_mode": "部署模式",
        "instances": "实例数", "kv_shared_backend": "共享KV后端",
        "router_policy": "路由策略",
    }
    parts = [f"{label_map.get(k, k)}: {v}" for k, v in constraints.items()]
    return " | ".join(parts)


def _as_number(value):
    """单元格值转 float；N/A、None、非数值返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


# 延迟类指标：越低越好，差异列符号与吞吐类相反
_LOWER_IS_BETTER_PREFIXES = ("TTFT_", "TPOT_", "ITL_", "E2E_")


def _is_lower_better(metric_name: str) -> bool:
    return metric_name.startswith(_LOWER_IS_BETTER_PREFIXES)


def _relative_delta(base, ref, *, lower_is_better: bool = False):
    """
    相对差异 (A vs B)，A=base（对比轴第一列），B=ref（第二列）。
    吞吐类：越高越好 → (A-B)/B，A 更高则为正。
    延迟类：越低越好 → (B-A)/B，A 更低则为正。
    """
    b, r = _as_number(base), _as_number(ref)
    if b is None or r is None or r == 0:
        return None
    if lower_is_better:
        return (r - b) / r
    return (b - r) / r


def _compare_pairs(column_labels: list) -> list[tuple]:
    """对比轴取值的两两组合 (A, B, "A vs B")，A 在前、B 在后。"""
    pairs = []
    for i, a in enumerate(column_labels):
        for b in column_labels[i + 1:]:
            pairs.append((a, b, f"{a} vs {b}"))
    return pairs


def _write_delta_cell(ws, row: int, col: int, delta, accum: dict[int, list[float]]):
    """写入单个差异单元格并累计块汇总。"""
    c = ws.cell(row=row, column=col, value=delta if delta is not None else "N/A")
    c.alignment = _CENTER
    c.border = _BORDER
    if delta is not None:
        c.number_format = _DELTA_FORMAT
        _style_delta_cell(c, delta)
        accum[col].append(delta)
    else:
        c.fill = _DELTA_FILL


def _style_delta_cell(cell, delta, *, bold: bool = False):
    """正数绿色、负数红色；零或 N/A 不着色。"""
    if not isinstance(delta, (int, float)):
        return
    if delta > 0:
        cell.font = Font(bold=bold, color="006100")
        cell.fill = _DELTA_POS_FILL
    elif delta < 0:
        cell.font = Font(bold=bold, color="C00000")
        cell.fill = _DELTA_NEG_FILL


def _dim_cell_value(val):
    """维度单元格展示：None → N/A。"""
    return "N/A" if val is None else val


_INVALID_SHEET_CHARS = re.compile(r"[:\\/?*\[\]]")


def _safe_sheet_title(name: str, used: set[str]) -> str:
    """Excel sheet 名：去非法字符、截断 31、去重。"""
    title = _INVALID_SHEET_CHARS.sub("_", str(name)).strip() or "sheet"
    title = title[:31]
    base, n = title, 2
    while title in used:
        suffix = f"_{n}"
        title = base[: 31 - len(suffix)] + suffix
        n += 1
    used.add(title)
    return title


def render_comparison(table: dict, compare_on: str, output_dir: str) -> str:
    """把对比宽表渲染为 xlsx，返回文件路径。

    若 table 含 "sheets"（按 sheet_dims 拆分，例如 text kind 下每个 prefix_rate
    一个 sheet），则逐 sheet 渲染；否则退化为单 sheet（旧行为）。
    sheet 集合 = 各副本在 sheet_dims 上取值的并集；某副本缺某取值时该列填 N/A，
    两列都有数据才计算差异（复用逐单元格逻辑）。
    """
    os.makedirs(output_dir, exist_ok=True)
    wb = Workbook()
    sheets = table.get("sheets")
    if sheets:
        used: set[str] = set()
        for i, view in enumerate(sheets):
            ws = wb.active if i == 0 else wb.create_sheet()
            ws.title = _safe_sheet_title(
                view.get("sheet_label") or f"sheet{i + 1}", used)
            _draw_sheet(ws, table, view, compare_on)
    else:
        ws = wb.active
        ws.title = "对比报告"
        _draw_sheet(ws, table, table, compare_on)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"对比报告_{compare_on}_{ts}.xlsx"
    path = os.path.join(output_dir, filename)
    wb.save(path)
    return path


def _draw_sheet(ws, table: dict, view: dict, compare_on: str) -> None:
    """在 ws 上绘制一个 sheet。全局信息（列轴/指标/显卡换算/notes）取自 table，
    分片信息（行键/矩阵/对齐率/场景标识）取自 view。单 sheet 时 view 即 table。"""
    column_labels = list(table["column_labels"])
    matrix = view["matrix"]
    metric_names = table["metric_names"]
    dim_labels = list(view.get("dim_labels") or table.get("dim_labels")
                      or schema.metric_dimension_keys())
    dim_keys = list(view.get("dim_keys") or table.get("dim_keys")
                    or schema.metric_dims())
    n_dims = len(dim_labels)

    gpu_scaled = table.get("gpu_scaled", False)
    column_gpus = table.get("column_gpus", {})
    column_gpu_types = table.get("column_gpu_types", {})
    column_instances = table.get("column_instances", {})
    column_scale = table.get("column_scale", {})
    coverage = view.get("coverage") or table.get("coverage") or {}
    notes = table.get("notes") or {}

    def _col_display(label) -> str:
        """列标签：弱扩展换算时追加 (×比例) 标识。"""
        scale = column_scale.get(label, 1)
        if gpu_scaled and scale not in (None, 1):
            return f"{label} (×{scale:g})"
        return str(label)

    def _metric_display(mname: str) -> str:
        """吞吐类指标名：换算后追加 (× scale) 标识。"""
        if gpu_scaled and mname in hardware.THROUGHPUT_METRICS:
            return f"{mname} (× scale)"
        return mname

    compare_pairs = _compare_pairs(column_labels)
    # 每个指标占的列数：对比轴取值数 + 两两差异列数
    group_width = len(column_labels) + len(compare_pairs)

    # ── 标题区 ──
    kind = notes.get("benchmark_kind") or table.get("benchmark_kind", "text")
    title = f"对比轴: {compare_on}　kind: {kind}"
    sheet_dims = view.get("sheet_dims") or {}
    if sheet_dims:
        sd_text = " ".join(
            f"{k}={'N/A' if v is None else v}" for k, v in sheet_dims.items())
        title += f"　场景: {sd_text}"
    ws.cell(row=1, column=1, value=title).font = _TITLE_FONT
    constraints = _constraints_text(table["constraints"])
    if constraints:
        ws.cell(row=2, column=1, value=f"约束: {constraints}")
    note_bits = []
    if notes.get("multi_framework"):
        note_bits.append("含多个框架（版本号不可跨框架比较）")
    if notes.get("multi_version"):
        note_bits.append("含多个框架版本（各自独立取出）")
    if len(column_labels) > 2:
        note_bits.append(f"对比轴 {len(column_labels)} 个取值，差异列为两两对比")
    if gpu_scaled:
        parts = []
        for label in column_labels:
            gpus = column_gpus.get(label)
            if gpus:
                scale = column_scale.get(label, 1)
                tag = f"×{scale:g}" if scale not in (None, 1) else "基准"
                parts.append(f"{label}={hardware.unit_desc(gpus, column_gpu_types.get(label, ''), column_instances.get(label))}({tag})")
        note_bits.append(
            "已按机器数弱扩展归一（机器数 = 卡数 ÷ 该型号每机卡数，可为 0.5/0.25 等小数）："
            "吞吐类×机器数比例、concurrency 同比对齐、"
            "延迟类(TTFT/TPOT/ITL/E2E)保持原值　" + "，".join(parts)
        )
    total = coverage.get("total_rows", 0)
    aligned = coverage.get("aligned_rows", 0)
    if total:
        rate = aligned / total if total else 0
        note_bits.append(
            f"对齐率 {aligned}/{total}（{rate:.0%}）：两边都有数据的场景行数 / 总场景行数")
        if rate < 0.5 and total >= 2:
            note_bits.append("对齐率偏低，可能两边扫描配置不一致（分辨率/图数/前缀等不同）")
    if notes.get("merged_from"):
        note_bits.append(
            f"同维度多条 run 已按场景行键合并：{', '.join(notes['merged_from'])}")
    if note_bits:
        ws.cell(row=3, column=1, value="说明: " + "；".join(note_bits))

    top_row, sub_row = 5, 6
    data_start = 7

    # ── 双层表头 ──
    # 左侧维度列：按 kind 动态渲染，纵向合并两行
    for idx, dim_label in enumerate(dim_labels, start=1):
        ws.merge_cells(start_row=top_row, start_column=idx, end_row=sub_row, end_column=idx)
        ws.cell(row=top_row, column=idx, value=dim_label)

    # 指标列组
    col = n_dims + 1
    delta_columns: list[int] = []
    for mname in metric_names:
        end_col = col + group_width - 1
        if group_width > 1:
            ws.merge_cells(start_row=top_row, start_column=col, end_row=top_row, end_column=end_col)
        ws.cell(row=top_row, column=col, value=_metric_display(mname))
        for offset, col_label in enumerate(column_labels):
            ws.cell(row=sub_row, column=col + offset, value=_col_display(col_label))
        for k, (label_a, label_b, _) in enumerate(compare_pairs):
            delta_col = col + len(column_labels) + k
            ws.cell(row=sub_row, column=delta_col,
                    value=f"{_col_display(label_a)} vs {_col_display(label_b)}")
            delta_columns.append(delta_col)
        col = end_col + 1

    last_col = col - 1
    for r in (top_row, sub_row):
        for j in range(1, last_col + 1):
            c = ws.cell(row=r, column=j)
            c.fill = _HEADER_FILL
            c.font = _HEADER_FONT
            c.alignment = _CENTER
            c.border = _BORDER

    # ── 数据区：按 Input_Length 分块，块尾追加差异均值汇总行 ──
    row_cursor = data_start
    delta_accum: dict[int, list[float]] = {j: [] for j in delta_columns}
    prev_input_length = None

    def flush_block(cursor: int) -> int:
        """写入当前块的差异均值汇总行，返回下一个可用行号。"""
        if not compare_pairs or not any(delta_accum.values()):
            delta_accum.update({j: [] for j in delta_columns})
            return cursor
        for j in delta_columns:
            vals = delta_accum[j]
            if not vals:
                continue
            avg = sum(vals) / len(vals)
            c = ws.cell(row=cursor, column=j, value=avg)
            c.alignment = _CENTER
            c.number_format = _DELTA_FORMAT
            c.border = _BORDER
            _style_delta_cell(c, avg, bold=True)
        delta_accum.update({j: [] for j in delta_columns})
        return cursor + 1

    for entry in matrix:
        dims = entry.get("dims") or {}
        il = dims.get("input_length", entry.get("input_length"))
        if prev_input_length is not None and il != prev_input_length:
            row_cursor = flush_block(row_cursor)
        prev_input_length = il

        for j, key in enumerate(dim_keys, start=1):
            c = ws.cell(row=row_cursor, column=j,
                        value=_dim_cell_value(dims.get(key, entry.get(key))))
            c.fill = _DIM_FILL
            c.alignment = _CENTER
            c.border = _BORDER

        col = n_dims + 1
        for mname in metric_names:
            per_column = entry["metrics"].get(mname, {})
            for offset, col_label in enumerate(column_labels):
                c = ws.cell(row=row_cursor, column=col + offset,
                            value=per_column.get(col_label, "N/A"))
                c.alignment = _CENTER
                c.border = _BORDER
            lower = _is_lower_better(mname)
            for k, (label_a, label_b, _) in enumerate(compare_pairs):
                delta_col = col + len(column_labels) + k
                delta = _relative_delta(
                    per_column.get(label_a),
                    per_column.get(label_b),
                    lower_is_better=lower,
                )
                _write_delta_cell(ws, row_cursor, delta_col, delta, delta_accum)
            col += group_width
        row_cursor += 1

    if prev_input_length is not None:
        row_cursor = flush_block(row_cursor)

    # 冻结表头 + 左侧维度列
    ws.freeze_panes = ws.cell(row=data_start, column=n_dims + 1)

    # 列宽自适应（简单估算）
    for j in range(1, last_col + 1):
        letter = get_column_letter(j)
        max_len = 0
        for i in range(sub_row, row_cursor):
            v = ws.cell(row=i, column=j).value
            if v is not None:
                max_len = max(max_len, len(f"{v:.4f}" if isinstance(v, float) else str(v)))
        ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 32)
