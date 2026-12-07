"""
硬件规模换算：读取入库时已算好的 gpu_count，并为"对齐卡数/机器数"的弱扩展对比做吞吐换算。

卡数在入库阶段（tools/to_csv.py extract_launch_params / PD extract_role）已按
tools/gpu_count.py 回填 tp/pp/dp 默认值并写入 extra.gpu_count（或表列 gpu_count）。
本模块**不再**从 params 反推 PD 总卡数，只消费入库结果；老数据无 gpu_count 时
才回退到 effective_gpu_count(params) × instances 兜底。

多实例集群（D28）：gpu_count 已是「单实例卡数 × instances」的集群总卡数，
机器数照常 = gpu_count / cards_per_machine，所以多实例 vs 单实例的弱扩展对比
无需特殊处理；instances 只用于表头展示（'16卡(2机,2实例)'）。

弱扩展对比（normalize_gpu_scale）：
  统一以**机器数**为基准，machines = gpu_count / cards_per_machine，**允许小数**
  （H20 4 卡 = 0.5 机、2 卡 = 0.25 机）。归一到组内最大机器数，
  吞吐类 × scale、concurrency × scale，延迟类保持原值。
  不再有"按卡数"的分支——同型号时机器数与卡数成正比，结果等价；
  跨型号时机器数才是可比口径（8 卡/机的 1 机 ≠ 16 卡/机的 1 机的卡数，但都是一台机器）。
"""
from __future__ import annotations

import importlib.util
import os

# 会随卡数线性换算的吞吐类指标（其余指标保持原值）
THROUGHPUT_METRICS: frozenset[str] = frozenset({
    "Request_Throughput",
    "Input_Throughput",
    "Output_Throughput",
    "Total_Throughput",
})

_GPU_COUNT_MOD = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "tools", "gpu_count.py",
)
_GPU_PRESETS_MOD = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "tools", "gpu_memory_presets.py",
)
_gc = None
_gp = None


def _load_gc():
    global _gc
    if _gc is not None:
        return _gc
    spec = importlib.util.spec_from_file_location("_autores_gpu_count", _GPU_COUNT_MOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _gc = mod
    return _gc


def _load_gpu_presets():
    global _gp
    if _gp is not None:
        return _gp
    spec = importlib.util.spec_from_file_location("_autores_gpu_presets_hw", _GPU_PRESETS_MOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _gp = mod
    return _gp


def gpus_per_machine(gpu_type: str) -> int:
    return _load_gpu_presets().gpus_per_machine(gpu_type)


def effective_gpu_count(framework: str, params: dict | None) -> int:
    """兜底：从 params 推算卡数（老数据或未走 extract 的路径）。"""
    return _load_gc().effective_gpu_count(framework, params)


def gpu_count_of_doc(doc: dict) -> int:
    """读取文档上的 gpu_count（入库时已算好）；缺失时从 params 兜底。"""
    if doc.get("gpu_count") is not None:
        return int(doc["gpu_count"])
    extra = doc.get("extra") or {}
    if extra.get("gpu_count") is not None:
        return int(extra["gpu_count"])
    per_instance = effective_gpu_count(doc.get("framework", ""), doc.get("params"))
    return per_instance * instances_of_doc(doc)


def instances_of_doc(doc: dict) -> int:
    """colocated 多实例台数；PD / 老数据（NULL）按 1。"""
    try:
        n = int(doc.get("instances") or 1)
    except (TypeError, ValueError):
        return 1
    return n if n >= 1 else 1


def machines_of(gpus: int, gpu_type: str = "") -> float:
    """
    卡数 → 机器数，允许小数：4 卡 / 8 卡每机 = 0.5 机，2 卡 = 0.25 机。
    未知型号按注册表回退值（8 卡/机）折算。
    """
    per = gpus_per_machine(gpu_type)
    n = int(gpus) if gpus else 0
    if n <= 0 or per <= 0:
        return 0.0
    return n / per


def fmt_machines(machines: float | None) -> str:
    """机器数的紧凑写法：2 / 1.5 / 0.5 / 0.25。"""
    if machines is None:
        return "—"
    if float(machines).is_integer():
        return str(int(machines))
    return f"{machines:g}"


def unit_desc(gpus: int, gpu_type: str = "", instances: int | None = None) -> str:
    """
    人类可读的规模描述，统一带机器数：'16卡(2机)' / '4卡(0.5机)'；
    多实例（instances > 1）追加实例数：'16卡(2机,2实例)'。
    """
    machines = machines_of(gpus, gpu_type)
    inst = f"{instances}实例" if instances and instances > 1 else ""
    if machines <= 0:
        return f"{gpus}卡({inst})" if inst else f"{gpus}卡"
    inner = fmt_machines(machines) + "机" + (f",{inst}" if inst else "")
    return f"{gpus}卡({inner})"


def _scaled_number(value, scale: float):
    """按比例换算一个数值；None 保持 None；整数结果去小数。"""
    if value is None or isinstance(value, bool):
        return value
    if not isinstance(value, (int, float)):
        return value
    scaled = value * scale
    if float(scaled).is_integer():
        return int(scaled)
    return scaled


def scale_metrics(metrics: list[dict], scale: float) -> list[dict]:
    """
    对一份 metric 记录按机器数比例做弱扩展换算：
      - 吞吐类 × scale
      - concurrency × scale（对齐每机并发）
      - 其余（延迟类、input_length 等）保持不变
    """
    out: list[dict] = []
    for m in metrics:
        rec = dict(m)
        if scale != 1:
            if rec.get("concurrency") is not None:
                rec["concurrency"] = _scaled_number(rec["concurrency"], scale)
            for key in THROUGHPUT_METRICS:
                if key in rec:
                    rec[key] = _scaled_number(rec[key], scale)
        out.append(rec)
    return out


def annotate_and_scale(docs: list[dict]) -> bool:
    """
    就地为每个 doc 读取 gpu_count、折算机器数，并归一到组内最大机器数。
    在 doc 上写入 _gpus / _instances / _machines / _scale / _unit_count 注记；
    返回是否发生了实际换算（存在 scale != 1）。
    """
    if not docs:
        return False

    for doc in docs:
        doc["_gpus"] = gpu_count_of_doc(doc)
        doc["_instances"] = instances_of_doc(doc)
        doc["_machines"] = machines_of(doc["_gpus"], doc.get("gpu_type", ""))

    bases = [doc["_machines"] for doc in docs if doc["_machines"] > 0]
    max_basis = max(bases) if bases else 0.0

    scaled_any = False
    for doc in docs:
        basis = doc["_machines"]
        scale = max_basis / basis if basis > 0 and max_basis > 0 else 1.0
        doc["_scale"] = scale
        doc["_unit"] = "machine"
        doc["_unit_count"] = basis
        if scale != 1:
            scaled_any = True
            doc["metrics"] = scale_metrics(doc.get("metrics", []), scale)
    return scaled_any
