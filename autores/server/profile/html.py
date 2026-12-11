"""profile 单文件 HTML：元信息 + 诊断结论 + 分阶段指标 + kernel 分类 / Top kernel + 主阶段甘特图（内嵌 SVG）。"""
from __future__ import annotations

import html
import json
import os
import re

SVG_INLINE_MAX = 8 * 1024 * 1024
_PHASE_LABEL = {"full": "全段", "steady": "稳态段", "decode": "纯 decode 段"}
_CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f6f7f9;color:#1f2328}
main{max-width:1280px;margin:0 auto;padding:24px}
h1{font-size:20px;margin:0 0 6px}h2{font-size:16px;margin:28px 0 10px;border-left:4px solid #3b82f6;padding-left:8px}
.sub{color:#59636e;font-size:13px}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:14px 16px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:6px 18px;font-size:13px}
.grid b{color:#59636e;font-weight:500;margin-right:6px}
.kpi{display:flex;gap:12px;flex-wrap:wrap}.kpi div{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:10px 14px;min-width:130px}
.kpi span{display:block;font-size:12px;color:#59636e}.kpi strong{font-size:20px}
.f{border-left:4px solid #9ca3af}.f.bad{border-left-color:#dc2626}.f h3{font-size:14px;margin:0 0 6px}
.tag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:4px;margin-right:6px;background:#eef2ff;color:#3730a3}
.tag.bad{background:#fee2e2;color:#991b1b}
.f ul{margin:4px 0 4px 18px;padding:0;font-size:13px}.f .adv{color:#065f46}
table{border-collapse:collapse;width:100%;font-size:13px;background:#fff}
th,td{border:1px solid #e5e7eb;padding:5px 8px;text-align:left}th{background:#f3f4f6;font-weight:600}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:10px;background:#3b82f6;border-radius:2px}
.svg{overflow:auto;background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:8px}
.svg svg{max-width:none}
code{background:#f3f4f6;padding:1px 4px;border-radius:3px;font-size:12px}
"""


def _e(v) -> str:
    return html.escape("" if v is None else str(v))


def _num(v, nd=1) -> str:
    if v is None:
        return "-"
    if isinstance(v, (int, float)):
        return f"{v:,.{nd}f}" if isinstance(v, float) else f"{v:,}"
    return _e(v)


def _read_svg(path: str) -> str | None:
    try:
        if os.path.getsize(path) > SVG_INLINE_MAX:
            return None
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return None
    return re.sub(r"^\s*<\?xml[^>]*\?>", "", text)


def _meta_section(doc: dict, meta: dict) -> str:
    params = doc.get("params") or {}
    prof = meta.get("profile") or doc.get("profile") or {}
    items = [
        ("模型", f"{doc.get('model')} {doc.get('model_version') or ''}".strip()),
        ("参数量", f"{doc.get('model_params_b')} B" if doc.get("model_params_b") else None),
        ("框架", f"{doc.get('framework')} {doc.get('framework_version')}"),
        ("显卡", f"{doc.get('gpu_type')} × {doc.get('gpu_count')}"),
        ("profiler", doc.get("profiler")),
        ("压测工具", doc.get("bench_framework")),
        ("并发 / 输入 / 输出", f"{doc.get('concurrency')} / {doc.get('input_len')} / {doc.get('output_len')}"),
        ("prompts", doc.get("prompts")),
        ("采集 step", doc.get("profile_steps")),
        ("TP / DP / PP", f"{params.get('tp')} / {params.get('dp')} / {params.get('pp')}"),
        ("EP", params.get("ep_enabled")),
        ("量化", params.get("quantization") or "无"),
        ("KV dtype", params.get("kv_cache_dtype")),
        ("torch.compile", params.get("torch_compile")),
        ("采集选项", json.dumps(prof.get("options") or {}, ensure_ascii=False) if prof.get("options") else None),
    ]
    cells = "".join(f"<div><b>{_e(k)}</b>{_e(v)}</div>" for k, v in items
                    if v is not None and v != "" and "None / None" not in str(v))
    cmd = doc.get("launch_cmd") or ""
    cmd_html = f'<div class="sub" style="margin-top:8px">启动命令：<code>{_e(cmd)}</code></div>' if cmd else ""
    return f'<div class="card"><div class="grid">{cells}</div>{cmd_html}</div>'


def _kpis(diag: dict) -> str:
    main = diag["phases"].get(diag["main_phase"], {})
    busy = (main.get("busy_pct") or {}).get("avg")
    dec = diag.get("decode_run") or {}
    problems = sum(1 for f in diag["findings"] if f["level"] == "问题")
    items = [
        ("主阶段", _PHASE_LABEL.get(diag["main_phase"], diag["main_phase"])),
        ("GPU 忙碌率", f"{busy}%" if busy is not None else "-"),
        ("暴露通信", f"{main.get('exposed_comm_pct_avg')}%"),
        ("每卡空闲 ms", _num(main.get("idle_ms_per_gpu"), 1)),
        ("decode step ms", _num(dec.get("period_ms"), 2) if dec else "-"),
        ("问题数", str(problems)),
    ]
    return '<div class="kpi">' + "".join(f"<div><span>{_e(k)}</span><strong>{_e(v)}</strong></div>"
                                        for k, v in items) + "</div>"


def _findings(diag: dict) -> str:
    fs = sorted(diag["findings"], key=lambda f: 0 if f["level"] == "问题" else 1)
    out = []
    for f in fs:
        bad = f["level"] == "问题"
        ev = "".join(f"<li>{_e(x)}</li>" for x in f.get("evidence") or [])
        adv = "".join(f'<li class="adv">{_e(x)}</li>' for x in f.get("advice") or [])
        out.append(f'<div class="card f{" bad" if bad else ""}"><h3><span class="tag{" bad" if bad else ""}">'
                   f'{_e(f["level"])}</span><span class="tag">{_e(f.get("rule", ""))}</span>{_e(f["title"])}</h3>'
                   f'{"<ul>" + ev + "</ul>" if ev else ""}{"<ul>" + adv + "</ul>" if adv else ""}</div>')
    errs = diag.get("rule_errors") or []
    if errs:
        rows = "".join(f"<li>{_e(e['rule'])}: {_e(e['error'])}</li>" for e in errs)
        out.append(f'<div class="card f"><h3>规则执行出错（不影响其它规则）</h3><ul>{rows}</ul></div>')
    return "".join(out) or '<div class="card">没有命中任何规则</div>'


def _phase_table(diag: dict) -> str:
    rows = []
    for name, m in diag["phases"].items():
        busy = m.get("busy_pct") or {}
        cat = (m.get("categories") or [{}])[0]
        rows.append(f"<tr><td>{_e(_PHASE_LABEL.get(name, name))}</td>"
                    f"<td class=n>{_num(m['range_ms'][0])} – {_num(m['range_ms'][1])}</td>"
                    f"<td class=n>{_num(m.get('span_ms'))}</td><td class=n>{m.get('gpus')}</td>"
                    f"<td class=n>{busy.get('avg')}% <span class=sub>({busy.get('min')}–{busy.get('max')})</span></td>"
                    f"<td class=n>{m.get('exposed_comm_pct_avg')}%</td><td class=n>{_num(m.get('idle_ms_per_gpu'), 2)}</td>"
                    f"<td>{_e(cat.get('name', '-'))} {cat.get('pct', '')}%</td></tr>")
    return ("<table><tr><th>阶段</th><th>区间 ms</th><th>时长 ms</th><th>GPU</th><th>忙碌率 avg (min–max)</th>"
            "<th>暴露通信</th><th>每卡空闲 ms</th><th>最大类别</th></tr>" + "".join(rows) + "</table>")


def _gaps(m: dict) -> str:
    gaps = m.get("gap_ms_per_gpu") or {}
    if not gaps:
        return ""
    peak = max(gaps.values()) or 1
    rows = "".join(f'<tr><td>{_e(k)}</td><td class=n>{v:.2f}</td><td style="width:50%"><div class="bar" '
                   f'style="width:{100 * v / peak:.1f}%;background:#f59e0b"></div></td></tr>' for k, v in gaps.items())
    return "<table><tr><th>空泡长度</th><th>每卡累计 ms</th><th></th></tr>" + rows + "</table>"


def _categories(m: dict) -> str:
    rows = "".join(f'<tr><td>{_e(c["name"])}</td><td class=n>{c["pct"]}%</td><td class=n>{c["ms_per_gpu"]:.2f}</td>'
                   f'<td style="width:45%"><div class="bar" style="width:{c["pct"]}%"></div></td></tr>'
                   for c in m.get("categories") or [])
    return "<table><tr><th>类别</th><th>占 kernel 时间</th><th>每卡 ms</th><th></th></tr>" + rows + "</table>"


def _top_kernels(m: dict) -> str:
    rows = "".join(f'<tr><td>{_e(k["name"][:140])}</td><td>{_e(k["cat"])}</td><td class=n>{k["pct"]}%</td>'
                   f'<td class=n>{k["count"]:,}</td><td class=n>{k["avg_us"]}</td></tr>'
                   for k in m.get("top_kernels") or [])
    return "<table><tr><th>kernel</th><th>类别</th><th>占比</th><th>次数</th><th>平均 µs</th></tr>" + rows + "</table>"


def render(doc: dict, diag: dict, run_dir: str, meta: dict) -> str:
    run_id = doc["run_id"]
    main = diag["main_phase"]
    m = diag["phases"].get(main, {})
    svg = _read_svg(os.path.join(run_dir, "report", main, "timeline.svg"))
    svg_html = (f'<div class="svg">{svg}</div><p class="sub">鼠标悬停色块看 kernel 名和耗时。</p>' if svg else
                '<div class="card sub">主阶段没有 timeline.svg（或文件超过 8 MiB，未内嵌）。</div>')
    traces = [p for p in ("decode", "steady", "full")
              if os.path.isfile(os.path.join(run_dir, "report", p, "trace.json"))]
    trace_html = ""
    if traces:
        links = " · ".join(f'<a href="/profiles/{_e(run_id)}/trace/{p}">{_PHASE_LABEL[p]} trace.json</a>'
                           for p in traces)
        trace_html = (f'<p class="sub">交互式时间线：下载 {links}，打开 <a href="https://ui.perfetto.dev" '
                      f'target="_blank">ui.perfetto.dev</a> → Open trace file（在浏览器本地解析，不上传）。</p>')
    title = f"{doc.get('model')} · {doc.get('framework')} {doc.get('framework_version')} · {doc.get('profiler')}"
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)} · {_e(run_id)}</title><style>{_CSS}</style></head>
<body><main>
<h1>{_e(title)}</h1>
<div class="sub">run_id {_e(run_id)} · 采集于 {_e(doc.get('run_timestamp'))} · 规则版本 {_e(diag['rules_version'])}</div>
{_meta_section(doc, meta)}
{_kpis(diag)}
<h2>诊断结论</h2>
{_findings(diag)}
<h2>分阶段指标</h2>
{_phase_table(diag)}
<h2>{_e(_PHASE_LABEL.get(main, main))}：空泡分布</h2>
{_gaps(m)}
<h2>{_e(_PHASE_LABEL.get(main, main))}：kernel 分类</h2>
{_categories(m)}
<h2>{_e(_PHASE_LABEL.get(main, main))}：Top kernel</h2>
{_top_kernels(m)}
<h2>{_e(_PHASE_LABEL.get(main, main))}：甘特图</h2>
{svg_html}
{trace_html}
<p class="sub">规则说明：docs/profile-analysis-rules.md。时间均相对整份 profile 的第一个 kernel。</p>
</main></body></html>
"""
