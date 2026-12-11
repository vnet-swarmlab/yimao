"""Read-only ``/memory`` page: what long-term memory this run was given (memory-v1 §5.12)."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from sn_agent.runtime.world_memory.store import WorldStore, scope_for

_STYLE = ("body{margin:0;background:#0e1116;color:#e6edf3;font:14px/1.5 -apple-system,'PingFang SC',sans-serif}"
          "main{max-width:1200px;margin:auto;padding:20px}a{color:#56d4cd}table{border-collapse:collapse;width:100%}"
          "td,th{border-bottom:1px solid #2d3540;padding:6px 8px;text-align:left;vertical-align:top}"
          "th{color:#8b98a5;font-weight:550}.cards{display:flex;gap:12px;flex-wrap:wrap}"
          ".card{background:#161b22;border:1px solid #2d3540;border-radius:8px;padding:12px 16px}"
          ".card b{display:block;font-size:22px}.muted{color:#8b98a5}")
_LABELS = {"facts": "库中事实", "rooms": "房间", "procedures": "流程经验", "shown": "本次取用的事实",
           "shown_then_refuted": "取用后被本次推翻", "facts_added": "本次写入事实", "procedure_evidence": "本次流程证据"}


def build_memory_page(run_dir: str | Path) -> str:
    run_dir = Path(run_dir)
    try:
        task = json.loads((run_dir / "session.json").read_text(encoding="utf-8")).get("task") or ""
    except (OSError, ValueError):
        task = ""
    root = run_dir.parent.parent.parent / ".world-memory"  # <launch dir>/data/runs/<run>
    cards, rows = "<p class='muted'>没有找到长期记忆库。</p>", []
    if (root / f"{scope_for(task)}.sqlite").exists():
        stats = WorldStore(root, scope_for(task)).stats(run_dir.name)
        cards = "".join(f"<div class='card'><span class='muted'>{_LABELS[k]}</span><b>{v}</b></div>"
                        for k, v in stats.items())
    try:
        lines = (run_dir / "memory_retrievals.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in reversed(lines[-50:]):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        items = [*(f"路线：{r}" for r in row.get("routes", [])),
                 *(f"{f['text']}（{f['level']}，{f['confidence']}）" for f in row.get("facts", []))]
        rows.append(f"<tr><td>{escape(row.get('ts', ''))}<br><span class='muted'>{escape(row.get('timing', ''))}"
                    f"</span></td><td>{escape(row.get('query', ''))}</td><td>"
                    + "<br>".join(escape(i) for i in items) + "</td></tr>")
    table = ("<table><thead><tr><th>时间 · 时机</th><th>查询</th><th>返回的记忆</th></tr></thead><tbody>"
             + "".join(rows) + "</tbody></table>") if rows else "<p class='muted'>本次还没有检索记录。</p>"
    return (f"<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta http-equiv='refresh' content='5'>"
            f"<title>长期记忆</title><style>{_STYLE}</style></head><body><main>"
            f"<p><a href='/'>← 目标监控</a></p><h1>长期记忆</h1><div class='cards'>{cards}</div>"
            f"<h2>最近 50 次检索</h2>{table}</main></body></html>")
