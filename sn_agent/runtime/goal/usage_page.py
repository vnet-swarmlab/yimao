"""Static, read-only page served by the existing Goal dashboard port."""

USAGE_PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM Token 监控</title>
<style>
:root{color-scheme:dark;--bg:#0e1116;--panel:#161b22;--line:#2d3540;--text:#e6edf3;--muted:#8b98a5;--cyan:#56d4cd;--green:#7ee787;--amber:#e3b341}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
header{padding:20px 24px;border-bottom:1px solid var(--line);display:flex;align-items:flex-start;justify-content:space-between;gap:16px;flex-wrap:wrap}
h1{margin:0;font-size:21px}h2{font-size:15px;margin:0 0 15px}.muted{color:var(--muted)}.tiny{font-size:12px}a{color:var(--cyan);text-decoration:none}a:hover{text-decoration:underline}
main{max-width:1350px;margin:auto;padding:22px 24px 60px}.cards{display:grid;grid-template-columns:repeat(5,minmax(150px,1fr));gap:12px}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:17px}.card .value{font-size:27px;font-weight:650;margin:3px 0}.card .label{color:var(--muted);font-size:12px}.panel{margin-top:16px;overflow:auto}
table{border-collapse:collapse;width:100%;min-width:800px}th,td{text-align:right;border-bottom:1px solid var(--line);padding:10px 8px;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:550;font-size:12px}tbody tr:last-child td{border-bottom:0}.name{font-weight:600}.bar{height:7px;background:#27313d;border-radius:20px;width:130px;margin-left:auto}.bar span{display:block;height:100%;background:var(--cyan);border-radius:20px}.hint{padding:12px 0;color:var(--muted)}.warn{color:var(--amber)}
@media(max-width:780px){main{padding:14px}.cards{grid-template-columns:repeat(2,minmax(130px,1fr))}.card .value{font-size:22px}}
</style></head><body>
<header><div><div class="tiny muted">● LIVE · 每 2 秒刷新</div><h1>LLM Token 监控</h1><div id="meta" class="tiny muted">读取中…</div></div><nav><a href="/">← 目标监控</a> · <a href="/context">上下文监控</a></nav></header>
<main>
<section class="cards" aria-label="总用量"><div class="card"><div class="label">LLM 调用次数</div><div class="value" id="total-calls">—</div><div class="tiny muted" id="call-coverage"></div></div><div class="card"><div class="label">总 Token</div><div class="value" id="total-tokens">—</div><div class="tiny muted">输入 + 输出；缓存命中不重复相加</div></div><div class="card"><div class="label">输入 / 输出</div><div class="value" id="io-tokens">—</div><div class="tiny muted" id="cached-tokens"></div></div><div class="card"><div class="label">失败 / 用量未知调用</div><div class="value" id="quality">—</div><div class="tiny muted">失败重试仍计入调用次数</div></div><div class="card"><div class="label">总耗时 · 任务执行</div><div class="value" id="duration">—</div><div class="tiny muted" id="duration-note"></div></div></section>
<section class="panel"><h2>按交互类型分布</h2><table><thead><tr><th>类型</th><th>调用次数</th><th>调用占比</th><th>失败</th><th>失败率</th><th>平均耗时</th><th>输入 Token</th><th>输出 Token</th><th>总 Token</th><th>Token 占比</th><th>平均 Token/次</th></tr></thead><tbody id="categories"></tbody></table></section>
<section class="panel"><h2>按调用来源</h2><table><thead><tr><th>来源</th><th>调用次数</th><th>总 Token</th></tr></thead><tbody id="callers"></tbody></table></section>
<section class="panel"><h2>按模型</h2><table><thead><tr><th>模型</th><th>调用次数</th><th>总 Token</th></tr></thead><tbody id="models"></tbody></table></section>
<section class="panel"><h2>错误调用分布</h2><table><thead><tr><th>交互类型</th><th>调用来源</th><th>错误类型</th><th>HTTP 状态</th><th>次数</th><th>可归因 Token</th><th>平均请求耗时</th></tr></thead><tbody id="errors"></tbody></table></section>
<section class="panel"><h2>最近 30 次实际请求</h2><table><thead><tr><th>时间</th><th>类型</th><th>来源</th><th>模型</th><th>状态</th><th>错误类型</th><th>耗时</th><th>输入</th><th>输出</th><th>总 Token</th></tr></thead><tbody id="recent"></tbody></table><div class="hint" id="coverage-note"></div></section>
</main>
<script>
const fmt=n=>Number(n||0).toLocaleString('zh-CN');
const duration=ms=>ms==null?'—':`${(ms/1000).toFixed(2)} 秒`;
const taskDuration=ms=>{if(ms==null)return '—';const s=Math.floor(ms/1000),h=Math.floor(s/3600),m=Math.floor(s%3600/60),sec=s%60;return h?`${h} 小时 ${m} 分 ${sec} 秒`:m?`${m} 分 ${sec} 秒`:`${sec} 秒`};
const el=id=>document.getElementById(id);
function cell(row,value,first=false){const node=document.createElement(first?'th':'td');node.textContent=String(value??'—');row.appendChild(node);return node}
function render(data){
 const t=data.totals,c=data.coverage;
 el('meta').textContent=`Session ${data.session_id} · 最近更新 ${new Date().toLocaleTimeString()}`;
 el('total-calls').textContent=fmt(t.calls);el('total-tokens').textContent=fmt(t.total_tokens);
 el('io-tokens').textContent=`${fmt(t.prompt_tokens)} / ${fmt(t.completion_tokens)}`;
 el('cached-tokens').textContent=`其中缓存命中 ${fmt(t.cached_tokens)} Token`;
 el('quality').textContent=`${fmt(t.failed_calls)} / ${fmt(t.unknown_usage_calls)}`;
 const task=data.task_timing||{};el('duration').textContent=taskDuration(task.duration_ms);
 el('duration-note').textContent=task.source==='recorded'?'实际执行时段之和，暂停期间不计入':task.source==='recorded_partial'?'仅已记录的执行时段；旧时段或丢失事件可能未计入':task.source==='session_estimate'?'旧任务按会话起止时间估算，可能包含空闲时间':'旧任务缺少可靠起止记录';
 el('call-coverage').textContent=`实时请求 ${fmt(c.live_attempts)} · 历史估算 ${fmt(c.historical_estimated_calls)}`+(c.dropped_attempts?` · 监控丢弃 ${fmt(c.dropped_attempts)}`:'');
 const categories=el('categories');categories.replaceChildren();
 for(const item of data.categories){const row=document.createElement('tr');cell(row,item.label,true);cell(row,fmt(item.calls));cell(row,`${item.call_percent}%`);cell(row,fmt(item.failed_calls));cell(row,`${item.failure_rate_percent}%`);cell(row,duration(item.avg_duration_ms));cell(row,fmt(item.prompt_tokens));cell(row,fmt(item.completion_tokens));cell(row,fmt(item.total_tokens));const share=cell(row,`${item.token_percent}%`);const bar=document.createElement('div');bar.className='bar';const fill=document.createElement('span');fill.style.width=`${Math.min(100,Math.max(0,item.token_percent))}%`;bar.appendChild(fill);share.appendChild(bar);cell(row,fmt(item.avg_tokens_per_call));categories.appendChild(row)}
 const callers=el('callers');callers.replaceChildren();for(const item of data.by_caller){const row=document.createElement('tr');cell(row,item.caller,true);cell(row,fmt(item.calls));cell(row,fmt(item.total_tokens));callers.appendChild(row)}
 const models=el('models');models.replaceChildren();for(const item of data.by_model){const row=document.createElement('tr');cell(row,item.model,true);cell(row,fmt(item.calls));cell(row,fmt(item.total_tokens));models.appendChild(row)}
 const errors=el('errors');errors.replaceChildren();if(!data.by_error.length){const row=document.createElement('tr');const empty=cell(row,'暂无错误调用');empty.colSpan=7;empty.style.textAlign='left';errors.appendChild(row)}for(const item of data.by_error){const row=document.createElement('tr');cell(row,data.categories.find(x=>x.key===item.category)?.label||item.category,true);cell(row,item.caller);cell(row,item.kind);cell(row,item.status_code==null?'—':item.status_code);cell(row,fmt(item.calls));cell(row,fmt(item.known_tokens));cell(row,duration(item.avg_duration_ms));errors.appendChild(row)}
 const recent=el('recent');recent.replaceChildren();if(!data.recent.length){const row=document.createElement('tr');const empty=cell(row,'暂无实时请求：监控启用后的每次实际请求会显示在这里');empty.colSpan=10;empty.style.textAlign='left';recent.appendChild(row)}for(const item of data.recent){const row=document.createElement('tr');cell(row,item.timestamp?new Date(item.timestamp).toLocaleString():'—',true);cell(row,data.categories.find(x=>x.key===item.category)?.label||item.category);cell(row,item.caller);cell(row,item.model||'—');cell(row,item.status);const reason=item.error_kind?item.error_kind+(item.error_status_code?` · HTTP ${item.error_status_code}`:''):'—';const error=cell(row,reason);if(item.error_kind)error.className='warn';cell(row,duration(item.duration_ms));cell(row,fmt(item.usage.prompt_tokens));cell(row,fmt(item.usage.completion_tokens));cell(row,fmt(item.usage.total_tokens));recent.appendChild(row)}
 el('coverage-note').textContent=c.note+(c.usage_missing_calls?` ${fmt(c.usage_missing_calls)} 次请求未返回 token 用量，显示为 0。`:'')+(c.duration_missing_calls?` ${fmt(c.duration_missing_calls)} 次请求缺少单次耗时。`:'')+` 已知请求平均耗时 ${duration(t.avg_duration_ms)}，${fmt(t.duration_known_calls)} 次有记录；顶部总耗时包含任务执行中的等待与工具调用。`;
}
let busy=false;async function tick(){if(busy)return;busy=true;try{const response=await fetch('/api/usage?t='+Date.now(),{cache:'no-store'});if(!response.ok)throw new Error(`HTTP ${response.status}`);render(await response.json())}catch(error){el('meta').textContent='读取失败，等待重试'}finally{busy=false;setTimeout(tick,2000)}}tick();
</script></body></html>'''
