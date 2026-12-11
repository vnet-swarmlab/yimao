"""Static, read-only page: the latest request's state view and focus card (context_view.json)."""

CONTEXT_PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>上下文监控</title>
<style>
:root{color-scheme:dark;--bg:#0e1116;--panel:#161b22;--line:#2d3540;--text:#e6edf3;--muted:#8b98a5;--cyan:#56d4cd;--green:#7ee787;--amber:#e3b341;--red:#ff7b72}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
header{padding:20px 24px;border-bottom:1px solid var(--line);display:flex;align-items:flex-start;justify-content:space-between;gap:16px;flex-wrap:wrap}
h1{margin:0;font-size:21px}h2{font-size:15px;margin:0 0 12px;display:flex;justify-content:space-between;gap:12px}.muted{color:var(--muted)}.tiny{font-size:12px}a{color:var(--cyan);text-decoration:none}a:hover{text-decoration:underline}nav a{margin-left:14px}
main{max-width:1350px;margin:auto;padding:22px 24px 60px}.cards{display:grid;grid-template-columns:repeat(5,minmax(150px,1fr));gap:12px}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:17px}.card .value{font-size:24px;font-weight:650;margin:3px 0}.card .label{color:var(--muted);font-size:12px}
.bar{height:7px;background:#27313d;border-radius:20px;margin-top:8px;display:flex;overflow:hidden}.bar span{display:block;height:100%}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:10px}.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}
.panel{margin-top:16px}pre{margin:0;white-space:pre-wrap;word-break:break-word;font:13px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace;max-height:75vh;overflow:auto}
pre b{color:var(--cyan);font-weight:600}pre .tag{color:var(--muted)}pre .warn{color:var(--amber)}.empty{color:var(--muted);padding:12px 0}
@media(max-width:780px){main{padding:14px}.cards{grid-template-columns:repeat(2,minmax(130px,1fr))}}
</style></head><body>
<header><div><div class="tiny muted">● LIVE · 每 2 秒刷新</div><h1>上下文监控</h1><div id="meta" class="tiny muted">读取中…</div></div><nav><a href="/">目标监控</a><a href="/usage">Token 监控</a></nav></header>
<main>
<section class="cards" aria-label="本次请求">
<div class="card"><div class="label">当前步 · 焦点目标</div><div class="value" id="step">—</div><div class="tiny muted" id="focus-goal"></div></div>
<div class="card" style="grid-column:span 2"><div class="label">请求总量 / 硬上限</div><div class="value" id="total">—</div><div class="bar" id="seg-bar"></div><div class="legend tiny muted" id="legend"></div></div>
<div class="card"><div class="label">工作集 · 已折叠回合</div><div class="value" id="working">—</div><div class="tiny muted" id="working-steps"></div></div>
<div class="card"><div class="label">本次降级</div><div class="value" id="degrade">—</div><div class="tiny muted" id="degrade-note"></div></div>
</section>
<section class="panel"><h2><span>焦点卡（请求最后一段）</span><span class="tiny muted" id="focus-size"></span></h2><pre id="focus"></pre></section>
<section class="panel"><h2><span>任务状态视图</span><span class="tiny muted" id="state-size"></span></h2><pre id="state"></pre></section>
</main>
<script>
const el=id=>document.getElementById(id);const fmt=n=>Number(n||0).toLocaleString('zh-CN');
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const SEGS=[['prefix','固定说明','#8b98a5'],['archive','档案索引','#a371f7'],['state','状态视图','#56d4cd'],['focus','焦点卡','#e3b341']];
function paint(text){return esc(text).split('\n').map(line=>/^\[\/?[A-Z ]+\]$/.test(line)?`<span class="tag">${line}</span>`:/另有 \d+ 条未展示|连续 \d+ 步未变/.test(line)?`<span class="warn">${line}</span>`:/^\S[^：]{0,40}：/.test(line)?line.replace(/^([^：]+：)/,'<b>$1</b>'):line).join('\n')}
const last={};function setPre(id,text){if(last[id]===text)return;last[id]=text;el(id).innerHTML=text?paint(text):'<span class="empty">（尚无）</span>'}
function render(d){
 if(!d.available){el('meta').textContent='尚无上下文快照：该 run 未启用 v3 上下文治理，或还没发出第一次请求';return}
 el('meta').textContent=`Session ${d.session_id} · 快照 ${d.timestamp?new Date(d.timestamp).toLocaleTimeString():'—'} · 页面刷新 ${new Date().toLocaleTimeString()}`;
 el('step').textContent=`step ${d.step}`;el('focus-goal').textContent=`焦点 ${d.focus_goal_id||'—'}`;
 const seg=d.segments||{},hard=d.hard_input_limit||1;el('total').textContent=`${fmt(d.total_tokens)} / ${fmt(hard)}`;
 const known=SEGS.reduce((a,[k])=>a+(seg[k]||0),0),rest=Math.max(0,(d.total_tokens||0)-known);
 // In request order: prefix and archive open it, the recent turns follow, state view and focus card close it.
 const parts=[...SEGS.slice(0,2).map(([k,n,c])=>[n,seg[k]||0,c]),['最近原文与工具',rest,'#3fb950'],...SEGS.slice(2).map(([k,n,c])=>[n,seg[k]||0,c])];
 el('seg-bar').innerHTML=parts.map(([,v,c])=>`<span style="width:${v/hard*100}%;background:${c}"></span>`).join('');
 el('legend').innerHTML=parts.map(([n,v,c])=>`<span><i style="background:${c}"></i>${n} ${fmt(v)}</span>`).join('');
 const ws=d.working_set_steps||[];el('working').textContent=`${ws.length} · ${fmt(d.collapsed_turns)}`;el('working-steps').textContent=ws.length?`工作集 step ${ws.join(', ')}`:'';
 const acts=d.degrade_actions||[];const counts={};acts.forEach(a=>counts[a]=(counts[a]||0)+1);
 el('degrade').textContent=acts.length?fmt(acts.length):'无';el('degrade').style.color=acts.length?'var(--amber)':'var(--green)';
 el('degrade-note').textContent=acts.length?Object.entries(counts).map(([k,v])=>`${k}×${v}`).join(' · '):'请求在上限内，未裁剪';
 el('focus-size').textContent=`${fmt(seg.focus)} token`;el('state-size').textContent=`${fmt(seg.state)} token`;
 setPre('focus',d.focus_card);setPre('state',d.state_view);
}
let busy=false;async function tick(){if(busy)return;busy=true;try{const r=await fetch('/api/context?t='+Date.now(),{cache:'no-store'});if(!r.ok)throw new Error(`HTTP ${r.status}`);render(await r.json())}catch(e){el('meta').textContent='读取失败，等待重试'}finally{busy=false;setTimeout(tick,2000)}}tick();
</script></body></html>'''
