import {newsPanel, bindTeamNews} from './team-news.js';

const $ = (s, root = document) => root.querySelector(s);
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = v => v == null ? '—' : Number(v).toLocaleString('en-CA');
const money = v => v == null ? '—' : `£${(v / 10).toFixed(1)}m`;
const points = v => v == null ? '—' : Number(v).toFixed(1);
const signed = v => `${v >= 0 ? '+' : ''}${points(v)}`;
const paths = {
  overview:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  squad:'<path d="m8 4 4 2 4-2 6 5-4 4-2-2v10H8V11l-2 2-4-4z"/>',
  planner:'<path d="M4 7h16m-4-4 4 4-4 4M20 17H4m4-4-4 4 4 4"/>',
  performance:'<path d="M3 3v18h18M7 16l5-7 4 4 5-8"/>',
  news:'<path d="M4 4h16v16H4zM7 8h10M7 12h10M7 16h6"/>',
  settings:'<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="9" cy="6" r="2"/><circle cx="16" cy="12" r="2"/><circle cx="8" cy="18" r="2"/>'
};
const labels = {overview:'Overview',squad:'My squad',planner:'Transfer planner',performance:'Performance',news:'Team news',settings:'Settings'};
let data, players = {}, view = 'overview', pitchMode = 'recommended', draft = [], planResult = null, planError = '', busy = false, lastJobState = '', toastTimer, pairingInfo = null, metadataPoll = 0;
const compactLabels = {planner:'Transfers', performance:'Results'};
$('#navigation').innerHTML = Object.entries(labels).map(([id,label]) => `<a class="nav-link" href="#${id}" data-nav="${id}"><svg viewBox="0 0 24 24" aria-hidden="true">${paths[id]}</svg>${compactLabels[id] ? `<span class="wide-label">${label}</span><span class="compact-label">${compactLabels[id]}</span>` : `<span>${label}</span>`}</a>`).join('');
$('.skip').onclick = event => {
  event.preventDefault();
  $('#main').focus();
};
$('#settings-shortcut').onclick = () => location.hash = 'settings';
$('#close-dialog').onclick = () => $('#player-dialog').close();
function toast(message) { const el=$('#toast'); el.textContent=message; el.hidden=false; clearTimeout(toastTimer); toastTimer=setTimeout(()=>el.hidden=true,6500); }
async function api(path, method='GET', body) {
  const response = await fetch(`/api/${path}`, {method, headers: {'Content-Type':'application/json','X-Gaffe-Token':data?.csrf_token || ''}, ...(body === undefined ? {} : {body:JSON.stringify(body)})});
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Check the values and try again.');
  return result;
}
function localDate(value, withTime = true) {
  if (!value) return 'Not available';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  const text = new Intl.DateTimeFormat('en-CA',{timeZone:data.preferences.timezone,month:'short',day:'numeric',...(withTime?{hour:'numeric',minute:'2-digit',timeZoneName:'short'}:{})}).format(date);
  // Alberta is on UTC-6 all year; browsers still say MDT, the time zone database and our alerts say CST.
  return data.preferences.timezone==='America/Edmonton' && date>=new Date('2026-11-01T08:00:00Z') ? text.replace('MDT','CST') : text;
}
function jersey(p) {
  const colors=['#f4e8ae','#e5edef','#cf5451','#83aed1','#d7d5f0','#edc163','#dbe9ca','#dbdce0'];
  const color=colors[(p?.club_id || 0)%colors.length];
  return `<svg class="jersey" viewBox="0 0 50 46" aria-hidden="true"><path d="m15 3 10 4 10-4 13 9-7 10-6-3v25H15V19l-6 3-7-10z" fill="${color}" stroke="#13382b44" stroke-width="1.3"/><path d="m19 4 6 5 6-5M15 19v-7m20 7v-7" fill="none" stroke="#13382b44" stroke-width="1.2"/><path d="M23 13h4v25h-4z" fill="#ffffff33"/></svg>`;
}
function footballer(pid, lineup) {
  const p=players[pid]; if(!p) return '';
  const mark=lineup.captain===pid?'C':lineup.vice===pid?'V':'';
  return `<button class="footballer" data-player="${pid}" aria-label="${esc(p.name)}, ${esc(p.position)}, ${p.forecast_available ? points(p.xpts)+' expected points' : 'forecast unavailable'}">${jersey(p)}${mark?`<span class="captain-mark ${mark==='V'?'vice':''}">${mark}</span>`:''}<span class="player-name">${esc(p.name)}</span><span class="player-points">${p.forecast_available?points(p.xpts):'—'} xPts</span></button>`;
}
function pitch(lineup) {
  if(!lineup?.starting_xi?.length) return '<div class="empty"><h2>Your squad belongs here.</h2><p>Refresh public data to bring in your team.<br>Then generate a forecast for the next deadline.</p><a class="button" href="#settings">Set up your team →</a></div>';
  return `<div class="pitch-wrap"><div class="pitch">${['GKP','DEF','MID','FWD'].map(pos=>`<div class="pitch-row">${lineup.starting_xi.filter(id=>players[id]?.position===pos).map(id=>footballer(id,lineup)).join('')}</div>`).join('')}</div><div class="bench-label">BENCH · OUTFIELD PRIORITY SHOWN</div><div class="bench">${(lineup.bench_order||[]).map(id=>footballer(id,lineup)).join('')}</div></div>`;
}
function actions() {return '<div class="heading-actions"><button class="button secondary" data-job="refresh"><span aria-hidden="true">↻</span> Refresh data</button><button class="button" data-job="recommend">Generate forecast <span aria-hidden="true">↗</span></button></div>';}
function heading(eyebrow,title,subtitle,buttons='') {return `<div class="page-heading"><div><div class="eyebrow">${esc(eyebrow)}</div><h1>${esc(title)}</h1><p class="subheading">${esc(subtitle)}</p></div>${buttons}</div><div id="job-slot"></div>`;}
function stat(label,value,detail,featured=false,icon='') {return `<div class="stat ${featured?'featured':''}"><div class="label">${label}</div><span class="stat-corner" aria-hidden="true">${icon}</span><div class="value">${value}</div><small>${detail}</small></div>`;}
function warnings() {return data.warnings.map(w=>`<div class="notice warning">${esc(w)}</div>`).join('');}
function pairTransfers(outs, ins) {
  // Show like-for-like swaps: pair each sale with a purchase in the same position.
  const remaining=[...ins];
  return outs.map(id=>{const i=remaining.findIndex(p=>players[p]?.position===players[id]?.position);const match=remaining.splice(i>=0?i:0,1)[0];return [id,match];});
}
function transfersHtml() {
  const d=data.recommendation.decisions;
  if(!d) return '<p class="explanation">Generate a forecast to see the model’s next move.</p>';
  const outs=d.transferred_out||[], ins=d.transferred_in||[];
  if(!ins.length) return '<div class="explanation"><strong>Hold your transfers.</strong><p>The model recommends keeping your squad for this deadline.</p></div>';
  return pairTransfers(outs,ins).map(([id,inId])=>{const out=players[id], incoming=players[inId];return `<div class="transfer"><div class="transfer-person"><div class="transfer-label">OUT</div><strong>${esc(out?.name||id)}</strong><small>${esc(out?.club)} · ${money(out?.selling_price)}</small></div><span class="transfer-direction" aria-hidden="true">→</span><div class="transfer-person in"><div class="transfer-label">IN</div><strong>${esc(incoming?.name||inId)}</strong><small>${esc(incoming?.club)} · ${money(incoming?.price)}</small></div></div>`;}).join('')+holdHtml();
}
function chipsHtml() {
  const used=new Set(data.team.chips_used||[]), plan=data.recommendation.chip_schedule||{};
  const names={WC:'Wildcard',FH:'Free Hit',BB:'Bench Boost',TC:'Triple Captain'};
  const gw=data.next_event.gameweek||0, half=gw<=19?'1':'2', end=half==='1'?19:38;
  const left=Object.keys(names).map(c=>c+half).filter(slot=>!used.has(slot));
  if(!left.length) return '';
  return `<p class="field-help chips-note"><strong>Chips left this half:</strong> ${left.map(slot=>`${names[slot.slice(0,2)]} ${plan[slot]?`· planned GW${plan[slot]}`:'· held'}`).join('; ')}. Unused chips expire after GW${end}.</p>`;
}
function holdHtml() {
  const {decisions, hold_comparison: horizon} = data.recommendation;
  const gain = data.hold && decisions && !decisions.chip_played
    ? decisions.expected_gw_points - data.hold.expected_points : null;
  const week = Number.isFinite(gain)
    ? `<p class="hold-note"><strong>${signed(gain)} xPts this week</strong> versus your best XI if you roll, after hits.</p>` : '';
  if (!horizon) return week;
  const close = horizon.beats_roll_bound === false || Math.abs(horizon.gain) <= horizon.tolerance;
  const verdict = close ? 'The solver could not confirm an advantage over rolling.'
    : horizon.gain > 0 ? 'The transfer plan scores higher.' : 'Rolling scores higher.';
  const sim = horizon.simulation;
  const risk = sim ? `<p class="field-help"><strong>Transfers win ${points(100*sim.profit)}%</strong> and tie ${points(100*sim.tie)}% of ${number(sim.draws)} simulations. The middle 80% range from ${signed(sim.p10)} to ${signed(sim.p90)} points versus rolling. Fixed lineups include hits and chips, before auto-subs and forecast adjustments.</p>` : '';
  return week + `<p class="field-help">Across ${number(horizon.weeks)} GWs, the transfer plan’s optimizer score differs by ${signed(horizon.gain)}. ${verdict}</p>` + risk;
}
function qualityCard() {
  const q=data.recommendation.quality, train=q.completed_results_through_gw;
  const gw=data.next_event.gameweek, coverage=q.bookmaker_coverage?.[gw];
  const market = coverage ? `<li>GW${gw} fixtures with odds <strong>${number(coverage.priced_fixtures)} of ${number(coverage.fixtures)}</strong></li>` : '';
  const fallback = coverage && coverage.priced_fixtures < coverage.fixtures
    ? '<div class="notice warning">Fixtures without direct odds use team ratings fitted to earlier odds.</div>' : '';
  return `<section class="card quality-card"><div class="card-head"><h2>Behind the forecast</h2><span class="badge">MODEL STATUS</span></div><div class="card-body"><ul class="quality-list"><li>Completed training results <strong>${train?`Through GW${train}`:'No forecast yet'}</strong></li>${market}<li>Last odds update <strong>${q.odds_fetched_at?esc(localDate(q.odds_fetched_at)):'—'}</strong></li><li>Simulations <strong>${number(q.simulation_iterations)}</strong></li><li>Validation <strong>${q.training_policy?.startsWith('chronological_')?'Chronological':'—'}</strong></li><li>Forecast updated <strong>${esc(localDate(data.recommendation.generated_at,false))}</strong></li></ul>${fallback}</div></section>`;
}
function overview() {
  const d=data.recommendation.decisions, cap=players[d?.captain], vice=players[d?.vice], perf=data.performance, latest=data.performance.rows.at(-1);
  const views = [
    ['current', 'Last XI', 'Your last saved XI', data.current],
    ...(data.hold ? [['hold', 'Roll transfer', 'Best XI with your current squad', data.hold]] : []),
    ['recommended', 'Suggested', 'The model’s starting XI', d],
  ];
  const [mode, , title, lineup] = views.find(([id]) => id === pitchMode) || views.at(-1);
  const viewButtons = views.map(([id, label]) =>
    `<button data-pitch="${id}" aria-pressed="${id === mode}" class="${id === mode ? 'selected' : ''}">${label}</button>`
  ).join('');
  const lineupPoints = mode === 'hold' ? lineup.expected_points : mode === 'recommended' ? d?.expected_gw_points : null;
  return heading(`YOUR DUGOUT · TEAM ${data.team.id||'NOT SET'}`,`Ready for the next move.`,`${data.team.name}${data.team.manager?' · '+data.team.manager:''}`,actions())+
    `<div class="deadline"><span class="badge amber">${data.next_event.gameweek?`GW${data.next_event.gameweek} DEADLINE`:'SEASON STATUS'}</span><span>${esc(localDate(data.next_event.deadline))}</span><span>•</span><span>${esc(data.preferences.timezone)}</span></div>
    <div class="stats">${stat('Your total points',number(data.team.points),latest?.provisional?'Includes provisional results':'Season to date',false,'◷')}${stat('Overall rank',number(data.team.rank),'Public FPL standing',false,'↗')}${stat('Bank / free transfers',`${money(data.team.bank)} <span class="subheading">/ ${number(data.team.free_transfers)} FT</span>`,'Current public squad state',false,'⇄')}${stat(`GW${data.next_event.gameweek||'—'} forecast`,d?`${points(d.expected_gw_points)} <span class="subheading">xPts</span>`:'—','Recommended XI + captain, after hits',true,'✧')}</div>
    <div class="grid-main"><section class="card"><div class="card-head lineup-head"><div><h2>${title}</h2><small>${lineupPoints == null ? 'Tap a player for details' : `GW${data.next_event.gameweek} · ${points(lineupPoints)} expected points`}</small></div><div class="segment" role="group" aria-label="Squad view">${viewButtons}</div></div>${pitch(lineup)}<div class="card-foot"><span><strong>C</strong> Captain &nbsp; <strong>V</strong> Vice captain &nbsp; · &nbsp; Forecast points</span><a href="#squad">Explore squad →</a></div></section>
    <div class="stack"><section class="card"><div class="card-head"><h2>Your next transfers</h2><span class="badge">${d?(d.hits?`${d.hits*4} PT HIT`:'NO HITS'):'WAITING'}</span></div><div class="card-body">${transfersHtml()}<div class="advice-total"><span>${number(data.team.free_transfers)} free transfers available</span><strong>${d?.transferred_in?.length||0} proposed</strong></div>${chipsHtml()}<a class="button full" href="#planner">Open transfer planner <span class="arrow">→</span></a></div></section>
    <section class="card"><div class="card-body"><div class="captain-card"><div class="captain-icon">${jersey(cap)}</div><div><div class="eyebrow">THE ARMBAND</div><strong>${esc(cap?.name||'Awaiting forecast')}</strong><small>${esc(cap?.club_name||'')} ${cap?'· Captain':''}</small></div></div><div class="metric-pair"><div><strong>${cap?points(cap.xpts*2):'—'}</strong><small>CAPTAIN xPts · DOUBLED</small></div><div><strong>${esc(vice?.name||'—')}</strong><small>VICE CAPTAIN</small></div></div></div></section>${qualityCard()}</div></div>
    <div class="notice">${perf.covered_weeks?`<strong>You’re ${perf.lead>=0?'ahead':'behind'} by ${number(Math.abs(perf.lead))} points</strong> across ${perf.covered_weeks} comparable weeks. Saved bot plans are independent weekly decisions; this is a partial season comparison. <a href="#performance">See the breakdown →</a>`:'No completed, saved pre-deadline comparisons yet. They’ll appear in Performance.'}</div>${warnings()}`;
}
function playerTable(ids) {
  return `<div class="table-scroll"><table><thead><tr><th>PLAYER</th><th>PRICE / SALE</th><th>GW${data.next_event.gameweek||'—'} xPTS</th><th>STATUS</th></tr></thead><tbody>${ids.map(id=>{const p=players[id];if(!p)return '';return `<tr><td><div class="player-cell">${jersey(p)}<button class="player-link" data-player="${id}"><strong>${esc(p.name)}</strong><small>${esc(p.club)} · ${esc(p.position)}</small></button></div></td><td>${money(p.price)}<small> / ${money(p.selling_price)}</small></td><td><strong>${p.forecast_available?points(p.xpts):'—'}</strong>${p.blend_xpts!=null?`<small>Blend ${points(p.blend_xpts)}</small>`:''}</td><td><span class="badge ${p.status!=='a'?'amber':''}">${p.status==='a'?'Available':p.availability!=null?`${p.availability}%`:'Check news'}</span></td></tr>`;}).join('')}</tbody></table></div>`;
}
function squad() {
  return heading('THE SQUAD',data.team.name,'Your latest saved selection, with fresh forecast points.',actions())+
    `<div class="squad-grid"><section class="card"><div class="card-head"><h2>Last saved lineup</h2><span class="badge">${data.current.squad.length} PLAYERS</span></div>${pitch(data.current)}<div class="card-foot"><span>${esc(data.team.source)} · ${esc(localDate(data.freshness.refreshed_at))}</span><span>Pending transfers may not be public yet</span></div></section><section class="card"><div class="card-head"><h2>Squad detail</h2><span class="badge">GW${data.next_event.gameweek||'—'}</span></div>${playerTable(data.current.squad)}<div class="table-caption">Sale prices follow FPL’s half-profit rule. Tap a player to read their news and horizon forecast.${data.current.squad.some(id=>players[id]?.blend_xpts!=null)?' Blend averages this forecast with a second model. It’s a trial and doesn’t change your recommendations.':''}</div></section></div>${warnings()}`;
}
let draftCaptain = null;
function seedDraft() {
  draftCaptain = null;
  const d=data.recommendation.decisions;
  const outs=d?.transferred_out||[], remaining=[...(d?.transferred_in||[])];
  draft=pairTransfers(outs,remaining).map(([out,incoming])=>({out,incoming}));
}
function priceSignal(p) {
  const s=p?.price_signal;
  if(!s)return '';
  if(Date.parse(s.locked_until)>Date.now())return 'Price locked';
  if(s.calibrating)return 'Price indicator calibrating';
  const v=s.projections?.find(row=>row.offset===0)?.projected_percent;
  return v==null?'':'FPL projected threshold '+Number(v).toFixed(1)+'%';
}
function options(list,selected,empty='Choose a player') {return `<option value="">${empty}</option>`+list.map(p=>`<option value="${p.id}" ${p.id===Number(selected)?'selected':''}>${esc(p.name)} · ${esc(p.club)} · ${money(p.price)}${p.forecast_available?' · '+points(p.xpts)+' xPts':''}${priceSignal(p)?' · '+esc(priceSignal(p)):''}</option>`).join('');}
function planner() {
  if(!data.hold) return heading('TRANSFER PLANNER','Make your next move.','Compare a plan with holding your squad.',actions())+`<section class="card"><div class="empty"><h2>A fresh forecast comes first.</h2><p>Refresh your public team, then generate a forecast to compare transfers.</p></div></section>${warnings()}`;
  const held=data.current.squad.map(id=>players[id]), pool=data.players.filter(p=>!data.current.squad.includes(p.id)&&p.forecast_available).sort((a,b)=>b.xpts-a.xpts);
  const result=planResult?.plan, planned=[...data.current.squad.filter(p=>!draft.some(t=>t.out===p)),...draft.map(t=>t.incoming).filter(Boolean)];
  if(!planned.includes(draftCaptain)) draftCaptain = null;
  return heading('TRANSFER PLANNER','A better move starts here.','Test the budget. Compare the points. Keep the final call.')+
    `<div class="grid-main"><div class="stack"><section class="card"><div class="card-head"><h2>Your what-if plan</h2><span class="badge">${number(data.team.free_transfers)} FREE TRANSFERS</span></div><div class="card-body"><form id="plan-form"><div class="eyebrow">SELL &nbsp; → &nbsp; BUY</div><p class="field-help">Players are ordered by next-week forecast. Incoming lists match the outgoing position.</p><div id="transfer-rows">${draft.map((t,i)=>`<div class="plan-row"><select aria-label="Sell player ${i+1}" data-out="${i}">${options(held,t.out,'Sell…')}</select><span aria-hidden="true">→</span><select aria-label="Buy player ${i+1}" data-in="${i}">${options(pool.filter(p=>!t.out||p.position===players[t.out]?.position),t.incoming,'Buy…')}</select><button type="button" class="remove-transfer" data-remove="${i}" aria-label="Remove transfer ${i+1}">×</button></div>`).join('')}</div><button type="button" class="button text" id="add-transfer">＋ Add a transfer</button><div class="field"><label for="plan-captain">Captain</label><select id="plan-captain">${options(planned.map(id=>players[id]).filter(Boolean),draftCaptain,'Let the model choose')}</select></div><div class="form-buttons"><button class="button" type="submit">Compare this plan →</button><button class="button secondary" type="button" id="reset-plan">Use recommendation</button><button class="button secondary" type="button" id="hold-plan">Hold squad</button></div>${planError?`<div class="form-error" role="alert">${esc(planError)}</div>`:''}</form><div class="notice">Budget: ${money(data.team.bank)} · 15 players · Up to 3 per club. Extra transfers cost 4 points each. This local planner models regular transfers.</div></div></section><section class="card"><div class="card-head"><h2>Model recommendation</h2><span class="badge">MULTI-WEEK PLAN</span></div><div class="card-body">${transfersHtml()}<p class="field-help">The saved recommendation considers the full horizon. The instant comparison below scores one week and can favor a different choice.</p></div></section></div>
    <section class="card"><div class="card-head"><h2>${result?'Your planned XI':'Plan comparison'}</h2><span class="badge">GW${data.next_event.gameweek}</span></div><div class="card-body"><div class="plan-metrics"><div class="plan-metric"><small>HOLD SQUAD</small><strong>${points(data.hold.expected_points)}</strong></div><div class="plan-metric"><small>PLAN · AFTER HITS</small><strong>${result?points(result.net_points):'—'}</strong></div><div class="plan-metric"><small>EXPECTED GAIN</small><strong class="${result?.gain<0?'negative':'positive'}">${result?signed(result.gain):'—'}</strong></div></div>${result?`<div class="legend"><span>${money(result.bank)} bank left</span><span>${result.hits} hit points</span><span>${draft.length} transfer${draft.length===1?'':'s'}</span></div>`:'<p class="explanation">Compare your plan to see its best legal XI and budget.</p>'}</div>${result?pitch(result):''}<div class="card-foot">${esc(planResult?.note||'One-week estimate. Transfer plans stay local; apply your chosen moves on FPL.')}</div></section></div>${warnings()}`;
}
function chart(rows) {
  if(!rows.length) return '<div class="empty">Your results will appear after a data refresh.</div>';
  const width=700,height=245,left=42,top=15,bottom=36,plot=height-top-bottom, max=Math.ceil(Math.max(...rows.map(r=>Math.max(r.team_points,r.bot_points||0)),20)/20)*20, step=(width-left-15)/rows.length;
  return `<svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Weekly actual team points and saved bot recommendation points. Missing bot weeks have no bar.">${Array.from({length:5},(_,i)=>{const val=max*i/4,y=height-bottom-val/max*plot;return `<line class="gridline" x1="${left}" x2="${width-10}" y1="${y}" y2="${y}"/><text x="${left-10}" y="${y+4}" text-anchor="end">${val}</text>`;}).join('')}${rows.map((r,i)=>{const x=left+step*i+step*.22,w=Math.min(step*.23,30),y=height-bottom;return `<rect x="${x}" y="${y-r.team_points/max*plot}" width="${w}" height="${Math.max(0,r.team_points/max*plot)}" rx="3" fill="#123b32"/>${r.bot_points!==null?`<rect x="${x+w+5}" y="${y-r.bot_points/max*plot}" width="${w}" height="${Math.max(0,r.bot_points/max*plot)}" rx="3" fill="#b8d95d"/>`:`<text x="${x+w+13}" y="${y-10}" text-anchor="middle">—</text>`}<text x="${left+step*i+step*.5}" y="${height-11}" text-anchor="middle">GW${r.gameweek}${r.provisional?'*':''}</text>`;}).join('')}</svg>`;
}
function botCard() {
  const bot=data.bot||{active:false}, plan=bot.latest_decision;
  return `<section class="card bot-card"><div class="card-head"><h2>The independent bot</h2><button class="button secondary" data-job="bot">${bot.active?'Update bot plan':'Start bot'}</button></div><div class="card-body">${bot.active?`<p class="explanation">Started from your GW${bot.start_gameweek} squad, bank, transfers and available chips. It now carries its own team forward.</p><div class="plan-metrics"><div class="plan-metric"><small>YOUR POINTS</small><strong>${number(bot.team_points)}</strong></div><div class="plan-metric"><small>BOT POINTS</small><strong>${number(bot.bot_points)}</strong></div><div class="plan-metric"><small>COMPARED WEEKS</small><strong>${bot.covered_weeks}</strong></div></div><p class="field-help">${bot.covered_weeks?`You are ${bot.lead>=0?'ahead':'behind'} by ${Math.abs(bot.lead)} points.`:'The first fair result arrives after both teams have a finalized week.'} ${bot.latest_status==='draft'?'The current plan is a draft. The last plan saved before the deadline counts, so generate a forecast before then.':bot.latest_status==='frozen'?'The decision is frozen and awaiting finalized results.':''}</p><div class="legend"><span>Bot bank ${money(bot.state.bank)}</span><span>${bot.state.free_transfers} free transfers</span></div>${plan?`<p class="explanation"><strong>Latest bot plan:</strong> ${(plan.transferred_out||[]).length?pairTransfers(plan.transferred_out||[],plan.transferred_in||[]).map(([id,inId])=>`${esc(players[id]?.name||id)} → ${esc(players[inId]?.name||inId)}`).join('; '):'Hold squad'}. Captain ${esc(players[plan.captain]?.name||plan.captain)}, vice ${esc(players[plan.vice]?.name||plan.vice)}. ${points(plan.expected_gw_points)} expected points after hits.${plan.chip_played?' Chip: '+esc(plan.chip_played)+'.':''}</p>`:''}${bot.rows.length?`<div class="table-scroll"><table><thead><tr><th>GAMEWEEK</th><th>YOU</th><th>BOT</th><th>STATUS</th></tr></thead><tbody>${bot.rows.map(r=>`<tr><td>GW${r.gameweek}</td><td>${r.team_points??'—'}</td><td>${r.bot_points??'—'}</td><td title="${esc(r.reason||'')}">${r.late_freeze?'frozen late':esc(r.status)}${r.status==='missed'&&r.reason?`<small>${esc(r.reason)}</small>`:''}</td></tr>`).join('')}</tbody></table></div>`:''}${bot.rows.some(r=>r.late_freeze)?'<p class="field-help">“Frozen late” means the computer was asleep at the deadline, so the last draft saved before the deadline was used.</p>':''}${bot.missing_weeks.length?`<div class="notice warning">Missed deadlines: ${bot.missing_weeks.map(g=>'GW'+g).join(', ')}. These weeks stay unscored.</div>`:''}`:'<p class="explanation">Start an independent bot from your current team. Its decisions are saved before deadlines and scored after results are finalized.</p>'}</div></section>`;
}
function phoneCard() {
  const access=data.access||{}, enabled=data.preferences.phone_enabled;
  if(!data.desktop_client) return '<section class="card"><div class="card-head"><h2>Your phone is paired</h2></div><div class="card-body explanation">You can browse, plan and run forecasts here. Manage pairing links and devices on your desktop.</div></section>';
  return `<section class="card" id="phone-card"><div class="card-head"><h2>Phone access</h2><span class="badge">${esc(access.status||'disabled')}</span></div><div class="card-body"><p class="explanation">${esc(access.message)}</p><p class="field-help">${number(access.devices||0)} paired devices. The computer and Gaffe service must stay running. Public links change when the tunnel restarts.</p><div class="form-buttons">${enabled?`${!access.helper_installed?'<button class="button" data-access="install">Connect across networks</button>':''}<button class="button" data-access="pair" ${['ready','local'].includes(access.status)?'':'disabled'}>Create pairing link</button><button class="button secondary" data-access="revoke">Revoke devices</button><button class="button secondary" data-access="disable">Disable</button>`:'<button class="button" data-access="enable">Enable phone access</button>'}</div>${access.status==='local'?'<p class="field-help">Local access uses a private certificate. The public HTTPS tunnel uses a trusted certificate and works across networks.</p>':''}<div id="pairing-area">${pairingInfo?`<div class="pairing-qr">${pairingInfo.qr_svg}</div><p class="field-help">Scan once before ${esc(localDate(pairingInfo.expires_at))}. Anyone with this link can pair, so keep it private.</p><a class="pairing-link" href="${esc(pairingInfo.url)}" rel="noreferrer">${esc(pairingInfo.url)}</a><button class="button secondary" id="copy-pairing">Copy link</button>`:''}</div></div></section>`;
}
function performance() {
  const perf=data.performance;
  return heading('THE SCOREBOARD','How are we doing?','Actual points against recommendations saved before the deadline.')+botCard()+ '<div class="section-label">EARLIER WEEKLY RECOMMENDATIONS</div>'+
    `<div class="stats">${stat('Your comparable points',number(perf.team_compared),`${perf.covered_weeks} completed gameweeks`)}${stat('Bot comparable points',number(perf.bot_compared),'Original saved plans, after hits')}${stat(`You’re ${perf.lead>=0?'ahead':'behind'} by`,number(Math.abs(perf.lead)),'Points in comparable weeks',true)}${stat('Comparison coverage',`${perf.covered_weeks} / ${perf.rows.length}`,'Missing weeks stay unscored')}</div><div class="performance-grid"><section class="card"><div class="card-head"><h2>Week by week</h2><div class="legend"><span><i></i>Your team</span><span><i class="bot"></i>Bot plan</span></div></div><div class="card-body table-scroll">${chart(perf.rows)}</div><div class="card-foot">* Provisional result · — No eligible saved recommendation</div></section><section class="card"><div class="card-head"><h2>A fair comparison</h2></div><div class="card-body explanation"><strong>Only recorded decisions count.</strong><p>We compare completed weeks with a recommendation saved before that week’s deadline. Missing weeks stay missing.</p><p>Each bot plan starts from your real squad that week. This is a partial comparison, rather than a continuous simulated bot season.</p><p>Chips and transfers affect the gap. Your chip history is shown below.</p></div></section></div><section class="card"><div class="card-head"><h2>Gameweek breakdown</h2><span class="badge">NET POINTS</span></div><div class="table-scroll"><table><thead><tr><th>GAMEWEEK</th><th>YOUR TEAM</th><th>BOT PLAN</th><th>YOUR LEAD</th><th>AVERAGE</th><th>TOTAL POINTS</th><th>STATUS</th></tr></thead><tbody>${perf.rows.map(r=>`<tr><td><strong>GW${r.gameweek}</strong></td><td>${r.team_points}</td><td>${r.bot_points??'—'}</td><td class="${r.lead<0?'negative':'positive'}">${r.lead===null?'—':(r.lead>=0?'+':'')+r.lead}</td><td>${r.average??'—'}</td><td>${number(r.total_points)}</td><td><span class="badge ${r.provisional?'amber':''}">${r.provisional?'Provisional':r.bot_points===null?'No saved plan':'Compared'}</span></td></tr>`).join('')}</tbody></table></div><div class="card-body"><div class="eyebrow">CHIPS USED</div><div class="chip-list">${data.team.chips_used.map(c=>`<span class="chip used">${esc(c)}</span>`).join('')||'<span class="field-help">No recorded chips</span>'}</div></div></section>${warnings()}`;
}
function automationCopy() {return `${esc(data.automation?.message||'')}${data.automation?.enabled&&data.automation?.next_run?'<br>Next scheduled check: '+esc(localDate(data.automation.next_run)):''}<br>Public FPL data reflects the last deadline’s team. Transfers you’ve made since then may not be visible until the next deadline.`;}
function settings() {
  return heading('YOUR DUGOUT, YOUR SETTINGS','Set up your next decision.','Team details and model controls. Credentials stay on the server.')+
    `<div class="settings-grid"><section class="card"><div class="card-head"><h2>Team & preferences</h2><span class="badge">LOCAL SETTINGS</span></div><div class="card-body"><form id="settings-form"><div class="field"><label for="team-id">FPL team ID</label><input id="team-id" type="number" min="1" max="100000000" required value="${data.preferences.team_id||''}"><span class="field-help">The number in your FPL team URL. Team changes load their own snapshots and recommendations.</span></div><div class="field"><label for="horizon">Forecast horizon</label><select id="horizon">${Array.from({length:8},(_,i)=>`<option value="${i+1}" ${data.preferences.horizon===i+1?'selected':''}>${i+1} gameweek${i?'s':''}</option>`).join('')}</select><span class="field-help">Applies the next time you generate a forecast. Longer horizons can take more time.</span></div><div class="field"><label for="timezone">Deadline timezone</label><input id="timezone" required value="${esc(data.preferences.timezone)}" list="timezones"><datalist id="timezones"><option value="America/Edmonton"><option value="Europe/London"><option value="America/New_York"><option value="UTC"></datalist></div><div class="field"><label><input id="automation-enabled" type="checkbox" ${data.preferences.automation_enabled?'checked':''}> Run scheduled updates</label><span class="field-help">Refresh results regularly. Generate plans six hours and 90 minutes before deadlines, then freeze the independent bot decision.</span></div><div class="field"><label>Computer usually asleep</label><div class="time-range"><input id="quiet-start" type="time" aria-label="Asleep from" value="${esc(data.preferences.quiet_start||'')}"><span>to</span><input id="quiet-end" type="time" aria-label="Asleep until" value="${esc(data.preferences.quiet_end||'')}"></div><span class="field-help">If the 90-minute run falls in these hours, the forecast runs the evening before. A plan saved before the deadline still counts if the computer wakes up later.</span></div><div class="field"><label for="notify-topic">Phone alerts (ntfy topic)</label><div class="time-range"><input id="notify-topic" autocomplete="off" spellcheck="false" placeholder="Leave blank for no alerts" value="${esc(data.preferences.notify_topic||'')}"><button type="button" class="button secondary" id="new-topic">Create</button><button type="button" class="button secondary" id="test-topic" ${data.preferences.notify_topic?'':'disabled'}>Test</button></div><span class="field-help">Install the free ntfy app and subscribe to this topic. Alerts say when a scheduled forecast is ready or the bot misses a deadline. Anyone who knows the topic can read the alerts, so keep it private.</span></div><div class="field"><label><input id="automation-odds" type="checkbox" ${data.preferences.automation_odds?'checked':''} ${data.connections.odds?'':'disabled'}> Refresh odds in scheduled forecasts</label><span class="field-help">Uses the configured API allowance.</span></div><button class="button" type="submit">Save preferences →</button></form><div class="notice" id="automation-status">${automationCopy()}</div></div></section><div class="stack">${phoneCard()}<section class="card"><div class="card-head"><h2>Data connections</h2></div><div class="card-body">${[['Public team snapshot',data.connections.snapshot,'Your squad and points'],['Player forecast',data.connections.forecast,'Current deadline predictions'],['Bookmaker API',data.connections.odds,'Optional odds refresh'],['Private FPL token',data.connections.private_fpl,'Optional server configuration']].map(([name,on,note])=>`<div class="connection"><div>${name}<small>${note}</small></div><span class="badge ${on?'':'amber'}">${on?'Ready':'Not loaded'}</span></div>`).join('')}<div class="notice">Freshness: ${esc(localDate(data.freshness.refreshed_at))}. The model needs the configured PostgreSQL database, historical training data and solver.</div></div></section><section class="card"><div class="card-head"><h2>Refresh & forecast</h2></div><div class="card-body"><p class="explanation">Refresh the public squad and finalized results, then generate a new recommendation.</p><div class="field"><label><input id="refresh-odds" type="checkbox" ${data.connections.odds?'':'disabled'}> Also refresh bookmaker odds</label><span class="field-help">Uses your configured API’s request allowance.</span></div>${actions()}<p class="field-help">Training can take several minutes. You can browse while it runs.</p></div></section></div></div>`;
}
function renderJob() {
  const slot=$('#job-slot'); if(!slot)return;
  const jobs=data.jobs||[], job=jobs[0]; busy=jobs.some(j=>['queued','running'].includes(j.status));
  document.querySelectorAll('[data-job],#settings-form button').forEach(b=>b.disabled=busy);
  if(!job){slot.innerHTML='';return;}
  const active=['queued','running'].includes(job.status);
  slot.innerHTML=`<div class="job-banner ${job.status==='failed'?'failed':''}">${active?'<span class="spinner"></span>':'<span aria-hidden="true">'+(job.status==='failed'?'!':'✓')+'</span>'}<div class="job-info">${esc(job.message)}<small>${esc({recommend:'Your forecast',refresh:'Data refresh',bot:'Independent bot',cycle:'Complete weekly cycle',freeze:'Freeze bot decision'}[job.kind]||job.kind)} · Team ${job.team_id} · ${esc(localDate(job.updated_at))}</small></div>${active?`<progress value="${Math.max(0,job.progress)}" max="100" aria-label="Job progress"></progress>`:''}</div>`;
}
function render() {
  if(!data)return;
  view=location.hash.slice(1);if(!Object.hasOwn(labels,view))view='overview';
  Object.keys(labels).forEach(id=>{const link=$(`[data-nav="${id}"]`);link.classList.toggle('active',id===view);if(id===view)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');});
  document.title=`${labels[view]} · Gaffe`;
  $('.local-badge').textContent=data.desktop_client?'LOCAL APP':'PAIRED PHONE';
  $('#season-label').textContent=`FANTASY PREMIER LEAGUE · ${2000+data.season}/${String(data.season+1).padStart(2,'0')}`;
  const initials=data.team.name.split(' ').slice(0,2).map(s=>s[0]).join('');
  $('#manager').innerHTML=`<div class="avatar">${esc(initials)}</div><div>${esc(data.team.name)}<small>TEAM ${data.team.id||'NOT SET'}</small></div>`;
  $('#main').innerHTML=({overview,squad,planner,performance,news:newsPanel,settings}[view])();
  renderJob();bind();
}
function bind() {
  if(view==='news') bindTeamNews({$, api, players, esc, points, rosterData:data.players, toast});
  bindPhone();
  document.querySelectorAll('[data-player]').forEach(b=>b.onclick=()=>showPlayer(Number(b.dataset.player)));
  document.querySelectorAll('[data-job]').forEach(b=>b.onclick=()=>startJob(b.dataset.job));
  document.querySelectorAll('[data-pitch]').forEach(b=>b.onclick=()=>{pitchMode=b.dataset.pitch;render();});
  if($('#settings-form'))$('#settings-form').onsubmit=async e=>{e.preventDefault();try{await api('preferences','PUT',{...data.preferences,team_id:Number($('#team-id').value),horizon:Number($('#horizon').value),timezone:$('#timezone').value.trim(),automation_enabled:$('#automation-enabled').checked,automation_odds:$('#automation-odds').checked,quiet_start:$('#quiet-start').value||null,quiet_end:$('#quiet-end').value||null,notify_topic:$('#notify-topic').value.trim()||null});await load();toast('Preferences saved. Refresh to load a changed team.');}catch(err){toast(err.message);}};
  if($('#new-topic'))$('#new-topic').onclick=()=>{const bytes=crypto.getRandomValues(new Uint8Array(12));$('#notify-topic').value='gaffe-'+Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('');toast('Topic created. Save preferences, then subscribe to it in ntfy.');};
  if($('#test-topic'))$('#test-topic').onclick=async()=>{try{await api('notify/test','POST',{});toast('Test alert sent.');}catch(err){toast(err.message);}};
  document.querySelectorAll('[data-out]').forEach(s=>s.onchange=()=>{draft[Number(s.dataset.out)]={out:Number(s.value)||null,incoming:null};planResult=null;planError='';render();});
  document.querySelectorAll('[data-in]').forEach(s=>s.onchange=()=>{draft[Number(s.dataset.in)].incoming=Number(s.value)||null;planResult=null;planError='';render();});
  document.querySelectorAll('[data-remove]').forEach(b=>b.onclick=()=>{draft.splice(Number(b.dataset.remove),1);planResult=null;render();});
  if($('#add-transfer'))$('#add-transfer').onclick=()=>{if(draft.length>=15)return;draft.push({out:null,incoming:null});planResult=null;render();};
  if($('#reset-plan'))$('#reset-plan').onclick=()=>{seedDraft();comparePlan();};
  if($('#hold-plan'))$('#hold-plan').onclick=()=>{draft=[];draftCaptain=null;comparePlan();};
  if($('#plan-captain'))$('#plan-captain').onchange=e=>{draftCaptain=Number(e.target.value)||null;planResult=null;planError='';render();$('#plan-captain').focus();};
  if($('#plan-form'))$('#plan-form').onsubmit=e=>{e.preventDefault();comparePlan(Number($('#plan-captain').value)||null);};
}
function bindPhone() {
  document.querySelectorAll('[data-access]').forEach(b=>b.onclick=async()=>{b.disabled=true;try{const result=await api('access/'+b.dataset.access,'POST',{});if(b.dataset.access==='pair')pairingInfo=result;else if(['disable','revoke'].includes(b.dataset.access))pairingInfo=null;await load();}catch(err){toast(err.message);b.disabled=false;}});
  if($('#copy-pairing'))$('#copy-pairing').onclick=async()=>{try{await navigator.clipboard.writeText(pairingInfo.url);toast('Pairing link copied.');}catch{toast('Select and copy the pairing link shown above.');}};
}
let latestComparison = 0;
async function comparePlan(captain=null) {
  const request = ++latestComparison;
  const form = $('#plan-form');
  if(draft.some(t=>!t.out||!t.incoming)){planError='Choose both players for each transfer.';render();return;}
  let result = null, error = '';
  try {
    result = await api('plan','POST',{transfers:draft,captain});
  } catch(err) {
    error = err.message;
  }
  if(request !== latestComparison || !form?.isConnected) return;
  planResult = result;
  planError = error;
  render();
}
function showPlayer(id) {
  const p=players[id];if(!p)return;
  $('#player-detail').innerHTML=`<div class="detail-head">${jersey(p)}<div><div class="eyebrow">${esc(p.club_name)} · ${esc(p.position)}</div><h2 id="player-detail-title">${esc(p.name)}</h2><span class="badge ${p.status==='a'?'':'amber'}">${p.status==='a'?'Available':p.availability!=null?`${p.availability}% chance to play`:'Check news'}</span></div></div><div class="metric-pair"><div><strong>${money(p.price)}</strong><small>BUY PRICE</small></div><div><strong>${money(p.selling_price)}</strong><small>YOUR SALE PRICE</small></div><div><strong>${number(p.total_points)}</strong><small>SEASON POINTS</small></div></div><div class="forecast-strip">${Object.entries(p.forecast).map(([gw,value])=>`<div class="forecast-week"><small>GW${gw}</small><strong>${points(value)}</strong></div>`).join('')}</div>${p.blend_xpts!=null?`<p class="field-help">Trial blend for GW${data.next_event.gameweek}: <strong>${points(p.blend_xpts)}</strong> (current forecast ${points(p.xpts)}). Recommendations use the current forecast.</p>`:''}<p>${esc(priceSignal(p))}</p><p class="detail-news">${esc(p.news||'No injury or availability news in the latest snapshot.')}</p><p class="field-help">Forecast figures are expected points before captain multipliers.</p>`;
  $('#player-dialog').showModal();
}
async function startJob(kind) {
  if(busy)return;
  try{const job=await api('jobs','POST',{kind,refresh_odds:kind==='refresh'&&Boolean($('#refresh-odds')?.checked)});data.jobs=[job,...data.jobs];lastJobState=`${job.id}:${job.status}`;renderJob();toast(kind==='refresh'?'Refreshing your public FPL data.':'Model job started. You can keep browsing.');}catch(err){toast(err.message);}
}
async function load() {
  const before=data?.preferences.team_id, previousGw=data?.next_event.gameweek;
  data=await api('dashboard');players=Object.fromEntries(data.players.map(p=>[p.id,p]));
  const job = data.jobs[0];
  lastJobState = job ? `${job.id}:${job.status}` : '';
  if(before!==data.preferences.team_id||previousGw!==data.next_event.gameweek){seedDraft();planResult=null;}
  render();
}
async function poll() {
  try{if(!data)return;const jobs=await api('jobs');const state=jobs[0]?`${jobs[0].id}:${jobs[0].status}`:'';data.jobs=jobs;if(state!==lastJobState&&['completed','failed'].includes(jobs[0]?.status)){lastJobState=state;await load();}else{lastJobState=state;renderJob();}if(++metadataPoll%4===0&&view==='settings'){data.automation=await api('automation');if($('#automation-status'))$('#automation-status').innerHTML=automationCopy();if(!data.desktop_client)return;const status=await api('access');if(JSON.stringify(status)!==JSON.stringify(data.access)){data.access=status;const card=$('#phone-card');if(card){card.outerHTML=phoneCard();bindPhone();}}}}catch{ /* The next poll reconnects after a temporary server interruption. */ }
}
window.addEventListener('hashchange',()=>{planError='';render();$('#main').focus({preventScroll:true});window.scrollTo(0,0);});
try{await load();}catch(err){$('#main').innerHTML=`<div class="empty"><h2>Couldn’t load your dugout.</h2><p>${esc(err.message)}</p><button class="button" id="retry">Try again</button></div>`;$('#retry').onclick=()=>location.reload();}
setInterval(poll,2500);
