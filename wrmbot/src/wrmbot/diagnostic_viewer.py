"""Generate a self-contained mobile viewer for private diagnostic replays."""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>__TITLE__</title>
<style>
:root{color-scheme:light;--ink:#17202a;--muted:#68727d;--line:#cfd5da;--panel:#f7f8f9;--p0:#2c9caa;--p1:#d65b5b;--neutral:#e4e7e9;--gold:#c8962e;--mountain:#42484e;--fog:#aeb5ba;--critical:#a62f3b}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;letter-spacing:0}button,select,input{font:inherit}button,select{border:1px solid var(--line);background:#fff;color:var(--ink);min-height:38px}button{width:40px;cursor:pointer}button:hover,button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #1e6a73;outline-offset:1px}.app{max-width:1180px;margin:auto;padding:12px}.top{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:10px;align-items:end;border-bottom:1px solid var(--line);padding-bottom:10px}.title{font-size:19px;font-weight:700;margin:0 0 5px}.eyebrow{font-size:12px;color:var(--muted);text-transform:uppercase}.select-wrap label,.control-label{display:block;font-size:11px;color:var(--muted);margin-bottom:3px}.select-wrap select{width:100%;padding:0 30px 0 9px}.mode{display:flex}.mode button{width:auto;padding:0 10px}.mode button.active{background:var(--ink);color:#fff;border-color:var(--ink)}.summary{display:flex;gap:12px;flex-wrap:wrap;font-size:13px;padding:9px 0}.summary strong{font-variant-numeric:tabular-nums}.layout{display:grid;grid-template-columns:minmax(300px,1fr) minmax(300px,380px);gap:14px}.board-shell{min-width:0}.board{display:grid;width:min(100%,calc(100vh - 245px));max-width:760px;aspect-ratio:1;border:1px solid #8f989f;background:#dfe3e5;user-select:none}.cell{position:relative;display:flex;align-items:center;justify-content:center;min-width:0;min-height:0;border:1px solid rgba(255,255,255,.25);font-size:clamp(8px,1.8cqw,18px);font-weight:700;font-variant-numeric:tabular-nums;overflow:hidden}.cell.p0{background:var(--p0);color:#fff}.cell.p1{background:var(--p1);color:#fff}.cell.neutral{background:var(--neutral)}.cell.mountain{background:var(--mountain);color:#fff}.cell.fog{background:var(--fog);color:transparent}.cell.unknown_structure{background:repeating-linear-gradient(135deg,#737b81 0 5px,#656d73 5px 10px);color:#fff}.cell.source{box-shadow:inset 0 0 0 3px #fff}.cell.destination{box-shadow:inset 0 0 0 3px #15191c}.cell.event:after{content:"";position:absolute;inset:10%;border:2px solid #ffd84f;pointer-events:none}.badge{position:absolute;top:1px;left:2px;font-size:.62em;line-height:1;color:#fff;text-shadow:0 1px 2px #000}.cell.neutral .badge{color:#6b4c00;text-shadow:none}.controls{display:grid;grid-template-columns:40px 40px 40px minmax(100px,1fr) auto;gap:6px;align-items:center;margin-top:9px}.controls input{width:100%}.speed{height:38px;padding:0 7px}.turn-readout{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums;text-align:right}.ticks{height:12px;position:relative;margin:2px 0 0}.tick{position:absolute;top:1px;width:3px;height:9px;background:var(--gold);border:0;padding:0;min-height:0;transform:translateX(-1px)}.side{border-left:1px solid var(--line);padding-left:14px;min-width:0}.section{padding:0 0 12px;margin:0 0 12px;border-bottom:1px solid var(--line)}.section:last-child{border:0}.section h2{font-size:13px;text-transform:uppercase;color:var(--muted);margin:0 0 7px}.player{display:grid;grid-template-columns:8px minmax(0,1fr) auto;gap:7px;align-items:start;padding:7px 0}.swatch{width:8px;height:100%;min-height:42px}.swatch.p0{background:var(--p0)}.swatch.p1{background:var(--p1)}.policy{font-weight:650;font-size:13px;overflow-wrap:anywhere}.action{font-size:12px;color:var(--muted);margin-top:2px;overflow-wrap:anywhere}.plan{font-size:11px;color:#39444e;margin-top:3px}.stat{text-align:right;font-size:12px;font-variant-numeric:tabular-nums}.event-list{max-height:300px;overflow:auto}.event-item{display:block;width:100%;height:auto;min-height:0;text-align:left;border:0;border-left:3px solid var(--gold);padding:6px 7px;margin:0 0 5px;background:var(--panel)}.event-item.critical{border-color:var(--critical)}.event-item.current{background:#fff1bc}.event-head{display:flex;justify-content:space-between;gap:8px;font-size:12px;font-weight:650}.event-detail{font-size:11px;color:var(--muted);margin-top:2px}.empty{font-size:12px;color:var(--muted)}.hash{font:11px ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere;color:var(--muted)}.legend{display:flex;gap:9px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin-top:7px}.legend i{display:inline-block;width:9px;height:9px;margin-right:3px;vertical-align:-1px}
@media(max-width:760px){.app{padding:9px}.top{grid-template-columns:1fr}.layout{grid-template-columns:1fr}.board{width:100%;max-width:none}.side{border-left:0;border-top:1px solid var(--line);padding:12px 0 0}.controls{grid-template-columns:38px 38px 38px minmax(70px,1fr) auto}.summary{gap:7px 12px}.event-list{max-height:220px}}
.behavior-summary{display:flex;flex-wrap:wrap;gap:4px;margin-bottom:7px}.behavior-count{font-size:10px;border:1px solid var(--line);background:var(--panel);padding:3px 5px}.behavior-count.observed{border-color:var(--gold);font-weight:650}
</style>
</head>
<body>
<main class="app">
  <header class="top">
    <div><div class="eyebrow" id="classification"></div><h1 class="title">__TITLE__</h1></div>
    <div class="mode" aria-label="View mode"><button id="fullMode" class="active" type="button">Full</button><button id="bcMode" type="button">Policy view</button><button id="player0Mode" type="button">P0 view</button><button id="player1Mode" type="button">P1 view</button></div>
  </header>
  <div class="select-wrap"><label for="gameSelect">Game</label><select id="gameSelect"></select></div>
  <div class="summary" id="summary"></div>
  <div class="layout">
    <section class="board-shell">
      <div id="board" class="board" aria-label="Replay board"></div>
      <div class="controls">
        <button id="prev" type="button" title="Previous turn" aria-label="Previous turn">&#9664;</button>
        <button id="play" type="button" title="Play or pause" aria-label="Play or pause">&#9654;</button>
        <button id="next" type="button" title="Next turn" aria-label="Next turn">&#9654;&#124;</button>
        <input id="turnSlider" type="range" min="0" value="0" step="1" aria-label="Turn">
        <select id="speed" class="speed" aria-label="Playback speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select>
      </div>
      <div class="ticks" id="ticks"></div>
      <div class="turn-readout" id="turnReadout"></div>
      <div class="legend"><span><i style="background:var(--p0)"></i>P0</span><span><i style="background:var(--p1)"></i>P1</span><span><i style="background:var(--neutral)"></i>Neutral</span><span><i style="background:var(--mountain)"></i>Mountain</span><span><i style="background:var(--gold)"></i>Diagnostic</span></div>
    </section>
    <aside class="side">
      <section class="section"><h2>Players and actions</h2><div id="players"></div></section>
      <section class="section"><h2>Behavior markers</h2><div id="behaviorSummary" class="behavior-summary"></div><div id="events" class="event-list"></div></section>
      <section class="section"><h2>Provenance</h2><div id="provenance"></div></section>
    </aside>
  </div>
</main>
<script id="replays" type="application/json">__REPLAY_DATA__</script>
<script>
"use strict";
const games=JSON.parse(document.getElementById("replays").textContent);
const els=Object.fromEntries(["classification","gameSelect","summary","board","prev","play","next","turnSlider","speed","ticks","turnReadout","players","behaviorSummary","events","provenance","fullMode","bcMode","player0Mode","player1Mode"].map(id=>[id,document.getElementById(id)]));
let gameIndex=0,frameIndex=0,mode="full",timer=null;
const esc=value=>String(value).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const currentGame=()=>games[gameIndex];
const frame=()=>currentGame().frames[frameIndex];
function routeText(action){if(action.kind==="pass")return "PASS";return `${action.source.join(",")} -> ${action.destination.join(",")} (${action.kind})`;}
function actionText(item){if(!item)return "No action";const requested=routeText(item.requested),actual=routeText(item.actual);return `requested ${requested} | actual ${actual}${item.actual.executed?"":" (no-op/rejected)"}`;}
function relayPlayerLabel(game,player){const relay=game.relay||{};if(!relay.opening||!relay.continuation)return game.policy_ids[player]||`P${player}`;if(player===game.bc_player)return `${relay.opening} -> ${relay.continuation}`;return relay.opponent||game.policy_ids[1]||`P${player}`;}
function activePolicy(game,player){const item=(frame().actions||[])[player];if(item&&item.policy_id)return item.policy_id;const relay=game.relay||{};if(player===game.bc_player&&relay.continuation&&relay.switch&&relay.switch.actual_turn!=null&&frame().turn>=relay.switch.actual_turn)return relay.continuation;return game.policy_ids[player]||`P${player}`;}
function label(game,index){return `${index+1}. ${game.classification} | ${relayPlayerLabel(game,0)} vs ${relayPlayerLabel(game,1)} | seed ${game.seed}`;}
function setupGames(){games.forEach((game,index)=>{const option=document.createElement("option");option.value=index;option.textContent=label(game,index);els.gameSelect.appendChild(option);});els.gameSelect.addEventListener("change",()=>{stop();gameIndex=Number(els.gameSelect.value);frameIndex=0;setupTimeline();render();});}
function setupTimeline(){const game=currentGame();els.turnSlider.max=game.frames.length-1;els.turnSlider.value=frameIndex;els.ticks.replaceChildren();const seen=new Set();for(const event of game.behavior_diagnostics.events){if(seen.has(event.turn))continue;seen.add(event.turn);const tick=document.createElement("button");tick.className="tick";tick.style.left=`${100*event.turn/Math.max(1,game.result.turns)}%`;tick.title=`Turn ${event.turn}`;tick.onclick=()=>{frameIndex=Math.min(event.turn,game.frames.length-1);render();};els.ticks.appendChild(tick);}}
function terrainAt(game,state,index){if(state.mountains.includes(index))return "mountain";if(state.generals.some(item=>item.index===index))return "general";if(state.cities.some(item=>item.index===index))return "city";return "land";}
function activeCells(f){const active=new Set();if(f.actions)for(const item of f.actions){for(const key of ["source","destination"]){const cell=item.actual&&item.actual[key];if(cell)active.add(cell[0]*f.state.width+cell[1]);}}return active;}
function renderBoard(){const game=currentGame(),f=frame(),state=f.state,view=selectedView(game,f),w=state.width,h=state.height;els.board.style.gridTemplateColumns=`repeat(${w},minmax(0,1fr))`;els.board.style.gridTemplateRows=`repeat(${h},minmax(0,1fr))`;els.board.style.aspectRatio=`${w}/${h}`;const fragment=document.createDocumentFragment(),active=activeCells(f),eventCells=new Set((f.events||[]).flatMap(e=>e.cells||[]));for(let index=0;index<w*h;index++){const cell=document.createElement("div");let owner,army,terrain;if(!view){owner=state.owners[index];army=state.armies[index];terrain=terrainAt(game,state,index);}else{owner=view.owners[index];army=view.armies[index];terrain=view.terrain[index];}cell.className="cell "+(terrain==="mountain"?"mountain":terrain==="fog"?"fog":terrain==="unknown_structure"?"unknown_structure":owner===0?"p0":owner===1?"p1":"neutral");if(active.has(index)){const action=(f.actions||[]).find(item=>item.actual&&item.actual.source&&item.actual.source[0]*w+item.actual.source[1]===index);cell.classList.add(action?"source":"destination");}if(eventCells.has(index))cell.classList.add("event");if(army!==null&&terrain!=="mountain"&&terrain!=="fog"&&terrain!=="unknown_structure")cell.append(String(army));if(terrain==="general"||terrain==="city"){const badge=document.createElement("span");badge.className="badge";badge.textContent=terrain==="general"?"G":"C";cell.append(badge);}cell.title=`${Math.floor(index/w)},${index%w}`;fragment.append(cell);}els.board.replaceChildren(fragment);}
function selectedView(game,f){if(mode==="full")return null;if(mode==="bc")return f.bc_view||null;const player=mode==="player0"?0:1;const key=mode==="player0"?"player0":"player1";return (f.views||{})[key]||(f.views||{})[mode==="player0"?"human":"zzd"]||(game.bc_player===player?f.bc_view:null)||null;}
function renderPlayers(){const game=currentGame(),f=frame(),state=f.state;els.players.replaceChildren();for(let player=0;player<2;player++){const action=(f.actions||[])[player];const row=document.createElement("div");row.className="player";const decision=action&&action.decision;row.innerHTML=`<div class="swatch p${player}"></div><div><div class="policy">P${player} ${esc(activePolicy(game,player))}${player===game.bc_player?" [policy]":""}</div><div class="action">${esc(actionText(action))}</div><div class="plan">${decision?esc(`${decision.plan_type}${decision.target?" @ "+decision.target.join(","):""}`):""}</div></div><div class="stat">${state.land[player]} land<br>${state.army[player]} army</div>`;els.players.append(row);}}
function renderEvents(){const game=currentGame(),diagnostics=game.behavior_diagnostics,all=diagnostics.events;els.behaviorSummary.replaceChildren();for(const [kind,count] of Object.entries(diagnostics.event_counts)){const item=document.createElement("span");item.className=`behavior-count${count?" observed":""}`;item.textContent=`${kind.replaceAll("_"," ")} ${count}`;els.behaviorSummary.append(item);}els.events.replaceChildren();if(!all.length){els.events.innerHTML='<div class="empty">No heuristic markers.</div>';return;}for(const event of all){const button=document.createElement("button");button.className=`event-item ${event.severity}${event.turn===frame().turn?" current":""}`;button.innerHTML=`<div class="event-head"><span>${esc(event.title)}</span><span>T${event.turn}</span></div><div class="event-detail">${esc(event.detail)}</div>`;button.onclick=()=>{frameIndex=Math.min(event.turn,game.frames.length-1);render();};els.events.append(button);}}
function renderProvenance(){const game=currentGame(),p=game.provenance||{};els.provenance.innerHTML=`<div class="hash">action ${esc(game.result.action_trajectory_sha256)}<br>replay ${esc(game.replay_sha256||"in manifest")}<br>checkpoint ${esc(p.checkpoint_sha256||"n/a")}<br>code ${esc(p.code_sha||"n/a")}</div>`;}
function render(){const game=currentGame(),f=frame(),view=selectedView(game,f);els.classification.textContent=game.classification;els.summary.innerHTML=`<span><strong>${game.map.height}x${game.map.width}</strong> map</span><span><strong>${game.seed}</strong> seed</span><span><strong>${game.result.turns}</strong> turns</span><span><strong>${game.result.winner<0?"draw":"P"+game.result.winner}</strong> winner</span><span>${esc(game.result.termination_reason)}</span><span>${view?`${mode} perspective`:`${mode} perspective not recorded; showing full state`}</span>`;els.turnSlider.value=frameIndex;els.turnReadout.textContent=`Turn ${f.turn} / ${game.result.turns}`;els.fullMode.classList.toggle("active",mode==="full");els.bcMode.classList.toggle("active",mode==="bc");els.player0Mode.classList.toggle("active",mode==="player0");els.player1Mode.classList.toggle("active",mode==="player1");renderBoard();renderPlayers();renderEvents();renderProvenance();}
function stop(){if(timer!==null){clearInterval(timer);timer=null;}els.play.innerHTML="&#9654;";}
function toggle(){if(timer!==null){stop();return;}els.play.innerHTML="&#10074;&#10074;";const delay=()=>350/Number(els.speed.value);timer=setInterval(()=>{const max=currentGame().frames.length-1;if(frameIndex>=max){stop();return;}frameIndex++;render();},delay());}
els.prev.onclick=()=>{stop();frameIndex=Math.max(0,frameIndex-1);render();};els.next.onclick=()=>{stop();frameIndex=Math.min(currentGame().frames.length-1,frameIndex+1);render();};els.play.onclick=toggle;els.turnSlider.oninput=()=>{stop();frameIndex=Number(els.turnSlider.value);render();};els.speed.onchange=()=>{if(timer!==null){stop();toggle();}};els.fullMode.onclick=()=>{mode="full";render();};els.bcMode.onclick=()=>{mode="bc";render();};els.player0Mode.onclick=()=>{mode="player0";render();};els.player1Mode.onclick=()=>{mode="player1";render();};document.addEventListener("keydown",event=>{if(event.key==="ArrowLeft")els.prev.click();if(event.key==="ArrowRight")els.next.click();if(event.key===" "){event.preventDefault();toggle();}});
setupGames();setupTimeline();render();
</script>
</body>
</html>
'''


def render_viewer(
    replays: Sequence[Mapping[str, Any]],
    *,
    title: str = "BC-v0 Replay Diagnostics",
) -> str:
    if not replays:
        raise ValueError("at least one replay is required")
    payload = json.dumps(
        list(replays), ensure_ascii=True, separators=(",", ":")
    ).replace("</", "<\\/")
    return _TEMPLATE.replace("__TITLE__", escape(title)).replace(
        "__REPLAY_DATA__", payload
    )


def write_viewer(
    path: str | Path,
    replays: Sequence[Mapping[str, Any]],
    *,
    title: str = "BC-v0 Replay Diagnostics",
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_viewer(replays, title=title), encoding="utf-8")


__all__ = ["render_viewer", "write_viewer"]
