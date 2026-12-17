import { number, pct, plural } from "./analytics-math.mjs";
import { loadTrainingPatterns } from "./walkthrough-transport.mjs";
import { recordingDate, matchClock } from "./walkthrough.mjs";

const $=id=>document.getElementById("training-"+id);
function node(tag,value,css) {
  const el=document.createElement(tag);
  if (value!=null) el.textContent=value;
  if (css) el.className=css;
  return el;
}
const mode=size=>size+"v"+size;
const sum=(rows,key)=>rows.reduce((total,r)=>total+r[key],0);
const rate=(value,total)=>total ? pct(100*value/total) : "—";
const actions={
  onBall:["Ball control","With room to play the ball","keepClose","release"],
  pressure:["Defending an attack","When an opponent has control","closeDown","hold"],
  support:["Off-ball support","When a teammate has space","push","cover"],
  teammatePush:["Covering a challenge","When a teammate moves in","push","cover"],
};
const names={keepClose:"Kept it close",release:"Played it ahead",closeDown:"Closed the gap",hold:"Held the lane",push:"Moved up",cover:"Stayed back"};

function bar(label,value,total) {
  const line=node("div",null,"stat-bar"),meter=node("progress");
  meter.max=total || 1;meter.value=value;meter.setAttribute("aria-label",label);
  line.append(node("span",label),meter,node("strong",rate(value,total)),node("small",number(value)));
  return line;
}
export function decisionSummary(data,role,situation,action) {
  const all=data.filter(r=>r.situation===situation && (!role || role===r.role));
  const chosen=all.filter(r=>r.action===action);
  // Compare choices within the same situation. Both halves must include
  // several independent games, not just many touches by one player.
  const halves=[2,1].map(half=>{
    const sample=all.filter(r=>r.half===half),total=sum(sample,"plays");
    if (total<12 || !sample.some(r=>r.matches>=5)) return null;
    return sum(sample.filter(r=>r.action===action),"plays")/total;
  });
  return {total:sum(all,"plays"),plays:sum(chosen,"plays"),good:sum(chosen,"positive"),
    bad:sum(chosen,"negative"),followed:sum(chosen,"followed"),later:sum(chosen,"later"),
    covered:sum(chosen,"covered"),halves};
}
function decisions(data,size) {
  const grid=$("actions");grid.replaceChildren();
  for (const [situation,[title,detail,first,second]] of Object.entries(actions)) {
    const rows=[first,second].map(action=>decisionSummary(data,$("role").value,situation,action));
    const {total,halves}=rows[0];
    if (!total) continue;
    const panel=node("article");
    panel.append(node("h3",title),node("p",detail+" · "+plural(total,"decision"),"caption"));
    for (const [i,choice] of [first,second].entries()) {
      const r=rows[i];
      panel.append(bar(names[choice],r.plays,total));
      if (!r.plays) continue;
      const result=node("div",null,"training-result");
      result.append(node("span",rate(r.good,r.plays)+" favorable"),node("span",rate(r.bad,r.plays)+" unfavorable"));
      if (r.followed) result.append(node("span",rate(r.later,r.followed)+" favorable later ("+number(r.followed)+" tracked)"));
      if (size>1) result.append(node("span",rate(r.covered,r.plays)+" with cover"));
      panel.append(result);
    }
    if (halves.every(Number.isFinite)) {
      panel.append(node("p",names[first]+" · "+pct(100*halves[0])+" in the older half → "+pct(100*halves[1])+" in the newer half","trend-note"));
    } else panel.append(node("p","Too few separate games to show a trend.","caption"));
    grid.append(panel);
  }
  if (!grid.childElementCount) grid.append(node("p","No measured decisions for this role in the sample.","empty"));
}
function movement(data) {
  $("moves").replaceChildren();
  for (const pressure of [true,false]) {
    const rows=data.filter(r=>r.pressure===pressure), total=sum(rows,"plays");
    const group=node("article");
    group.append(node("h3",pressure ? "Opponent nearby" : "Opponent farther away"),
      node("p",plural(total,"movement sample"),"caption"));
    const moves=["Stayed on line","Slowed or turned back","Turned toward ball side","Turned away"];
    if (total) moves.forEach((label,i)=>group.append(bar(label,sum(rows.filter(r=>r.direction===i),"plays"),total)));
    $("moves").append(group);
  }
}
function renderUsage(current,watch) {
  const {game,playerId}=current || {};
  const panel=$("usage"),usage=game?.training;
  panel.replaceChildren();
  $("match").textContent=!game ? "Open a match to see how much of the library Norm used for that review." :
    [game.teamSize && mode(game.teamSize),recordingDate(game.startedAt)].filter(Boolean).join(" · ");
  if (!game) return;
  if (usage) {
    for (const [key,label] of [["sampled","Earlier matches sampled"],["fitted","Used to learn movement"],
      ["heldOut","Set aside to test movement"],["decisions","Decisions in comparable groups"],["comparisons","Comparisons in coaching notes"]]) {
      const line=node("p",null,"training-count");line.append(node("span",label),node("strong",number(usage[key])));panel.append(line);
    }
    panel.append(node("p","Norm uses earlier games of the same format. Only similar plays with consistent results can add a comparison.","caption"));
  } else panel.append(node("p","This review has no recorded training sample.","caption"));
  const player=game.players.find(p=>p.linked && p.id===playerId);
  if (!player) return;
  const examples=(game.proExamples ?? []).filter(r=>r.playerId===playerId);
  panel.append(node("h3",player.name+" vs. professionals"));
  for (const r of examples) {
    const button=node("button",matchClock(r.t)+" · "+names[r.choice]+" · "+(r.choice===r.common ? "Same choice" : "Different choice"));
    button.type="button";
    button.addEventListener("click",()=>watch(r));panel.append(button);
  }
  if (!examples.length) panel.append(node("p","No reliable pro comparison for this player in this match.","caption"));
}
export function trainingView({card,watch}) {
  let snapshot,job,report;
  const cache=new Map();
  function hide() {job?.abort();job=null;}
  async function inspect() {
    hide();
    const size=Number($("size").value),source=$("source").value;
    const sample=$("sample").value==="sample";
    const matches=sum(snapshot.training.filter(r=>r.size===size && (source==="all" || r.source===source)),"matches");
    const roles=size===1 ? [] : [["first","First player"],...(size>=3 ? [["support","Support"]] : []),["last","Last defender"]];
    $("role").replaceChildren(new Option("All roles",""),...roles.map(([id,label])=>new Option(label,id)));
    $("role").parentElement.hidden=!roles.length;
    $("detail").hidden=$("retry").hidden=true;
    $("cohort").textContent=plural(matches,"accepted match","accepted matches")+" in this group at the last refresh.";
    if (!matches) {
      $("loading").textContent="No games recorded for this selection. Choose another mode or group.";
      return;
    }
    const key=size+"/"+source+"/"+sample;
    const request=new AbortController();job=request;
    $("loading").textContent="Reading decisions and movement…";
    try {
      const result=cache.get(key) ?? await loadTrainingPatterns(snapshot.guild.id,size,source,request.signal,sample);
      if (request.signal.aborted) return;
      $("loading").textContent="";
      if (!result.games) {
        $("loading").textContent="No examples for this group. Refresh data to check for new imports.";return;
      }
      cache.set(key,result);report=result;
      $("cohort").textContent+=" "+(sample ? "Library sample" : "Recent sample")+" · "+
        plural(report.games,"game")+" ("+report.oldest+" to "+report.newest+
        "). Trends compare the older and newer halves of up to 200 games. Later outcomes use up to 15 seconds when available.";
      decisions(report.decisions,size);movement(report.movements);$("detail").hidden=false;
    } catch(error) {
      if (request.signal.aborted) return;
      $("loading").textContent=error.message.includes("fresh analytics link") ? "Open a fresh analytics link." :
        "Patterns are unavailable right now. Try again when Norm is online.";
      $("retry").hidden=false;
    }
  }
  for (const id of ["size","source","sample"]) $(id).addEventListener("change",inspect);
  $("retry").addEventListener("click",inspect);
  $("role").addEventListener("change",()=>decisions(report.decisions,Number($("size").value)));
  return {hide,open(data,current) {
    if (snapshot!==data) cache.clear();
    const changed=snapshot?.guild.id!==data.guild.id;
    snapshot=data;
    const rows=data.training ?? [],total=sum(rows,"matches");
    $("explorer").hidden=$("totals").hidden=!total;
    $("totals").replaceChildren();$("formats").replaceChildren();
    renderUsage(current,watch);
    if (!total) {
      $("status").textContent=data.training ? "Norm hasn’t accepted any training replays yet." :
        "Training metrics are unavailable on this host. Refresh after the updated bot starts.";
      return;
    }
    const formats=[1,2,3,4].map(size=>({size,count:sum(rows.filter(r=>r.size===size),"matches")}));
    $("totals").append(card("Training matches",number(total),"Unique accepted games"),
      card("Replay hours",number(sum(rows,"durationMs")/3600000),"Both teams, counted once"),
      card("Last 7 days",number(sum(rows,"recent")),"New matches imported"),
      card("Professional",number(sum(rows.filter(r=>r.source==="pro"),"matches")),"Pro matches in the library"));
    for (const r of formats) $("formats").append(bar(mode(r.size),r.count,total));
    $("status").textContent="Latest import "+recordingDate(rows.map(r=>r.latest).sort().at(-1))+
      ". Rank filters use the saved label. Unverified ranks stay in the high-level group.";
    const previous=changed ? current?.game.teamSize : Number($("size").value);
    $("size").replaceChildren(...formats.map(r=>new Option(mode(r.size),r.size)));
    $("size").value=String(formats.find(r=>r.size===previous && r.count)?.size ?? formats.sort((a,b)=>b.count-a.count)[0].size);
    if (changed) {$("source").value="all";$("sample").value="latest";}
    inspect();
  }};
}
