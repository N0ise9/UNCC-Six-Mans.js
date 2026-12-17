import {defaultCamera,frameCamera,observedFrame,paintField,panCamera,rotateCamera,zoomCamera} from "./walkthrough-field.mjs";
import {flightTime,forecastOptions} from "./walkthrough-flight.mjs";
import {dayLabel,sourceLabel,matchFinder} from "./walkthrough-library.mjs";

const $=id=>document.getElementById("walk-"+id);
const dateFormat=new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",month:"short",day:"numeric",year:"numeric",
  hour:"numeric",minute:"2-digit",second:"2-digit",timeZoneName:"short"});
export function recordingDate(stamp) {
  const date=new Date(stamp);
  return stamp!=null && Number.isFinite(date.valueOf()) ? dateFormat.format(date) : "Time unavailable";
}
export function matchClock(ms) {
  const seconds=Math.floor(Math.max(0,ms)/1000);
  return Math.floor(seconds/60)+":"+String(seconds%60).padStart(2,"0");
}
function text(tag,value) {const el=document.createElement(tag);el.textContent=value;return el;}
const first="1st man · Pressure";
const formats={
  1:{roles:{solo:"Solo"},hint:"After each touch, check whether you can recover in time to stop a shot."},
  2:{roles:{first,last:"2nd man · Last defender"},
    hint:"The first player pressures the ball. The second supports the play and protects the goal until their partner gets back."},
  3:{roles:{first,support:"2nd man · Support",last:"3rd man · Last defender"},
    hint:"The first player pressures the ball, the second reads the next touch, and the third covers a counterattack."},
  4:{roles:{first,support:"Middle support",last:"4th man · Last defender"},
    hint:"The first player pressures the ball. The middle players share support, and the last player covers a counterattack."},
};
export function walkthroughFormat(size) {
  if (!Number.isInteger(size) || size<1 || size>8) return {
    label:"Format unknown",roles:{},hint:"The recording doesn’t confirm team sizes. Role coaching is unavailable.",
  };
  return {label:size+"v"+size,...(formats[size] ?? {roles:{},hint:"Role coaching covers 1v1 through 4v4."})};
}
function titleFor(match) {
  const source=sourceLabel(match.source);
  return [walkthroughFormat(match.teamSize).label,recordingDate(match.startedAt),match.recorder,source,
    match.durationMs>0 && matchClock(match.durationMs)].filter(Boolean).join(" · ");
}

export function walkthroughView({loadPage,loadMatch}) {
  const top=$("top"),orbit=$("3d"),picker=$("match"),seek=$("seek"),jump=$("moment");
  let active=false,guild,version,pageRequest,detailRequest,nextCursor,loaded=false,matchId,game,players=new Map();
  let choices=[],moments=[],coaching=[],selectedPoint=null,selectedMoment=null,preview=null,retry=null,firstPosition=null;
  let t=0,playing=false,lastTick=null,animation=0,camera=defaultCamera(),cameraMode="orbit",drag=null;
  let filmEnd=null,related=null,previousPoint=null;
  let filters={},profiles=[];
  const finder=matchFinder({loadPage,select:usePage,pause,matchClock,format:walkthroughFormat});

  function playLabel() {
    const flight=preview?.option.flight;
    $("play").textContent=playing ? "Pause" : !flight ? "Play" :
      preview.clock>=preview.point.t+flight.end ? "Replay simulation" : "Play simulation";
  }
  function pause() {
    playing=false;lastTick=null;cancelAnimationFrame(animation);playLabel();
  }
  function draw() {
    if (!game || !active) return;
    const frame=observedFrame(game.frames,t,players,game.sampleMs);
    const covered=frame?.cars?.length || frame?.ball;
    let gap="";
    if (!firstPosition) {
      gap=(game.source==="live" ? "Norm has only the live recording for this match. " : "")+
        "This recording has no car or ball positions. A replay with movement data can add maps and show how the play developed.";
    } else if (!covered) gap="No positions were recorded at this point.";
    if ($("gap").textContent!==gap) $("gap").textContent=gap;
    $("first").hidden=!(firstPosition && firstPosition.t>t && !covered);
    seek.value=String(t);
    const clock=matchClock(t)+" / "+matchClock(game.durationMs);
    if ($("clock").textContent!==clock) {
      $("clock").textContent=clock;
      seek.setAttribute("aria-valuetext",matchClock(t)+" elapsed of "+matchClock(game.durationMs));
    }
    const event=latest(game.events,t);
    const callout=event && t-event.t<2000 ? [players.get(event.playerId)?.name,event.label].filter(Boolean).join(" · ") : "";
    if ($("live-event").textContent!==callout) {$("live-event").textContent=callout;$("live-event").hidden=!callout;}
    showLiveRole();showRead(frame);highlightStep();updateFlightTime();
    if (firstPosition) {
      const focus=$("report-player").value;
      paintField(top,null,game,players,frame,t,preview,focus);
      paintField(orbit,camera,game,players,frame,t,preview,focus);
    }
  }
  function latest(rows,time) {
    let low=0,high=rows.length;
    while (low<high) {
      const i=(low+high)>>>1;
      if (rows[i].t<=time) low=i+1;else high=i;
    }
    return rows[low-1];
  }
  function tick(now) {
    if (!playing || !active || !game) return;
    const end=filmEnd ?? preview?.option.path.at(-1)?.t ?? game.durationMs;
    const from=t;
    const delta=lastTick===null ? 0 : (now-lastTick)*Number($("speed").value);
    if (preview?.option.flight) preview.clock=Math.min(end,preview.clock+delta);
    else t=Math.min(end,t+delta);
    const moment=latest(coaching,t);
    const watchingPlay=currentPlay && $("sequence").open && t<=currentPlay.end;
    if (filmEnd===null && !preview && !watchingPlay && moment && moment.t>=from && moment.row!==selectedPoint) {
      selectedPoint=moment.row;selectedMoment=null;jump.value=moment.key;review();
    }
    lastTick=now;draw();
    if ((preview?.clock ?? t)>=end) {pause();filmEnd=null;} else animation=requestAnimationFrame(tick);
  }
  function start() {
    if (!active || !game || !game.durationMs) return;
    if (playing) pause();
    if (preview?.option.flight) {
      if (preview.clock>=preview.option.path.at(-1).t) preview.clock=preview.point.t;
    } else {
      if (preview && (preview.still || !preview.option.path.length)) clearPreview();
      if (preview && t>=preview.option.path.at(-1).t) t=preview.option.path[0].t;
      else if (t>=game.durationMs) scrub(0);
    }
    playing=true;lastTick=null;playLabel();
    draw();animation=requestAnimationFrame(tick);
  }
  function seekTo(ms) {
    if (!game) return;
    filmEnd=null;
    t=Math.max(0,Math.min(game.durationMs,ms));lastTick=null;draw();
  }
  function legend() {
    const container=$("legend");container.replaceChildren();
    const entries=[["blue","Blue team"],["orange","Orange team"],["ball","Ball"]];
    if (game.pads.length) entries.push(["pad","Boost pad"]);
    const flight=preview?.option.flight;
    if (preview?.option.path.length) {
      if (!flight?.untouched) entries.push(["projected","Projected car"]);
      entries.push(["ball-route",flight?.untouched ? "Ball if untouched" : "Projected ball"]);
    }
    if (preview?.option.contactAt!=null) entries.push(["contact","Possible touch"]);
    if (preview?.option.target) entries.push(["target",preview.option.target.label]);
    if (flight?.marks.some(m=>m.kind==="bounce")) entries.push(["bounce","Bounce"]);
    if (flight?.marks.some(m=>m.kind==="meet")) entries.push(["target","Possible arrival"]);
    for (const [color,name] of entries) {
      const item=document.createElement("span"),swatch=document.createElement("i");
      swatch.className=color;swatch.setAttribute("aria-hidden","true");item.append(swatch,name);container.append(item);
    }
    const linked=game.players.filter(p=>p.linked && p.name);
    if (linked.length) {
      const row=text("span","Linked players · "+linked.map(p=>p.name).join(", "));container.append(row);
    }
  }
  function clearPreview() {
    filmEnd=null;
    if (!preview) return;
    if (preview.option.flight && playing) pause();
    if (camera.center) camera=defaultCamera();
    preview=null;playLabel();legend();review();
  }
  let practiceLog=null,preferredName,roleNames={};
  const corrections=new Map();
  const roleName=role=>roleNames[role] ?? "Role unclear";
  function configureFormat() {
    const format=walkthroughFormat(game.teamSize);
    // One recording may only show a single car. Visible markers cannot establish the format.
    roleNames=!firstPosition || game.standardPitch===false ? {} : format.roles;
    $("format").textContent=format.label;
    $("format-hint").textContent=!firstPosition ? "Available stats can still help guide practice." :
      game.standardPitch===false && Object.keys(format.roles).length
      ? "Role coaching requires a recognized standard field." : format.hint;
    const filter=$("report-role");
    filter.replaceChildren(new Option("All roles",""));
    for (const [role,name] of Object.entries(roleNames)) filter.add(new Option(name,role));
    if (roleNames.first) filter.add(new Option("Unclear","unknown"));
    filter.parentElement.hidden=!Object.keys(roleNames).length;
    for (const option of $("report-skill").querySelectorAll('[value="team"],[value="support"]')) {
      option.hidden=option.disabled=!roleNames.first;
    }
    $("last-back").hidden=!roleNames.last;
    $("role-now").hidden=filter.parentElement.hidden;
    const index=choices.findIndex(match=>match.id===game.id);
    if (index>=0) picker.options[index].textContent=titleFor({...choices[index],teamSize:game.teamSize});
  }
  const roleData=id=>(game?.roles ?? []).find(row=>row.playerId===id);
  const roleKey=point=>JSON.stringify([guild,game.id,point.playerId,point.t]);
  function autoRole(point) {
    if (roleNames.solo) return "solo";
    // Two converging players can share a clear team decision without a clear order.
    if (point.decision==="adapt" && !point.context?.role) return undefined;
    const span=latest(roleData(point.playerId)?.spans ?? [],point.t);
    const role=point.context?.role ?? (span && point.t<span.end ? span.role : undefined);
    return roleNames[role] ? role : undefined;
  }
  function effectiveRole(point) {
    const corrected=corrections.get(roleKey(point));
    return roleNames[corrected] && point.roleWorkup?.[corrected] ? corrected : autoRole(point);
  }
  // A route or team decision and a general role read can suggest different actions. Use one
  // source for the entire review, including its skill filters and map references.
  function adviceFor(point,role=effectiveRole(point)) {
    if ((point.options?.some(o=>!o.illustrated) || point.decision==="adapt") && role===autoRole(point)) return point;
    return point.roleWorkup?.[role] ?? point;
  }
  const coachFor=point=>point && effectiveRole(point)===autoRole(point) ? point.coach : undefined;
  const heading=point=>coachFor(point)?.title ?? adviceFor(point).title;
  function showLiveRole() {
    const playerId=$("report-player").value;
    const span=latest(roleData(playerId)?.spans ?? [],t);
    const role=span && t<span.end ? span.role :
      selectedPoint?.t===t && selectedPoint.playerId===playerId ? autoRole(selectedPoint) : undefined;
    const label=roleNames.solo ?? roleName(role);
    if ($("role-now").textContent!==label) $("role-now").textContent=label;
  }
  let livePoint=null,readStops=[];
  function showRead(frame) {
    const id=$("report-player").value,player=players.get(id);
    const moments=game.standardPitch===true && player?.linked && player.tracked!==false &&
      game.liveReads?.find(row=>row.playerId===id)?.moments;
    const panel=$("read"),button=$("read-show");
    const hidden=!firstPosition || !moments?.length;
    if (panel.hidden!==hidden) panel.hidden=hidden;
    if (hidden) {
      if (livePoint) $("notebook").classList.remove("walk-shared-read");
      livePoint=null;return;
    }
    // No nearest-neighbor lookahead. The last sample stops applying at the
    // next tick or as soon as a touch, interruption or missing car intervenes.
    let row=latest(moments,t);
    if (row && (t-row.t>=(game.sampleMs ?? 1000) || !frame?.ball || frame.cut ||
        !frame.cars.some(car=>car.id===id) || (selectedPoint?.t===row.t &&
          effectiveRole(selectedPoint)!==autoRole(selectedPoint)))) row=null;
    if (row && latest(readStops,t)?.t>row.t) row=null;
    const inspecting=!!preview?.point.live;
    if (button.getAttribute("aria-pressed")!==String(inspecting)) button.setAttribute("aria-pressed",String(inspecting));
    // When a highlight is also the current read, show its specific coaching
    // once. The evidence and review controls stay with the selected decision.
    const shared=row && selectedPoint?.playerId===id && selectedPoint.t===row.t &&
      selectedPoint.kind==="decision" && coachFor(selectedPoint);
    if (livePoint && livePoint.row===row && livePoint.playerId===id && livePoint.shared===shared) return;
    $("notebook").classList.toggle("walk-shared-read",!!shared);
    livePoint={row,shared,playerId:id,t:row?.t,title:row?.title,live:true,options:shared ? [] : forecastOptions(row,player.team)};
    button.hidden=!livePoint.options.length;
    $("read-time").textContent=row ? matchClock(row.t)+(row.t%1000 ? "."+String(row.t%1000).padStart(3,"0").replace(/0+$/,"") : "") : "";
    $("read-title").textContent=shared?.title ?? row?.title ?? "";
    $("read-action").textContent=shared?.action ?? row?.action ?? "There isn’t enough information to suggest a move here.";
    $("read-detail").hidden=!!shared || (!row?.why && !row?.watch);
    $("read-why").textContent=row?.why ?? "";
    $("read-watch").textContent=row?.watch ?? "";
  }
  $("read-show").addEventListener("click",()=>{
    if (!livePoint?.options.length) return;
    showAlternative(livePoint.options[0],true,livePoint);
    onMaps();
  });
  function focusDecision() {
    $(livePoint?.shared ? "read" : "decision-panel").scrollIntoView({block:"nearest"});
    $(livePoint?.shared ? "read-title" : "coaching-title").focus({preventScroll:true});
  }
  function openRoleMoment(point) {
    const moment=moments.find(m=>m.type==="coach" && m.row===point);
    if (!moment) return;
    chooseMoment(moment);
    focusDecision();
  }
  const scenarioNames={
    onBall:"Ball at your car",underPressure:"Close pressure on the ball",opponentCarry:"Pressure an opponent",
    looseBall:"Loose ground ball",aerial:"Aerial opportunity",attackingSupport:"Support a teammate on the ball",
    defensiveCover:"Defensive coverage",protectCounter:"Protect against a counter",contestedSupport:"Cover a contested touch",
  };
  const choiceNames={
    shot:"Recorded shot",aerialApproach:"Went up toward the ball",advancedWithBall:"Advanced near the ball",
    closedDown:"Closed the gap",stayedAvailable:"Stayed in support range",movedIntoPlay:"Moved toward the play",
    droppedBack:"Dropped back",heldGoalSide:"Stayed goal-side",boostGain:"Boost increased",
    unclear:"Action unclear",
  };
  const outcomeNames={
    teamGoal:"Team scored",opponentGoal:"Opponents scored",teamShot:"Team shot",opponentShot:"Opponent shot",
    ballAdvanced:"Ball advanced",ballRetreated:"Ball moved back",similarTerritory:"Similar ball territory",
    unobserved:"Follow-up unavailable",
  };
  function outcomeName(key) {
    if (roleNames.solo && key==="teamGoal") return "You scored";
    if (roleNames.solo && key==="teamShot") return "You took a shot";
    if (roleNames.solo && key==="opponentGoal") return "Opponent scored";
    return outcomeNames[key] ?? key;
  }
  function measuredScenarios(details,id,role) {
    const groups=(game.roleAnalysis ?? []).find(row=>row.playerId===id)?.groups?.filter(g=>g.role===role) ?? [];
    if (!groups.length) {
      details.append(text("p","No full plays could be measured in this role."));
      return;
    }
    details.append(text("p","The replay shows what happened next. It can’t establish what caused the result."));
    for (const group of groups) {
      const block=document.createElement("section");block.className="walk-role-scenario";
      block.append(text("h5",(scenarioNames[group.scenario] ?? "Observed situation")+" / "+
        group.opportunities+" "+(group.opportunities===1 ? "opportunity" : "opportunities")));
      const choices=document.createElement("ul");
      for (const [choice,count] of Object.entries(group.choices).sort((a,b)=>b[1]-a[1])) {
        const next=Object.entries(group.afterChoice?.[choice] ?? {}).map(([key,n])=>outcomeName(key)+": "+n);
        const pattern=count>=3 && choice!=="unclear" ? " (repeated this match)" : "";
        choices.append(text("li",(choiceNames[choice] ?? choice)+": "+count+" of "+group.opportunities+pattern+
          (next.length ? ". Next: "+next.join("; ") : "")));
      }
      block.append(choices);
      for (const clip of group.examples ?? []) {
        const button=text("button",matchClock(clip.t)+" / "+(choiceNames[clip.choice] ?? clip.choice));
        button.type="button";
        button.addEventListener("click",()=>{
          const recorded=(choiceNames[clip.choice] ?? clip.choice)+", then "+
            outcomeName(clip.outcome).toLowerCase()+
            (clip.outcomeMs>0 ? " within "+(clip.outcomeMs/1000).toFixed(1)+" s." : ".");
          const shared=moments.find(m=>m.type==="coach" && m.row.playerId===id && m.t===clip.t && autoRole(m.row)===role);
          chooseMoment(shared ?? {row:roleMoment(clip,group,id,recorded),type:"coach",key:""});
          focusDecision();
        });
        block.append(button);
      }
      details.append(block);
    }
  }
  function roleMoment(clip,group,id,recorded) {
    const tip=clip.roleWorkup?.[group.role];
    return {t:clip.t,playerId:id,kind:"decision",title:tip?.title ?? scenarioNames[group.scenario] ?? "Observed situation",
      context:{role:group.role},recordedChoice:recorded,evidence:clip.evidence,roleWorkup:clip.roleWorkup,
      options:[],...clip.review};
  }
  function appendDecisions(details,decisions) {
    for (const point of decisions) {
      const advice=adviceFor(point),item=document.createElement("article");
      const button=text("button","Review at "+matchClock(point.t));
      button.type="button";button.addEventListener("click",()=>openRoleMoment(point));
      item.append(text("strong",heading(point)));
      if (!coachFor(point)) for (const note of new Set([advice.detail,advice.cue,advice.compare]))
        if (note) item.append(text("p",note));
      item.append(button);details.append(item);
    }
  }
  function renderRoleWorkups(id) {
    const panel=$("role-workups"),row=roleData(id);
    panel.replaceChildren();
    if (!Object.keys(roleNames).length) return;
    panel.append(text("h4",roleNames.solo ? "Solo decisions" : "Role and rotation review"));
    if (!row?.spans.length) {
      panel.append(text("p",roleNames.solo ? "Not enough continuous positions to measure solo play." :
        "Not enough continuous teammate and ball positions to measure rotations."));
    } else if (!roleNames.solo) {
      const changes=(row.rotations ?? []).filter(r=>roleNames[r.from] && roleNames[r.role]);
      if (!changes.length) {
        panel.append(text("p","No clear role changes were recorded."));
      } else {
        const measure=changes.map(r=>r.settleMs).sort((a,b)=>a-b);
        const median=(measure[Math.floor((measure.length-1)/2)]+measure[Math.floor(measure.length/2)])/2;
        panel.append(text("p",changes.length+" observed role "+(changes.length===1 ? "change." : "changes.")+
          " The median gap between clear roles was "+(median/1000).toFixed(1)+
          " s. This timing can’t tell us how quickly you reacted."));
        const details=document.createElement("details");
        details.append(text("summary","Review rotation handoffs"));
        const list=document.createElement("ul");
        for (const change of changes) {
          const li=document.createElement("li"),button=text("button",matchClock(change.t)+" / "+
            roleName(change.from)+" to "+roleName(change.role)+" ("+(change.settleMs/1000).toFixed(1)+" s)");
          button.type="button";
          button.addEventListener("click",()=>{pause();scrub(change.t);$("fields").scrollIntoView({block:"start"});});
          li.append(button);list.append(li);
        }
        details.append(list);panel.append(details);
      }
    }
    const points=game.suggestions.filter(point=>point.playerId===id);
    for (const role of Object.keys(roleNames)) {
      const details=document.createElement("details");
      const ms=(row?.spans ?? []).filter(s=>s.role===role)
        .reduce((sum,s)=>sum+Math.max(0,Math.min(s.end,game.durationMs)-s.t),0);
      const decisions=points.filter(point=>effectiveRole(point)===role);
      if (!ms && !decisions.length) continue;
      details.append(text("summary",roleName(role)+" · "+Math.round(ms/1000)+" s observed"+
        (decisions.length ? " · "+decisions.length+(decisions.length===1 ? " decision" : " decisions") : "")));
      measuredScenarios(details,id,role);
      if (decisions.length) {
        details.append(text("h5","Additional coached moments"));
        appendDecisions(details,decisions);
      }
      panel.append(details);
    }
    const unclear=points.filter(point=>point.decision==="adapt" && !effectiveRole(point));
    if (roleNames.first && unclear.length) {
      const details=document.createElement("details");
      details.append(text("summary","Team decisions · Role unclear ("+unclear.length+")"));
      appendDecisions(details,unclear);
      panel.append(details);
    }
  }
  function renderRoleEditor(point,role,advice) {
    const panel=$("role-edit"),select=$("role-choice"),out=$("role-tip");
    panel.hidden=true;out.replaceChildren();select.replaceChildren();
    if (!point) return;
    const automatic=autoRole(point);
    const available=Object.keys(roleNames).filter(r=>point.roleWorkup?.[r]);
    const editable=!roleNames.solo && available.some(r=>r!==automatic);
    panel.hidden=!editable && advice===point && advice.decision!=="adapt";
    $("role-picker").hidden=!editable;
    if (editable) {
      select.add(new Option("Detected · "+roleName(automatic),""));
      for (const r of available) select.add(new Option(roleName(r),r));
      select.value=role!==automatic ? role : "";
    }
    if (coachFor(point)) {
      panel.hidden=!editable;
    } else if (advice.decision==="adapt") {
      out.append(text("h4","Team decision"),text("p",advice.cue),
        text("h4","How to adjust"),text("p",advice.compare));
    } else if (advice!==point) out.append(text("p",advice.cue),text("p",advice.compare));
  }
  $("role-choice").addEventListener("change",()=>{
    if (!selectedPoint || !game) return;
    const key=roleKey(selectedPoint),value=$("role-choice").value;
    if (roleNames[value] && value!==autoRole(selectedPoint) && selectedPoint.roleWorkup?.[value]) corrections.set(key,value);
    else corrections.delete(key);
    pause();clearPreview();review();draw();
    renderRoleWorkups($("report-player").value);
    renderReportTactics($("report-player").value);
  });
  const skills={aerial:"air",jump:"air",demolition:"resources",boostSteal:"resources",
    rotate:"rotation",cover:"rotation",backPost:"rotation",support:"support",challenge:"ground",
    shot:"ground",control:"ground",contain:"rotation",contest:"rotation",outlet:"support",adapt:"team"};

  function renderReportTactics(playerId) {
    const role=$("report-role").value,skill=$("report-skill").value;
    const filtered=!!(role || skill);
    const list=moments.filter(({row,type,label})=>{
      if (type==="play") return !filtered && row.playerId===playerId;
      if (type==="event") return !role && (!skill || skill==="events") &&
        (!filtered || !playerId || row.playerId===playerId || !row.playerId || /goal|kickoff/i.test(label));
      if ((playerId && row.playerId!==playerId) || skill==="events") return false;
      const assigned=effectiveRole(row);
      if (role && (assigned ?? "unknown")!==role) return false;
      const advice=adviceFor(row,assigned);
      return !skill || [advice.decision,advice.tactic,...(advice.options ?? []).map(o=>o.tactic)].some(t=>skills[t]===skill);
    });
    const previous=jump.value;
    coaching=list.filter(moment=>moment.type==="coach");
    const hasPlays=list.some(moment=>moment.type==="play");
    const prompt=hasPlays ? "Choose a key play or moment" : list.length ? "Choose a moment" : "No matching moments";
    jump.replaceChildren(new Option(prompt,""));
    const plays=document.createElement("optgroup"),other=hasPlays ? document.createElement("optgroup") : document.createDocumentFragment();
    plays.label="Key plays";
    if (hasPlays) other.label="Match moments";
    for (const moment of list) {
      const {row,type}=moment;
      const assigned=type==="coach" && effectiveRole(row);
      const pointTitle=type==="coach" ? heading(row) : moment.label;
      const who=players.get(row.playerId);
      const prefix=type==="coach" ? "Coach: " : "";
      const time=type==="play" ? playTime(row) : matchClock(row.t);
      const description=[time,prefix+pointTitle,assigned && roleName(assigned),who?.linked && who.name]
        .filter(Boolean).join(" / ");
      moment.description=description;
      (type==="play" ? plays : other).append(new Option(description,moment.key));
    }
    if (hasPlays) jump.append(plays);
    if (other.childElementCount) jump.append(other);
    if (list.some(moment=>moment.key===previous)) jump.value=previous;
    jump.disabled=!list.length;
    updateNavigator();
    $("report-tactics").textContent=list.length+" "+(list.length===1 ? "moment" : "moments")+
      (filtered ? " match these filters." : " in the selector.");
    marks();
  }
  function updateNavigator() {
    const i=coaching.findIndex(m=>m.row===selectedPoint);
    $("moment-label").textContent=i>=0 ? "Decision "+(i+1)+" of "+coaching.length : "Jump to a moment";
    $("prev").disabled=!coaching.length || i===0;
    $("next").disabled=!coaching.length || i===coaching.length-1;
    $("navigator").hidden=!firstPosition && jump.disabled;
  }
  function stepDecision(delta) {
    const i=coaching.findIndex(m=>m.row===selectedPoint);
    const next=coaching[i<0 ? (delta<0 ? coaching.length-1 : 0) : i+delta];
    if (next) chooseMoment(next);
  }
  $("prev").addEventListener("click",()=>stepDecision(-1));
  $("next").addEventListener("click",()=>stepDecision(1));

  function practiceProgress(row) {
    const button=$("report-log"),output=$("report-progress");
    const name=players.get(row?.playerId)?.name;
    const same=practiceLog?.name===name && practiceLog?.teamSize===game.teamSize;
    const entries=same ? practiceLog.games : new Map();
    const count=entries.size;
    button.disabled=!(row && row.challenge+row.shadow>0 && name && game.teamSize) ||
      (same && (entries.has(game.id) || count>=5));
    button.textContent=entries.has(game.id) ? "Match counted" : same || !practiceLog ? "Count this match" : "Start a separate practice check";
    let challenged=0,classified=0;
    for (const game of entries.values()) {challenged+=game.challenge;classified+=game.challenge+game.shadow;}
    output.textContent=count
      ? count+" of 5 matches you selected in this tab. Stepped toward the ball in "+challenged+" of "+classified+
        " clear situations. Only count recordings of the same player."
      : "After trying the focus, open another replay, select the same player, and count the match. The check stays in this tab.";
  }

  function appendMatchSources(panel,row) {
    const sources=document.createElement("ul");
    sources.className="walk-match-sources";
    sources.setAttribute("aria-label","Recording sources");
    for (const [games,label] of [
      [row.liveGames,"live only"],
      [row.replayGames,row.replayGames===1 ? "with a replay" : "with replays"],
      [row.seriesGames,row.seriesGames===1 ? "series game" : "series games"],
    ]) {
      if (Number.isSafeInteger(games) && games>0) sources.append(text("li",games+" "+label));
    }
    if (sources.childElementCount) panel.append(sources);
  }
  function learningHelp(format,validation) {
    const help=document.createElement("details");
    help.append(text("summary","How coaching adapts"),
      text("p","Only earlier "+format+" matches from active pairings on this server count. Live stats like shots, touches and boost use can help even without positions. A replay can add movement without counting the game twice."),
      text("p","With tracked positions, Norm checks the first three seconds after a decision. When the recording allows, it follows the same play for up to 15 seconds to see how it developed. Recent games have more weight when choosing a practice focus."),
      text("p","When enough players here have a similar pace and results, their anonymous group averages can help fine-tune the focus. Norm doesn’t estimate rank."));
    if (validation) help.append(text("h5","Checking the estimates"),
      text("p","Norm checks its predictions on matches it set aside before training. "+validation));
    return help;
  }
  function renderLearning(playerId) {
    const panel=$("learning"),player=players.get(playerId);
    panel.hidden=true;panel.replaceChildren();
    // Names can be shared. Match only the recording's linked player handle.
    const row=game.learning?.find(item=>item.playerId===playerId);
    if (!player?.linked || !row || !Number.isSafeInteger(row.games) || row.games<0) return;
    const format=game.teamSize ? $("format").textContent : "same-format";
    panel.hidden=false;
    if (row.currentSummary) panel.append(text("h4","This match · "+player.name),text("p",row.currentSummary));
    panel.append(text("h4",row.currentSummary ? "Earlier matches" : "Earlier matches · "+player.name));
    const count=row.games+" comparable "+format+(row.games===1 ? " match" : " matches");
    const summary=row.games
      ? "Based on "+count+" recorded before this one."+(row.pending ? " More recordings are still being processed." : "")
      : (row.pending ? "Earlier "+format+" matches are still being processed." :
        "No earlier "+format+" matches were available for comparison.")+
        (row.validation ? " Estimates can still draw on similar plays in this server." : " This review uses only the current recording.");
    const caption=text("p",summary);caption.className="caption";panel.append(caption);
    if (!row.games) {
      if (row.validation) panel.append(learningHelp(format,row.validation));
      return;
    }
    appendMatchSources(panel,row);
    if (Number.isSafeInteger(row.counterGames) && row.counterGames>0 && row.counterGames<=row.games) {
      const subset=row.games===1 ? "That match" : row.counterGames===row.games ? "All "+row.games+" matches" :
        row.counterGames+" of "+row.games+" matches";
      const coverage=text("p",subset+" had stats only, with no tracked positions.");
      coverage.className="caption";panel.append(coverage);
    }
    if (row.counterSummary) panel.append(text("p",row.counterSummary));
    if (row.level) panel.append(text("p",row.level));
    if (row.focus) panel.append(text("h5","Practice focus"),text("p",row.focus));
    const progress=row.progression?.title && row.progression.detail ? row.progression : null;
    if (progress) {
      const block=document.createElement("div");block.className="walk-progress";
      block.append(text("h5",progress.title),text("p",progress.detail));
      if (progress.next && progress.next!==row.focus) block.append(text("p",progress.next));
      panel.append(block);
    }
    const patterns=document.createElement("div");patterns.className="walk-patterns";
    for (const pattern of row.patterns ?? []) {
      const item=document.createElement("article"),detail=text("p",pattern.detail);
      detail.className="caption";
      item.append(text("h5",pattern.title),detail);
      if (pattern.next && pattern.next!==row.focus && pattern.next!==progress?.next) item.append(text("p",pattern.next));
      patterns.append(item);
    }
    if (patterns.childElementCount) panel.append(patterns);
    else if (!row.focus && !progress && !row.pending && !row.counterSummary) panel.append(text("p","No consistent pattern stands out yet."));
    panel.append(learningHelp(format,row.validation));
  }
  function renderPlayerReview() {
    const playerId=$("report-player").value;
    const pros=(game.proExamples ?? []).filter(item=>item.playerId===playerId);
    $("pros").hidden=!firstPosition || !playerId || (!pros.length && !game.training);
    $("pros").open=false;
    $("pros-summary").textContent="Compare with pros"+(pros.length ? " · "+pros.length : "");
    $("pros-list").replaceChildren(...pros.map(row=>{
      const button=text("button",matchClock(row.t)+" · "+(row.choice===row.common ? "Same choice" : "Different choice")+
        " · "+situationNames[row.scenario]);
      button.type="button";
      button.addEventListener("click",()=>showPro(row));
      return button;
    }));
    if (!pros.length) $("pros-list").append(text("p","No reliable professional comparison for this player in this match."));
    renderReportTactics(playerId);renderLearning(playerId);renderRoleWorkups(playerId);showLiveRole();
    const report=$("coach-report");
    report.hidden=!playerId || ($("learning").hidden && !Object.keys(roleNames).length);
    if (!firstPosition && !report.hidden) report.open=true;
    const examples=$("report-examples");examples.replaceChildren();
    if (!roleNames.last) return;
    const row=(game.lastBack ?? []).find(item=>item.playerId===playerId);
    const practice=$("report-practice");practice.hidden=!row?.opportunities;
    const summary=$("report-summary");
    if (!row?.observedSeconds) {
      summary.textContent="Not enough verified team and ball positions to review last-back decisions.";
      return;
    }
    if (!row.opportunities) {
      summary.textContent="No clear last-back situations found in "+row.observedSeconds+" seconds with full roster coverage.";
      return;
    }
    summary.textContent=row.opportunities+" last-back situations in "+row.observedSeconds+" tracked seconds: "+
      row.challenge+" stepped toward the ball, "+row.shadow+" stayed goal-side, "+row.unclear+" unclear."+
      (row.opportunities<3 ? " Too few to call it a pattern." : "");
    for (const e of row.examples) {
      const card=document.createElement("article"),button=text("button","Show play at "+matchClock(e.t));
      button.type="button";
      const label=e.decision==="challenge" ? "Stepped toward the ball" : "Stayed goal-side";
      button.setAttribute("aria-label",label+": show play at "+matchClock(e.t));
      button.addEventListener("click",()=>{
        const tip={title:label,cue:e.cue,compare:[e.alternative,e.tradeoff].filter(Boolean).join(" "),
          guide:e.guide,advanced:e.advanced};
        const shared=moments.find(m=>m.type==="coach" && m.row.playerId===playerId && m.t===e.t && autoRole(m.row)==="last");
        chooseMoment(shared ?? {key:"",type:"coach",row:{
          t:e.t,playerId,title:label,context:{role:"last"},evidence:e.evidence,roleWorkup:{last:tip},options:[],...e.review,
        }});
        if (!shared && !e.review && e.guide) showAlternative(alternatives.at(-1));
        $("fields").scrollIntoView({block:"start"});
        $("play").focus({preventScroll:true});
      });
      card.append(text("strong",label),text("p",e.cue),
        text("p",e.alternative),text("p",e.tradeoff),button);
      examples.append(card);
    }
    practiceProgress(row);
  }

  function selectReviewPlayer() {
    const rows=(game.lastBack ?? []).filter(row=>players.get(row.playerId)?.linked);
    const select=$("report-player");
    const linked=game.players.filter(p=>p.linked);
    $("perspective").hidden=!linked.length;
    $("playback").hidden=!firstPosition && !moments.length && linked.length<2;
    $("report-title").textContent=$("format").textContent+" coaching summary";
    select.replaceChildren();
    for (const player of linked) select.add(new Option(player.name,player.id));
    select.disabled=!linked.length;
    const requested=profiles.find(p=>p.id===filters.playerId)?.name;
    const preferred=linked.filter(p=>p.name===(requested ?? practiceLog?.name ?? preferredName));
    const coached=linked.find(p=>game.suggestions.some(s=>s.playerId===p.id));
    if (preferred?.length===1) select.value=preferred[0].id;
    else if (coached) select.value=coached.id;
    else if (rows.length) select.value=(rows.find(row=>row.opportunities) ?? rows[0]).playerId;
    $("report-role").value="";
    $("report-skill").value="";
    $("last-back").open=false;
    renderPlayerReview();
  }
  $("report-player").addEventListener("change",()=>{
    if (!game) return;
    pause();scrub(t);renderPlayerReview();review();draw();
    if (coaching[0]?.row.coach) chooseMoment(coaching[0]);
  });
  for (const key of ["report-role","report-skill"]) $(key).addEventListener("change",()=>{
    if (!game) return;
    renderReportTactics($("report-player").value);
    if ((selectedPoint && !coaching.some(moment=>moment.row===selectedPoint)) || (selectedMoment && !jump.value)) scrub(t);
    else if (!selectedPoint && !selectedMoment) review();
  });
  $("report-log").addEventListener("click",()=>{
    const row=(game.lastBack ?? []).find(item=>item.playerId===$("report-player").value);
    const name=players.get(row?.playerId)?.name;
    if (!row || !name || !game.teamSize || !(row.challenge+row.shadow)) return;
    if (practiceLog && (practiceLog.name!==name || practiceLog.teamSize!==game.teamSize)) {
      if (!window.confirm("Start a new practice check for this player and team size? This replaces the current tab’s tally.")) return;
      practiceLog=null;
    }
    if (!practiceLog) practiceLog={name,teamSize:game.teamSize,games:new Map()};
    if (practiceLog.games.size>=5) return;
    practiceLog.games.set(game.id,{challenge:row.challenge,shadow:row.shadow});
    practiceProgress(row);
  });
  let alternatives=[];
  const mapChoices=()=>preview?.point.live ? preview.point.options : alternatives;
  // Scrubbing the prediction should never seek the recording, cross a goal,
  // change player roles or reveal later movement as part of the forecast.
  function scrubFlight(ms) {
    const flight=preview?.option.flight;
    if (!flight || !Number.isFinite(ms)) return;
    preview.clock=preview.point.t+Math.max(0,Math.min(flight.end,ms));
    pause();draw();
  }
  const flightSeek=$("flight-seek");
  flightSeek.addEventListener("input",()=>scrubFlight(Number(flightSeek.value)));
  flightSeek.addEventListener("keydown",event=>{
    const offsets={ArrowLeft:-50,ArrowDown:-50,ArrowRight:50,ArrowUp:50,PageDown:-500,PageUp:500};
    if (event.key in offsets) {event.preventDefault();scrubFlight(Number(flightSeek.value)+offsets[event.key]);}
  });
  function updateFlightTime() {
    const flight=preview?.option.flight;
    if (!flight) return;
    const elapsed=preview.clock-preview.point.t;
    flightSeek.value=String(elapsed);
    const afterTouch=preview.option.contactAt!=null && preview.clock>=preview.option.contactAt;
    const cue=[afterTouch ? preview.option.outcome : flight.cue,flight.estimated && "Starting speed is estimated."].filter(Boolean).join(" ");
    if ($("flight-cue").textContent!==cue) $("flight-cue").textContent=cue;
    const time=(elapsed/1000).toFixed(2)+" / "+(flight.end/1000).toFixed(2)+" s";
    if ($("flight-clock").textContent===time) return;
    $("flight-clock").textContent=time;
    flightSeek.setAttribute("aria-valuetext",flightTime(elapsed)+" after the decision");
    for (const button of $("flight-marks").children)
      button.setAttribute("aria-current",String(Math.abs(Number(button.dataset.time)-elapsed)<20));
  }
  function configureFlight() {
    const flight=preview?.option.flight;
    $("flight").hidden=!flight;
    $("flight-clock").textContent="";
    const marks=$("flight-marks");
    marks.replaceChildren();
    if (!flight) {
      $("flight-cue").textContent="";
      return;
    }
    flightSeek.max=String(flight.end);
    $("flight-title").textContent=flight.untouched ? "If untouched" : "Simulated play";
    const stops=[...flight.marks];
    if (preview.option.contactAt!=null)
      stops.push({label:"Touch",t:preview.option.contactAt-preview.point.t});
    for (const mark of stops.sort((a,b)=>a.t-b.t)) {
      const button=text("button",mark.label+" "+flightTime(mark.t));
      button.type="button";button.dataset.time=String(mark.t);
      button.setAttribute("aria-label","Show "+mark.label.toLowerCase()+" at "+flightTime(mark.t)+" on both maps");
      button.addEventListener("click",()=>scrubFlight(mark.t));
      marks.append(button);
    }
    updateFlightTime();
  }
  function updateMapControls(point) {
    const button=$("map-preview"),select=$("preview-option"),picker=$("preview-pick"),advice=$("map-advice");
    const choices=mapChoices();
    select.replaceChildren();
    choices.forEach((option,index)=>select.add(new Option(option.label,String(index))));
    const current=choices.findIndex(option=>option.label===preview?.option.label);
    select.selectedIndex=Math.max(0,current);
    picker.hidden=choices.length<2;
    select.disabled=choices.length<2;
    button.hidden=!choices.length || !!preview?.option.flight;
    button.setAttribute("aria-pressed",String(!!preview && !preview.still));
    const chosen=choices[select.selectedIndex];
    button.textContent=chosen?.flight ? "Show simulation" : chosen?.path?.length>=2 ?
      (preview && !preview.still ? "Replay alternative" : "Play alternative") : "Show position";
    $("original").hidden=!preview;
    advice.textContent=point ? [matchClock(point.t),heading(point),preview?.option.label].filter(Boolean).join(" · ") : "";
    advice.hidden=!advice.textContent;
    configureFlight();
  }
  function showAlternative(option,still=false,point=selectedPoint) {
    if (!point || !option) return;
    pause();filmEnd=null;preview={point,option,still};
    t=option.path[0]?.t ?? point.t;
    if (option.flight) preview.clock=t;
    if (!still || option.flight || option.contactAt!=null)
      camera=frameCamera(preview,observedFrame(game.frames,t,players,game.sampleMs));
    playLabel();
    legend();
    updateMapControls(point);
    for (const button of $("options").querySelectorAll("button")) {
      button.setAttribute("aria-pressed",String(!point.live && button.dataset.alternative===option.label));
    }
    if (option.path.length>=2 && !still) start();
    else draw();
  }
  $("map-preview").addEventListener("click",()=>showAlternative(alternatives[$("preview-option").selectedIndex]));
  $("preview-option").addEventListener("change",()=>{
    const option=mapChoices()[$("preview-option").selectedIndex];
    if (preview) showAlternative(option,false,preview.point);
    else $("map-preview").textContent=option?.flight ? "Show simulation" :
      option?.path?.length>=2 ? "Play alternative" : "Show position";
  });
  function renderEvidence(point,role,advice) {
    const section=$("evidence"),list=$("observations"),recorded=$("recorded-choice");
    section.hidden=true;list.replaceChildren();recorded.textContent="";
    // These observations describe the original decision. A role correction
    // can change which player, lane or challenge the coach is discussing.
    if (!point || role!==autoRole(point)) return;
    if (advice.decision==="adapt") recorded.textContent=point.recordedChoice ?? "";
    if (!point.evidence && !recorded.textContent) return;
    const normalize=value=>value.trim().replace(/\s+/g," ").toLowerCase().replace(/[.!?]+$/,"");
    const shown=[advice.title,advice.detail,advice.cue,advice.compare,point.recordedChoice].filter(Boolean).map(normalize);
    for (const [key,label] of [["before","Before"],["at","At "+matchClock(point.t)],["after","After"]]) {
      const value=point.evidence?.[key];
      if (typeof value!=="string") continue;
      const note=normalize(value);
      if (!note || shown.some(line=>line.includes(note))) continue;
      const item=document.createElement("div");
      item.append(text("dt",label),text("dd",value.trim()));
      list.append(item);shown.push(note);
    }
    section.hidden=!list.childElementCount && !recorded.textContent;
  }
  const playTime=play=>matchClock(play.start)+" – "+matchClock(play.end);
  let currentPlay=null,currentStep=null;
  function highlightStep() {
    if (!currentPlay) return;
    const step=(!preview && t<=currentPlay.end && latest(currentPlay.steps,t)) || null;
    if (step===currentStep) return;
    const list=$("steps");
    list.querySelector("[aria-current]")?.removeAttribute("aria-current");
    if (step) list.children[currentPlay.steps.indexOf(step)].firstChild.setAttribute("aria-current","step");
    currentStep=step;
  }
  function renderSequence(play,standalone) {
    const panel=$("sequence"),list=$("steps");
    if (!play?.steps?.length || play.playerId!==$("report-player").value) play=null;
    if (play===currentPlay) return;
    currentPlay=play;currentStep=null;
    panel.hidden=!play;list.replaceChildren();
    panel.open=!!play && standalone;
    $("sequence-title").textContent=!play ? "" : standalone ? "How the play developed" :
      "Key play · "+playTime(play)+" · "+play.title;
    // The full decision already has advice for this player and role. A general
    // lesson for the whole play may refer to a different moment in the build-up.
    $("lesson").textContent=standalone ? play?.lesson ?? "" : "";
    if (!play) return;
    for (const step of play.steps) {
      const item=document.createElement("li"),button=document.createElement("button");
      button.type="button";
      button.append(text("strong",matchClock(step.t)),text("span",step.text));
      button.setAttribute("aria-label","Jump to "+matchClock(step.t)+" · "+step.text);
      button.addEventListener("click",()=>{
        // Keep this decision open while looking at its lead-up or outcome.
        pause();clearPreview();seekTo(step.t);
        (firstPosition ? $("fields") : seek).scrollIntoView({block:"nearest"});
      });
      item.append(button);list.append(item);
    }
    highlightStep();
  }
  function renderInsight(insight,illustrations=[]) {
    const panel=$("insight");
    panel.hidden=true;panel.replaceChildren();
    if (!insight) return;
    if (insight.forecast) panel.append(text("h4","Estimate from similar plays"),text("p",insight.forecast));
    const choices=document.createElement("dl");
    for (const option of insight.alternatives ?? []) {
      if (!option.action || !option.detail) continue;
      if (illustrations.some(o=>o.label===option.action)) continue;
      const item=document.createElement("div");
      item.append(text("dt",option.action),text("dd",option.detail));choices.append(item);
    }
    if (choices.childElementCount) panel.append(text("h4",choices.childElementCount===1 ? "Another option" : "Compare options"),choices);
    if (insight.takeaway) {
      const note=text("p",insight.takeaway);note.className="walk-takeaway";panel.append(note);
    }
    if (!panel.childElementCount) return;
    if (insight.basis) {
      const basis=document.createElement("details");
      basis.append(text("summary","What this is based on"),text("p",insight.basis));panel.append(basis);
    }
    panel.hidden=false;
  }
  function onMaps() {
    const fields=$("fields").getBoundingClientRect();
    if (fields.top<0 || fields.bottom>innerHeight) $("fields").scrollIntoView({block:"start"});
  }
  function watchPart(which) {
    if (!selectedPoint) return;
    const at=selectedPoint.t,seq=currentPlay;
    pause();clearPreview();
    if (which==="freeze") {
      seekTo(at);
      if (alternatives[0]) showAlternative(alternatives[0],true);
    } else if (seq) {
      seekTo(which==="lead" ? seq.start : at);
      filmEnd=which==="lead" ? at : seq.end;
      if (filmEnd>t) start();
    }
    onMaps();
  }
  for (const part of ["lead","freeze","follow"]) $(part).addEventListener("click",()=>watchPart(part));
  $("compare").addEventListener("click",()=>{if (related) chooseMoment(related);});
  function renderCoach(point,coach,role) {
    $("instruction").hidden=$("practice").hidden=$("situation").hidden=!coach;
    $("action").textContent=coach?.action ?? "";
    $("pattern").hidden=!coach || !point.pattern;
    $("pattern").textContent=coach && point.pattern || "";
    $("checkpoint").textContent=coach?.checkpoint ?? "";
    $("situation").textContent=coach ? [matchClock(point.t),role && roleName(role),point.context?.zone]
      .filter(Boolean).join(" · ") : "";
    const observed=coach && [point.recordedChoice,coach.observed].filter(Boolean);
    $("observed").hidden=!observed?.length;
    $("observed").textContent=observed?.length ? "In the replay · "+[...new Set(observed)].join(" ") : "";
    related=coach?.relatedAt==null ? null : coaching.find(m=>m.t===coach.relatedAt &&
      m.row.playerId===point.playerId && effectiveRole(m.row)===role && coachFor(m.row));
    $("compare").hidden=!related;
    $("compare").textContent=related ? "Compare with "+matchClock(related.t) : "";
    $("film").hidden=!point || !currentPlay;
    if (point && currentPlay) {
      const lead=(point.t-currentPlay.start)/1000,after=(currentPlay.end-point.t)/1000;
      $("lead").disabled=lead<=0;$("follow").disabled=after<=0;
      $("lead").textContent="Build-up"+(lead>0 ? " · "+Number(lead.toFixed(1))+"s" : "");
      $("freeze").textContent=matchClock(point.t);
      $("freeze").setAttribute("aria-label","Pause at the decision, "+matchClock(point.t));
      $("follow").textContent="Afterward"+(after>0 ? " · "+Number(after.toFixed(1))+"s" : "");
    }
  }
  const situationNames={onBall:"Ball control",pressure:"Defending an attack",support:"Supporting possession",teammatePush:"Teammate challenging"};
  const moveNames={keepClose:"kept the ball close",release:"played the ball ahead",closeDown:"closed the gap",
    hold:"held the goal-side lane",push:"moved upfield",cover:"stayed back in cover"};
  const proChecks={
    keepClose:"Watch the nearest defender’s turn. How long could you keep the ball within reach of a second touch?",
    release:"Check the lane ahead. Who could reach the ball first after a heavier touch?",
    closeDown:"Look for the moment the attacker loses close control. Could you reach the ball before the next touch?",
    hold:"Watch the angle from the ball to your goal. Could you block the shot and still turn with the attacker?",
    push:"Check the passing lane and the player behind you. When could you move up without exposing the counter?",
    cover:"Follow your teammate into the challenge. Which part of the field would you need to cover if the ball came back?",
  };
  function showPro(row) {
    if (!game?.proExamples?.includes(row)) return;
    if ($("report-player").value!==row.playerId) {
      $("report-player").value=row.playerId;renderPlayerReview();
    }
    $("pros").open=false;
    chooseMoment({type:"professional",row,key:""});
    onMaps();
  }
  function review() {
    $("decision-panel").hidden=!firstPosition && !selectedMoment && !selectedPoint;
    const options=$("options");options.replaceChildren();
    const point=selectedPoint,role=point && effectiveRole(point),advice=point && adviceFor(point,role);
    renderRoleEditor(point,role,advice);
    renderEvidence(point,role,advice);
    const original=point && role===autoRole(point) && point.playerId===$("report-player").value ? point : null;
    const coach=original?.coach;
    const keyPlay=selectedMoment?.type==="play";
    renderSequence(keyPlay ? selectedMoment.row : original?.sequence,keyPlay);
    renderInsight(original?.insight,original?.options);
    updateNavigator();renderCoach(point,coach,role);
    const history=original?.history;
    $("history").hidden=!history;
    $("history-note").textContent=history || "";
    const details=$("analysis");
    details.hidden=!keyPlay && (!point || (!original?.sequence && $("evidence").hidden && $("insight").hidden &&
      !history && !advice.advanced));
    if (previousPoint!==point || !coach) {
      details.open=!coach;
      $("advanced").open=false;
    }
    previousPoint=point;
    details.classList.toggle("walk-standalone",keyPlay || !coach);
    $("advanced").hidden=true;$("advanced-notes").replaceChildren();
    if (!point) {alternatives=[];updateMapControls(null);}
    if (selectedMoment?.type==="professional") {
      const row=selectedMoment.row, same=row.choice===row.common;
      $("coaching-title").textContent=matchClock(row.t)+" · "+situationNames[row.scenario];
      $("coach-note").textContent=roleName(row.role)+". You "+moveNames[row.choice]+". In "+
        row.count+" of "+row.total+" similar professional plays, the player "+moveNames[row.common]+".";
      options.append(text("p",(same ? "Your choice matched the common pro play. " :
        "Your choice was different, which can still fit the play. ")+proChecks[row.common]));
      const play=text("button","Watch the decision");
      play.type="button";play.addEventListener("click",()=>{pause();seekTo(row.t);filmEnd=Math.min(row.t+2000,game.durationMs);start();onMaps();});
      options.append(play);
      return;
    }
    if (!selectedPoint && selectedMoment) {
      const {row,label}=selectedMoment;
      const who=players.get(row.playerId);
      $("coaching-title").textContent=[keyPlay ? playTime(row) : matchClock(row.t),label,who?.linked && who.name].filter(Boolean).join(" / ");
      $("coach-note").textContent=keyPlay ? "Select a step to jump to that moment in the recording." : "Recorded match event.";
      return;
    }
    if (!selectedPoint) {
      $("coaching-title").textContent="Decision review";
      $("coach-note").textContent=coaching.length ? "Select a marker or choose a moment to review a linked player’s decision." :
        !game.suggestions.length ? "No coaching points were identified from the available movement data." :
        "No coaching points match this player and the current filters.";
      return;
    }
    const name=players.get(point.playerId)?.name;
    $("coaching-title").textContent=coach?.title ?? [matchClock(point.t),name,role && roleName(role),advice.title]
      .filter(Boolean).join(" · ");
    const recorded=role===autoRole(point) && advice.decision!=="adapt" && point.recordedChoice;
    $("coach-note").textContent=coach?.why ?? [advice.detail!==advice.cue && advice.detail,recorded].filter(Boolean).join(" ");
    $("advanced").hidden=!advice.advanced;
    if (advice.advanced) $("advanced-notes").append(text("p",advice.advanced));
    const predictions=firstPosition && game.standardPitch===true ? forecastOptions(original,players.get(point.playerId)?.team) : [];
    const legacy=original?.forecast || original?.options?.length ? original.options ?? [] : advice.options ?? (advice.guide ? [{label:advice.guide.label,target:advice.guide,path:[],
      outcome:"A reference position for the next touch."}] : []);
    // The physical simulation supersedes the old touch illustration. If we
    // only know the free flight, keep any separate coaching route available.
    const ordered=predictions.length>1 ? predictions : [...predictions,...legacy];
    alternatives=ordered.filter(option=>option.path?.length>=2 || option.target?.p);
    updateMapControls(point);
    for (const option of ordered) {
      const motion=option.path?.length>=2;
      const card=document.createElement("article"),button=text("button",coach ?
        (motion ? "▶  " : "◎  ")+option.label : motion ? "Preview on maps" : "Show position on maps");
      button.type="button";button.dataset.alternative=option.label;
      button.setAttribute("aria-label",(motion ? "Preview " : "Show ")+option.label+" on both maps");
      button.setAttribute("aria-pressed",String(option.label===preview?.option.label));
      button.disabled=!(motion || option.target?.p);
      button.addEventListener("click",()=>{showAlternative(option);onMaps();});
      if (coach) card.append(button,text("p",option.outcome));
      else card.append(text("strong",option.label),text("p",option.outcome),button);
      options.append(card);
    }
    if (ordered.some(option=>option.path?.length>=2)) {
      const note=text("p",predictions.length
        ? "The simulation holds the recording at this decision. Choose Play recorded to see what really happened."
        : "Dashed paths are simulations. Other cars follow the recording.");
      note.className="caption";options.append(note);
    }
  }
  function chooseMoment(moment) {
    pause();clearPreview();selectedPoint=moment.type==="coach" ? moment.row : null;
    selectedMoment=moment.type==="coach" ? null : moment;
    jump.value=moment.key;review();seekTo(moment.row.t);
    if (alternatives[0]?.flight || (coachFor(selectedPoint) && alternatives.length))
      showAlternative(alternatives[0],true);
  }
  function timeline() {
    // Merge additional measured role examples into this same selector and
    // review, keeping the original markers when they cover the same play.
    const extra=[];
    for (const {playerId,groups} of game.roleAnalysis ?? []) for (const group of groups) {
      for (const clip of group.examples ?? []) {
        if (!clip.review?.coach || [...game.suggestions,...extra].some(p=>p.playerId===playerId &&
          Math.abs(p.t-clip.t)<4500)) continue;
        extra.push(roleMoment(clip,group,playerId));
        break;
      }
    }
    moments=[
      ...game.events.map((row,i)=>({row,type:"event",key:"e"+i,label:row.label})),
      ...[...game.suggestions,...extra].map((row,i)=>({row,t:row.t,type:"coach",key:"c"+i,label:row.title})),
      ...(game.sequences ?? []).filter(play=>players.get(play.playerId)?.linked && play.steps?.length)
        .map((play,i)=>({row:{...play,t:play.start},type:"play",key:"p"+i,label:play.title})),
    ].sort((a,b)=>a.row.t-b.row.t);
    jump.replaceChildren(new Option("Choose a moment",""));
    for (const point of moments) {
      const player=players.get(point.row.playerId);
      point.description=[matchClock(point.row.t),player?.linked && player.name,point.label].filter(Boolean).join(" · ");
    }
  }
  function marks() {
    if (!game) return;
    for (const [type,id] of [["event","events"],["coach","coach-marks"]]) {
      const lane=$(id);lane.replaceChildren();
      const bins=new Map(),slots=Math.max(1,Math.floor(lane.clientWidth/17));
      for (const point of type==="coach" ? coaching : moments.filter(m=>m.type===type)) {
        const fraction=game.durationMs ? point.row.t/game.durationMs : 0;
        const bin=Math.min(slots-1,Math.floor(fraction*slots));
        if (!bins.has(bin)) bins.set(bin,[]);bins.get(bin).push(point);
      }
      for (const cluster of bins.values()) {
        const first=cluster[0],button=document.createElement("button");
        button.type="button";button.style.left=(game.durationMs ? first.row.t/game.durationMs*100 : 0)+"%";
        button.title=cluster.map(p=>p.description).join("\n");
        button.setAttribute("aria-label",first.description+(cluster.length>1 ? " and "+(cluster.length-1)+" nearby. Click to cycle." : ""));
        button.addEventListener("click",()=>{
          const previous=cluster.findIndex(p=>p.key===jump.value);
          chooseMoment(cluster[(previous+1)%cluster.length]);
        });
        lane.append(button);
      }
    }
  }
  // Only the layout changes. Keep the playhead, preview, selection and camera
  // intact so a paused touch can be inspected from either angle.
  const mapViews=$("fields").querySelectorAll("[data-map-view]");
  for (const button of mapViews) button.addEventListener("click",()=>{
    const mode=button.dataset.mapView;
    for (const option of mapViews) option.setAttribute("aria-pressed",String(option===button));
    $("fields").classList.toggle("walk-enlarged",mode!=="both");
    top.parentElement.hidden=mode==="3d";
    orbit.parentElement.hidden=$("camera").hidden=$("camera-hint").hidden=mode==="top";
    draw();
  });
  function setCameraMode(mode) {
    cameraMode=mode;
    $("orbit").setAttribute("aria-pressed",String(mode==="orbit"));
    $("pan").setAttribute("aria-pressed",String(mode==="pan"));
  }
  function moveCamera(dx,dy) {
    if (cameraMode==="orbit") rotateCamera(camera,dx,dy);
    else panCamera(camera,dx/orbit.clientWidth,dy/orbit.clientHeight);
    draw();
  }
  $("orbit").addEventListener("click",()=>setCameraMode("orbit"));
  $("pan").addEventListener("click",()=>setCameraMode("pan"));
  function zoom(factor) {zoomCamera(camera,factor);draw();}
  $("zoom-in").addEventListener("click",()=>zoom(1.15));
  $("zoom-out").addEventListener("click",()=>zoom(1/1.15));
  $("reset-camera").addEventListener("click",()=>{camera=defaultCamera();setCameraMode("orbit");draw();});
  orbit.addEventListener("pointerdown",event=>{
    if (!event.isPrimary || event.button!==0) return;
    orbit.setPointerCapture(event.pointerId);drag={x:event.clientX,y:event.clientY};
  });
  orbit.addEventListener("pointermove",event=>{
    if (!drag || !orbit.hasPointerCapture(event.pointerId)) return;
    moveCamera(event.clientX-drag.x,event.clientY-drag.y);drag={x:event.clientX,y:event.clientY};
  });
  orbit.addEventListener("lostpointercapture",()=>{drag=null;});
  orbit.addEventListener("keydown",event=>{
    const arrows={ArrowLeft:[-18,0],ArrowRight:[18,0],ArrowUp:[0,-18],ArrowDown:[0,18]};
    if (arrows[event.key]) {event.preventDefault();moveCamera(...arrows[event.key]);}
    else if (["+","=","-"].includes(event.key)) {event.preventDefault();zoom(event.key==="-" ? 1/1.15 : 1.15);}
  });
  function scrub(value) {
    clearPreview();selectedPoint=null;selectedMoment=null;jump.value="";review();seekTo(value);
  }
  seek.addEventListener("input",()=>scrub(Number(seek.value)));
  seek.addEventListener("keydown",event=>{
    const offsets={ArrowLeft:-1000,ArrowDown:-1000,ArrowRight:1000,ArrowUp:1000,PageDown:-10000,PageUp:10000};
    if (event.key in offsets) {event.preventDefault();scrub(t+offsets[event.key]);}
  });
  $("first").addEventListener("click",()=>{if (firstPosition) scrub(firstPosition.t);});
  $("play").addEventListener("click",()=>playing ? pause() : start());
  $("original").addEventListener("click",()=>{
    if (!preview) return;
    const at=preview.point.t;
    pause();clearPreview();seekTo(at);start();
  });
  jump.addEventListener("change",()=>{
    const moment=moments.find(m=>m.key===jump.value);
    if (moment) chooseMoment(moment);else scrub(t);
  });
  const viewer=$("viewer");
  const resize=new ResizeObserver(entries=>{
    if (!active || !game) return;
    for (const {target,contentRect} of entries) {
      // Let a taller viewer scroll far enough to reach the playback controls
      // before pinning it beside the coaching notes.
      if (target===viewer) viewer.style.setProperty("--viewer-height",contentRect.height+"px");
      if (target===seek) marks();
    }
    if (entries.some(({target})=>target===top || target===orbit)) draw();
  });
  for (const element of [top,orbit,seek,viewer]) resize.observe(element);
  document.addEventListener("visibilitychange",()=>{if (document.hidden) pause();});

  function clearDetail() {
    pause();game=null;players.clear();moments=[];coaching=[];selectedPoint=null;selectedMoment=null;preview=null;drag=null;firstPosition=null;
    playLabel();configureFlight();livePoint=null;readStops=[];$("read").hidden=true;$("read-detail").open=false;
    $("notebook").classList.remove("walk-shared-read");
    filmEnd=null;currentPlay=null;currentStep=null;related=null;previousPoint=null;alternatives=[];
    $("coach-report").open=false;
    $("game").hidden=true;$("clock").textContent="";$("gap").textContent="";
  }
  function status(message,onRetry=null) {
    $("status").textContent=message;retry=onRetry;$("retry").hidden=!retry;
  }
  function errorMessage(error,fallback) {
    if ([401,403].includes(error?.status) || error?.message?.includes("fresh analytics link"))
      return "Your analytics session ended. Open a fresh server analytics link.";
    if (error?.status===404 || error?.message==="This recording is no longer available.") return "This recording is no longer available.";
    return fallback;
  }
  async function chooseMatch(id) {
    detailRequest?.abort();clearDetail();matchId=id;
    if (!id) return;
    const req=new AbortController();detailRequest=req;status("Loading match positions and events…");
    try {
      const detail=await loadMatch(guild,id,req.signal);
      if (req.signal.aborted) return;
      game=detail;players=new Map(game.players.map(player=>[player.id,player]));t=0;
      readStops=[...game.events.filter(e=>/touch|shot|goal|kickoff|demo|countdown|pause|respawn|round start|play resumed/i.test(e.label)),
        ...(game.touchQuality??[]).flatMap(row=>row.touches??[])].sort((a,b)=>a.t-b.t);
      firstPosition=game.frames.find(f=>f.cars.length || f.ball);
      configureFormat();
      camera=defaultCamera();setCameraMode("orbit");
      $("game").hidden=false;$("fields").hidden=!firstPosition;
      $("studio").classList.toggle("walk-sparse",!firstPosition);
      $("legend").hidden=!firstPosition;
      $("replay-help").hidden=!!firstPosition || game.source!=="live";
      $("replay-help").open=false;
      $("filters").hidden=!firstPosition;
      const coverage=[];
      const maxCars=game.frames.reduce((max,f)=>Math.max(max,f.cars.length),0);
      if (firstPosition && maxCars===1) coverage.push("This recording tracks one car at a time.");
      if (firstPosition && !game.frames.some(f=>f.ball)) coverage.push("Ball positions are unavailable for this recording.");
      if (firstPosition && game.standardPitch===false) coverage.push("Reference pitch with available recorded pad locations.");
      if (firstPosition && game.sampleMs>1000) coverage.push("Positions are sampled every "+(game.sampleMs/1000)+" seconds.");
      if (game.frames.some(f=>f.ball?.[2]===null || f.cars.some(c=>c.p[2]===null)))
        coverage.push("Markers with unrecorded height appear at field level.");
      $("coverage").textContent=coverage.join(" ");
      legend();timeline();
      const playable=game.durationMs>0 && (firstPosition || moments.length);
      seek.max=String(game.durationMs);seek.disabled=!playable;$("play").disabled=!playable;
      $("playback").classList.toggle("events-only",!firstPosition);
      $("playback").classList.toggle("player-only",!firstPosition && !moments.length);
      selectReviewPlayer();review();draw();
      if (coaching[0]?.row.coach) chooseMoment(coaching[0]);
      status("");
    } catch (error) {
      if (!req.signal.aborted) {
        clearDetail();status(errorMessage(error,"Match data is unavailable. Try again when Norm is online."),()=>chooseMatch(id));
      }
    } finally {if (detailRequest===req) detailRequest=null;}
  }
  function usePage(page,requested,id,append=false) {
    filters=requested;
    if (!append) {choices=[];picker.replaceChildren();}
    const seen=new Set(choices.map(m=>m.id));
    let group;
    for (const match of page.matches) if (!seen.has(match.id)) {
      choices.push(match);seen.add(match.id);
      const day=dayLabel(match.startedAt);
      if (group?.label!==day) {
        group=document.createElement("optgroup");group.label=day;picker.append(group);
      }
      group.append(new Option(titleFor(match),match.id));
    }
    finder.show(page,filters);
    nextCursor=page.nextCursor;loaded=true;
    $("more").hidden=Number.isInteger(page.total) || !nextCursor;picker.disabled=!choices.length;
    if (!choices.length) {
      matchId=null;clearDetail();
      return status(Object.values(filters).some(Boolean) ? "No recordings match this selection. Use Find a match to search again." :
        "No indexed matches are available in this server yet.");
    }
    if (append) return status(page.matches.length+" earlier matches loaded.");
    picker.value=id && seen.has(id) ? id : choices[0].id;
    return chooseMatch(picker.value);
  }
  async function catalog(append=false) {
    pageRequest?.abort();
    const req=new AbortController();pageRequest=req;
    const cursor=append ? nextCursor : null;
    $("more").disabled=true;
    if (append) status("Loading earlier matches…"); else status("Loading server recordings…");
    try {
      const page=await loadPage(guild,cursor,req.signal,filters);
      if (req.signal.aborted) return;
      usePage(page,filters,matchId,append);
    } catch (error) {
      if (error.message==="Update the Norm bot to search match history." && !req.signal.aborted) {
        filters={};return catalog();
      }
      if (!req.signal.aborted) status(errorMessage(error,"The list of recordings is unavailable. Try again when Norm is online."),()=>catalog(append));
    } finally {if (pageRequest===req) {pageRequest=null;$("more").disabled=false;}}
  }
  picker.addEventListener("change",()=>chooseMatch(picker.value));
  $("more").addEventListener("click",()=>catalog(true));
  $("retry").addEventListener("click",()=>retry?.());
  function hide() {
    active=false;finder.close();pause();pageRequest?.abort();detailRequest?.abort();
    pageRequest=null;detailRequest=null;$("more").disabled=false;
  }
  return {
    open(server,stamp,name,roster,requested) {
      preferredName=name;profiles=roster;
      if (guild!==server || version!==stamp || requested) {
        hide();clearDetail();if (guild!==server) {matchId=null;practiceLog=null;}
        if (requested || guild!==server || (filters.playerId && !roster.some(p=>p.id===filters.playerId))) {
          filters=requested ?? {};matchId=null;
        }
        finder.setup(server,roster);
        guild=server;version=stamp;loaded=false;choices=[];nextCursor=null;
        picker.replaceChildren();picker.disabled=true;$("more").hidden=true;
      }
      if (active) return;
      active=true;
      if (!loaded) catalog();
      else if (matchId && !game) chooseMatch(matchId);
      else if (game) {status("");draw();marks();}
    },
    current(server,stamp) {
      if (server===guild && stamp===version && game)
        return {game,playerId:$("report-player").value};
    },
    showPro,
    hide,
  };
}
