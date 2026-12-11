import {defaultCamera,observedFrame,paintField,panCamera,rotateCamera,zoomCamera} from "./walkthrough-field.mjs";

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
function titleFor(match) {
  const source={both:"Live + replay",replay:"Replay",live:"Live",series:"Series"}[match.source] ?? match.source;
  return [recordingDate(match.startedAt),match.recorder,source,match.durationMs>0 && matchClock(match.durationMs)].filter(Boolean).join(" · ");
}

export function walkthroughView({loadPage,loadMatch}) {
  const top=$("top"),orbit=$("3d"),picker=$("match"),seek=$("seek"),jump=$("moment");
  let active=false,guild,version,pageRequest,detailRequest,nextCursor,loaded=false,matchId,game,players=new Map();
  let choices=[],moments=[],selectedPoint=null,selectedMoment=null,preview=null,retry=null,firstPosition=null;
  let t=0,playing=false,lastTick=null,animation=0,camera=defaultCamera(),cameraMode="orbit",drag=null;

  function pause() {
    playing=false;lastTick=null;cancelAnimationFrame(animation);$("play").textContent="Play";
  }
  function draw() {
    if (!game || !active) return;
    const frame=observedFrame(game.frames,t,players,game.sampleMs);
    const covered=frame?.cars?.length || frame?.ball;
    let gap="";
    if (!firstPosition) {
      gap=game.source==="live"
        ? "Norm has only the live recording for this match. Its samples didn’t track car or ball movement. On the recorder’s PC, open Profile → Match History in Rocket League and save the replay if it is still available. With Import new saved replays enabled, the companion can pick it up automatically. You can also use More options → Saved replays → Choose replay files."
        : "This recording has no tracked car or ball positions for the maps.";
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
    showLiveRole();
    if (firstPosition) {
      paintField(top,null,game,players,frame,t,preview);
      paintField(orbit,camera,game,players,frame,t,preview);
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
    const end=preview?.option.path.at(-1)?.t ?? game.durationMs;
    const from=t;
    if (lastTick!==null) t=Math.min(end,t+(now-lastTick)*Number($("speed").value));
    const point=latest(game.suggestions,t);
    if (!preview && point && point.t>=from && point!==selectedPoint) {selectedPoint=point;selectedMoment=null;review();}
    lastTick=now;draw();
    if (t>=end) pause(); else animation=requestAnimationFrame(tick);
  }
  function start() {
    if (!active || !game || !game.durationMs) return;
    if (playing) pause();
    if (preview && !preview.option.path.length) clearPreview();
    if (preview && t>=preview.option.path.at(-1).t) t=preview.option.path[0].t;
    else if (t>=game.durationMs) t=0;
    playing=true;lastTick=null;$("play").textContent="Pause";
    draw();animation=requestAnimationFrame(tick);
  }
  function seekTo(ms) {
    if (!game) return;
    t=Math.max(0,Math.min(game.durationMs,ms));lastTick=null;draw();
  }
  function legend() {
    const container=$("legend");container.replaceChildren();
    const entries=[["blue","Blue team"],["orange","Orange team"],["ball","Ball"]];
    if (game.pads.length) entries.push(["pad","Boost pad"]);
    if (preview?.option.path.length) entries.push(["projected","Projected player and ball"]);
    if (preview?.option.target) entries.push(["target",preview.option.target.label]);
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
    if (!preview) return;
    preview=null;legend();review();
  }
  let practiceLog=null,preferredName;
  const roleNames={first:"First player",support:"Second / support",last:"Last defender",solo:"Solo"};
  const corrections=new Map();
  const roleName=role=>role==="last" && game?.teamSize===3 ? "Third / last defender" :
    roleNames[role] ?? "Role unclear";
  const roleData=id=>(game?.roles ?? []).find(row=>row.playerId===id);
  const roleKey=point=>JSON.stringify([guild,game.id,point.playerId,point.t]);
  function autoRole(point) {
    const span=latest(roleData(point.playerId)?.spans ?? [],point.t);
    return span && point.t<span.end ? span.role : point.context?.role;
  }
  function effectiveRole(point) { return corrections.get(roleKey(point)) ?? autoRole(point); }
  function showLiveRole() {
    const role=latest(roleData($("report-player").value)?.spans ?? [],t);
    const label=role && t<role.end ? roleName(role.role) : "Role unclear";
    if ($("role-now").textContent!==label) $("role-now").textContent=label;
  }
  function openRoleMoment(point) {
    const moment=moments.find(m=>m.type==="coach" && m.row===point);
    if (!moment) return;
    chooseMoment(moment);
    $("decision-panel").scrollIntoView({block:"start"});
    $("role-choice").focus({preventScroll:true});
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
  function measuredScenarios(details,id,role) {
    const groups=(game.roleAnalysis ?? []).find(row=>row.playerId===id)?.groups?.filter(g=>g.role===role) ?? [];
    if (!groups.length) {
      details.append(text("p","No continuous, classifiable opportunities detected for this role."));
      return;
    }
    details.append(text("p","The next result is what the replay recorded, not proof that your choice caused it."));
    for (const group of groups) {
      const block=document.createElement("section");block.className="walk-role-scenario";
      block.append(text("h5",(scenarioNames[group.scenario] ?? "Observed situation")+" / "+
        group.opportunities+" "+(group.opportunities===1 ? "opportunity" : "opportunities")));
      const choices=document.createElement("ul");
      for (const [choice,count] of Object.entries(group.choices).sort((a,b)=>b[1]-a[1])) {
        const next=Object.entries(group.afterChoice?.[choice] ?? {}).map(([key,n])=>(outcomeNames[key] ?? key)+": "+n);
        const pattern=count>=3 && choice!=="unclear" ? " (repeated this match)" : "";
        choices.append(text("li",(choiceNames[choice] ?? choice)+": "+count+" of "+group.opportunities+pattern+
          (next.length ? ". Next: "+next.join("; ") : "")));
      }
      block.append(choices);
      for (const clip of group.examples ?? []) {
        const button=text("button",matchClock(clip.t)+" / "+(choiceNames[clip.choice] ?? clip.choice));
        button.type="button";
        button.addEventListener("click",()=>{
          const recorded=(choiceNames[clip.choice] ?? clip.choice)+"; then "+
            (outcomeNames[clip.outcome] ?? clip.outcome).toLowerCase()+
            (clip.outcomeMs>0 ? " within "+(clip.outcomeMs/1000).toFixed(1)+" s." : ".");
          const point={t:clip.t,playerId:id,title:scenarioNames[group.scenario] ?? "Observed situation",
            context:{role},recordedChoice:recorded,roleWorkup:clip.roleWorkup,options:[]};
          chooseMoment({row:point,type:"coach",key:""});
          $("decision-panel").scrollIntoView({block:"start"});
          $("role-choice").focus({preventScroll:true});
        });
        block.append(button);
      }
      details.append(block);
    }
  }
  function renderRoleWorkups(id) {
    const panel=$("role-workups"),row=roleData(id);
    panel.replaceChildren(text("h4","Role and rotation review"));
    if (!row?.spans.length) {
      panel.append(text("p","Not enough continuous teammate and ball positions to measure rotations."));
    } else {
      const measure=row.rotations.map(r=>r.settleMs).sort((a,b)=>a-b);
      const timing=measure.length ? " Middle handoff: "+(measure[Math.floor(measure.length/2)]/1000).toFixed(1)+" s." : "";
      panel.append(text("p",row.rotations.length+" observed role changes."+timing+
        " Timing is between clear role observations, not a reaction-time grade."));
      if (row.rotations.length) {
        const details=document.createElement("details");
        details.append(text("summary","Review rotation handoffs"));
        const list=document.createElement("ul");
        for (const change of row.rotations) {
          const li=document.createElement("li"),button=text("button",matchClock(change.t)+" / "+
            roleName(change.from)+" to "+roleName(change.role)+" ("+(change.settleMs/1000).toFixed(1)+" s)");
          button.type="button";
          button.addEventListener("click",()=>{pause();scrub(change.t);$("fields").scrollIntoView({block:"start"});});
          li.append(button);list.append(li);
        }
        details.append(list);panel.append(details);
      }
    }
    for (const role of ["first","support","last"]) {
      const details=document.createElement("details");
      details.append(text("summary",roleName(role)+" workup"));
      const ms=(row?.spans ?? []).filter(s=>s.role===role)
        .reduce((sum,s)=>sum+Math.max(0,Math.min(s.end,game.durationMs)-s.t),0);
      const decisions=game.suggestions.filter(point=>point.playerId===id &&
        effectiveRole(point)===role && point.roleWorkup?.[role]);
      details.append(text("p",Math.round(ms/1000)+" s of clearly detected role time; "+
        decisions.length+" reviewed decisions. Corrections change the review, not the measured time."));
      measuredScenarios(details,id,role);
      if (decisions.length) details.append(text("h5","Additional coached moments"));
      for (const point of decisions) {
        const tip=point.roleWorkup[role], item=document.createElement("article");
        const button=text("button","Review at "+matchClock(point.t));
        button.type="button";button.addEventListener("click",()=>openRoleMoment(point));
        item.append(text("strong",tip.title),text("p",tip.cue),text("p",tip.compare),button);details.append(item);
      }
      panel.append(details);
    }
  }
  function renderRoleEditor(point) {
    const panel=$("role-edit"),select=$("role-choice"),out=$("role-tip");
    panel.hidden=!point;out.replaceChildren();
    if (!point) return;
    const automatic=autoRole(point),role=effectiveRole(point),tip=point.roleWorkup?.[role];
    select.options[0].textContent="Use detected role ("+roleName(automatic)+")";
    select.options[3].textContent=roleName("last");
    select.value=corrections.get(roleKey(point)) ?? "";
    if (tip) out.append(text("strong",tip.title),text("p",tip.cue),text("p",tip.compare));
    else out.append(text("p","Not enough evidence for role-specific advice at this moment."));
  }
  $("role-choice").addEventListener("change",()=>{
    if (!selectedPoint || !game) return;
    const key=roleKey(selectedPoint),value=$("role-choice").value;
    if (["first","support","last"].includes(value)) corrections.set(key,value);
    else corrections.delete(key);
    pause();clearPreview();review();
    renderRoleWorkups($("report-player").value);
    renderReportTactics($("report-player").value);
  });
  const skills={aerial:"air",jump:"air",demolition:"resources",boostSteal:"resources",
    rotate:"rotation",cover:"rotation",backPost:"rotation",support:"support",challenge:"ground"};

  function renderReportTactics(playerId) {
    const role=$("report-role").value,skill=$("report-skill").value;
    const filtered=!!(role || skill);
    const list=moments.filter(({row,type,label})=>{
      if (type==="touch") return !role && (!skill || skill==="touches") && (!playerId || row.playerId===playerId);
      if (type==="event") return !role && (!skill || skill==="events") &&
        (!filtered || !playerId || row.playerId===playerId || !row.playerId || /goal|kickoff/i.test(label));
      if ((playerId && row.playerId!==playerId) || skill==="events" || skill==="touches") return false;
      if (role && (effectiveRole(row) ?? "unknown")!==role) return false;
      return !skill || [row.tactic,...(row.options ?? []).map(o=>o.tactic)].some(t=>skills[t]===skill);
    });
    const previous=jump.value;
    jump.replaceChildren(new Option(list.length ? "Choose a moment" : "No matching moments",""));
    for (const moment of list) {
      const {row,type}=moment;
      const pointTitle=type==="coach" && !row.options?.length
        ? row.roleWorkup?.[effectiveRole(row)]?.title ?? moment.label : moment.label;
      const who=players.get(row.playerId);
      const prefix=type==="coach" ? "Coach: " : type==="touch" ? "Touch: " : "";
      jump.add(new Option([matchClock(row.t),prefix+pointTitle,who?.linked && who.name].filter(Boolean).join(" / "),moment.key));
    }
    if (list.some(moment=>moment.key===previous)) jump.value=previous;
    jump.disabled=!list.length;
    $("report-tactics").textContent=list.length+" "+(list.length===1 ? "moment" : "moments")+
      (filtered ? " match these filters." : " in the selector.");
  }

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
      ? count+" of 5 matches you selected in this tab. Stepped out in "+challenged+" of "+classified+
        " clear situations. Only count recordings of the same player."
      : "After trying the focus, open another replay, select the same player, and count the match. The check stays in this tab.";
  }

  function renderLastBack() {
    const playerId=$("report-player").value;
    const row=(game.lastBack ?? []).find(item=>item.playerId===playerId);
    renderReportTactics(playerId);renderRoleWorkups(playerId);showLiveRole();
    const examples=$("report-examples");examples.replaceChildren();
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
      row.challenge+" stepped out, "+row.shadow+" stayed goal-side, "+row.unclear+" unclear."+
      (row.opportunities<3 ? " Too few to call it a pattern." : "");
    for (const e of row.examples) {
      const card=document.createElement("article"),button=text("button","Show play at "+matchClock(e.t));
      button.type="button";
      const label=e.decision==="challenge" ? "Stepped out without cover" : "Stayed goal-side";
      button.setAttribute("aria-label",label+": show play at "+matchClock(e.t));
      button.addEventListener("click",()=>{
        const tip={title:label,cue:e.cue,compare:[e.alternative,e.tradeoff].filter(Boolean).join(" "),guide:e.guide};
        chooseMoment({key:"",type:"coach",row:{
          t:e.t,playerId,title:label,context:{role:"last"},roleWorkup:{last:tip},recordedChoice:e.cue,options:[],
        }});
        if (e.guide) showAlternative(alternatives.at(-1));
        $("fields").scrollIntoView({block:"start"});
        $("play").focus({preventScroll:true});
      });
      card.append(text("strong",label),text("p",e.cue),
        text("p",e.alternative),text("p",e.tradeoff),button);
      examples.append(card);
    }
    practiceProgress(row);
  }

  function lastBackPlayers() {
    const rows=(game.lastBack ?? []).filter(row=>players.get(row.playerId)?.linked);
    const select=$("report-player");
    const linked=game.players.filter(p=>p.linked);
    $("coach-report").hidden=!linked.length;
    select.replaceChildren();
    for (const player of linked) select.add(new Option(player.name,player.id));
    select.disabled=!linked.length;
    const preferred=linked.filter(p=>p.name===(practiceLog?.name ?? preferredName));
    if (preferred?.length===1) select.value=preferred[0].id;
    else if (rows.length) select.value=(rows.find(row=>row.opportunities) ?? rows[0]).playerId;
    $("report-role").value="";
    $("report-skill").value="";
    $("last-back").open=false;
    renderLastBack();
  }
  $("report-player").addEventListener("change",renderLastBack);
  for (const key of ["report-role","report-skill"]) $(key).addEventListener("change",()=>{
    if (game) renderReportTactics($("report-player").value);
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
  function selectedTouchReport() {
    return game?.touchQuality?.find(row=>row.playerId===$("touch-player").value);
  }
  function touchReport() {
    const row=selectedTouchReport();
    if (!row) return;
    $("touch-average").textContent=row.average===null ? "No grade" : row.average+" / 100";
    $("touch-count").textContent=row.scored+" of "+row.observed+" recorded "+(row.observed===1 ? "touch" : "touches")+" graded";
    const select=$("touch");
    select.replaceChildren();
    for (const [i,touch] of row.touches.entries()) {
      const score=touch.score===null ? "Ungraded" : touch.score+" / 100";
      select.add(new Option(matchClock(touch.t)+" · "+score,String(i)));
    }
    $("touch-controls").hidden=!row.touches.length;
    $("touch-reason").textContent=row.touches[0]?.detail ?? (row.observed
      ? "These touches were counted together. The recording lacks separate timestamps for review."
      : "This recording has no touches attributed to this player.");
  }
  function touchPlayers() {
    const rows=(game.touchQuality ?? []).filter(row=>players.get(row.playerId)?.linked);
    $("quality").hidden=!rows.length;
    const select=$("touch-player");
    select.replaceChildren();
    for (const row of rows) select.add(new Option(players.get(row.playerId).name,row.playerId));
    if (rows.length) {
      select.value=(rows.find(row=>row.scored) ?? rows.find(row=>row.observed) ?? rows[0]).playerId;
      touchReport();
    }
  }
  $("touch-player").addEventListener("change",touchReport);
  $("touch").addEventListener("change",()=>{
    const touch=selectedTouchReport()?.touches[$("touch").selectedIndex];
    $("touch-reason").textContent=touch?.detail ?? "";
  });
  $("touch-seek").addEventListener("click",()=>{
    const touch=selectedTouchReport()?.touches[$("touch").selectedIndex];
    if (!touch) return;
    pause();scrub(touch.t);seek.focus({preventScroll:true});
    (firstPosition ? $("fields") : seek).scrollIntoView({block:"start"});
  });
  let alternatives=[];
  function updateMapControls(point,tip) {
    const button=$("map-preview"),select=$("preview-option"),picker=$("preview-pick"),advice=$("map-advice");
    const prior=alternatives[Number(select.value)];
    select.replaceChildren();
    alternatives.forEach((option,index)=>select.add(new Option(option.label,String(index))));
    const current=alternatives.findIndex(option=>option.label===(preview?.option.label ?? prior?.label));
    select.selectedIndex=Math.max(0,current);
    picker.hidden=alternatives.length<2;
    select.disabled=alternatives.length<2;
    button.hidden=!alternatives.length;
    button.setAttribute("aria-pressed",String(!!preview));
    const chosen=alternatives[select.selectedIndex];
    button.textContent=chosen?.path?.length>=2 ? (preview ? "Replay alternative" : "Play alternative") : "Show position";
    $("original").hidden=!preview;
    advice.textContent=point ? (tip?.title ?? point.title) : "";
    advice.hidden=!advice.textContent;
  }
  function showAlternative(option) {
    if (!selectedPoint || !option) return;
    pause();preview={point:selectedPoint,option};
    t=option.path[0]?.t ?? selectedPoint.t;
    legend();
    const tip=selectedPoint.roleWorkup?.[effectiveRole(selectedPoint)];
    updateMapControls(selectedPoint,tip);
    for (const button of $("options").querySelectorAll("button")) {
      button.setAttribute("aria-pressed",String(button.dataset.alternative===option.label));
    }
    if (option.path.length>=2) start();
    else draw();
  }
  $("map-preview").addEventListener("click",()=>showAlternative(alternatives[$("preview-option").selectedIndex]));
  $("preview-option").addEventListener("change",()=>{
    const option=alternatives[$("preview-option").selectedIndex];
    if (preview) showAlternative(option);
    else $("map-preview").textContent=option?.path?.length>=2 ? "Play alternative" : "Show position";
  });
  function review() {
    const options=$("options");options.replaceChildren();
    const point=selectedPoint,role=point && effectiveRole(point),tip=point?.roleWorkup?.[role];
    renderRoleEditor(point);
    if (!point) {alternatives=[];updateMapControls(null,null);}
    if (!selectedPoint && selectedMoment) {
      const {row,label,type}=selectedMoment;
      const who=players.get(row.playerId);
      $("coaching-title").textContent=[matchClock(row.t),label,who?.linked && who.name].filter(Boolean).join(" / ");
      $("coach-note").textContent=type==="touch" ? (row.detail ?? "Recorded touch.") : "Recorded match event.";
      return;
    }
    if (!selectedPoint) {
      $("coaching-title").textContent="Decision review";
      $("coach-note").textContent=game.suggestions.length ? "Select a marker or choose a moment to review a linked player’s decision." :
        "No coaching points were identified from the available movement data.";
      return;
    }
    const name=players.get(point.playerId)?.name;
    const corrected=corrections.has(roleKey(point));
    const title=(!point.options.length || corrected) && tip ? tip.title : point.title;
    $("coaching-title").textContent=[matchClock(point.t),name,title].filter(Boolean).join(" · ");
    $("coach-note").textContent=[!corrected && point.options.length ? point.detail : null,
      point.recordedChoice].filter(Boolean).join(" ");
    const priorities={
      first:["challenge","aerial","demolition"],support:["support","rotate","boostSteal"],
      last:["cover","backPost","jump","rotate"],
    }[effectiveRole(point)] ?? [];
    const order=option=>priorities.indexOf(option.tactic) < 0 ? 99 : priorities.indexOf(option.tactic);
    const ordered=corrected ? [...point.options].sort((a,b)=>order(a)-order(b)) : [...point.options];
    if (tip?.guide) ordered.push({label:tip.guide.label,target:tip.guide,path:[],
      outcome:"A position reference for the next touch, not a simulated drive path."});
    alternatives=ordered.filter(option=>option.path?.length>=2 || option.target?.p);
    updateMapControls(point,tip);
    for (const option of ordered) {
      const motion=option.path?.length>=2;
      const card=document.createElement("article"),button=text("button",motion ? "Preview on maps" : "Show position on maps");
      button.type="button";button.dataset.alternative=option.label;
      button.setAttribute("aria-label",(motion ? "Preview " : "Show ")+option.label+" on both maps");
      button.setAttribute("aria-pressed",String(option.label===preview?.option.label));
      button.disabled=!(motion || option.target?.p);
      button.addEventListener("click",()=>showAlternative(option));
      card.append(text("strong",option.label),text("p",option.outcome),button);options.append(card);
    }
    if (ordered.some(option=>option.path?.length>=2)) {
      const note=text("p","Preview paths show one possible outcome. Other cars follow the recording.");
      note.className="caption";options.append(note);
    } else if (!ordered.length) {
      const note=text("p","No map preview for this moment. There is not enough evidence for a specific route.");
      note.className="caption";options.append(note);
    }
  }
  function chooseMoment(moment) {
    pause();clearPreview();selectedPoint=moment.type==="coach" ? moment.row : null;
    selectedMoment=moment.type==="coach" ? null : moment;
    jump.value=moment.key;review();seekTo(moment.row.t);
  }
  function timeline() {
    moments=[
      ...game.events.map((row,i)=>({row,type:"event",key:"e"+i,label:row.label})),
      ...game.suggestions.map((row,i)=>({row,type:"coach",key:"c"+i,label:row.title})),
      ...(game.touchQuality ?? []).filter(entry=>players.get(entry.playerId)?.linked)
        .flatMap((entry,i)=>entry.touches.filter(row=>row.score!=null).map((row,j)=>({
          row:{...row,playerId:entry.playerId},type:"touch",key:"t"+i+"/"+j,label:"Recorded touch",
        }))),
    ].sort((a,b)=>a.row.t-b.row.t);
    jump.replaceChildren(new Option("Choose a moment",""));
    for (const point of moments) {
      const player=players.get(point.row.playerId);
      point.description=[matchClock(point.row.t),player?.linked && player.name,point.label].filter(Boolean).join(" · ");
    }
    renderReportTactics($("report-player").value);marks();
  }
  function marks() {
    if (!game) return;
    for (const [type,id] of [["event","events"],["coach","coach-marks"]]) {
      const lane=$(id);lane.replaceChildren();
      const bins=new Map(),slots=Math.max(1,Math.floor(lane.clientWidth/17));
      for (const point of moments.filter(m=>m.type===type)) {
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
    else if (["+","=","-"].includes(event.key)) {event.preventDefault();zoomCamera(camera,event.key==="-" ? 1/1.15 : 1.15);draw();}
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
  $("original").addEventListener("click",()=>{pause();clearPreview();seekTo(selectedPoint.t);start();});
  jump.addEventListener("change",()=>{const moment=moments.find(m=>m.key===jump.value);if (moment) chooseMoment(moment);});
  new ResizeObserver(()=>{if (active && game) {draw();marks();}}).observe(top);
  document.addEventListener("visibilitychange",()=>{if (document.hidden) pause();});

  function clearDetail() {
    pause();game=null;players.clear();moments=[];selectedPoint=null;selectedMoment=null;preview=null;drag=null;firstPosition=null;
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
      camera=defaultCamera();setCameraMode("orbit");
      firstPosition=game.frames.find(f=>f.cars.length || f.ball);
      $("game").hidden=false;$("fields").hidden=!firstPosition;
      $("legend").hidden=!firstPosition;
      const coverage=[];
      const maxCars=game.frames.reduce((max,f)=>Math.max(max,f.cars.length),0);
      if (firstPosition && maxCars===1) coverage.push("This recording tracks one car at a time.");
      if (firstPosition && !game.frames.some(f=>f.ball)) coverage.push("Ball positions are unavailable for this recording.");
      if (firstPosition && game.standardPitch===false) coverage.push("Reference pitch with available recorded pad locations.");
      if (firstPosition && game.sampleMs>1000) coverage.push("Positions are sampled every "+(game.sampleMs/1000)+" seconds.");
      if (game.frames.some(f=>f.ball?.[2]===null || f.cars.some(c=>c.p[2]===null)))
        coverage.push("Markers with unrecorded height appear at field level.");
      $("coverage").textContent=coverage.join(" ");
      const playable=game.durationMs>0 && (firstPosition || game.events.length || game.touchQuality?.some(row=>row.observed));
      seek.max=String(game.durationMs);seek.disabled=!playable;$("play").disabled=!playable;
      legend();timeline();review();touchPlayers();lastBackPlayers();draw();
      status("");
    } catch (error) {
      if (!req.signal.aborted) {
        clearDetail();status(errorMessage(error,"Match data is unavailable. Try again when Norm is online."),()=>chooseMatch(id));
      }
    } finally {if (detailRequest===req) detailRequest=null;}
  }
  async function catalog(append=false) {
    pageRequest?.abort();
    const req=new AbortController();pageRequest=req;
    const cursor=append ? nextCursor : null;
    $("more").disabled=true;
    if (append) status("Loading earlier matches…"); else status("Loading server recordings…");
    try {
      const page=await loadPage(guild,cursor,req.signal);
      if (req.signal.aborted) return;
      const seen=new Set(choices.map(m=>m.id));
      for (const match of page.matches) if (!seen.has(match.id)) {
        choices.push(match);seen.add(match.id);picker.add(new Option(titleFor(match),match.id));
      }
      nextCursor=page.nextCursor;loaded=true;
      $("more").hidden=!nextCursor;picker.disabled=!choices.length;
      if (!choices.length) {matchId=null;return status("No indexed matches are available in this server yet.");}
      if (!append) {picker.value=matchId && seen.has(matchId) ? matchId : choices[0].id;await chooseMatch(picker.value);}
      else status(page.matches.length+" earlier matches loaded.");
    } catch (error) {
      if (!req.signal.aborted) status(errorMessage(error,"The list of recordings is unavailable. Try again when Norm is online."),()=>catalog(append));
    } finally {if (pageRequest===req) {pageRequest=null;$("more").disabled=false;}}
  }
  picker.addEventListener("change",()=>chooseMatch(picker.value));
  $("more").addEventListener("click",()=>catalog(true));
  $("retry").addEventListener("click",()=>retry?.());
  function hide() {
    active=false;pause();pageRequest?.abort();detailRequest?.abort();
    pageRequest=null;detailRequest=null;$("more").disabled=false;
  }
  return {
    open(server,stamp,name) {
      preferredName=name;
      if (guild!==server || version!==stamp) {
        hide();clearDetail();if (guild!==server) {matchId=null;practiceLog=null;}
        guild=server;version=stamp;loaded=false;choices=[];nextCursor=null;
        picker.replaceChildren();picker.disabled=true;$("more").hidden=true;
      }
      if (active) return;
      active=true;
      if (!loaded) catalog();
      else if (matchId && !game) chooseMatch(matchId);
      else if (game) {status("");draw();marks();}
    },
    hide,
  };
}
