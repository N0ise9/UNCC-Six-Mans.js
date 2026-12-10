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
  let choices=[],moments=[],selectedPoint=null,preview=null,retry=null,firstPosition=null;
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
    const end=preview?.option.path.at(-1).t ?? game.durationMs;
    const from=t;
    if (lastTick!==null) t=Math.min(end,t+(now-lastTick)*Number($("speed").value));
    const point=latest(game.suggestions,t);
    if (!preview && point && point.t>=from && point!==selectedPoint) {selectedPoint=point;review();}
    lastTick=now;draw();
    if (t>=end) pause(); else animation=requestAnimationFrame(tick);
  }
  function start() {
    if (!active || !game || !game.durationMs) return;
    if (playing) pause();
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
    if (preview) entries.push(["projected","Projected player and ball"]);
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
  function review() {
    const options=$("options");options.replaceChildren();$("original").hidden=!preview;
    if (!selectedPoint) {
      $("coaching-title").textContent="Decision review";
      $("coach-note").textContent=game.suggestions.length ? "Select a coaching marker beneath the timeline to review a linked player’s decision." :
        "No coaching points were identified from the available movement data.";
      return;
    }
    const point=selectedPoint,name=players.get(point.playerId)?.name;
    $("coaching-title").textContent=[matchClock(point.t),name,point.title].filter(Boolean).join(" · ");
    $("coach-note").textContent=point.detail;
    for (const option of point.options) {
      const card=document.createElement("article"),button=text("button","Preview on maps");
      button.type="button";button.setAttribute("aria-label","Preview "+option.label+" on both maps");
      button.setAttribute("aria-pressed",String(option===preview?.option));
      button.disabled=!(option.path?.length>=2);
      button.addEventListener("click",()=>{
        pause();preview={point,option};t=option.path[0].t;
        for (const b of options.querySelectorAll("button")) b.setAttribute("aria-pressed",String(b===button));
        $("original").hidden=false;legend();start();
      });
      card.append(text("strong",option.label),text("p",option.outcome),button);options.append(card);
    }
    if (point.options.length) {
      const note=text("p","Preview paths show one possible outcome. Other cars follow the recording.");
      note.className="caption";options.append(note);
    }
  }
  function chooseMoment(moment) {
    pause();clearPreview();selectedPoint=moment.type==="coach" ? moment.row : null;
    jump.value=moment.key;review();seekTo(moment.row.t);
  }
  function timeline() {
    moments=[
      ...game.events.map((row,i)=>({row,type:"event",key:"e"+i,label:row.label})),
      ...game.suggestions.map((row,i)=>({row,type:"coach",key:"c"+i,label:row.title})),
    ].sort((a,b)=>a.row.t-b.row.t);
    jump.replaceChildren(new Option("Choose a moment",""));
    for (const point of moments) {
      const player=players.get(point.row.playerId);
      point.description=[matchClock(point.row.t),player?.linked && player.name,point.label].filter(Boolean).join(" · ");
      jump.add(new Option((point.type==="coach" ? "Coaching · " : "")+point.description,point.key));
    }
    jump.disabled=!moments.length;marks();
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
    clearPreview();selectedPoint=null;jump.value="";review();seekTo(value);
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
    pause();game=null;players.clear();moments=[];selectedPoint=null;preview=null;drag=null;firstPosition=null;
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
      legend();timeline();review();touchPlayers();draw();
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
    open(server,stamp) {
      if (guild!==server || version!==stamp) {
        hide();clearDetail();if (guild!==server) matchId=null;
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
