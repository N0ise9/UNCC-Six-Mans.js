import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { once } from "node:events";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { gzipSync } from "node:zlib";
import { rankLineups } from "../cloudflare/public/companion-assets/analytics-lineups.mjs";

const browser = [process.env.CHROME_BIN,
  path.join(process.env.ProgramFiles || "", "Google/Chrome/Application/chrome.exe"),
  "/usr/bin/chromium", "/usr/bin/google-chrome"].find(bin => bin && existsSync(bin));
const root = new URL("../cloudflare/public/",import.meta.url);
function windowStats(games,goals,assists,saves) {
  return { totals:{games,finished:games,goals,assists,saves,shots:goals*2},
    reported:{goals:games,assists:games,saves:games,shots:games}, shooting:{goals,shots:goals*2,games} };
}
const players = ["Finisher","Passer","Keeper","Flex","Rookie"].map((name,i) => ({
  id: String(i+1), name, recent:[], months:[], windows:{
    all:windowStats(i===4 ? 1 : 7,[21,3,2,8,1][i],[3,19,5,8,1][i],[2,5,25,9,0][i]),
    month:windowStats([13,1,1,0,0][i], [9,3,1,0,0][i], [6,0,2,0,0][i], [11,2,1,0,0][i]),
    week:windowStats(0,0,0,0) }
}));
players[0].styles = {all:{observedSeconds:123,recordings:1,boostSamples:123,lowBoostPercent:0,
  speedAverage:29.2,speedSamples:123,contactSpeedAverage:78.9,contactSpeedSamples:8,
  boostAverage:82,contactHeightSamples:8,highContactPercent:0,flagSamples:{wall:23,boosting:123},
  wallPercent:100,boostingPercent:33.33}};
players[1].styles = {all:{observedSeconds:1000,recordings:4,boostSamples:1000,lowBoostPercent:15.6,
  speedAverage:82.8,speedSamples:350,
  boostAverage:60,contactHeightSamples:60,highContactPercent:20}};
players[2].styles = {all:{observedSeconds:1000,recordings:4,boostSamples:1000,lowBoostPercent:65,
  boostAverage:24,contactHeightSamples:60,highContactPercent:80}};
players[4].styles = {all:{observedSeconds:1,recordings:1,boostSamples:1,lowBoostPercent:100,
  boostAverage:5,contactHeightSamples:1,highContactPercent:100}};
players[0].styles.all.field = {columns:12,rows:15,touches:[[0,2],[179,6]],occupancy:[[0,3],[179,9]],liveSeconds:3,replaySeconds:9,knownGamesDeduplicated:true};
players[0].styles.all.events = {BallHit:8,BoostPickup:2};
players[0].styles.all.field.pickups = [[179,4]];
players[0].styles.all.field.boostPickups = {observed:6,replayGames:1,replayMapped:4,liveMapped:0};
players[1].styles.all.field = {columns:12,rows:15,pickups:[],
  boostPickups:{observed:0,replayGames:1,replayMapped:0,liveMapped:0}};
players[0].styles.all.field.travel={sequences:12,patterns:[
  {zones:[1,4,7],passes:6,recordings:3},{zones:[6,3,0],passes:4,recordings:2},{zones:[1,4,1],passes:2,recordings:1}]};
players[0].mechanics = {all:{AirDribble:{count:3,games:2},OwnGoal:{count:0,games:1}}};
players[0].context = {all:{games:2,teammateSpacingSeconds:60,averageTeammateDistanceM:12.34,
  opponentDistanceSeconds:23,averageNearestOpponentM:3,rotationSeconds:60,lastBackSeconds:9,furthestForwardSeconds:0,
  ballDistanceSeconds:50,averageBallDistanceM:.85}};
const reviewedAt="2026-12-07T12:00:00Z";
players[0].replayTeammates=[
  {game:"trios",at:reviewedAt,format:3,teammates:2,counters:{goals:{total:0,reported:2},shots:{total:3,reported:1}},
    teammateSpacingSeconds:0,averageTeammateDistanceM:null},
  {game:"duos",at:"2026-11-02T10:00:00Z",format:2,teammates:1,counters:{},teammateSpacingSeconds:90,averageTeammateDistanceM:12.5},
];
players[0].coaching={version:1,games:[{at:reviewedAt,format:2,recovery:{opportunities:4,completed:4,seconds:[1,3,5,7]},
  boostRoutes:[],clearances:[],kickoffs:[],shots:[{x:.5,y:.9,goal:true},{x:.52,y:.89,goal:null}],
  review:[1,3,5,7].map(seconds=>({kind:"recovery",outcome:"goal-side",seconds,trackedMs:seconds*1000,
    at:new Date(Date.parse(reviewedAt)+seconds*20000).toISOString(),elapsedMs:seconds*20000,
    clock:null,description:"Back between the ball and own goal.",path:[[.5,.7],[.5,.35]],ballPath:[[.6,.6],[.4,.4]]}))}]};
players[0].coachTeams={partners:[{id:"2",format:2,games:[{at:reviewedAt,seconds:120,bothAheadSeconds:4,fullTeamSeconds:120,exposedSeconds:4,averageSpacing:1250}]}],series:[]};
players[1].mechanics = {all:{AirDribble:{count:2,games:1}}};
players[2].mechanics = {all:{AirDribble:{count:2,games:3}}};
players[3].styles = {all:{observedSeconds:0,field:{columns:12,rows:15,occupancy:[[0,86400]],liveSeconds:0,replaySeconds:86400}}};
players[4].styles.all.field = {columns:12,rows:15,occupancy:[[0,1],[179,9999]],liveSeconds:0,replaySeconds:10000};
players[0].recent = [
  {at:"2026-12-07T12:00:00Z",finished:false,source:"replay",replay:{blue:2,orange:2,durationMs:325000},goals:null,saves:0},
  {at:"2026-11-28T12:00:00Z",finished:true,source:"both",goals:3,saves:2}
];
players[1].months = [{month:"2026-12",goals:8,reported:{goals:4}}];
for (const p of players) p.windows.quarter = {totals:{games:20,finished:0},reported:{},shooting:{games:0,shots:0,goals:0}};
players[0].styles.quarter={boostSamples:40000,observedSeconds:40000,lowBoostSeconds:1,lowBoostPercent:0};
players[0].coachTeams.series = [{id:"prior",games:[{game:1,at:"2026-11-02T10:00:00Z",seconds:60,
  aheadSeconds:30,medianRecoverySeconds:2,recoveryCount:2,kickoffs:1,nextKickoffShotsFor:1}]}];
const seriesGameplay = [{id:"active",opened:reviewedAt,closed:null,teamSize:2,
  roster:[{id:"1",slot:0},{id:"3",slot:2}], games:[0,1].map(i => ({
    key:"g"+i,started:new Date(Date.parse(reviewedAt)+i*360000).toISOString(),live:true,replay:i===0,complete:i===0,
    scores:{blue:1,orange:0},teams:{blue:{anonymousPlayers:1,totals:i===0?{Shots:4,Goals:4,Whiff:0,boostPickups:7}:{Shots:3,Goals:1},
      reported:i===0?{Shots:2,Goals:2,Whiff:1,boostPickups:2}:{Shots:1,Goals:1}},
      orange:{anonymousPlayers:1,totals:i===0?{Shots:2}:{},reported:i===0?{Shots:2}:{}}},
    players:[{slot:0,scoreboard:{Goals:1,Saves:0,Shots:3,...(i===0?{Whiff:0,boostPickups:4}:{})},
      ...(i===0?{context:{teammateSpacingSeconds:60,averageTeammateDistanceM:12.5,opponentDistanceSeconds:3,
        averageNearestOpponentM:0.55,rotationSeconds:60,lastBackSeconds:10,furthestForwardSeconds:30}}:{}),
      movement:{averageSpeedKmh:50,speedSeconds:60,averageBoost:75,boostSeconds:60,positionSeconds:60,aheadSeconds:i?12:30}},
      ...(i===0 ? [{slot:2,scoreboard:{Shots:1}}] : [])]
  }))}];
const snapshot = { version:1,walkthrough:true,guild:{id:"guild",name:"Fixture server"},playerCount:players.length,seriesGameplay,seriesCount:1,
  generatedAt:"2026-12-08T12:00:00Z",players };
const refreshed = structuredClone(snapshot);
refreshed.generatedAt = "2026-12-08T12:06:00Z";
refreshed.players[0].styles.all.lowBoostPercent = 55;
refreshed.players[0].styles.all.boostAverage = 30;
refreshed.players[3].name = refreshed.players[4].name = "Teammate";

const recordings=[
  {id:"winter",startedAt:"2026-12-09T03:22:10Z",durationMs:12000,recorder:"Finisher",source:"replay",teamSize:3},
  {id:"summer",startedAt:"2026-07-08T03:22:10Z",durationMs:0,recorder:"Keeper",source:"live"},
  {id:"doubles",startedAt:"2026-06-18T03:22:10Z",durationMs:12000,recorder:"Finisher",source:"replay"},
  {id:"duel",startedAt:"2026-05-12T03:22:10Z",durationMs:12000,recorder:"Finisher",source:"series",teamSize:1},
];
function walkthroughFixture(item) {
  if (item==="catalog/") return {matches:recordings.slice(0,1),nextCursor:"more"};
  if (item==="catalog/more") return {matches:recordings.slice(1),nextCursor:null};
  const players=[{id:"one",name:"Finisher",team:0,linked:true},{id:"anon",team:1,linked:false}];
  const detail={...recordings[1],players,frames:[],events:[],pads:[],suggestions:[]};
  if (item==="game/summer") return detail;
  const frames=Array.from({length:13},(_,i)=>({t:i*1000,ball:[400,-900+i*150,260],cars:[
    {id:"one",p:[0,-1800+i*250,null]},{id:"anon",p:[-1000,2000,35]}]}));
  if (item==="game/duel") return {...detail,...recordings[3],frames,standardPitch:true,
    roles:[{playerId:"one",spans:[{t:0,end:12000,role:"solo"}],rotations:[]}],
    suggestions:[{t:2000,playerId:"one",kind:"decision",context:{role:"solo"},title:"Shoot or control the ball?",
      roleWorkup:{solo:{decision:"shot",title:"Shoot or control the ball?",cue:"The shot lane looks open.",
        compare:"Shoot if you can reach it. Otherwise keep your first touch close."}},
      options:[]},{t:9000,playerId:"one",kind:"decision",context:{role:"solo"},title:"Control the first touch",
      roleWorkup:{solo:{decision:"control",title:"Control the first touch",cue:"You have time.",
        compare:"Take a small touch.",advanced:"Watch the defender's turn."}},options:[]}]};
  if (item!=="game/winter" && item!=="game/doubles") throw Error("Unexpected walkthrough fixture request");
  // Older reports can have an extra support role for doubles. The UI must ignore it.
  const meta=item==="game/doubles" ? {...recordings[2],teamSize:2} : recordings[0];
  return {...detail,...meta,frames,standardPitch:true,pads:[{x:3072,y:4096,large:true}],
    lastBack:[{playerId:"one",observedSeconds:11,opportunities:2,challenge:1,shadow:1,unclear:0,
      examples:[{t:2000,decision:"challenge",cue:"Stepped out in front of a threatening carrier.",alternative:"Shadow the carrier.",
        tradeoff:"Protect the direct shot.",advanced:"Track the next touch."},{t:6000,decision:"shadow",cue:"Held the goal-side lane.",
        alternative:"Wait for cover.",tradeoff:"Delay instead of diving."}]}],
    roleAnalysis:[{playerId:"one",groups:[{role:"support",scenario:"attackingSupport",opportunities:3,
      choices:{stayedAvailable:3},outcomes:{teamShot:2,ballRetreated:1},
      afterChoice:{stayedAvailable:{teamShot:2,ballRetreated:1}},
      examples:[{t:6500,choice:"stayedAvailable",outcome:"teamShot",outcomeMs:1500,
        roleWorkup:{support:{title:"Stay open",cue:"Leave a passing lane",compare:"Don't crowd the first player.",
            guide:{label:"Goal-side cover",p:[200,-1200,20]}},
          last:{title:"Protect against a counter",cue:"Stay behind the play",compare:"Wait for cover."}}}]}]}],
    roles:[{playerId:"one",spans:[{t:0,end:2500,role:"first"},{t:3000,end:5500,role:"last"},
      {t:6000,end:11000,role:"support"}],rotations:[{t:3000,from:"first",role:"last",settleMs:1000}]}],
    players:[...players,{id:"two",name:"Keeper",team:1,linked:true}],
    touchQuality:[
      {playerId:"one",observed:2,scored:1,average:85,touches:[{t:1250,score:85,detail:"A recorded save."},
        {t:8000,score:null,detail:"The next contact was unavailable."}]},
      {playerId:"two",observed:0,scored:0,average:null,touches:[]}
    ],
    events:[{t:7000,label:"Goal",playerId:"one"}],suggestions:[{t:3000,playerId:"one",kind:"decision",
      title:"Hold the near post",context:{role:"last",zone:"defensive end"},roleWorkup:{
      first:{title:"Pressure the carrier",cue:"Look for the lane",compare:"Contain or challenge."},
      support:{title:"Cover the next touch",cue:"A teammate is closer",compare:"Hold an outlet instead.",advanced:"Read the bounce.",
        decision:"outlet",guide:{label:"Support lane",p:[1200,-1900,20]}},
      last:{title:"Commit to a shot",cue:"The ball is free.",compare:"Shoot now.",advanced:"Check the shooting lane.",
        decision:"shot",guide:{label:"Shooting lane",p:[0,4600,20]}}
    },tactic:"cover",detail:"A teammate can reach the ball first.",advanced:"Check your approach angle.",
      options:[{label:"Defend the near post",tactic:"cover",
        outcome:"Leaves a shorter route to the goal line.",target:{label:"Near post",p:[600,-3000,20]},path:[{t:3000,car:[0,-1050,null],ball:[400,-450,260]},
          {t:5000,car:[600,-3000,null],ball:[0,-1200,130]}]}]},
      {t:6000,playerId:"two",kind:"decision",title:"Keep the ball close",options:[]}]};
}

// This script runs inside the real dashboard at both viewport widths.
async function check(expectedTeams) {
  const byId = id => document.getElementById(id);
  const verify = (condition,msg) => { if (!condition) throw Error(msg); };
  const waitForDashboard = () => new Promise(resolve => {
    if (!byId("dashboard").hidden) return resolve();
    const observer = new MutationObserver(() => { if (!byId("dashboard").hidden) { observer.disconnect(); resolve(); } });
    observer.observe(byId("dashboard"),{attributes:true,attributeFilter:["hidden"]});
  });
  try {
    await waitForDashboard();
    const change = (el,val) => { el.value = val; el.dispatchEvent(new Event("change",{bubbles:true})); };
    document.querySelector('[data-view="walkthrough"]').click();
    const walk=id=>byId("walk-"+id);
    const waitForWalk = ready => new Promise(resolve=>{
      if (ready()) return resolve();
      const obs=new MutationObserver(()=>{if(ready()){obs.disconnect();resolve();}});
      obs.observe(byId("walkthrough"),{attributes:true,childList:true,characterData:true,subtree:true});
    });
    await waitForWalk(()=>!walk("game").hidden);
    const roleOptions=id=>[...walk(id).options].map(o=>o.value).join("/");
    verify(walk("match").selectedOptions[0].text.startsWith("3v3") &&
      walk("format").textContent==="3v3" && walk("format-hint").textContent.includes("third") &&
      roleOptions("report-role")==="/first/support/last/unknown" && walk("role-now").textContent.includes("1st man"),
      "triples label, roles, and first-player read follow the confirmed format despite two visible cars");
    verify(walk("match").selectedOptions[0].text.includes("10:22:10 PM EST") &&
      walk("legend").textContent.includes("Finisher") && walk("coverage").textContent.includes("height"),
      "Eastern winter recording date, linked car identity and measured height coverage");
    const beforeTop=walk("top").toDataURL(),before3d=walk("3d").toDataURL();
    walk("events").querySelector("button").click();
    verify(walk("seek").value==="7000" && walk("clock").textContent==="0:07 / 0:12" && walk("live-event").textContent.includes("Goal") &&
      walk("top").toDataURL()!==beforeTop && walk("3d").toDataURL()!==before3d,"event seeks and redraws both views");
    walk("coach-marks").querySelector("button").click();
    verify(walk("seek").value==="3000" && walk("coaching-title").textContent.includes("Finisher"),"coaching marker selects linked player's decision");
    verify(walk("coach-marks").childElementCount===1 && !walk("advanced").hidden && !walk("advanced").open &&
      walk("advanced-notes").textContent==="Check your approach angle." && !walk("role-tip").textContent &&
      walk("preview-option").options.length===1 && !walk("options").textContent.includes("Shooting lane") &&
      walk("coach-note").innerText.includes("A teammate can reach the ball first."),
      "the route keeps its own advice, advanced read and target without a conflicting role suggestion");
    const recordedTop=walk("top").toDataURL(),recorded3d=walk("3d").toDataURL();
    verify(walk("play").parentElement===walk("map-preview").parentElement &&
      walk("map-advice").textContent.includes("Hold the near post") &&
      walk("coaching-title").textContent.includes("Hold the near post"),
      "play and alternative are together under the maps with the same recommendation as the review");
    walk("map-preview").click();
    verify(walk("play").textContent==="Pause" && !walk("original").hidden && walk("legend").textContent.includes("Projected") &&
      walk("legend").textContent.includes("Near post") && walk("top").toDataURL()!==recordedTop &&
      walk("3d").toDataURL()!==recorded3d,"alternative playback overlays paths and the tactical target on both fields");
    const playbackButtons=["play","map-preview","original"].map(id=>walk(id));
    const centers=playbackButtons.map(button=>{
      const rect=button.getBoundingClientRect();
      return rect.top+rect.height/2;
    });
    verify(playbackButtons.every(button=>parseFloat(getComputedStyle(button).marginTop)===0) &&
      (innerWidth<700 || Math.max(...centers)-Math.min(...centers)<1) &&
      document.documentElement.scrollWidth<=innerWidth,"playback buttons align on desktop and wrap on mobile");
    walk("original").click();walk("play").click();
    verify(walk("play").textContent==="Play" && walk("original").hidden && walk("top").toDataURL()===recordedTop,"return to the observed play and pause");
    const turn = () => walk("3d").dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowRight",bubbles:true,cancelable:true}));
    turn();const turned=walk("3d").toDataURL();walk("pan").click();turn();
    verify(turned!==recorded3d && walk("3d").toDataURL()!==turned && walk("top").toDataURL()===recordedTop,
      "orbit and pan change only the three-dimensional view");
    walk("seek").value=1000;walk("seek").dispatchEvent(new Event("input",{bubbles:true}));
    verify(walk("clock").textContent==="0:01 / 0:12" && walk("moment").value==="","reverse seek restores recorded state");
    verify(!walk("quality").hidden && walk("touch-average").textContent==="85 / 100" &&
      walk("touch-count").textContent.includes("1 of 2") && walk("touch-player").options.length===2,
      "touch quality reports scored coverage and links scores only to named players");
    change(walk("touch"),"1");walk("touch-seek").click();
    verify(walk("seek").value==="8000" && walk("touch-reason").textContent.includes("next contact") &&
      walk("touch").selectedOptions[0].text.includes("Ungraded"),"an ungraded touch explains its evidence and seeks the recording");
    change(walk("touch-player"),"two");
    verify(walk("touch-average").textContent==="No grade" && walk("touch-controls").hidden &&
      walk("touch-reason").textContent.includes("no touches"),"missing evidence is separate from a zero grade");
    verify(!document.querySelector('[data-view="coach-report"]') && !byId("walkthrough").hidden &&
      !walk("coach-report").hidden && !walk("coach-report").open &&
      walk("decision-panel").previousElementSibling.classList.contains("walk-playback") &&
      walk("decision-panel").nextElementSibling===walk("coach-report"),
      "one walkthrough tab puts the selected decision right under playback");
    verify(walk("report-summary").textContent.includes("2 last-back situations") &&
      walk("report-examples").querySelectorAll("button").length===2,
      "specialized role evidence stays in the coaching summary");
    verify([...walk("moment").options].some(o=>o.text.includes("Goal")) &&
      [...walk("moment").options].some(o=>o.text.includes("Hold the near post")) &&
      !walk("report-tactics").querySelector("article"),"moments share one picker, not a card grid");
    change(walk("moment"),"e0");
    verify(walk("coach-note").textContent==="Recorded match event." && walk("seek").value==="7000",
      "selecting an event opens the single review panel");
    change(walk("report-skill"),"touches");
    verify(walk("moment").options.length===2,"only scored touches appear in the moment picker");
    change(walk("moment"),walk("moment").options[1].value);
    verify(walk("coach-note").textContent.includes("A recorded save."),"touch opens its evidence in the review panel");
    change(walk("report-skill"),"");
    change(walk("report-role"),"first");
    verify(walk("moment").disabled && !walk("coach-marks").childElementCount,"role filter hides decisions in other roles");
    change(walk("report-role"),"last");
    verify(walk("moment").options.length===2,"role filter finds the last defender");
    change(walk("report-skill"),"ground");
    verify(walk("moment").disabled,"a generic shooting read cannot put a coverage route in the shooting filter");
    change(walk("report-skill"),"rotation");
    verify(walk("moment").options.length===2,"skill filter finds the actual coverage route");
    change(walk("report-skill"),"air");
    verify(walk("moment").disabled,"skill and role filters combine");
    change(walk("report-skill"),"");
    walk("coach-report").open=true;
    walk("last-back").open=true;
    walk("report-examples").querySelector("button").click();
    verify(walk("seek").value==="2000" && walk("advanced-notes").textContent.includes("Track the next touch.") &&
      walk("coaching-title").textContent.includes("3rd man"),"summary opens the recorded decision in the correct role");
    change(walk("moment"),"c0");

    verify(walk("seek").value==="3000" && walk("options").textContent.includes("Defend the near post"),
      "shared alternative opens the same walkthrough point");
    verify(walk("role-now").textContent==="3rd man · Last defender" &&
      walk("role-workups").textContent.includes("1 observed role change.") &&
      walk("role-workups").textContent.includes("2nd man · Support"),"playhead shows detected rotations and timing");
    const roleChoice=walk("role-choice");
    verify(walk("role-workups").textContent.includes("Hold the near post") &&
      walk("role-workups").textContent.includes("A teammate can reach the ball first.") &&
      !walk("role-workups").textContent.includes("Commit to a shot"),"coaching summary agrees with the assessed route");
    change(walk("report-role"),"");
    roleChoice.value="support";roleChoice.dispatchEvent(new Event("change"));
    verify(walk("coaching-title").textContent.includes("Cover the next touch") &&
      walk("role-tip").textContent.includes("Hold an outlet instead.") &&
      walk("role-now").textContent==="3rd man · Last defender" &&
      walk("advanced-notes").textContent==="Read the bounce." && walk("map-preview").textContent==="Show position" &&
      walk("options").textContent.includes("Support lane") && walk("preview-option").options.length===1 &&
      walk("role-workups").textContent.includes("Hold an outlet instead.") &&
      !walk("role-workups").textContent.includes("Hold the near post") && !walk("coach-note").textContent &&
      !walk("options").textContent.includes("Defend the near post") &&
      walk("seek").value==="3000","correction changes advice without editing observed rotations or moving the replay");
    change(walk("report-skill"),"support");
    verify(walk("moment").options.length===2 && walk("moment").options[1].text.includes("Cover the next touch"),
      "skill and moment selector follow the corrected role's decision");
    roleChoice.value="";roleChoice.dispatchEvent(new Event("change"));
    verify(walk("moment").disabled && walk("coaching-title").textContent.includes("Hold the near post") &&
      !walk("role-tip").textContent && walk("map-preview").textContent==="Play alternative" &&
      walk("advanced-notes").textContent==="Check your approach angle.",
      "reset restores the original recommendation and drops the corrected skill");
    change(walk("report-skill"),"");
    const measured=walk("role-workups").querySelector(".walk-role-scenario");
    verify(measured.textContent.includes("Support a teammate on the ball / 3 opportunities") &&
      measured.textContent.includes("Team shot: 2") && measured.textContent.includes("repeated this match"),
      "role workup links measured opportunities to observed actions and follow-up");
    measured.closest("details").open=true;
    measured.querySelector("button").click();
    verify(walk("seek").value==="6500" && walk("coaching-title").textContent.includes("Stay open") &&
      walk("role-tip").textContent.includes("Leave a passing lane") &&
      walk("coach-note").textContent.includes("team shot"),"measured play opens its evidence and advice");
    const mapGuide=walk("options").querySelector("button");
    verify(mapGuide?.textContent==="Show position on maps","a grounded role guide is distinct from a simulated route");
    verify(walk("map-preview").textContent==="Show position","static alternative is next to the replay controls");
    walk("map-preview").click();
    verify(walk("legend").textContent.includes("Goal-side cover") &&
      !walk("legend").textContent.includes("Projected player and ball") && walk("play").textContent==="Play",
      "static positioning guide draws on the paused maps without a simulated ball");
    change(walk("role-choice"),"last");
    verify(walk("options").textContent.includes("No map preview") && !walk("options").querySelector("button"),
      "uncertain alternatives explain why they do not invent a map preview");
    walk("report-log").click();
    verify(walk("report-log").disabled && walk("report-progress").textContent.includes("1 of 5") &&
      walk("report-progress").textContent.includes("1 of 2"),"practice tally counts a chosen match once");
    document.querySelector('[data-view="walkthrough"]').click();
    verify(!byId("walkthrough").hidden &&
      (walk("fields").compareDocumentPosition(walk("coach-report"))&Node.DOCUMENT_POSITION_FOLLOWING),
      "same report stays available under the walkthrough map");
    walk("more").click();
    await waitForWalk(()=>walk("match").options.length===4);
    verify(walk("match").options[1].text.includes("11:22:10 PM EDT") && walk("more").hidden,"older games use Eastern daylight time");
    const fields=[walk("top"),walk("3d")].map(el=>el.getBoundingClientRect());
    verify((innerWidth<700 ? fields[0].bottom<=fields[1].top : fields[0].right<=fields[1].left) &&
      document.documentElement.scrollWidth<=innerWidth,"two fields are adjacent on desktop and stack on mobile");
    change(walk("match"),"doubles");await waitForWalk(()=>!walk("game").hidden);
    walk("coach-marks").querySelector("button").click();
    verify(walk("match").selectedOptions[0].text.startsWith("2v2") && walk("format").textContent==="2v2" &&
      roleOptions("role-choice")==="/first/last" && roleOptions("report-role")==="/first/last/unknown" &&
      walk("role-now").textContent==="2nd man · Last defender" &&
      !walk("role-workups").textContent.includes("Support") && !walk("role-workups").textContent.includes("3rd man") &&
      !walk("report-progress").textContent.includes("1 of 5"),
      "doubles uses a single second/last role and separate practice history, even with an old catalog");
    change(walk("report-player"),"two");
    verify(walk("advanced").hidden && walk("role-edit").hidden && walk("coach-marks").childElementCount===1,
      "changing players clears the prior player's advice");
    // Step through a marker from each player without relying on wall-clock animation timing.
    const raf=window.requestAnimationFrame;
    let step;
    try {
      window.requestAnimationFrame=callback=>{step=callback;return -1;};
      walk("seek").value=0;walk("seek").dispatchEvent(new Event("input"));
      walk("play").click();step(0);step(3500);
      verify(walk("coaching-title").textContent==="Decision review","autoplay skips other players' recommendations");
      step(6500);walk("play").click();
      verify(walk("coaching-title").textContent.includes("Keeper") && walk("moment").value==="c1",
        "autoplay follows the selected player");
    } finally {window.requestAnimationFrame=raf;}
    walk("coach-marks").querySelector("button").click();
    verify(walk("coaching-title").textContent.includes("Keeper") && walk("seek").value==="6000",
      "coaching markers are specific to the selected player");
    change(walk("match"),"duel");await waitForWalk(()=>!walk("game").hidden);
    change(walk("report-skill"),"ground");
    verify(walk("coach-marks").childElementCount===2,
      "ground skill filters include shot and first-touch decisions without a projected route");
    walk("coach-marks").querySelector("button").click();
    verify(walk("format").textContent==="1v1" && walk("role-now").textContent==="Solo" &&
      roleOptions("report-role")==="/solo" && walk("role-picker").hidden && walk("last-back").hidden &&
      walk("role-tip").innerText.includes("keep your first touch close.") && walk("advanced").hidden &&
      !walk("role-workups").textContent.includes("role changes") &&
      walk("report-skill").querySelector('[value="support"]').hidden,
      "duels offer solo decisions without teammate advice, corrections or handoff counts");
    change(walk("moment"),"c1");
    verify(walk("role-tip").textContent.includes("Take a small touch.") &&
      walk("advanced-notes").textContent.includes("Watch the defender's turn.") &&
      walk("role-workups").textContent.includes("Control the first touch"),
      "a first-touch read has consistent advice in the review and summary");
    change(walk("match"),"summer");await waitForWalk(()=>walk("fields").hidden && !walk("game").hidden);
    verify(walk("format").textContent==="Format unknown" && walk("role-now").hidden &&
      walk("coach-report").hidden && walk("report-role").parentElement.hidden,
      "unconfirmed formats do not reuse the previous recording's role controls");
    verify(walk("play").disabled && !walk("coach-marks").childElementCount && !walk("options").childElementCount,"scoreboard-only game clears old advice and positions");
    verify(walk("quality").hidden,"an older host response clears the previous game's touch quality panel");
    verify(walk("gap").textContent.includes("only the live recording") && walk("gap").textContent.includes("Match History") &&
      walk("gap").textContent.includes("Choose replay files"),"empty live recording explains how the recorder can recover the maps");
    document.querySelector('[data-view="series"]').click();
    verify(byId("series-select").options.length===2 && byId("series-status").textContent.includes("2 recognized games"),"server series and historical reviews");
    verify(byId("series-scoreboards").textContent.includes("Orange team") && byId("series-scoreboards").textContent.includes("Keeper"),"show both rosters from one recording");
    verify(byId("series-timeline").textContent.includes("Partial") && byId("series-trend").textContent.includes("-30 pp"),"early end coverage and later positional change");
    verify(byId("series-pressure").childElementCount===1 && byId("series-pressure").textContent.includes("Blue 4 · Orange 2"),"shot shares require complete roster coverage");
    verify(byId("series-scoreboards").querySelector("tbody tr:last-child").cells[2].textContent==="5 (3/4)" &&
      byId("series-coverage").textContent.includes("anonymous replay contributions"),"team totals include all measured cars with the correct denominator");
    const labels=[...byId("series-scoreboards").querySelectorAll("tbody th")].map(th=>th.textContent);
    verify(labels.join(",")==="Finisher,Team total,Keeper,Team total" && byId("series-context").querySelectorAll("article").length===1,
      "individual measurements belong only to linked players");
    verify(document.documentElement.scrollWidth<=innerWidth,"series tables and picker stay within the viewport");
    change(byId("series-game"),"g0");
    verify(byId("series-positions").textContent.includes("50 km/h") && byId("series-positions").textContent.includes("1 minute") &&
      byId("series-scoreboards").querySelector("tbody tr").cells[2].textContent==="1","game-specific stats, pace and coverage");
    verify(byId("series-context").textContent.includes("12.5 m") && byId("series-context").textContent.includes("55 cm") &&
      byId("series-context").textContent.includes("50%"),"display linked car spacing, opposition and rotations in a mixed game");
    verify(byId("series-mechanics").textContent.includes("Likely whiffs") &&
      byId("series-mechanics").querySelector("tbody tr").cells[3].textContent==="0","observed zero in replay mechanics");
    change(byId("series-game"),"g1");
    verify(byId("series-mechanics-panel").hidden,"missing replay counts remain unavailable");
    verify(byId("series-context-panel").hidden,"a game without aligned positions does not inherit another game's spacing");
    change(byId("series-select"),"prior");
    verify(!byId("series-history-panel").hidden && byId("series-history").textContent.includes("2 seconds (2)"),"historical linked replay remains readable");
    change(byId("series-select"),"active");
    document.querySelector('[data-view="overview"]').click();
    change(byId("player"),"1"); change(byId("peer"),"2");
    byId("open-coaching").click();
    verify(!byId("coaching").hidden && byId("coach-plays").querySelectorAll("canvas").length===3,"review a real field path for three distinct plays");
    verify(byId("coach-plays").textContent.includes("took 7 seconds") && byId("coach-plays").textContent.includes("took 1 second"),"include a faster recovery alongside slower examples");
    verify(byId("coach-findings").textContent.includes("100% (1/1)"),"shots with unknown outcomes excluded from conversion");
    const teammatePicker=byId("teammate-replay"), teammateStats=byId("teammate-replay-stats");
    verify(teammatePicker.options.length===2 && teammatePicker.value==="trios","replay picker independent of timestamped play availability");
    const teamCells=Array.from(teammateStats.querySelectorAll("tbody tr"),row=>Array.from(row.cells,c=>c.textContent));
    verify(teamCells[0].join(",")==="Goals,0,2 / 2" && teamCells[1].join(",")==="Shots,3,1 / 2" &&
      teamCells[2].join(",")==="Assists,—,Unreported" && teammateStats.textContent.includes("Spacing is unavailable"),
      "scoreboard-only replays separate observed zero, partial counts and missing measurements");
    change(teammatePicker,"duos");
    verify(teammateStats.textContent.includes("12.5 m") && teammateStats.textContent.includes("1.5 minutes"),"teammate spacing comes from the selected replay");
    change(byId("coach-topic"),"boost");
    verify(teammatePicker.value==="duos","topic changes preserve the selected replay");
    change(byId("period"),"week");
    verify(teammatePicker.options.length===1 && teammatePicker.value==="trios","weekly replay filter uses the actual game date");
    change(byId("coach-format"),"2");
    verify(teammatePicker.closest("label").hidden && !teammateStats.childElementCount &&
      !byId("replay-all-time").hidden && byId("teammate-replay-note").textContent.includes("Older replays"),
      "no stale totals for empty date and format intersection");
    byId("replay-all-time").click();
    verify(byId("period").value==="all" && teammatePicker.value==="duos","older replay shortcut restores the global date range and current format");
    byId("open-match-context").click();
    verify(!byId("playstyle").hidden && document.activeElement===byId("match-context-heading"),"open the selected player's all-game spacing");
    change(byId("period"),"week");
    verify(!byId("context-all-time").hidden,"older positioning measurements are discoverable");
    byId("context-all-time").click();
    verify(byId("period").value==="all" && byId("match-context").textContent.includes("12.34 m"),"restore older play-style samples");
    document.querySelector('[data-view="coaching"]').click();
    change(byId("coach-topic"),"recovery");
    change(byId("coach-format"),"3");
    verify(!byId("coach-plays").querySelector("canvas") && !byId("coach-findings").textContent.includes("Passer"),"format filters both solo and teammate evidence");
    change(byId("coach-format"),"2");
    const chemistryRow=[...byId("coach-findings").querySelectorAll("tbody tr")].find(row=>row.cells[0].textContent==="Passer");
    verify(chemistryRow?.cells[3].textContent==="2 minutes" && chemistryRow.cells[4].textContent==="12.5 m",
      "named teammate with scaled overlap and spacing in the selected format");
    change(byId("coach-topic"),"shot");
    verify(byId("coach-plays").textContent.includes("No timestamped examples"),"sparse data is explicit");
    change(byId("player"),"2");
    verify(byId("coach-coverage").textContent.includes("updated Norm host"),"older host snapshots load");
    verify(byId("teammate-replay-note").textContent.includes("updated Norm host") && !teammateStats.childElementCount,
      "switching to a player on a legacy snapshot clears previous evidence");
    change(byId("player"),"1");change(byId("coach-format"),"");change(byId("coach-topic"),"recovery");
    document.querySelector('[data-view="overview"]').click();change(byId("peer"),"2");
    change(byId("basis"),"total");
    const row = key => [...byId("comparison").children].find(r=>r.children[0].textContent===key);
    verify(row("Goals").children[1].textContent==="21" && row("Goals").children[2].textContent==="3","total comparison on a named peer");
    change(byId("basis"),"rate");
    verify(row("Goals").children[1].textContent==="3" && row("Goals").children[2].textContent==="0.43","per-reporting-game comparison");
    change(byId("trend-group"),"games");
    const chartKey = key => byId("trend-chart").dispatchEvent(new KeyboardEvent("keydown",{key,bubbles:true}));
    chartKey("Home");
    verify(byId("chart-inspect").textContent.includes("3 goals"),"inspect oldest chart point");
    chartKey("ArrowRight");
    verify(byId("chart-inspect").textContent.includes("No reported value"),"chart inspection preserves an unreported game");
    verify(byId("games").rows[0].cells[1].textContent.includes("2v2 observed") && byId("games").rows[0].cells[1].textContent.includes("5.42 minutes saved") &&
      byId("games").rows[0].cells[2].textContent==="—" && byId("games").rows[0].cells[5].textContent==="0","recent-game source and measured zero");
    change(byId("rank-metric"),"saves");
    verify(byId("roster-ranks").firstChild.querySelector("button").textContent==="Keeper","per-game roster sort");
    const rosterSearch=byId("roster-search");
    rosterSearch.value="passer";rosterSearch.dispatchEvent(new Event("input",{bubbles:true}));
    byId("roster-ranks").querySelector("button").click();
    verify(byId("player").value==="2" && byId("peer").value==="","opening a ranked player clears a self comparison");
    rosterSearch.value="";rosterSearch.dispatchEvent(new Event("input",{bubbles:true}));
    change(byId("player"),"1");change(byId("peer"),"2");
    document.querySelector('[data-view="scenarios"]').click();
    const input=(id,val)=>{byId(id).value=val;byId(id).dispatchEvent(new Event("input",{bubbles:true}));};
    input("extra-shots","0");input("accuracy","0");input("game-count","7");
    verify(byId("scenario-result").querySelector("strong").textContent==="21","shooting scenario returns actual goals with unchanged inputs");
    input("accuracy","25");
    verify(byId("scenario-result").querySelector("strong").textContent==="31.5","conversion changes are percentage points");
    document.querySelector('[data-view="overview"]').click();
    change(byId("trend-group"),"months");
    verify(byId("trend-legend").textContent.includes("12-month average 2"),"monthly chart uses the matching peer window");
    change(byId("period"),"week");
    verify(byId("scorecards").textContent.includes("No comparable goals and shots"),"missing conversion shows unavailable coverage");
    change(byId("period"),"quarter");
    verify(byId("insights").textContent.includes("Build a comparison baseline"),"games without shared stat coverage cannot yield a comparison");
    document.querySelector('[data-view="scenarios"]').click();
    change(byId("scenario"),"boost");
    verify(Number(byId("target-boost").value)===.0025 && byId("scenario-result").querySelector("strong").textContent==="1 second",
      "boost scenario preserves one measured second even when its rounded percentage is zero");
    change(byId("period"),"all");
    document.querySelector('[data-view="field"]').click();
    verify(/3 seconds out of [\d.]+ minutes of observed active play/.test(byId("field-coverage").textContent) &&
      byId("field-coverage").textContent.includes("Saved replays contribute 9 seconds") &&
      byId("field-coverage").textContent.includes("most mapped time") && byId("zone-bars").textContent.includes("75%"),
      "field time uses mapped replay and live seconds while identifying measured live coverage");
    change(byId("player"),"4");
    byId("field-values").open=true;
    byId("field-values").dispatchEvent(new Event("toggle"));
    verify(byId("zone-bars").textContent.includes("100%") && byId("field-coverage").textContent.includes("24 hours mapped") &&
      byId("field-inspect").textContent.includes("24 hours") && byId("field-max").textContent.includes("24 hours per cell") &&
      byId("field-table-body").textContent.includes("24 hours"), "replay-only heatmap scales all time readouts, including the accessible table");
    byId("field-values").open=false;
    change(byId("player"),"5");
    verify(byId("zone-bars").textContent.includes("<0.1%") && byId("zone-bars").textContent.includes(">99.9%"),
      "rarely visited and almost-exclusive zones do not round to never or always");
    change(byId("player"),"1"); change(byId("field-layer"),"touches");
    verify(byId("field-layer").value === "touches" && byId("field-coverage").textContent.includes("8 contacts mapped"),"touch coverage on the field");
    verify(byId("zone-bars").textContent.includes("75%"),"six of eight touches in attacking third");
    change(byId("field-layer"),"pickups");
    verify(byId("field-coverage").textContent.includes("4 pickups mapped out of 6 recorded pickups") &&
      byId("zone-bars").textContent.includes("100%"),"mapped replay pickups have measured coverage");
    change(byId("player"),"2");
    verify(byId("field-coverage").textContent.includes("Zero pickups reported across 1 analyzed replay"),
      "a measured zero has evidence");
    change(byId("player"),"3");
    verify(byId("field-coverage").textContent.includes("unavailable") && byId("field-empty-detail").textContent.includes("Sync a saved replay"),
      "missing pickup data gives a recovery path");
    change(byId("player"),"1");
    byId("field-values").open = true;
    change(byId("field-layer"),"travel");
    verify(byId("travel-patterns").children.length===3 && byId("field-inspect").textContent.includes("6 passages across 3 recordings"),"ranked passes and recordings");
    byId("travel-patterns").children[2].querySelector("button").click();
    verify(byId("field-inspect").textContent.includes("Defensive center → Middle center → Defensive center"),"return path is navigable");
    change(byId("travel-direction"),"back");
    verify(byId("travel-patterns").children.length===1 && byId("field-inspect").textContent.includes("Attacking left → Middle left → Defensive left"),"rotation direction filter");
    change(byId("player"),"2");
    verify(byId("pitch-figure").hidden && !byId("field-empty").hidden,"map and cell values hidden for player without locations");
    verify(byId("field-empty").textContent.includes("No repeated path"),"historic snapshot without patterns");
    document.querySelector('[data-view="scenarios"]').click();
    change(byId("scenario"),"boost");
    const target = byId("target-boost");
    verify(Number(target.value) === 15.6,"what-if starts at observed boost share");
    target.value = "20"; target.dispatchEvent(new Event("input",{bubbles:true}));
    verify(byId("scenario-result").textContent.includes("3.33 minutes"),"boost scenario projects the selected share of 1000 seconds");
    document.querySelector('[data-view="teams"]').click();
    const size = byId("team-size"), list = byId("best-list");
    function checkRoles() {
      for (const side of ["best","worst"]) {
        const cards = byId(side + "-list").children, teams = expectedTeams[size.value][side];
        verify(cards.length === teams.length,"matching lineup count for " + side);
        for (let i = 0; i < teams.length; i++) {
          const team = teams[i], card = cards[i];
          const entries = card.querySelectorAll(".team-roles > span");
          verify(card.querySelector("h3").textContent === team.names.join(" + "),"lineup heading order");
          verify(entries.length === team.names.length,"one role entry per teammate for " + size.value + "v" + size.value);
          team.names.forEach((name,index) => {
            const roles = team.roles.filter(role => role.playerId === team.ids[index]).map(role => role.label);
            verify(entries[index].querySelector("strong")?.textContent === name,"role entries follow lineup order");
            verify(entries[index].textContent === name + " · " + (roles.join(" + ") || "Team depth"),"assigned roles for " + name);
          });
        }
      }
    }
    verify(size.value === "3" && list.children.length === 2,"default 3v3 results");
    checkRoles();
    verify(/4 of 5 players eligible/.test(byId("team-coverage").textContent),"sample coverage");
    verify(!byId("worst-teams").hidden && document.querySelectorAll(".team-reason").length >= 4,"explained low and high fits");
    verify(/Smallest player sample 7 games/.test(list.textContent),"per-player sample size");
    verify(byId("player").closest("label").hidden,"irrelevant filters hidden");
    change(size,"4");
    checkRoles();
    verify(list.children.length === 1 && byId("worst-teams").hidden,"single unique team");
    change(size,"2");
    checkRoles();
    verify(list.children.length === 3 && byId("worst-list").children.length === 3,"six doubles combinations");
    document.querySelector(".team-pool summary").click();
    verify(document.querySelectorAll("#pool-choices input:checked").length === 4,"default all eligible");
    verify(document.querySelector('#pool-choices input[value="5"]').disabled,"short samples excluded");
    byId("pool-none").click();
    verify(!byId("team-missing").hidden && !byId("pool-all").disabled,"empty pool feedback");
    for (const id of [1,2]) document.querySelector('#pool-choices input[value="'+id+'"]').click();
    verify(list.children.length === 1 && /Finisher \+ Passer/.test(list.textContent),"custom pool");
    const search = byId("pool-search");
    search.value = "Keeper"; search.dispatchEvent(new Event("input"));
    verify(document.querySelectorAll("#pool-choices label:not([hidden])").length === 1,"roster search");
    change(byId("period"),"week");
    verify(/0 eligible players/.test(byId("team-missing-detail").textContent),"period with no data");
    change(byId("period"),"all");
    byId("pool-all").click();
    change(size,"3"); change(byId("period"),"month");
    verify(!byId("team-missing").hidden && /Include players with 1–2 games/.test(byId("team-missing-detail").textContent),"provisional discovery");
    byId("team-provisional").click();
    verify(!byId("team-results").hidden && byId("worst-teams").hidden && list.children.length === 1,"provisional lineup");
    verify(/2 provisional players/.test(list.textContent) && /1 game/.test(list.textContent),"provisional coverage");
    byId("team-provisional").click();
    verify(!byId("team-missing").hidden,"opt out of limited data");
    change(byId("period"),"all");
    verify(!byId("team-results").hidden && document.documentElement.scrollWidth <= innerWidth,"layout overflow");
    document.querySelector('[data-view="overview"]').click();
    verify(!byId("player").closest("label").hidden,"individual filters restored");
    document.querySelector('[data-view="playstyle"]').click();
    change(byId("player"),"1");
    change(byId("peer"),"2");
    const habits = byId("habits");
    verify(byId("match-context").childElementCount===1 && byId("match-context").textContent.includes("12.34 m") &&
      byId("match-context").textContent.includes("85 cm") && byId("match-context").textContent.includes("15%") &&
      byId("match-context").textContent.includes("Finisher"),"ordinary matches present linked-player spacing, ball distance and rotation");
    change(byId("period"),"week");
    verify(!byId("match-context").childElementCount && byId("match-context-note").textContent.includes("older matches"),
      "historical or unmeasured periods clear match context");
    change(byId("period"),"all");
    const pickups = () => [...byId("events").querySelectorAll("li")].find(item=>item.textContent.startsWith("Boost Pickup"));
    verify(pickups()?.querySelector("strong").textContent==="6","recorded events show combined pickup coverage without counting live events twice");
    change(byId("player"),"2");
    verify(pickups()?.querySelector("strong").textContent==="0","analyzed replay with no pickups displays a measured zero");
    change(byId("player"),"1");change(byId("peer"),"2");
    const move = name => [...byId("mechanics-results").rows].find(row => row.cells[0].textContent === name);
    verify(move("Air dribbles").cells[1].textContent.includes("1.5 / game") && move("Air dribbles").cells[1].textContent.includes("3 in 2 games"),
      "replay mechanics uses only the games that measured the selected move");
    verify(move("Possible own goals").cells[1].textContent.includes("0 / game") && move("Possible own goals").cells[2].textContent === "—",
      "measured zero distinguished from a missing comparison");
    change(byId("peer"),"");
    verify(move("Air dribbles").cells[2].textContent.includes("1 / game") && move("Air dribbles").cells[2].textContent.includes("4 player-games"),
      "server peer mechanics pool observations across player-games");
    change(byId("peer"),"2");
    const metric = title => [...byId("style-metrics").children].find(card => card.querySelector("h3").textContent === title);
    verify(metric("On the wall").querySelector("strong").textContent === "23 seconds" &&
      metric("On the wall").textContent.includes("1.67 minutes unreported"),"sparse car-state reports distinguish confirmed and unknown time");
    verify(metric("Average car speed").querySelector("strong").textContent === "29.2 km/h" &&
      metric("Average car speed").querySelector("small").textContent.includes("82.8 km/h"),"player and peer car speeds reflect the feed's metric scale");
    verify(metric("Average ball speed after contact").querySelector("strong").textContent === "78.9 km/h" &&
      metric("Average ball speed after contact").querySelector("small").textContent.endsWith("—"),"ball speed keeps missing peer measurements distinct from zero");
    verify(metric("Touches at or above 3 m").querySelector("strong").textContent === "0%" && habits.textContent.includes("below 3 m"),
      "touch-height card and coaching share the metric threshold");
    verify(metric("Using boost").querySelector("strong").textContent === "33.3%","fully observed car state reports its time share");
    verify(metric("Supersonic").querySelector("strong").textContent === "—","unreported state is unavailable");
    const boostPractice = () => [...habits.querySelectorAll(".practice")].some(card => /boost|pad/i.test(card.textContent));
    verify(/boost/i.test(habits.textContent) && !boostPractice(),"zero low-boost seconds should not suggest boost practice");
    verify(!/pick a high touch|review a high touch|find a high touch/i.test(habits.textContent),
      "a player with zero high contacts should not be asked to review a high touch");
    const firstHabits = habits.textContent;
    change(byId("player"),"3");
    verify(habits.textContent !== firstHabits && boostPractice(),"frequent low boost should produce different coaching");
    change(byId("player"),"5");
    verify(!habits.querySelector(".practice"),"a lone boost second or contact cannot establish a habit");
    change(byId("period"),"week");
    verify(byId("mechanics-table").hidden && byId("mechanics-coverage").textContent.includes("No replay mechanics"),"no data in selected week");
    verify(!boostPractice() && habits.textContent !== firstHabits,"habits should honor the selected telemetry window");
    change(byId("period"),"all");
    change(byId("player"),"1"); change(byId("peer"),"2");
    byId("refresh").click(); await waitForDashboard();
    verify(/checked again/i.test(byId("updated").textContent) && !boostPractice(),"refresh explains an unchanged shared snapshot");
    byId("refresh").click(); await waitForDashboard();
    verify(!byId("playstyle").hidden && byId("player").value==="1" && byId("peer").value==="2" &&
      byId("period").value==="all" && boostPractice(),"new snapshot updates habits and preserves current filters and tab");
    change(byId("player"),"4"); change(byId("peer"),"5");
    document.querySelector('[data-view="overview"]').click();
    const columns=byId("comparison").querySelector(".column-head").children;
    verify(columns[1].textContent==="Teammate · 4" && columns[2].textContent==="Teammate · 5",
      "two players with the same displayed name remain distinguishable in the comparison");
    parent.postMessage("pass " + innerWidth,location.origin);
  } catch (e) { parent.postMessage("fail " + e.message,location.origin); }
}
test("match walkthroughs, teams, player habits and refreshed snapshots on desktop and mobile", {skip:browser ? false : "Set CHROME_BIN to Chromium or Chrome"}, async t => {
  const loads = new Map();
  const refreshHeaders = new Map();
  const server = createServer(async (req,res) => {
    const url = new URL(req.url,"http://localhost");
    if (url.pathname === "/") {
      res.setHeader("Content-Type","text/html");
      return res.end('<body><script>onmessage=e=>{if(e.origin===location.origin)document.body.append(e.data+";")}</script>' +
        [1100,360].map(w=>'<iframe style="width:'+w+'px;height:800px;border:0" src="/analytics?frame='+w+'"></iframe>').join(""));
    }
    if (url.pathname === "/v2/analytics/data") {
      res.setHeader("Content-Type","application/json");
      const frame = new URL(req.headers.referer).searchParams.get("frame");
      const part = Number(req.headers["x-analytics-part"] || 0);
      if (!refreshHeaders.has(frame)) refreshHeaders.set(frame, []);
      refreshHeaders.get(frame).push(req.headers["x-analytics-refresh"] ?? null);
      if (part === 0) loads.set(frame, (loads.get(frame) || 0) + 1);
      const report = loads.get(frame) <= 2 ? snapshot : refreshed;
      const request = report.generatedAt;
      if (part === 1 && (req.headers["x-analytics-request"] !== request || req.headers["x-analytics-guild"] !== report.guild.id)) {
        res.writeHead(409); return res.end("{}");
      }
      return res.end(JSON.stringify({snapshot:{...report,seriesGameplay:part===0 ? [] : report.seriesGameplay,
        players:part===0 ? report.players.slice(0,1) : report.players.slice(1)},
        viewer:"1",part,parts:2,request}));
    }
    if (url.pathname === "/v2/analytics/walkthrough") {
      if (req.headers["x-analytics-guild"]!==snapshot.guild.id) {res.writeHead(403);return res.end();}
      const page=walkthroughFixture(req.headers["x-walkthrough-item"]);
      res.setHeader("Content-Type","application/json");
      return res.end(JSON.stringify({request:"fixture",part:0,parts:1,data:gzipSync(JSON.stringify(page)).toString("base64")}));
    }
    if (url.pathname === "/check.mjs") {
      res.setHeader("Content-Type","text/javascript");
      const teams = Object.fromEntries([2,3,4].map(size => [size,rankLineups(players,"all",size)]));
      return res.end("(" + check.toString() + ")(" + JSON.stringify(teams) + ")");
    }
    if (url.pathname === "/analytics") {
      res.setHeader("Content-Type","text/html");
      // Distinguish the two headless clients at the fixture server.
      const html = (await readFile(new URL("analytics.html",root),"utf8")).replace('name="referrer" content="no-referrer"', 'name="referrer" content="same-origin"');
      return res.end(html.replace("</body>",'<script type="module" src="/check.mjs"></script></body>'));
    }
    if (!/^\/companion-assets\/[\w.-]+$/.test(url.pathname)) { res.writeHead(404); return res.end(); }
    const mime = { ".mjs":"text/javascript",".js":"text/javascript",".css":"text/css",".woff2":"font/woff2",".webp":"image/webp",".png":"image/png" };
    res.setHeader("Content-Type",mime[path.extname(url.pathname)] || "application/octet-stream");
    try { res.end(await readFile(new URL("." + url.pathname,root))); } catch { res.writeHead(404); res.end(); }
  });
  server.listen(0,"127.0.0.1");
  await once(server,"listening");
  t.after(() => new Promise(resolve => server.close(resolve)));
  const profile = await mkdtemp(path.join(tmpdir(),"norm-team-browser-"));
  t.after(() => rm(profile,{recursive:true,force:true,maxRetries:5,retryDelay:250}));
  const { stdout } = await promisify(execFile)(browser,["--headless","--disable-gpu","--no-sandbox","--disable-extensions",
    "--disable-background-networking","--no-first-run","--hide-scrollbars","--user-data-dir=" + profile,
    "--virtual-time-budget=7000","--dump-dom","http://127.0.0.1:" + server.address().port],
    {windowsHide:true,timeout:45000,maxBuffer:2<<20});
  assert.doesNotMatch(stdout,/fail [^;<]+;/);
  for (const width of [1100,360]) assert.ok(stdout.includes("pass " + width + ";"),stdout);
  for (const requests of refreshHeaders.values()) {
    assert.deepEqual(requests,[null,null,"1",null,"1",null],"only the first page of an explicit refresh asks for a new snapshot");
  }
});
