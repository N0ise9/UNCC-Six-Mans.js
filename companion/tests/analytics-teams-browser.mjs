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
const widths = [1440,1100,360];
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
  training:["ssl","elite","pro"].map((source,i)=>({size:2,source,matches:(i+1)*20,durationMs:3600000,recent:4,
    latest:"2026-12-01T12:00:00Z"})),
  generatedAt:"2026-12-08T12:00:00Z",players };
const refreshed = structuredClone(snapshot);
delete refreshed.walkthrough;
delete refreshed.training;
refreshed.generatedAt = "2026-12-08T12:06:00Z";
refreshed.players[0].styles.all.lowBoostPercent = 55;
refreshed.players[0].styles.all.boostAverage = 30;
refreshed.players[3].name = refreshed.players[4].name = "Teammate";

const recordings=[
  {id:"winter",startedAt:"2026-12-09T03:22:10Z",durationMs:12000,recorder:"Finisher",source:"replay",teamSize:3},
  {id:"summer",startedAt:"2026-07-08T03:22:10Z",durationMs:0,recorder:"Keeper",source:"live"},
  {id:"doubles",startedAt:"2026-06-18T03:22:10Z",durationMs:12000,recorder:"Finisher",source:"replay"},
  {id:"duel",startedAt:"2026-05-12T03:22:10Z",durationMs:12000,recorder:"Finisher",source:"series",teamSize:1},
  {id:"stats",startedAt:"2026-05-11T03:22:10Z",durationMs:12000,recorder:"Finisher",source:"live",teamSize:2},
  {id:"totals",startedAt:"2026-05-10T03:22:10Z",durationMs:12000,recorder:"Finisher",source:"live",teamSize:2},
  {id:"coached",startedAt:"2026-05-09T03:22:10Z",durationMs:52000,recorder:"Finisher",source:"both",teamSize:2},
];

// A newer host supplies one player's decision, two possible touches, a
// comparable earlier play and a separately measured example for their role.
function coachedMatch() {
  const frames=Array.from({length:53},(_,i)=>{
    const y=-1000+Math.round(1200*Math.sin((i-36)*.3));
    return {t:i*1000,ball:[0,y,93],cars:[
      {id:"one",p:[0,y-150,17],boost:36},{id:"two",p:[-500,y-1650,17]},
      {id:"near",p:[1450+Math.max(-600,Math.min(600,500*(i-36))),y,17]},{id:"far",p:[-1400,2800,17]},
    ]};
  });
  const roleWorkup={
    first:{decision:"control",title:"Control the ball",cue:"You had space.",compare:"Take a small touch."},
    last:{decision:"contain",title:"Protect the center",cue:"You were last.",compare:"Keep a route back."},
  };
  const marker=(t,title)=>({playerId:"one",t,title:"Control the ball",kind:"decision",options:[],
    context:{role:"first",zone:"defensive end"},roleWorkup,
    coach:{title,why:"The defender backed off to 14.5 m.",action:"Take one touch up the right side.",
      checkpoint:"Can you reach the second touch?"}});
  const carry=marker(36000,"Use the space on the right");
  carry.coach.relatedAt=22000;
  carry.recordedChoice=carry.coach.observed="You kept the ball close.";
  carry.history="Your team kept possession in 5 earlier plays.";
  carry.evidence={before:"You had a teammate behind you.",at:"The defender turned away.",after:"You moved upfield."};
  carry.sequence={playerId:"one",start:21000,decisionAt:36000,end:51000,title:"Around the first touch",steps:[
    {t:21000,text:"Build-up · A teammate moved back."},{t:36000,text:"Decision · You reached the ball."},
    {t:51000,text:"Afterward · Your team took a shot."}]};
  carry.options=["Keep it close","Play it ahead"].map((label,i)=>{
    const path=[0,.5,1].map(s=>({t:36000+s*1000,car:[0,-1150+s*400,17],ball:[0,-1000+s*(490+i*960),93]}));
    return {label,path,illustrated:true,contactAt:36000,target:{label:"Ball after the touch",p:path.at(-1).ball},
      outcome:i ? "Check who can reach the longer touch." : "Stay within reach of the ball."};
  });
  carry.insight={alternatives:carry.options.map(o=>({action:o.label,detail:o.outcome})),forecast:"An opponent may turn back."};
  function forecast(i) {
    const jump=i===24,start=frames[i],arrival={t:500,p:[120,start.ball[1]+400,jump ? 190 : 105]},
      bounce={t:1200,p:[500,start.ball[1]+1200,93]};
    const path=[{t:0,p:start.ball},arrival,bounce,{t:1800,p:[840,start.ball[1]+1500,120]}];
    return {source:"estimated",cue:"Arrive before it bounces.",path,meet:{...arrival,who:"you"},
      bounces:[{...bounce,surface:"ground"}],
      play:{label:"Push it wide",launchAt:jump ? 250 : undefined,contactAt:500,
        path:[...path.slice(0,2),{t:1800,p:[1600,start.ball[1]+1450,260]}],
        car:[{t:0,p:start.cars[0].p},{t:250,p:[40,arrival.p[1]-400,17]},
          {t:500,p:[80,arrival.p[1]-130,jump ? 115 : 17]},{t:1800,p:[1300,start.ball[1]+1290,17]}]}};
  }
  return {...recordings[6],frames,sampleMs:1000,standardPitch:true,pads:[],
    events:[{t:23400,label:"Touch",playerId:"near"},{t:51000,label:"Shot",playerId:"one"}],
    liveReads:[{playerId:"one",moments:[
      {t:22000,title:"Take the space",action:"Carry it upfield.",why:"The nearest opponent turned away.",
        watch:"Watch for the second challenger.",forecast:forecast(22)},
      {t:23000,title:"Get wide",action:"Steer toward the wall.",why:"Your teammate came across.",watch:"Look behind."},
      {t:24000,title:"Shield the ball",action:"Keep the ball close.",why:"Pressure is coming.",watch:"Check the gap.",forecast:forecast(24)},
    ]}],
    training:{sampled:72,comparisons:3,fitted:48,heldOut:24,decisions:145},
    proExamples:[{t:22000,playerId:"one",role:"first",scenario:"onBall",choice:"release",common:"keepClose",count:14,total:17},
      {t:36000,playerId:"one",role:"first",scenario:"onBall",choice:"keepClose",common:"keepClose",count:18,total:22}],
    players:[{id:"one",name:"Finisher",team:0,linked:true},{id:"two",name:"Keeper",team:0,linked:true},
      {id:"near",team:1,linked:false},{id:"far",team:1,linked:false}],
    suggestions:[{...marker(22000,"Turn upfield"),forecast:forecast(22)},carry],
    roleAnalysis:[{playerId:"one",groups:[{role:"first",scenario:"onBall",opportunities:1,choices:{advancedWithBall:1},
      examples:[{t:27000,roleWorkup,choice:"advancedWithBall",outcome:"ballAdvanced",outcomeMs:1800,
        review:{coach:marker(27000,"Use the inside lane").coach,forecast:{...forecast(27),play:undefined},options:[]}}]}]}]};
}

function walkthroughFixture(item) {
  if (["training/2/all","training/2/pro","training/2/pro/sample"].includes(item)) return {
    games:item==="training/2/all" ? 120 : 60,oldest:item.endsWith("/sample") ? "2024-12-12" : "2025-11-06",newest:"2026-05-18",
    decisions:[1,2].map(half=>({half,role:"first",situation:"onBall",action:"keepClose",plays:20,
      matches:12,positive:12,negative:1,covered:4,followed:10,later:7})),
    movements:[{half:1,direction:2,pressure:true,plays:64}]};
  if (item==="catalog/?day=&size=&offset=0&player=1") return {matches:[recordings[0]],total:126};
  if (item==="catalog/?day=&size=&offset=80&player=1") return {matches:[recordings[2]],total:126};
  if (item==="catalog/?day=2026-05-08&size=2&offset=0&player=1") return {matches:[recordings[6]],total:1};
  if (item==="catalog/?day=2026-05-08&size=3&offset=0&player=1") return {matches:[],total:0};
  if (item==="catalog/") return {matches:recordings.slice(0,1),nextCursor:"more"};
  if (item==="catalog/more") return {matches:recordings.slice(1),nextCursor:null};
  if (item==="game/coached") return coachedMatch();
  const players=[{id:"one",name:"Finisher",team:0,linked:true},{id:"anon",team:1,linked:false}];
  const detail={...recordings[1],players,frames:[],events:[],pads:[],suggestions:[]};
  if (item==="game/summer") return detail;
  if (item==="game/stats") return {...detail,...recordings[4],standardPitch:false,
    frames:[{t:0,cars:[],ball:null},{t:3000,cars:[],ball:null}],events:[{t:3000,playerId:"one",label:"Shot"}],
    players:[players[0],{id:"two",name:"Keeper",team:1,linked:true}],
    learning:[{playerId:"one",games:3,liveGames:3,counterGames:3,currentSummary:"You took 2 shots.",
      counterSummary:"You scored on 3 of 9 shots.",patterns:[]},
      {playerId:"two",games:0,currentSummary:"You made 2 saves.",patterns:[]}]};
  if (item==="game/totals") return {...detail,...recordings[5],standardPitch:true,
    learning:[{playerId:"one",games:1,liveGames:1,counterGames:1,counterSummary:"You recorded 4 touches.",patterns:[]}]};
  const frames=Array.from({length:13},(_,i)=>({t:i*1000,ball:[400,-900+i*150,260],cars:[
    {id:"one",p:[0,-1800+i*250,null]},{id:"anon",p:[-1000,2000,35]}]}));
  if (item==="game/duel") return {...detail,...recordings[3],frames,standardPitch:true,
    players:[players[0],{id:"two",name:"Keeper",team:1,linked:true}],
    learning:[{playerId:"one",games:1,liveGames:0,replayGames:1,seriesGames:0,pending:true,patterns:[]},
      {playerId:"two",games:0,pending:true,patterns:[]}],
    roles:[{playerId:"one",spans:[{t:0,end:12000,role:"solo"}],rotations:[]}],
    suggestions:[{t:2000,playerId:"one",kind:"decision",context:{role:"solo"},title:"Shoot or control the ball?",
      roleWorkup:{solo:{decision:"shot",title:"Shoot or control the ball?",cue:"The shot lane looks open.",
        compare:"Shoot if you can reach it. Otherwise keep your first touch close."}},
      options:[]},{t:9000,playerId:"one",kind:"decision",context:{role:"solo"},title:"Control the first touch",
      evidence:{before:" ",at:" You have time ",after:"The defender turned back to goal."},
      roleWorkup:{solo:{decision:"control",title:"Control the first touch",cue:"You have time.",
        compare:"Take a small touch.",advanced:"Watch the defender's turn."}},options:[]}]};
  if (item!=="game/winter" && item!=="game/doubles") throw Error("Unexpected walkthrough fixture request");
  // Older reports can have an extra support role for doubles. The UI must ignore it.
  const meta=item==="game/doubles" ? {...recordings[2],teamSize:2} : recordings[0];
  const sequence=meta.teamSize===3 ? {playerId:"one",start:1000,end:7000,title:"From defense to a goal",steps:[
    {t:1000,text:"The ball was in your end. An opponent had the shortest route to the ball by distance. You were between the ball and your goal."},
    {t:3000,text:"You covered the near post."},
    {t:7000,text:"Your teammate scored from midfield."}],lesson:"Your cover gave your teammate room to move."} : undefined;
  return {...detail,...meta,frames,standardPitch:true,pads:[{x:3072,y:4096,large:true}],
    sequences:sequence ? [sequence,{...sequence,playerId:"two",title:"Another player’s play"},
      {...sequence,playerId:"anon",title:"Not linked"}] : undefined,
    learning:meta.teamSize===3 ? [
      {playerId:"two",games:0,liveGames:0,replayGames:0,seriesGames:0,patterns:[]},
      {playerId:"three",games:4,patterns:[]},
      {playerId:"one",games:7,liveGames:2,replayGames:4,seriesGames:1,
        counterGames:1,counterSummary:"You scored on 2 of 8 shots.",
        level:"You usually played at a steady pace.",focus:"Check for cover before leaving the goal.",
        progression:{title:"First touches under pressure",detail:"Your team kept the next touch in 8 of 12 recent plays, up from 4 of 12.",
          next:"Watch for the second defender."},validation:"The estimates were checked on 20 later plays.",
        patterns:[{title:"Covering the middle",detail:"You stayed between the ball and goal in 5 of 8 plays.",
          next:"Check for cover before leaving the goal."},
          {title:"First touches",detail:"Your team reached 9 of 12 follow-ups.",next:"Watch for the second defender."}]},
    ] : undefined,
    lastBack:[{playerId:"one",observedSeconds:11,opportunities:2,challenge:1,shadow:1,unclear:0,
      examples:[{t:2000,decision:"challenge",cue:"Stepped out in front of a threatening carrier.",alternative:"Shadow the carrier.",
        evidence:{before:"An opponent carried the ball toward the middle."},
        tradeoff:"Protect the direct shot.",advanced:"Track the next touch."},{t:6000,decision:"shadow",cue:"Held the goal-side lane.",
        alternative:"Wait for cover.",tradeoff:"Delay instead of diving."}]}],
    roleAnalysis:[{playerId:"one",groups:[{role:"support",scenario:"attackingSupport",opportunities:3,
      choices:{stayedAvailable:3},outcomes:{teamShot:2,ballRetreated:1},
      afterChoice:{stayedAvailable:{teamShot:2,ballRetreated:1}},
      examples:[{t:6500,choice:"stayedAvailable",outcome:"teamShot",outcomeMs:1500,
        evidence:{before:"The ball moved toward your goal.",at:"Your teammate kept the ball close.",
          after:"The closest opponent turned away."},
        roleWorkup:{support:{title:"Stay open",cue:"Leave a passing lane",compare:"Don't crowd the first player.",
            guide:{label:"Goal-side cover",p:[200,-1200,20]}},
          last:{title:"Protect against a counter",cue:"Stay behind the play",compare:"Wait for cover."}}}]}]}],
    roles:[{playerId:"one",spans:[{t:0,end:2500,role:"first"},{t:3000,end:5500,role:"last"},
      {t:6000,end:11000,role:"support"}],rotations:[{t:3000,from:"first",role:"last",settleMs:1000}]}],
    players:[...players,{id:"two",name:"Keeper",team:1,linked:true},
      ...(meta.teamSize===3 ? [{id:"three",name:"Passer",team:0,linked:true}] : [])],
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
      history:meta.teamSize===3 ? "You stayed between the ball and goal in 5 of 8 earlier plays." : undefined,
      sequence,insight:meta.teamSize===3 ? {forecast:"The nearest opponent may turn away from the ball (68%).",
        alternatives:[{action:"Stay near the post",detail:"You could cover the direct shot."},
          {action:"Move out",detail:"You could leave the center open."}],
        takeaway:"Wait for a heavy touch before moving out.",basis:"Similar situations in earlier matches."} : undefined,
      evidence:meta.teamSize===3 ? {before:"An opponent moved down the wing.",at:"You were near the middle.",
        after:"The ball came across the goal."} : undefined,
      options:[{label:"Defend the near post",tactic:"cover",
        outcome:"Leaves a shorter route to the goal line.",target:{label:"Near post",p:[600,-3000,20]},path:[{t:3000,car:[0,-1050,null],ball:[400,-450,260]},
          {t:5000,car:[600,-3000,null],ball:[0,-1200,130]}]}]},
      {t:6000,playerId:"two",kind:"decision",title:"Keep the ball close",options:[]},
      ...(meta.teamSize===3 ? [
        {t:8000,playerId:"one",kind:"decision",context:{role:"support"},title:"Protect the counter",
          recordedChoice:"You kept moving upfield.",evidence:{before:"Your teammate had been behind you.",
            at:"Your teammate moved past you.",after:"You kept moving upfield."},
          roleWorkup:{support:{decision:"adapt",title:"Protect the counter",
            cue:"Your teammate pushed up early and left the middle open.",
            compare:"Turn back and cover the middle until a teammate recovers.",
            advanced:"Angle your turn to keep the opponent in view."}},options:[]},
        {t:10000,playerId:"two",kind:"decision",decision:"adapt",title:"Avoid a double challenge",
          cue:"Both cars approached the same ball.",detail:"Both cars approached the same ball.",
          compare:"Leave your teammate space and prepare for the next touch.",advanced:"Check your partner’s approach angle.",
          recordedChoice:"You turned toward your goal.",roleWorkup:{
            first:{title:"Pressure the carrier",cue:"Look for the lane",compare:"Contain or challenge."}},options:[]},
      ] : [])]};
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
    verify([...document.querySelectorAll("[data-view]")].slice(0,3).map(el=>el.dataset.view).join("/")==="overview/walkthrough/coaching",
      "Match walkthrough follows Overview and precedes Replay review");
    document.querySelector('[data-view="walkthrough"]').click();
    const walk=id=>byId("walk-"+id);
    // Step past a marker without relying on wall-clock animation timing.
    function withPlayback(run,button=walk("play")) {
      const raf=window.requestAnimationFrame;
      let frame;
      try {
        window.requestAnimationFrame=callback=>{frame=callback;return -1;};
        button.click();frame(0);run(ms=>frame(ms));
      } finally {
        if (walk("play").textContent==="Pause") walk("play").click();
        window.requestAnimationFrame=raf;
      }
    }
    const waitForWalk = ready => new Promise(resolve=>{
      if (ready()) return resolve();
      const obs=new MutationObserver(()=>{if(ready()){obs.disconnect();resolve();}});
      obs.observe(byId("dashboard"),{attributes:true,childList:true,characterData:true,subtree:true});
    });
    await waitForWalk(()=>!walk("game").hidden);
    const sideBySide=innerWidth>1100, narrowCoach=sideBySide || innerWidth<=700;
    const roleOptions=id=>[...walk(id).options].map(o=>o.value).join("/");
    const observationLabels=()=>[...walk("observations").querySelectorAll("dt")].map(el=>el.textContent).join("/");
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
    verify(!walk("history").hidden && walk("history-note").innerText.includes("5 of 8 earlier plays") &&
      !walk("evidence").innerText.includes("earlier plays"),"earlier play history is separate from this game's observations");
    const insight=walk("insight"),sequence=walk("sequence"),steps=walk("steps");
    const [stay,moveOut]=[...insight.querySelectorAll("dl>div")].map(el=>el.getBoundingClientRect());
    verify(!insight.hidden && insight.innerText.includes("Estimate from similar plays") && insight.innerText.includes("68%") &&
      !walk("evidence").innerText.includes("68%") && insight.innerText.includes("Wait for a heavy touch") &&
      insight.innerText.includes("Stay near the post") && insight.innerText.includes("leave the center open") &&
      (narrowCoach ? stay.bottom<=moveOut.top : stay.right<=moveOut.left) && document.documentElement.scrollWidth<=innerWidth,
      "estimates and tradeoffs are separate from facts and stack when the coaching column is narrow");
    const basis=insight.querySelector("details");
    verify(!basis.open && basis.textContent.includes("Similar situations in earlier matches."),"estimate basis available on demand");
    verify(!sequence.hidden && !sequence.open && sequence.innerText.includes("From defense to a goal") &&
      steps.childElementCount===3 && steps.querySelector("[aria-current=step]").textContent.includes("0:03"),
      "a decision links one collapsed key play with the current step marked");
    sequence.open=true;steps.querySelector("button").click();
    verify(walk("seek").value==="1000" && walk("moment").value==="c0" &&
      steps.querySelector("[aria-current=step]").textContent.includes("0:01") &&
      !walk("lesson").textContent && document.documentElement.scrollWidth<=innerWidth,
      "reviewing the lead-up preserves the selected decision without adding competing advice");
    steps.querySelectorAll("button")[1].click();
    verify(walk("coach-marks").childElementCount===2 && !walk("advanced").hidden && !walk("advanced").open &&
      walk("advanced-notes").textContent==="Check your approach angle." && !walk("role-tip").textContent &&
      walk("preview-option").options.length===1 && !walk("options").textContent.includes("Shooting lane") &&
      walk("coach-note").innerText.includes("A teammate can reach the ball first."),
      "the route keeps its own advice, advanced read and target without a conflicting role suggestion");
    const observations=walk("observations");
    const [before,at,after]=[...observations.children].map(item=>item.getBoundingClientRect());
    verify(!walk("evidence").hidden && observationLabels()==="Before/At 0:03/After" &&
      observations.innerText.includes("The ball came across the goal.") &&
      !walk("options").textContent.includes("The ball came across the goal.") &&
      !walk("coach-note").textContent.includes("The ball came across the goal.") &&
      (narrowCoach ? before.bottom<=at.top && at.bottom<=after.top : before.right<=at.left && at.right<=after.left),
      "recorded observations follow the play in order, distinct from advice and projections on both layouts");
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
    verify(walk("clock").textContent==="0:01 / 0:12" && walk("moment").value==="" && walk("history").hidden &&
      walk("evidence").hidden && !observations.childElementCount,"reverse seek clears the previous decision and its context");
    verify(!walk("quality") && !walk("touch-average") && !walk("report-skill").querySelector('[value="touches"]') &&
      !/Ball touch quality|85 \/ 100|Recorded touch|How touches are graded/.test(byId("walkthrough").textContent),
      "older reports containing touch grades cannot surface the removed rating or touch picker");
    verify(insight.hidden && !insight.childElementCount && sequence.hidden && !steps.childElementCount,
      "reverse seek clears estimates and key plays");
    verify(!document.querySelector('[data-view="coach-report"]') && !byId("walkthrough").hidden &&
      !walk("coach-report").hidden && !walk("coach-report").open &&
      walk("notebook").contains(walk("report-player")) && walk("notebook").contains(walk("moment")) &&
      walk("notebook").contains(walk("decision-panel")) && walk("notebook").previousElementSibling.contains(walk("playback")) &&
      walk("decision-panel").nextElementSibling===walk("coach-report"),
      "one walkthrough tab keeps the player, moment, decision and summary together beside the map controls");
    verify(walk("report-summary").textContent.includes("2 last-back situations") &&
      walk("report-examples").querySelectorAll("button").length===2,
      "specialized role evidence stays in the coaching summary");
    verify([...walk("moment").options].some(o=>o.text.includes("Goal")) &&
      [...walk("moment").options].some(o=>o.text.includes("Hold the near post")) &&
      !walk("report-tactics").querySelector("article"),"moments share one picker, not a card grid");
    change(walk("moment"),"e0");
    verify(walk("coach-note").textContent==="Recorded match event." && walk("seek").value==="7000",
      "selecting an event opens the single review panel");
    const plays=walk("moment").querySelector("optgroup");
    verify(plays.label==="Key plays" && plays.childElementCount===1 && plays.innerText.includes("From defense to a goal"),
      "only the selected linked player’s key plays appear before other moments");
    change(walk("moment"),plays.firstChild.value);
    verify(walk("seek").value==="1000" && sequence.open && !sequence.hidden && insight.hidden &&
      walk("coaching-title").innerText.includes("From defense to a goal") && steps.innerText.includes("scored from midfield") &&
      sequence.innerText.split("Your cover gave your teammate room").length===2,
      "a key play opens directly at the first recorded step");
    withPlayback(step=>{
      step(2500);
      verify(walk("moment").value==="p0" && steps.querySelector("[aria-current=step]").innerText.includes("near post"),
        "playing through a marker follows the selected sequence without opening a different decision");
    });
    steps.querySelectorAll("button")[2].click();
    verify(walk("seek").value==="7000" && walk("live-event").textContent.includes("Goal") &&
      walk("map-preview").hidden,"key play steps seek to the recorded outcome");
    change(walk("report-role"),"first");
    verify(walk("moment").disabled && sequence.hidden && !walk("coach-marks").childElementCount,
      "role filter hides match-wide plays and decisions in other roles");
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
    const learning=walk("learning");
    const sourceCounts=()=>[...learning.querySelectorAll(".walk-match-sources li")].map(item=>item.textContent).join("/");
    verify(sourceCounts()==="2 live only/4 with replays/1 series game","history distinguishes live, replay and recognized series games");
    verify(learning.innerText.includes("1 of 7 matches had stats only") && learning.innerText.includes("2 of 8 shots"),
      "games with stats only are a subset of earlier matches");
    const learningHelp=learning.querySelector("details");
    verify(!learningHelp.open && learningHelp.querySelector("summary").textContent==="How coaching adapts",
      "explanation is available without crowding the coaching summary");
    learningHelp.open=true;
    verify(["earlier 3v3 matches","active pairings on this server","shots, touches and boost","without positions",
      "With tracked positions","three seconds","practice focus",
      "anonymous group averages","doesn’t estimate rank","without counting the game twice","checked on 20 later plays"].every(s=>learningHelp.innerText.includes(s)) &&
      document.documentElement.scrollWidth<=innerWidth,"the explanation describes comparison limits on desktop and mobile");
    learningHelp.open=false;
    const [cover,touches]=[...learning.querySelectorAll("article")].map(el=>el.getBoundingClientRect());
    verify(!learning.hidden && learning.innerText.includes("Finisher") && learning.innerText.includes("7 comparable 3v3 matches") &&
      learning.innerText.includes("steady pace") && learning.innerText.includes("Practice focus") &&
      learning.innerText.split("Check for cover before leaving the goal.").length===2 &&
      learning.innerText.includes("5 of 8 plays") && learning.innerText.split("Watch for the second defender.").length===2 &&
      learning.innerText.includes("First touches under pressure") && learning.innerText.includes("up from 4 of 12") &&
      (narrowCoach ? cover.bottom<=touches.top : cover.right<=touches.left) && document.documentElement.scrollWidth<=innerWidth,
      "selected player history summarizes comparable matches, measured level and distinct practice ideas at both widths");
    walk("last-back").open=true;
    walk("report-examples").querySelector("button").click();
    verify(walk("seek").value==="2000" && walk("advanced-notes").textContent.includes("Track the next touch.") &&
      walk("coaching-title").textContent.includes("3rd man") && walk("coaching-title").textContent.includes("Stepped toward the ball") &&
      observationLabels()==="Before" && observations.textContent.includes("carried the ball"),
      "last-back clips use the recorded movement and only the available observations");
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
      walk("history").hidden && !walk("history-note").textContent && learning.innerText.includes("7 comparable 3v3 matches") &&
      walk("evidence").hidden && !observations.childElementCount && insight.hidden && sequence.hidden &&
      !walk("options").textContent.includes("Defend the near post") &&
      walk("seek").value==="3000","correction changes advice without editing observed rotations or moving the replay");
    change(walk("report-skill"),"support");
    verify(walk("moment").options.length===2 && walk("moment").options[1].text.includes("Cover the next touch"),
      "skill and moment selector follow the corrected role's decision");
    roleChoice.value="";roleChoice.dispatchEvent(new Event("change"));
    verify(walk("moment").disabled && walk("coaching-title").textContent.includes("Hold the near post") &&
      !walk("role-tip").textContent && !walk("history").hidden && !insight.hidden && !sequence.hidden &&
      walk("map-preview").textContent==="Play alternative" &&
      walk("advanced-notes").textContent==="Check your approach angle." && observationLabels()==="Before/At 0:03/After",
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
      observations.innerText.includes("Your teammate kept the ball close.") &&
      observations.innerText.includes("The closest opponent turned away.") &&
      walk("coach-note").textContent.includes("team shot"),"measured play opens its evidence and advice");
    const mapGuide=walk("options").querySelector("button");
    verify(mapGuide?.textContent==="Show position on maps","a grounded role guide is distinct from a simulated route");
    verify(walk("map-preview").textContent==="Show position","static alternative is next to the replay controls");
    walk("map-preview").click();
    verify(walk("legend").textContent.includes("Goal-side cover") &&
      !walk("legend").textContent.includes("Projected player and ball") && walk("play").textContent==="Play",
      "static positioning guide draws on the paused maps without a simulated ball");
    change(walk("role-choice"),"last");
    verify(!walk("options").childElementCount && walk("map-preview").hidden,
      "a role read without a route doesn't invent a map preview or imply missing evidence");
    walk("report-log").click();
    verify(walk("report-log").disabled && walk("report-progress").textContent.includes("1 of 5") &&
      walk("report-progress").textContent.includes("1 of 2"),"practice tally counts a chosen match once");
    const teamSkill=walk("report-skill").querySelector('[value="team"]');
    verify(!teamSkill.hidden && !teamSkill.disabled && teamSkill.text==="Team decisions",
      "team decisions are available for a confirmed team game");
    change(walk("report-skill"),"team");
    verify(walk("moment").options.length===2 && walk("coach-marks").childElementCount===1 &&
      walk("moment").options[1].text.includes("Protect the counter"),"team decisions isolate a teammate adjustment");
    walk("coach-marks").querySelector("button").click();
    const parts=[...walk("role-tip").children].map(el=>el.textContent);
    verify(parts[0]==="Team decision" && parts[1].includes("pushed up early") &&
      parts[2]==="How to adjust" && parts[3].includes("cover the middle") &&
      walk("recorded-choice").innerText==="You kept moving upfield." && observationLabels()==="Before/At 0:08" &&
      !walk("coach-note").textContent && !walk("options").childElementCount && walk("map-preview").hidden &&
      walk("advanced-notes").textContent.includes("Angle your turn") && document.documentElement.scrollWidth<=innerWidth,
      "team assessments and suggested responses are separate from recorded movement and repeated facts");
    change(walk("report-player"),"three");
    verify(!learning.hidden && learning.innerText.includes("4 comparable 3v3 matches") &&
      !sourceCounts() && !learning.querySelector(".walk-match-sources"),
      "an older profile without source counts keeps its history without inheriting another player's totals");
    change(walk("report-player"),"two");
    verify(learning.innerText.includes("Keeper") && learning.innerText.includes("No earlier 3v3 matches") &&
      learning.innerText.includes("only the current recording") && !learning.innerText.includes("Finisher") &&
      !learning.querySelector("article,details,.walk-match-sources"),
      "a player with no comparable recordings starts with this match alone");
    change(walk("report-role"),"unknown");
    verify(walk("moment").options.length===2 && walk("moment").options[1].text.includes("Avoid a double challenge"),
      "role ambiguity keeps standalone teammate reads available");
    const unassigned=walk("role-workups").querySelector("details");
    verify(unassigned.querySelector("summary").textContent==="Team decisions · Role unclear (1)" &&
      unassigned.textContent.split("Both cars approached the same ball.").length===2,
      "the coaching summary lists an overlap without inventing an order or repeating the cue");
    unassigned.open=true;unassigned.querySelector("button").click();
    verify(walk("role-now").textContent==="Role unclear" && walk("role-tip").innerText.includes("Leave your teammate space") &&
      walk("decision-panel").innerText.split("Both cars approached the same ball.").length===2 &&
      !walk("evidence").hidden && walk("recorded-choice").innerText==="You turned toward your goal." &&
      !observations.childElementCount && walk("map-preview").hidden,
      "standalone team decisions show one cue, the response and a recorded choice even without extra observations");
    change(walk("role-choice"),"first");
    verify(walk("moment").disabled && !walk("recorded-choice").textContent && walk("evidence").hidden &&
      !walk("role-workups").textContent.includes("Team decisions · Role unclear") &&
      !walk("role-tip").textContent.includes("Team decision") && walk("role-tip").textContent.includes("Contain or challenge."),
      "an edited role uses its own workup and clears the previous team assessment");
    change(walk("role-choice"),"");
    verify(!walk("moment").disabled && walk("role-tip").textContent.includes("Leave your teammate space"),
      "resetting an unclear role restores the observed team decision");
    document.querySelector('[data-view="walkthrough"]').click();
    verify(!byId("walkthrough").hidden &&
      (walk("fields").compareDocumentPosition(walk("coach-report"))&Node.DOCUMENT_POSITION_FOLLOWING),
      "same report stays available under the walkthrough map");
    walk("more").click();
    await waitForWalk(()=>walk("match").options.length===7);
    verify(walk("match").options[1].text.includes("11:22:10 PM EDT") && walk("more").hidden,"older games use Eastern daylight time");
    const fields=[walk("top"),walk("3d")].map(el=>el.getBoundingClientRect());
    verify((innerWidth<700 ? fields[0].bottom<=fields[1].top : fields[0].right<=fields[1].left) &&
      document.documentElement.scrollWidth<=innerWidth,"two fields are adjacent on desktop and stack on mobile");
    const mapMode=name=>byId("walk-fields").querySelector('[data-map-view="'+name+'"]');
    const timeBefore=walk("seek").value;
    for (const [index,id] of ["top","3d"].entries()) {
      mapMode(id).click();
      const rect=walk(id).getBoundingClientRect();
      verify(rect.width*rect.height>fields[index].width*fields[index].height &&
        mapMode(id).getAttribute("aria-pressed")==="true" && walk("seek").value===timeBefore &&
        walk(id==="top" ? "3d":"top").closest("figure").hidden,"focus mode enlarges "+id+" and keeps the playhead");
    }
    mapMode("both").click();
    change(walk("match"),"doubles");await waitForWalk(()=>!walk("game").hidden);
    walk("coach-marks").querySelector("button").click();
    verify(walk("match").selectedOptions[0].text.startsWith("2v2") && walk("format").textContent==="2v2" &&
      learning.hidden && !learning.childElementCount && walk("history").hidden &&
      !teamSkill.hidden && !walk("report-skill").value && walk("evidence").hidden && !observations.childElementCount &&
      roleOptions("role-choice")==="/first/last" && roleOptions("report-role")==="/first/last/unknown" &&
      walk("role-now").textContent==="2nd man · Last defender" &&
      !walk("role-workups").textContent.includes("Support") && !walk("role-workups").textContent.includes("3rd man") &&
      !walk("report-progress").textContent.includes("1 of 5"),
      "doubles uses a single second/last role and separate practice history, even with an old catalog");
    change(walk("report-player"),"two");
    verify(walk("advanced").hidden && walk("role-edit").hidden && walk("coach-marks").childElementCount===1,
      "changing players clears the prior player's advice");
    walk("seek").value=0;walk("seek").dispatchEvent(new Event("input"));
    withPlayback(step=>{
      step(3500);
      verify(walk("coaching-title").textContent==="Decision review","autoplay skips other players' recommendations");
      step(6500);
      verify(walk("coaching-title").textContent.includes("Keeper") && walk("moment").value==="c1",
        "autoplay follows the selected player");
    });
    walk("coach-marks").querySelector("button").click();
    verify(walk("coaching-title").textContent.includes("Keeper") && walk("seek").value==="6000",
      "coaching markers are specific to the selected player");
    change(walk("match"),"duel");await waitForWalk(()=>!walk("game").hidden);
    verify(!walk("coach-report").open,"loading another recording resets expanded match summaries");
    walk("coach-report").open=true;
    change(walk("report-skill"),"ground");
    verify(walk("coach-marks").childElementCount===2,
      "ground skill filters include shot and first-touch decisions without a projected route");
    walk("coach-marks").querySelector("button").click();
    verify(walk("format").textContent==="1v1" && walk("role-now").textContent==="Solo" &&
      learning.innerText.includes("1 comparable 1v1 match recorded") && learning.innerText.includes("still being processed") &&
      sourceCounts()==="1 with a replay" &&
      roleOptions("report-role")==="/solo" && walk("role-picker").hidden && walk("last-back").hidden &&
      walk("role-tip").innerText.includes("keep your first touch close.") && walk("advanced").hidden &&
      !walk("role-workups").textContent.includes("role changes") &&
      walk("report-skill").querySelector('[value="support"]').hidden && teamSkill.hidden && teamSkill.disabled,
      "duels offer solo decisions without teammate advice, corrections or handoff counts");
    change(walk("moment"),"c1");
    verify(walk("role-tip").textContent.includes("Take a small touch.") &&
      walk("advanced-notes").textContent.includes("Watch the defender's turn.") &&
      observationLabels()==="After" && observations.innerText.includes("The defender turned back to goal.") &&
      walk("role-workups").textContent.includes("Control the first touch"),
      "first-touch context omits gaps and evidence already stated in the recommendation");
    change(walk("report-player"),"two");
    verify(learning.innerText.includes("Earlier 1v1 matches are still being processed") &&
      !learning.innerText.includes("No earlier"),"pending history is distinct from an empty history");
    walk("coach-report").open=false;
    change(walk("match"),"stats");await waitForWalk(()=>!walk("game").hidden);
    verify(walk("fields").hidden && walk("legend").hidden && walk("role-now").hidden &&
      walk("last-back").hidden && !walk("role-workups").childElementCount && walk("decision-panel").hidden &&
      walk("filters").hidden && !walk("coach-report").hidden && walk("coach-report").open && !learning.hidden &&
      learning.innerText.includes("This match · Finisher") && learning.innerText.includes("You took 2 shots.") &&
      learning.innerText.includes("All 3 matches had stats only, with no tracked positions.") &&
      learning.innerText.includes("You scored on 3 of 9 shots.") && sourceCounts()==="3 live only" &&
      walk("gap").innerText.includes("no car or ball positions") && walk("gap").innerText.includes("add maps") &&
      document.documentElement.scrollWidth<=innerWidth,
      "live stats support coaching even when the pitch and positions are missing");
    change(walk("moment"),"e0");
    verify(!walk("play").disabled && !walk("decision-panel").hidden && walk("seek").value==="3000" &&
      walk("coach-note").innerText==="Recorded match event.","recorded events remain reviewable without maps");
    change(walk("report-player"),"two");
    verify(walk("decision-panel").hidden && learning.innerText.includes("This match · Keeper") &&
      learning.innerText.includes("You made 2 saves.") && learning.innerText.includes("No earlier 2v2 matches") &&
      !learning.innerText.includes("shots"),"new players can review this game's stats without another player's history");
    change(walk("match"),"totals");await waitForWalk(()=>!walk("game").hidden);
    verify(walk("playback").hidden && walk("role-now").hidden && walk("last-back").hidden && !learning.hidden &&
      learning.innerText.includes("That match had stats only") && learning.innerText.includes("4 touches") &&
      !learning.innerText.includes("This match ·"),"a known pitch cannot imply movement or roles from totals alone");
    change(walk("match"),"summer");await waitForWalk(()=>walk("fields").hidden && !walk("game").hidden);
    verify(walk("format").textContent==="Format unknown" && walk("role-now").hidden &&
      walk("coach-report").hidden && walk("report-role").parentElement.hidden && teamSkill.hidden && teamSkill.disabled,
      "unconfirmed formats do not reuse the previous recording's role controls");
    verify(walk("play").disabled && !walk("coach-marks").childElementCount && !walk("options").childElementCount,"scoreboard-only game clears old advice and positions");
    verify(!walk("quality") && insight.hidden && sequence.hidden,"an older host response has no stale play context or grades");
    verify(walk("gap").textContent.includes("only the live recording") && !walk("replay-help").hidden &&
      walk("replay-help").textContent.includes("Match History") && walk("replay-help").textContent.includes("Choose replay files"),
      "empty live recording explains how the recorder can recover the maps");

    change(walk("match"),"coached");await waitForWalk(()=>!walk("game").hidden);
    const viewer=walk("viewer").getBoundingClientRect(),notebook=walk("notebook").getBoundingClientRect();
    verify((sideBySide ? viewer.right<=notebook.left : viewer.bottom<=notebook.top) &&
      document.documentElement.scrollWidth<=innerWidth,"maps and coaching share the desktop view and stack on smaller screens");
    verify(walk("prev").disabled && !walk("next").disabled && walk("seek").value==="22000" &&
      walk("coaching-title").textContent==="Turn upfield","open on the selected player's first coached decision");
    verify(!walk("flight").hidden && walk("flight-cue").textContent.includes("Arrive before") &&
      walk("flight-cue").textContent.includes("estimated") && walk("play").textContent==="Play simulation" &&
      walk("flight-marks").innerText.includes("Touch +0.5 s") && walk("read-title").innerText==="Turn upfield" &&
      walk("notebook").innerText.split("Take one touch up the right side.").length===2 && walk("read-show").hidden,
      "the decision shows a timed forecast and one recommendation shared with the current read");
    const beforeFlight=[walk("top").toDataURL(),walk("3d").toDataURL()];
    walk("flight-marks").querySelector("button").click();
    verify(walk("flight-clock").textContent==="0.50 / 1.80 s" && walk("seek").value==="22000" &&
      walk("flight-cue").textContent.includes("sideways") &&
      beforeFlight[0]!==walk("top").toDataURL() && beforeFlight[1]!==walk("3d").toDataURL(),
      "jump to a simulated touch on both maps without revealing later recorded frames");
    change(walk("speed"),"0.5");
    withPlayback(step=>{
      step(1000);
      verify(walk("flight-seek").value==="1000" && walk("seek").value==="22000","simulation follows playback speed");
      step(3500);
      verify(walk("play").textContent==="Replay simulation" && walk("flight-seek").value==="1800",
        "simulation stops at the end of its forecast");
    });
    change(walk("speed"),"1");
    withPlayback(step=>{
      step(1250);
      verify(walk("legend").textContent.includes("Ball if untouched") && walk("flight-marks").textContent.includes("Ground +1.2 s") &&
        walk("flight-marks").textContent.includes("You +0.5 s") && !walk("legend").textContent.includes("Projected car") &&
        document.documentElement.scrollWidth<=innerWidth,"untouched path shows a possible arrival and bounce on narrow and wide screens");
    },walk("options").querySelectorAll("button")[1]);
    walk("flight-seek").value="300";walk("flight-seek").dispatchEvent(new Event("input"));
    verify(walk("flight-clock").textContent==="0.30 / 1.80 s" && walk("seek").value==="22000","scrub just the forecast");
    withPlayback(step=>{
      step(990);
      verify(walk("flight").hidden && walk("read-title").innerText==="Turn upfield","the next read never appears early");
      step(1010);
      verify(walk("read-title").innerText==="Get wide" && walk("read-show").hidden,"playback follows the selected player's current situation");
      step(1400);
      verify(!walk("read-title").innerText && walk("read-action").innerText.includes("enough information"),
        "a recorded touch ends a read even before the next sample");
    },walk("original"));
    walk("seek").value="24500";walk("seek").dispatchEvent(new Event("input"));
    verify(walk("read-title").innerText==="Shield the ball" && !walk("read-show").hidden && !walk("moment").value,
      "a player can review play between selected highlights");
    walk("read-show").click();
    verify(!walk("flight").hidden && walk("seek").value==="24000" && walk("preview-option").options.length===2 &&
      walk("read-show").getAttribute("aria-pressed")==="true","inspect a read from its exact sample time");
    walk("flight-marks").querySelector("button").click();
    verify(walk("flight-marks").querySelector('[aria-current="true"]').textContent==="Jump +0.25 s" &&
      walk("flight-seek").value==="250","a jump marker locates takeoff on the same timeline as the touch");
    withPlayback(step=>{
      step(1100);
      verify(walk("flight").hidden && walk("seek").value==="25100" && !walk("read-title").innerText,
        "return from a live simulation to the recording, expiring stale advice");
    },walk("original"));
    change(walk("moment"),"c0");
    walk("next").click();
    verify(walk("seek").value==="27000" && walk("coaching-title").textContent==="Use the inside lane" &&
      !walk("flight").hidden && walk("legend").textContent.includes("Ball if untouched"),
      "measured examples are included in the same chronological navigation");
    walk("next").click();
    const atCarry=()=>walk("moment").value==="c1" && walk("coaching-title").textContent==="Use the space on the right";
    verify(atCarry() && walk("next").disabled && walk("coach-note").innerText.includes("14.5 m") &&
      walk("action").innerText.includes("right side") && walk("checkpoint").innerText.includes("second touch") &&
      walk("observed").innerText.split("You kept the ball close.").length===2 && !walk("role-tip").textContent &&
      !walk("analysis").open && walk("history-note").textContent.includes("5 earlier plays") &&
      !walk("insight").querySelector("dl"),"one cue, observation and replay check with evidence available on demand");
    verify(walk("flight").hidden && walk("play").textContent==="Play" && walk("legend").textContent.includes("Projected car") &&
      walk("legend").textContent.includes("Projected ball") && walk("legend").textContent.includes("Possible touch"),
      "the first illustrated route is visible on selection without starting playback");
    const views=()=>[walk("top").toDataURL(),walk("3d").toDataURL()];
    const weights=walk("options").querySelectorAll("button"),routes=[];
    verify(weights.length===2 && walk("preview-option").options.length===2,"choose either illustrated touch");
    for (const button of weights) withPlayback(step=>{
      step(750);routes.push(views());step(1100);
      verify(atCarry() && walk("play").textContent==="Play" && walk("seek").value==="37000" &&
        walk("preview-option").selectedOptions[0].text===button.dataset.alternative,
        "map selector follows the chosen touch and pauses at its endpoint");
    },button);
    verify(routes[0].every((image,i)=>image!==routes[1][i]),"both maps distinguish the two projected touches");
    withPlayback(step=>{
      verify(walk("seek").value==="21000","build-up uses the measured lead-in");
      step(7000);verify(atCarry(),"crossing an earlier marker preserves the reviewed decision");
      step(16000);
      verify(atCarry() && walk("play").textContent==="Play" && walk("seek").value==="36000",
        "build-up stops at the decision");
    },walk("lead"));
    withPlayback(step=>{
      step(16000);
      verify(atCarry() && walk("play").textContent==="Play" && walk("seek").value==="51000",
        "follow-up stops at the end of the decision window");
    },walk("follow"));
    walk("freeze").click();
    verify(walk("seek").value==="36000" && walk("play").textContent==="Play" && atCarry(),
      "freeze returns to the decision");
    walk("compare").click();
    verify(walk("seek").value==="22000" && walk("compare").hidden,"compare goes back to the related earlier play");
    change(walk("moment"),"c1");walk("prev").click();
    verify(walk("seek").value==="27000","previous returns to the neighboring role example");
    walk("next").click();change(walk("role-choice"),"last");
    verify(walk("instruction").hidden && walk("observed").hidden && walk("history").hidden && walk("compare").hidden &&
      walk("map-preview").hidden && walk("coaching-title").textContent.includes("Protect the center"),
      "an alternate role does not inherit the personalized plan or preview");
    change(walk("role-choice"),"");change(walk("report-player"),"two");
    verify(walk("read").hidden && walk("flight").hidden,"no prediction or live coaching leaks to the next player");
    verify(!walk("action").textContent && !walk("observed").textContent && !walk("history-note").textContent &&
      !walk("options").childElementCount && !walk("coach-marks").childElementCount && walk("film").hidden,
      "switching player clears personalized text and map actions together");
    verify(!walk("pros-list").querySelector("button"),"pro links are specific to the selected player");
    change(walk("report-player"),"one");
    walk("pros").open=true;
    const examples=walk("pros-list").querySelectorAll("button");
    verify(examples.length===2 && examples[0].textContent.includes("Different") && examples[1].textContent.includes("Same"),
      "show both agreements and differences in the professional sample");
    examples[1].click();
    verify(walk("seek").value==="36000" && walk("coach-note").textContent.includes("18 of 22"),"same choice opens at the correct timestamp");
    document.querySelector('[data-view="training"]').click();
    await waitForWalk(()=>!byId("training-detail").hidden);
    const training=id=>byId("training-"+id);
    verify(training("totals").textContent.includes("120") && training("moves").textContent.includes("64") &&
      training("actions").textContent.includes("70% favorable later") && training("usage").textContent.includes("145") &&
      byId("player").closest(".filters").hidden && document.documentElement.scrollWidth<=innerWidth,
      "training separates all accepted matches from the last walkthrough, with no profile filters or overflow");
    change(training("source"),"pro");
    await waitForWalk(()=>!training("detail").hidden);
    verify(training("cohort").textContent.includes("60 accepted matches"),"pro group has a separate breakdown");
    change(training("sample"),"sample");
    await waitForWalk(()=>!training("detail").hidden);
    verify(training("cohort").textContent.includes("2024-12-12"),"a whole-library sample can reach older games");
    change(training("role"),"last");
    verify(training("actions").textContent.includes("No measured decisions"),"roles with no data do not inherit first player actions");
    change(training("size"),"1");
    verify(training("loading").textContent.includes("No games") && training("detail").hidden,"empty mode has no stale chart");
    training("usage").querySelector("button").click();
    verify(!byId("walkthrough").hidden && walk("seek").value==="22000" && walk("coach-note").textContent.includes("14 of 17") &&
      walk("coach-note").textContent.includes("played the ball ahead"),"training example reopens the selected decision in the original match");
    document.querySelector('[data-view="overview"]').click();
    document.querySelector('.filters [data-walkthrough-link="player"]').click();
    await waitForWalk(()=>!walk("game").hidden && !walk("find").disabled);
    walk("find").click();
    verify(walk("library").open && walk("player").value==="1" && walk("page").max==="4" &&
      walk("library").scrollWidth<=walk("library").clientWidth,"dialog opens with the linked profile and a direct page jump");
    walk("page").value="3";walk("page-controls").requestSubmit();
    await waitForWalk(()=>walk("results-status").textContent.includes("81–81"));
    verify(walk("match").value==="winter" && walk("results").textContent.includes("Jun"),"browsing a distant page preserves playback");
    walk("day").value="2026-05-08";walk("size").value="3";walk("search").requestSubmit();
    await waitForWalk(()=>walk("results-status").textContent.includes("No matches"));
    verify(!walk("results").childElementCount,"no stale matches on an empty day");
    walk("size").value="2";walk("search").requestSubmit();
    await waitForWalk(()=>walk("results").querySelector("button"));
    verify(walk("results").textContent.includes("May 8") && walk("page-controls").hidden,"search uses Eastern calendar day");
    walk("results").querySelector("button").click();
    await waitForWalk(()=>!walk("game").hidden);
    verify(!walk("library").open && walk("match").value==="coached","open selected recording without loading intermediate pages");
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
    verify(!byId("overview").textContent.includes("Show me three plays") && !byId("coach-preview"),"overview omits the old coaching banner");
    document.querySelector('[data-view="coaching"]').click();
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
    verify(document.querySelector('[data-view="walkthrough"]').hidden &&
      [...document.querySelectorAll("[data-walkthrough-link]")].every(el=>el.hidden),
      "snapshots without walkthrough support hide the tab and shortcuts");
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
        widths.map(w=>'<iframe style="width:'+w+'px;height:800px;border:0" src="/analytics?frame='+w+'"></iframe>').join(""));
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
      // Distinguish the headless clients at the fixture server.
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
  for (const width of widths) assert.ok(stdout.includes("pass " + width + ";"),stdout);
  for (const requests of refreshHeaders.values()) {
    assert.deepEqual(requests,[null,null,"1",null,"1",null],"only the first page of an explicit refresh asks for a new snapshot");
  }
});
