import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";
import { gzipSync } from "node:zlib";
import { createRequire } from "node:module";

// A complete 48-second recording. Blue repeatedly advances into pressure and
// turns back, with one tracked partner covering and two tracked opponents.
function lineup(start, size, guest) {
  const point = (X,Y,Z=17) => ({X,Y,Z});
  const track = [-1700,-1100,-500,100,700,1300,1900,1400,800,100,-500,-1100];
  return Array.from({length:48}, (_,second) => {
    const phase = second % track.length, y = track[phase], pressure = phase>=6;
    const carrier = {...point(0,y-(pressure ? 1350 : 220)),car:{Boost:40}};
    const cover = {...point(900,y-1800),car:{Boost:30}};
    const teammates = [{...(guest ? carrier : cover),slot:0,...(guest && {walkthroughPlayer:guest})}];
    const opponents = [
      {...point(pressure ? 400 : 1600,y+310),slot:0},
      {...point(-800,3300),slot:1},
    ];
    if (size===3) {
      teammates.push({...point(-1200,y-1000),slot:1});
      opponents.push({...point(2600,1400),slot:2});
    }
    return {kind:"playerContext",utc:new Date(start+second*1000).toISOString(),second,
      selfTeam:0,teamSize:size,opponentSize:size,self:guest ? cover : carrier,
      teammates,opponents,ball:point(0,y,93)};
  });
}

export async function testWalkthroughHistory(db, {buildWalkthroughPage,buildWalkthroughMatch,indexWalkthroughHistory,readCoachingMatch},
  indexContext) {
  const guild=randomUUID(), otherGuild=randomUUID(), base=Date.UTC(2026,9,2);
  const time = minute => base+minute*60000;
  async function member(server,name) {
    const id=randomUUID(), link=randomUUID();
    await db.query(`INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link,discord_username)
      VALUES ($1,$2,$3,$4,$5,$3)`,[id,server,name,"fixture-"+name,link]);
    return {id,link,name};
  }
  const player=await member(guild,"wing"), partner=await member(guild,"partner");
  const neighbor=await member(otherGuild,player.name);
  const chat=(options={},server=guild)=>readCoachingMatch(db,server,player.name,options);
  async function observations(owner,capture,start,size,guest) {
    const frames=lineup(start,size,guest);
    await db.query(`INSERT INTO norm_stats.player_context_evidence
      (member_id,game_key,capture,source,minute,observations,gzip) VALUES ($1,$2,$2,'replay',0,$3,$4)`,
      [owner.id,capture,frames.length,gzipSync(JSON.stringify(frames))]);
  }
  async function replay(owner,minute,{size=2,sharedGame=randomBytes(32).toString("hex"),guest,summaryOnly=false}={}) {
    const capture=randomUUID(), start=time(minute);
    await db.query(`INSERT INTO norm_stats.replay_summaries(member_id,capture,started_at,scoreboard,context)
      VALUES ($1,$2,$3,'{}',$4)`,[owner.id,capture,new Date(start),
      {arena:"Stadium_P",durationMs:48000,exactStart:true,blue:size,orange:size,sharedGame}]);
    let ref;
    if (guest) {
      ref=randomUUID();
      await db.query(`INSERT INTO norm_stats.walkthrough_players(id,recorder,capture,subject,grant_link)
        VALUES ($1,$2,$3,$4,$5)`,[ref,owner.id,capture,guest.id,guest.link]);
    }
    if (!summaryOnly) await observations(owner,capture,start,size,ref);
    return {capture,start,size,sharedGame};
  }
  async function index(server=guild) {
    while (await indexContext(db)) { /* resolve all context bounds before indexing games */ }
    for (let i=0;i<25;i++) if (!await indexWalkthroughHistory(db,server,2)) return;
    assert.fail("Historical analysis did not finish its bounded batches");
  }
  async function read(minute,server=guild,pending=false,reader=db) {
    let page=await buildWalkthroughPage(db,server);
    while (page.nextCursor && Date.parse(page.matches.at(-1).startedAt)>time(minute))
      page=await buildWalkthroughPage(db,server,page.nextCursor);
    const match=page.matches.find(m=>Date.parse(m.startedAt)===time(minute));
    assert.ok(match,"The selected game must remain visible");
    const detail=await buildWalkthroughMatch(reader,server,match.id);
    const actor=detail.players.find(p=>p.linked && p.name===player.name);
    assert.ok(actor,"The linked player must be present in the selected game");
    const history=detail.learning?.find(row=>row.playerId===actor.id);
    assert.equal(history?.pending,pending,"The review should report any unfinished history indexing");
    if (minute===30) {
      const recorder=detail.players.find(p=>p.name===partner.name);
      assert.equal(detail.learning.find(row=>row.playerId===recorder.id)?.games,0,
        "The recorder does not inherit the guest's playing history");
    }
    assert.ok(detail.learning.every(row=>detail.players.some(p=>p.linked && p.id===row.playerId)),
      "Anonymous slots cannot carry learning between games");
    if (minute===70) {
      const clips=detail.roleAnalysis.flatMap(row=>row.groups.flatMap(g=>g.examples.map(e=>e.review))).filter(Boolean);
      const examples=[...detail.suggestions,...clips];
      assert.ok(examples.some(n=>n.coach?.why && n.coach?.action && n.coach?.checkpoint),
        "A measured game includes personal evidence, an adjustment and a replay check");
      const touches=examples.flatMap(n=>n.options).filter(o=>o.illustrated && o.contactAt!=null);
      assert.ok(touches.length && touches.every(o=>o.path.some(step=>step.t===o.contactAt) &&
        o.path.at(-1).t-o.path[0].t===1000 && o.path.length<=12),"The display can locate each projected touch");
    }
    const publicData=JSON.stringify(detail.learning);
    assert.doesNotMatch(JSON.stringify(detail),/"(?:motion|state|followUp|probabilities)"\s*:/,
      "Model inputs and labels must stay on the host");
    for (const key of [player.id,player.link,partner.id,partner.link,neighbor.id,neighbor.link])
      assert.ok(!publicData.includes(key),"History must use only walkthrough-local player handles");
    return history;
  }

  // Upload out of order. The known shared game has two copies, and in one
  // earlier match the player is identified only in a partner's recording.
  await replay(player,50);
  await replay(player,60);
  await replay(player,70);
  const first=await replay(player,10);
  await replay(player,10,{sharedGame:first.sharedGame});
  await replay(player,20,{size:3});
  await replay(partner,30,{guest:player});
  const late=await replay(player,40,{summaryOnly:true});
  await replay(neighbor,5);
  // Push all earlier games off the first page without adding any measurements.
  await db.query(`INSERT INTO norm_stats.replay_summaries(member_id,capture,started_at,scoreboard,context)
    SELECT $1,gen_random_uuid(),$2,'{}','{}' FROM generate_series(1,41)`,[player.id,new Date(time(45))]);
  await index(otherGuild);
  assert.equal(await indexWalkthroughHistory(db,guild,2),true,"One bounded pass should report work remaining");
  await read(70,guild,true);
  assert.equal((await chat()).learning.pending,true,"Chat must disclose incomplete history indexing");
  await index();
  const cold=await read(10);
  assert.equal(cold.games,0,"A first game cannot learn from itself, later games or another server");
  assert.deepEqual(cold.patterns,[],"No personal pattern is known on a first game");
  const second=await chat({recent:2});
  assert.equal(Date.parse(second.startedAt),time(60));
  assert.equal(second.learning.games,3,"The selected game and newer matches cannot become its own baseline");
  const triples=await chat({teamSize:3});
  assert.equal(Date.parse(triples.startedAt),time(20),"A format filter must reach games beyond the first catalog page");
  assert.equal(triples.learning.games,0);
  assert.equal(await chat({teamSize:3,recent:2}),null,"Apply the format filter before counting games");
  assert.equal(await chat({teamSize:4}),null);
  await db.query("SAVEPOINT before_pro_import");
  const require=createRequire(import.meta.url);
  const {prepareProReplay,saveProReplay,saveProReplayBatch,trainingCheckpointKey}=
    require("../../src/runtime/proReplayImport.ts");
  const checkpoint=await trainingCheckpointKey(db);
  assert.match(checkpoint,/^[0-9a-f]{64}$/);
  const {readProReference}=require("../../src/runtime/proReplayLibrary.ts");
  const roster=["b0","b1","o0","o1"].map((id,i)=>({id,team:i<2?0:1}));
  const proFrames=lineup(base,2).map(f=>({
    t:f.second*1000,ball:[f.ball.X,f.ball.Y,f.ball.Z],
    cars:[f.self,...f.teammates,...f.opponents].map(({X,Y,Z,car},i)=>({
      id:roster[i].id,p:[X,Y,Z],boost:car?.Boost,
    })),
  }));
  const libraryRow=(i,source="pro")=>({source,...prepareProReplay({version:1,matchId:(i+1).toString(16).padStart(32,"0"),
    size:2,arena:"Stadium_P",startedAt:time(-i-1),players:roster,frames:proFrames,events:[]},
  (i+1).toString(16).padStart(64,"0"))});
  const before=await buildWalkthroughPage(db,guild), other=await buildWalkthroughPage(db,otherGuild);
  const secondPage=await buildWalkthroughPage(db,guild,before.nextCursor);
  const target=secondPage.matches.find(m=>Date.parse(m.startedAt)===time(10));
  const firstRecord=libraryRow(0);
  const situation=firstRecord.observations.find(o=>o.scenario==="onBall" && o.outcome==="positive");
  assert.ok(situation);
  assert.equal(await readProReference(db,2,time(10)),undefined);
  assert.equal(await saveProReplay(db,firstRecord),true);
  assert.equal(await saveProReplay(db,firstRecord),false);
  assert.equal(await saveProReplay(db,{...firstRecord,fileHash:"d".repeat(64)}),false,
    "A second recording with the same match GUID is ignored");
  for(let i=1;i<11;i++)assert.equal(await saveProReplay(db,libraryRow(i)),true);
  assert.equal((await readProReference(db,2,time(10))).compare(situation),undefined);
  assert.equal(await saveProReplay(db,libraryRow(11)),true);
  const reference=await readProReference(db,2,time(10));
  assert.match(reference.compare(situation),/12 of 12 similar 2v2/);
  assert.equal(reference,await readProReference(db,2,time(10)),"Use the cached model until evidence changes");
  assert.equal(await readProReference(db,3,time(10)),undefined);
  assert.equal(await readProReference(db,2,time(-20)),undefined);
  assert.deepEqual(await buildWalkthroughPage(db,guild),before);
  assert.deepEqual(await buildWalkthroughPage(db,guild,before.nextCursor),secondPage);
  assert.deepEqual(await buildWalkthroughPage(db,otherGuild),other);
  assert.deepEqual(await read(10),cold,"Training examples must never contribute to the player's history");
  const coached=await buildWalkthroughMatch(db,guild,target.id);
  assert.ok(coached.suggestions.some(n=>n.insight?.forecast?.includes("pro reference")),
    "Comparable professional data should inform coaching without creating a catalog entry");
  assert.ok(!JSON.stringify(coached).includes(firstRecord.gameKey));
  // The same Discord user in a second server has only one recording. Its
  // coaching can use the shared benchmarks, but none of the first server's history.
  const pro=await chat({},otherGuild);
  assert.equal(Date.parse(pro.startedAt),time(5));
  assert.equal(pro.learning.games,0);
  const moment=pro.moments.find(m=>m.reference?.includes("high-level matches"));
  assert.ok(moment,"Only supported walkthrough comparisons should reach /norm");
  const focused=await chat({atSeconds:moment.elapsedSeconds},otherGuild);
  assert.ok(focused.moments.some(m=>m.elapsedSeconds===moment.elapsedSeconds && m.reference===moment.reference));
  const serialized=JSON.stringify(pro);
  assert.doesNotMatch(serialized,/"(?:frames|cars|observations|motion|probabilities|playerId|gameKey|recorder)"\s*:/);
  for (const key of [neighbor.id,neighbor.link,firstRecord.gameKey,firstRecord.fileHash])
    assert.ok(!serialized.includes(key),"The chat projection must omit private identifiers and training hashes");
  assert.equal((await db.query("SELECT count(*)::int AS n FROM norm_stats.pro_replay_training")).rows[0].n,12);
  const mixed=Array.from({length:12},(_,i)=>libraryRow(i+12,i<6?"ssl":"elite"));
  assert.deepEqual(await saveProReplayBatch(db,mixed),Array(12).fill(true));
  assert.deepEqual(await saveProReplayBatch(db,mixed),Array(12).fill(false));
  assert.match((await readProReference(db,2,time(10))).compare(situation),/pro reference/i,
    "Six SSL and six general matches cannot reach the decision threshold together");
  const promotion=mixed.slice(6).map(row=>({...row,source:"ssl",observations:[]}));
  assert.deepEqual(await saveProReplayBatch(db,promotion),Array(6).fill(true));
  assert.deepEqual(await saveProReplayBatch(db,mixed),Array(12).fill(false));
  assert.match((await readProReference(db,2,time(10))).compare(situation),/SSL/i,
    "An upgrade preserves the original observations and refreshes the reference");
  assert.ok((await chat({},otherGuild)).moments.some(m=>m.reference===moment.reference),
    "Source labels stay behind the scenes when the same high-level pattern is supported");
  const pair=libraryRow(24,"elite");
  assert.deepEqual(await saveProReplayBatch(db,[pair,{...pair,source:"pro"},libraryRow(25,"elite"),
    {...libraryRow(26,"ssl"),fileHash:firstRecord.fileHash}]),[false,true,true,false]);
  assert.equal(await trainingCheckpointKey(db),checkpoint);
  assert.equal((await db.query("SELECT count(*)::int AS n FROM norm_stats.pro_replay_training")).rows[0].n,26);
  assert.deepEqual(await buildWalkthroughPage(db,guild),before);
  assert.deepEqual(await buildWalkthroughPage(db,otherGuild),other);
  assert.deepEqual(await read(10),cold);
  await replay(neighbor,-20);
  await index(otherGuild);
  const earlier=await chat({recent:2},otherGuild);
  assert.equal(Date.parse(earlier.startedAt),time(-20));
  assert.ok(earlier.moments.length && earlier.moments.every(m=>!m.reference),
    "Cached comparisons from games played after the selected match cannot leak into an earlier review");
  await db.query("ROLLBACK TO SAVEPOINT before_pro_import");
  assert.equal(await readProReference(db,2,time(10)),undefined);
  console.info("Manual training is duplicate-safe, refreshes on import and stays outside both servers' catalogs.");
  assert.equal((await read(20)).games,0,"Doubles history cannot become a triples baseline");
  assert.equal((await read(30)).games,1,"A paired guest keeps their own history across recording perspectives");
  assert.equal((await read(50)).games,2,"Count each earlier eligible doubles game once, including the guest track");
  assert.equal((await read(60)).games,3,"The reviewed match becomes history for a later one");
  await observations(player,late.capture,late.start,late.size);
  await index();
  assert.equal((await read(50)).games,3,"Late movement data can qualify an earlier scoreboard-only replay");
  const learned=await read(70);
  assert.equal(learned.games,5);
  assert.ok(learned.level && learned.focus && learned.patterns.some(p=>p.title && p.detail && p.next),
    "Repeated situations across several games should produce a personal practice focus");
  const latest=await chat();
  assert.equal(Date.parse(latest.startedAt),time(70));
  assert.equal(latest.learning.games,learned.games);
  assert.equal(latest.learning.focus,learned.focus,"Chat should use the walkthrough engine's own practice priority");
  await db.query("UPDATE norm_stats.members SET link=NULL WHERE id=$1",[partner.id]);
  assert.deepEqual((await read(60)).patterns,[],"Revoked evidence must disappear even before another indexing pass");
  await index();
  assert.equal((await read(50)).games,2,"Removing the recorder's pairing withdraws their match from guest history");
  const sparse=lineup(late.start,late.size).slice(0,1);
  await db.query(`UPDATE norm_stats.player_context_evidence SET gzip=$2,observations=1 WHERE capture=$1`,
    [late.capture,gzipSync(JSON.stringify(sparse))]);
  await index();
  assert.equal((await read(50)).games,1,"Correcting the same recording invalidates its old measurements");
  assert.equal((await read(5,otherGuild)).games,0,"The same game account has separate histories in separate servers");
  const live=randomUUID(), key=randomUUID(), start=time(80), frames=lineup(start,2);
  const baseline=(await read(70)).games+1;
  await replay(player,90);
  await db.query(`INSERT INTO norm_stats.analytics_coach_captures(member_id,capture,first_at,last_at,report,dirty)
    VALUES ($1,$2,$3,$4,'{"source":"live","format":2}',false)`,
    [player.id,live,new Date(start),new Date(start+48000)]);
  const measured=frames.map((f,i)=>({at:start+i*1000,barrier:true,source:"live",format:2,seq:i,
    side:0,car:[f.self.X,f.self.Y],carZ:f.self.Z}));
  await db.query(`INSERT INTO norm_stats.analytics_coach_minutes VALUES ($1,$2,$3,$4)`,
    [player.id,live,new Date(start),{events:{},frames:{...measured}}]);
  await db.query(`INSERT INTO norm_stats.player_context_evidence
    (member_id,game_key,capture,source,minute,observations,gzip) VALUES ($1,$2,$3,'live',0,$4,$5)`,
    [player.id,key,live,frames.length,gzipSync(JSON.stringify(frames))]);
  await index();
  const fresh={query:(sql,args)=>db.query(sql,args)};
  const liveOnly=await read(90,guild,false,fresh);
  assert.equal(liveOnly.liveGames,1,"Active Soccar live tracking works without arena name or replay");
  assert.equal(liveOnly.games,baseline+1,"A fresh host must be able to use stored data without backfill");
  const indexed=async ()=>(await db.query(`SELECT samples FROM norm_stats.walkthrough_learning
    WHERE guild_id=$1 AND game_id=$2`,[guild,(await buildWalkthroughPage(db,guild)).matches
      .find(m=>Date.parse(m.startedAt)===start).id])).rows[0].samples;
  const saved=async ()=>(await indexed())[0].observations;
  const inferred=await saved();
  assert.ok(inferred.length && inferred.every(o=>!o.confirmed),"Live geometry can teach even without contact packets");
  assert.ok(inferred.every(o=>o.state?.length===11) && inferred.some(o=>o.followUp?.seconds===15),
    "A complete live game supplies both pre-decision features and longer outcomes");
  assert.ok(inferred.some(o=>o.buildup?.length===6 && o.buildup[0]===15),
    "The learning record preserves the last 15 seconds of buildup without a replay");
  assert.equal((await indexed()).filter(s=>s.motion?.rows.length).length,1);
  const upgrade=await replay(player,80,{summaryOnly:true});
  await db.query(`UPDATE norm_stats.replay_summaries SET game_key=$2,
    context=jsonb_set(context,'{durationMs}','2000') WHERE capture=$1`,[upgrade.capture,key]);
  await index();
  assert.deepEqual(await saved(),inferred,"A replay header alone cannot wipe out valid live observations");
  await db.query(`UPDATE norm_stats.replay_summaries SET context=jsonb_set(context,'{durationMs}','48000')
    WHERE capture=$1`,[upgrade.capture]);
  await db.query(`INSERT INTO norm_stats.player_context_evidence
    (member_id,game_key,capture,source,minute,observations,gzip) VALUES ($1,$2,$3,'replay',0,$4,$5)`,
    [player.id,key,upgrade.capture,frames.length,gzipSync(JSON.stringify(frames))]);
  const impact=inferred.find(o=>o.scenario==="onBall");
  assert.ok(impact);
  await db.query(`INSERT INTO norm_stats.analytics_coach_minutes VALUES ($1,$2,$3,$4)`,
    [player.id,upgrade.capture,new Date(start),{frames:{},events:{
      1:{at:start+impact.t-100,kind:"replayCoach",event:"touch",side:0,seq:1,xy:[0,-1100],nextTeam:0}
    }}]);
  await index();
  const upgraded=await read(90,guild,false,fresh);
  assert.equal(upgraded.games,liveOnly.games,"Adding a replay never counts the match twice");
  assert.equal(upgraded.liveGames,0);
  assert.equal(upgraded.replayGames,liveOnly.replayGames+1);
  const detailed=await saved();
  assert.equal((await indexed()).filter(s=>s.motion?.rows.length).length,1,
    "Live and replay perspectives share one set of movement statistics");
  assert.equal(detailed.length,inferred.length);
  assert.ok(detailed.some(o=>o.t===impact.t && o.confirmed),"A replay contact strengthens the same decision");
  // The live feed can have team scores and anonymous counters but no
  // coordinates for any car, even on a recognized ranked playlist.
  const startStats=time(100), stats=randomUUID();
  const empty={Goals:0,Shots:0,Saves:0,Touches:0,Demos:0};
  const series=Array.from({length:40},(_,i)=>({
    kind:"playerContext",utc:new Date(startStats+i*1000).toISOString(),second:i,
    selfTeam:0,teamSize:2,opponentSize:2,
    self:{car:{...empty,Touches:Math.floor((i+2)/4),Boost:30,Speed:1200,bHasCar:true}},
    teammates:[{slot:0,car:{...empty,Touches:Math.floor((i+1)/4)}}],
    opponents:[{slot:0,car:empty},{slot:1,car:empty}],
  }));
  const liveFrames=series.map((f,i)=>({at:startStats+i*1000,barrier:true,source:"live",format:2,seq:i,side:0}));
  await db.query(`INSERT INTO norm_stats.analytics_coach_captures(member_id,capture,first_at,last_at,report,dirty)
    VALUES ($1,$2,$3,$4,'{"source":"live","format":2}',false)`,
    [player.id,stats,new Date(startStats),new Date(startStats+40000)]);
  await db.query(`INSERT INTO norm_stats.analytics_coach_minutes VALUES ($1,$2,$3,$4)`,
    [player.id,stats,new Date(startStats),{frames:{...liveFrames},events:{
      1:{seq:1,at:startStats+1000,kind:"RoundStarted"},
      2:{seq:2,at:startStats+30000,kind:"GoalScored",team:1},
      3:{seq:3,at:startStats+34000,kind:"GoalScored",team:0},
    }}]);
  await db.query(`INSERT INTO norm_stats.player_context_evidence
    (member_id,game_key,capture,source,minute,observations,gzip) VALUES ($1,$2,$2,'live',0,$3,$4)`,
    [player.id,stats,series.length,gzipSync(JSON.stringify(series))]);
  await replay(player,110);
  await index();
  const statsId=(await buildWalkthroughPage(db,guild)).matches.find(m=>Date.parse(m.startedAt)===startStats).id;
  const info=await buildWalkthroughMatch(fresh,guild,statsId);
  assert.equal(info.standardPitch,false);
  assert.deepEqual(info.suggestions,[]);
  assert.deepEqual(info.sequences,[]);
  assert.deepEqual(info.roles,[]);
  assert.equal(info.events.filter(e=>/goal/i.test(e.label)).length,1,"A cinematic echo contributes no second goal");
  assert.match(info.learning[0].currentSummary,/ball touches/);
  const counters=await chat({recent:2});
  assert.equal(counters.source,"live");
  assert.equal(counters.learning.currentSummary,info.learning[0].currentSummary);
  assert.deepEqual(counters.moments,[],"Live counters alone cannot justify positioning advice");
  const later=await read(110,guild,false,fresh);
  assert.equal(later.counterGames,1);
  assert.equal(later.liveGames,1);
  assert.match(later.counterSummary,/next touch/);
  await db.query("UPDATE norm_stats.members SET link=NULL WHERE id=$1",[player.id]);
  assert.equal(await chat(),null,"A removed pairing cannot fall back to the user's other server");
  assert.equal((await db.query(`SELECT * FROM norm_stats.walkthrough_learning
    WHERE $1=ANY(participants)`,[player.id])).rows.length,0,"Unlinking immediately removes stored observations");
  console.info("Walkthrough history respects game order, format, identity, late evidence and withdrawn grants.");
}
