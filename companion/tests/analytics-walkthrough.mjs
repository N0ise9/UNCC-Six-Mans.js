import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { createRequire } from "node:module";
import { gzipSync } from "node:zlib";
import { testWalkthroughGrants } from "./walkthrough-grants.mjs";
import { testWalkthroughHistory } from "./walkthrough-history.mjs";

export async function testWalkthrough(pool, walkthrough, indexContext) {
  const {buildWalkthroughPage,buildWalkthroughMatch,readCoachingMatch} = walkthrough;
  const db = await pool.connect(), guild = "walkthrough-test";
  const members = [randomUUID(),randomUUID()], captures = members.map(()=>randomUUID());
  const discord = ["700000000000000008","700000000000000009"];
  const search = ({day="",size="",player="",offset=0},cursor="") =>
    buildWalkthroughPage(db,guild,`${cursor}?day=${day}&size=${size}&offset=${offset}&player=${player}`);
  const shared = "c".repeat(64), base = Date.UTC(2026,10,1,5,30);
  const at = (s,shift=0)=>new Date(base+shift+1000*s).toISOString();
  const xyz = (x,y,z)=>({X:x,Y:y,Z:z});
  const contextKey = randomUUID(), legacy = randomUUID();
  try {
    await db.query("BEGIN");
    for (let i=0;i<2;i++) {
      await db.query(`INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link,discord_username)
        VALUES ($1,$2,$3,$4,$5,$6)`,[members[i],guild,discord[i],"walk-platform-"+i,randomUUID(),["atlas","nova"][i]]);
      const shift = i*1800000;
      await db.query(`INSERT INTO norm_stats.replay_summaries(member_id,capture,started_at,scoreboard,context)
        VALUES($1,$2,$3,'{}',$4)`,[members[i],captures[i],at(0,shift),{arena:"Stadium_P",durationMs:9000,sharedGame:shared}]);
      const loc = xyz(300,i*400,30);
      await db.query(`INSERT INTO norm_stats.analytics_coach_minutes VALUES ($1,$2,$3,$4)`,[members[i],captures[i],at(0,shift),{
        events:{2:{seq:2,at:base+shift+1200,kind:"replayCoach",event:"touch",side:i,nextTeam:0,xy:[10,20]},
          3:{seq:3,at:base+shift+3000,kind:"replayCoach",event:"goal",side:1},
          ...(i ? {5:{seq:5,at:base+shift+3090,kind:"StatfeedEvent",stat:"Goal"}} : {})},frames:{
          4:{seq:4,at:base+shift+1000,source:"replay",side:i,car:[loc.X,loc.Y],carZ:loc.Z,ball:[10,20],ballZ:335},
        }}]);
    }
    // One recorder's companion connected eight seconds before kickoff.
    const early=randomUUID();
    await db.query(`UPDATE norm_stats.replay_summaries SET game_key=$2 WHERE capture=$1`,[captures[0],early]);
    await db.query(`INSERT INTO norm_stats.capture_summaries(member_id,capture,game_key,sample_at,finished)
      VALUES ($1,$2,$3,$4,true)`,[members[0],randomUUID(),early,at(-8)]);
    const sample = {kind:"playerContext",utc:at(1),second:1,selfTeam:0,teamSize:1,opponentSize:1,
      self:xyz(300,0,30),teammates:[],opponents:[{...xyz(300,400,30),slot:0}],ball:xyz(10,20,335)};
    await db.query(`INSERT INTO norm_stats.player_context_evidence
      (member_id,game_key,capture,source,minute,observations,gzip) VALUES ($1,$2,$2,'replay',0,1,$3),
      ($1,$4,$4,'live',0,1,$5)`,[members[0],captures[0],gzipSync(JSON.stringify([sample])),contextKey,
      gzipSync(JSON.stringify([{...sample,utc:at(101)}]))]);
    await indexContext(db);
    await db.query(`INSERT INTO norm_stats.analytics_minutes(member_id,capture,minute,observations,measured,first_at,last_at)
      VALUES ($1,$2,$3,'{}','{}',$3,$4)`,[members[0],legacy,at(200),at(209)]);
    const {matches} = await buildWalkthroughPage(db,guild);
    assert.equal(matches.length,3,"Shared replays merge and context-only and legacy-only captures remain selectable");
    const header = matches.find(g=>g.source==="both");
    assert.deepEqual((await search({day:"2026-11-01",size:1,player:discord[1]})).matches,[header],
      "Filter complete merged games by an exact linked player and Eastern date");
    assert.equal((await search({size:3})).total,0);
    assert.equal((await search({day:"2026-10-31"})).total,0);
    assert.equal(header.durationMs,17000,"Both clocks keep the longest common lead-in plus the recorded game");
    assert.equal(header.startedAt,at(-8));
    const detail = await buildWalkthroughMatch(db,guild,header.id);
    assert.deepEqual([header.teamSize,detail.teamSize],[1,1],
      "Indexed team counts identify duels across multiple viewpoints without counting markers");
    assert.equal(detail.players.filter(p=>p.linked).length,2);
    assert.deepEqual(detail.players.filter(p=>p.linked).map(p=>p.name).sort(),["atlas","nova"]);
    const sampleFrame = detail.frames.find(f=>f.t===9000);
    assert.equal(sampleFrame.cars.length,2,"Linked and anonymous observations at the same measured location share a marker");
    assert.deepEqual(sampleFrame.ball,[10,20,335]);
    assert.equal(detail.pads.length,34);
    assert.equal(detail.pads.filter(p=>p.large).length,6);
    assert.deepEqual(detail.events.map(e=>[e.t,e.label]),[[11000,"Orange goal"]]);
    for (const [name,score] of [["atlas",62],["nova",42]]) {
      const review=detail.touchQuality.find(r=>r.playerId===detail.players.find(p=>p.name===name).id);
      assert.deepEqual([review.observed,review.scored,review.average],[1,1,score]);
      assert.deepEqual(review.touches.map(v=>[v.t,v.score]),[[9200,score]],"Touch grades follow the shared match clock");
    }
    assert.equal(detail.events[0].playerId,detail.players.find(p=>p.name==="nova").id);
    // A finished live game and a saved replay keep their identity when a spectator later seeks
    // the file. The replay's native duration includes any overtime.
    const original=randomUUID(), playback=randomUUID(), exactReplay=randomUUID(), key=randomUUID();
    await db.query(`INSERT INTO norm_stats.replay_summaries(member_id,capture,game_key,started_at,scoreboard,context)
      VALUES ($1,$2,$3,$4,'{}',$5)`,[members[0],exactReplay,key,at(600),{durationMs:1505970,exactStart:true}]);
    await db.query(`INSERT INTO norm_stats.capture_summaries(member_id,capture,game_key,sample_at,finished,finished_at)
      VALUES ($1,$2,$4,$5,true,$6),($1,$3,$4,$7,false,NULL)`,
      [members[0],original,playback,key,at(605),at(2120),at(3400)]);
    await db.query(`INSERT INTO norm_stats.analytics_coach_minutes VALUES ($1,$2,$3,$4),($1,$5,$6,$7)`,
      [members[0],original,at(600),{frames:{},events:{1:{kind:"Demolish",at:+new Date(at(611)),seq:1}}},
        playback,at(3360),{frames:{},events:{1:{kind:"MatchPaused",at:+new Date(at(3400)),seq:1}}}]);
    const exact=(await buildWalkthroughPage(db,guild)).matches.find(r=>r.startedAt===at(600));
    assert.deepEqual([exact.source,exact.durationMs],["both",1505970]);
    const exactDetail=await buildWalkthroughMatch(db,guild,exact.id);
    assert.deepEqual(exactDetail.events.map(e=>[e.t,e.label]),[[11000,"Demolition"]]);
    // Some files saved from Match History only carry an estimated recording date.
    await db.query(`UPDATE norm_stats.replay_summaries SET started_at=$2,context=context||'{"exactStart":false}'
      WHERE capture=$1`,[exactReplay,at(8500)]);
    const delayed=(await buildWalkthroughPage(db,guild)).matches.find(r=>r.id===exact.id);
    assert.deepEqual([delayed.startedAt,delayed.durationMs,delayed.source],[at(605),1515000,"both"]);
    assert.deepEqual((await buildWalkthroughMatch(db,guild,exact.id)).events.map(e=>e.t),[6000]);
    await db.query("DELETE FROM norm_stats.replay_summaries WHERE capture=$1",[exactReplay]);
    const live=(await buildWalkthroughPage(db,guild)).matches.find(r=>r.startedAt===at(605));
    assert.deepEqual([live.source,live.durationMs],["live",1515000],"Postgame playback cannot extend a live-only match");
    await db.query("DELETE FROM norm_stats.capture_summaries WHERE capture=ANY($1::uuid[])",[[original,playback]]);
    await db.query("DELETE FROM norm_stats.analytics_coach_minutes WHERE capture=ANY($1::uuid[])",[[original,playback]]);
    assert.equal(await buildWalkthroughMatch(db,"neighbour-server",header.id),null);
    assert.deepEqual(await buildWalkthroughPage(db,guild,"unrecognised cursor"),{matches:[],nextCursor:null});
    const liveEntry = matches.find(r=>r.startedAt===at(100));
    const ctx = await buildWalkthroughMatch(db,guild,liveEntry.id);
    assert.deepEqual([liveEntry.teamSize,ctx.teamSize],[1,1],"Live-only context contributes roster counts");
    assert.deepEqual(ctx.frames.find(f=>f.t===1000).ball,[10,20,335]);
    const substitutions=Array.from({length:10},(_,second)=>({...sample,second,utc:at(100+second),
      teamSize:2,opponentSize:3,teammates:[{...xyz(-600,400,23),slot:0}],
      opponents:[...sample.opponents,{...xyz(600,800,32),slot:1},{slot:2,car:{Score:7}}]}));
    await db.query(`UPDATE norm_stats.player_context_evidence SET gzip=$2,observations=10
      WHERE capture=$1`,[contextKey,gzipSync(JSON.stringify(substitutions))]);
    await indexContext(db);
    const changed=(await buildWalkthroughPage(db,guild)).matches.find(m=>m.id===liveEntry.id);
    assert.deepEqual([changed.teamSize,(await buildWalkthroughMatch(db,guild,changed.id)).teamSize],[2,2],
      "A departed player's score does not hide a consistent doubles roster in either view");
    const empty = await buildWalkthroughMatch(db,guild,matches.find(r=>r.startedAt===at(200)).id);
    assert.equal(empty.frames.length,0,"A summary-only capture must not invent geometry");
    assert.equal(empty.teamSize,null);
    // Replays without context still have team counts from their position summary.
    await db.query(`UPDATE norm_stats.replay_summaries SET context=context||'{"blue":3,"orange":3}'
      WHERE capture=ANY($1::uuid[])`,[captures]);
    assert.equal((await buildWalkthroughPage(db,guild)).matches.find(m=>m.id===header.id).teamSize,3);
    const short = await buildWalkthroughMatch(db,guild,header.id);
    assert.equal(short.teamSize,3);
    assert.ok(short.roles.every(r=>r.spans.length===0),"A partial 3v3 frame cannot produce a solo role");
    await db.query(`UPDATE norm_stats.replay_summaries SET context=context||'{"blue":2,"orange":2}'
      WHERE capture=$1`,[captures[1]]);
    assert.equal((await buildWalkthroughPage(db,guild)).matches.find(m=>m.id===header.id).teamSize,null);
    assert.equal((await buildWalkthroughMatch(db,guild,header.id)).teamSize,null);
    const series="123456789012345678", game="z-first";
    await db.query(`INSERT INTO norm_stats.gameplay_series(guild_id,series_id,match_id,opened_at,team_size,expected)
      VALUES ($1,$2,'series',$3,1,$4)`,[guild,series,at(300),discord]);
    await db.query(`INSERT INTO norm_stats.gameplay_games(guild_id,series_id,game_key,started_at,last_at,live,replay,complete,team_scores)
      VALUES($1,$2,$3,$4,$5,true,false,true,'{}')`,[guild,series,game,at(300),at(310)]);
    for (const [i,member] of members.entries()) {
      await db.query(`INSERT INTO norm_stats.gameplay_roster(guild_id,series_id,slot,discord_id,member_id,player_id,link)
        SELECT guild_id,$2,$3,discord_id,id,player_id,link FROM norm_stats.members WHERE id=$1`,[member,series,i]);
      await db.query(`INSERT INTO norm_stats.gameplay_player_frames(guild_id,series_id,game_key,slot,reporter,source,at,recorded_at,data,game)
        VALUES($1,$2,$3,$4,$5,'live',$6,$6,$7,$8)`,[guild,series,game,i,members[0],at(301),
        {TeamNum:i,Location:xyz(350,i*600,22)},{Arena:"Stadium_P",BallLocation:xyz(0,80,135)}]);
    }
    const selected=(await buildWalkthroughPage(db,guild)).matches.find(m=>m.source==="series");
    assert.deepEqual((await search({size:1,player:discord[1]})).matches,[selected],"Search includes linked series players");
    const seriesDetail=await buildWalkthroughMatch(db,guild,selected.id);
    assert.deepEqual([selected.teamSize,seriesDetail.teamSize],[1,1]);
    assert.deepEqual(seriesDetail.players.map(p=>[p.name,p.team,p.linked]),[["atlas",0,true],["nova",1,true]]);
    assert.deepEqual(seriesDetail.frames[0].ball,[0,80,135]);
    assert.equal(await buildWalkthroughMatch(db,"neighbour-server",selected.id),null);
    // Deliberately reverse the key order. Game numbers must agree with the
    // series tool's recording order, even when the player has personal games too.
    await db.query(`INSERT INTO norm_stats.gameplay_games(guild_id,series_id,game_key,started_at,last_at,live,replay,complete,team_scores)
      VALUES($1,$2,'a-second',$3,$4,true,false,true,'{}')`,[guild,series,at(320),at(330)]);
    await db.query(`INSERT INTO norm_stats.gameplay_player_frames(guild_id,series_id,game_key,slot,reporter,source,at,recorded_at,data,game)
      SELECT guild_id,series_id,'a-second',slot,reporter,source,$3,$3,data,game
      FROM norm_stats.gameplay_player_frames WHERE guild_id=$1 AND series_id=$2 AND game_key=$4`,
      [guild,series,at(321),game]);
    const firstGame=await readCoachingMatch(db,guild,discord[0],{seriesGame:1});
    assert.deepEqual([firstGame.source,firstGame.startedAt],["series",at(300)]);
    const options={seriesPostId:series,seriesGame:2};
    const secondGame=await readCoachingMatch(db,guild,discord[1],options);
    assert.equal(secondGame.startedAt,at(320));
    const { readSeriesGameplay } = createRequire(import.meta.url)("../../src/runtime/analyticsSeriesGameplay.ts");
    const summary=()=>readSeriesGameplay(db,guild,at(340),{post:series,members:[discord[1]]});
    assert.deepEqual((await summary())[0].games.map(g=>g.started),[firstGame.startedAt,secondGame.startedAt]);
    assert.equal(await readCoachingMatch(db,guild,discord[1],{...options,seriesGame:3}),null);
    assert.equal(await readCoachingMatch(db,guild,"not-on-roster",options),null);
    assert.equal(await readCoachingMatch(db,"neighbour-server",discord[0],options),null);
    await db.query("UPDATE norm_stats.gameplay_series SET withdrawn=true WHERE guild_id=$1 AND series_id=$2",[guild,series]);
    assert.equal(await readCoachingMatch(db,guild,discord[1],options),null,"Withdrawing the series also removes chat access");
    assert.equal((await search({size:1,player:discord[1]})).total,0,"Search excludes withdrawn series");
    assert.deepEqual(await summary(),[],"Series totals and coaching must honor the same withdrawal");
    assert.ok(!(await buildWalkthroughPage(db,guild)).matches.some(m=>m.id===selected.id));
    assert.equal(await buildWalkthroughMatch(db,guild,selected.id),null);
    await db.query(`INSERT INTO norm_stats.replay_summaries(member_id,capture,started_at,scoreboard,context)
      SELECT $1,gen_random_uuid(),$2,'{}','{}' FROM generate_series(1,45)`,[members[0],at(500)]);
    const firstPage=await buildWalkthroughPage(db,guild);
    const secondPage=await buildWalkthroughPage(db,guild,firstPage.nextCursor);
    assert.equal(firstPage.matches.length,40);
    assert.equal(secondPage.nextCursor,null);
    assert.equal(new Set([...firstPage.matches,...secondPage.matches].map(m=>m.id)).size,48);
    assert.equal(firstPage.total,48);
    assert.deepEqual(await search({offset:40}),secondPage,"Jumping to page 2 preserves tie ordering and all 48 matches");
    assert.deepEqual(await search({offset:80}),{matches:[],nextCursor:null,total:48});
    assert.deepEqual(await search({player:discord[0]},firstPage.nextCursor),secondPage);

    for (const [day,start,end] of [["2026-11-01","2026-11-01T04:00Z","2026-11-02T05:00Z"],
      ["2026-03-08","2026-03-08T05:00Z","2026-03-09T04:00Z"]]) {
      const times=[Date.parse(start)-1,Date.parse(start),Date.parse(end)-1,Date.parse(end)].map(ms=>new Date(ms).toISOString());
      await db.query(`INSERT INTO norm_stats.replay_summaries(member_id,capture,started_at,scoreboard,context)
        SELECT $1,gen_random_uuid(),t,'{}','{"blue":4,"orange":4}' FROM unnest($2::timestamptz[]) t`,[members[0],times]);
      const page=await search({day,size:4});
      assert.deepEqual(page.matches.map(m=>m.startedAt),[times[2],times[1]],"Use exact Eastern day across DST changes");
    }
    await db.query("UPDATE norm_stats.members SET link=NULL WHERE id=$1",[members[1]]);
    assert.equal((await search({player:discord[1]})).total,0,"Withdrawn recorder cannot select a shared game");
    const unlinked=await buildWalkthroughMatch(db,guild,header.id);
    assert.ok(!unlinked.players.some(p=>p.name==="nova"));
    assert.equal(unlinked.touchQuality.length,1,"Withdrawing a pairing also withdraws that player's touch grades");
    assert.ok(!JSON.stringify(unlinked).includes("nova"));
    await db.query("UPDATE norm_stats.members SET link=NULL WHERE id=$1",[members[0]]);
    assert.deepEqual((await buildWalkthroughPage(db,guild)).matches,[]);
    assert.equal(await buildWalkthroughMatch(db,guild,header.id),null);
    await testWalkthroughGrants(db,buildWalkthroughPage,buildWalkthroughMatch,indexContext);
    await testWalkthroughHistory(db,walkthrough,indexContext);
    console.info("Walkthrough keeps synchronized linked opponents, context and legacy games, pagination and withdrawal scoped.");
  } finally { await db.query("ROLLBACK"); db.release(); }
}
