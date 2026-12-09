import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";

export async function testGameplayProjection(pool, readSeriesGameplay) {
  const client = await pool.connect();
  const guild = "611000000000000001", post = "612000000000000001", game = randomUUID();
  const start = new Date("2026-12-01T12:00:00Z");
  const members = [randomUUID(),randomUUID()];
  const ids = ["613000000000000001","613000000000000002"];
  try {
    await client.query("BEGIN");
    await client.query(`INSERT INTO norm_stats.gameplay_series(guild_id,series_id,match_id,opened_at,team_size,expected)
      VALUES($1,$2,'match',$3,1,$4)`,[guild,post,start,ids]);
    for (const [slot,id] of members.entries()) {
      const link = randomUUID(), player = "Steam|"+(slot+1)+"|0";
      await client.query("INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link) VALUES($1,$2,$3,$4,$5)",
        [id,guild,ids[slot],player,link]);
      await client.query(`INSERT INTO norm_stats.gameplay_roster(guild_id,series_id,slot,discord_id,member_id,player_id,link)
        VALUES($1,$2,$3,$4,$5,$6,$7)`,[guild,post,slot,ids[slot],id,player,link]);
    }
    await client.query(`INSERT INTO norm_stats.gameplay_games(guild_id,series_id,game_key,started_at,last_at,live,replay,complete,team_scores)
      VALUES($1,$2,$3,$4,$4,true,true,false,'{"blue":1,"orange":0}')`,[guild,post,game,start]);
    await client.query(`INSERT INTO norm_stats.gameplay_player_summaries(guild_id,series_id,game_key,slot,scoreboard)
      VALUES($1,$2,$3,0,'{"Goals":1,"Saves":0}')`,[guild,post,game]);
    for (const [reporter,count] of [[members[0],2],[members[1],1]]) {
      for (let i=0;i<count;i++) {
        const at = new Date(start.getTime()+1000*i);
        await client.query(`INSERT INTO norm_stats.gameplay_player_frames(guild_id,series_id,game_key,slot,reporter,source,at,recorded_at,data,game)
          VALUES($1,$2,$3,0,$4,'live',$5,$5,$6,'{"BallLocation":{"Y":0}}')`,
        [guild,post,game,reporter,at,{Speed:20*i,Boost:40*i,TeamNum:1,Location:{Y:i?10:-10}}]);
      }
    }
    const at = new Date(start.getTime()+3000).toISOString();
    assert.deepEqual(await readSeriesGameplay(client,"other-guild",at),[]);
    const [series] = await readSeriesGameplay(client,guild,at);
    assert.deepEqual(series.roster,ids.map((id,slot)=>({id,slot})));
    assert.equal(series.games[0].complete,false);
    assert.deepEqual(series.games[0].scores,{blue:1,orange:0});
    assert.deepEqual(series.games[0].players,[{slot:0,scoreboard:{Goals:1,Saves:0},
      movement:{speedSeconds:2,averageSpeedKmh:10,boostSeconds:2,averageBoost:20,positionSeconds:2,aheadSeconds:1}}]);
    const otherPost = "612000000000000002";
    await client.query(`INSERT INTO norm_stats.gameplay_series(guild_id,series_id,match_id,opened_at,team_size,expected)
      VALUES($1,$2,'newer',$3,1,$4)`,[guild,otherPost,at,ids]);
    await client.query(`INSERT INTO norm_stats.gameplay_roster(guild_id,series_id,slot,discord_id,member_id,player_id,link)
      SELECT guild_id,$3,slot,discord_id,member_id,player_id,link FROM norm_stats.gameplay_roster
      WHERE guild_id=$1 AND series_id=$2 AND slot=1`,[guild,post,otherPost]);
    await client.query(`INSERT INTO norm_stats.gameplay_games(guild_id,series_id,game_key,started_at,last_at,live,replay,complete,team_scores)
      SELECT $1,$2,'extra-'||n,$3::timestamptz+interval '1 millisecond'*n,$3,false,true,false,'{}' FROM generate_series(1,5) n`,
    [guild,post,start]);
    const [latest] = await readSeriesGameplay(client,guild,at,{members:[]});
    assert.equal(latest.id,otherPost);
    const [filtered] = await readSeriesGameplay(client,guild,at,{members:ids});
    assert.equal(filtered.id,post);
    assert.equal(filtered.recordedGameCount,6);
    assert.equal(filtered.games.length,5);
    assert.equal((await readSeriesGameplay(client,guild,at,{members:[],post}))[0].id,post);
    assert.deepEqual(await readSeriesGameplay(client,guild,at,{members:[ids[0]],post:otherPost}),[]);
    assert.deepEqual(await readSeriesGameplay(client,"other-guild",at,{members:ids,post}),[]);
    await testAnonymousContext(client,readSeriesGameplay,guild,ids,members);
    console.info("Series Gameplay reports both rosters, observed score and a single source per measurement.");
  } finally {
    await client.query("ROLLBACK");
    client.release();
  }
}

async function testAnonymousContext(client,readSeriesGameplay,guild,ids,members) {
  const seriesId="612000000000000003", first= randomUUID(), second=randomUUID();
  const unlinked=["613999999999999991","613999999999999992"], start=Date.parse("2026-12-02T10:00:00Z");
  const at=(ms)=>new Date(start+ms).toISOString();
  await client.query(`INSERT INTO norm_stats.gameplay_series(guild_id,series_id,match_id,opened_at,team_size,expected)
    VALUES($1,$2,'mixed', $3,2,$4)`,[guild,seriesId,at(0),[ids[0],unlinked[0],ids[1],unlinked[1]]]);
  for (const [i,member] of members.entries()) {
    await client.query(`INSERT INTO norm_stats.gameplay_roster(guild_id,series_id,slot,discord_id,member_id,player_id,link)
      SELECT guild_id,$1,$2,discord_id,id,player_id,link FROM norm_stats.members WHERE id=$3`,[seriesId,2*i,member]);
  }
  for (const [i,game] of [first,second].entries()) {
    await client.query(`INSERT INTO norm_stats.gameplay_games
      (guild_id,series_id,game_key,started_at,last_at,live,replay,complete,team_scores,named_slots)
      VALUES($1,$2,$3,$4,$4,false,true,false,'{}',5)`,[guild,seriesId,game,at(i*10000)]);
    for (const [slot,scoreboard] of [[0,{Shots:1}],[2,{Shots:2}],[16,{Shots:5,Goals:0}],[24,{Goals:i+1}]]) {
      const table=slot>=16?"gameplay_anonymous_summaries":"gameplay_player_summaries";
      await client.query(`INSERT INTO norm_stats.${table}(guild_id,series_id,game_key,slot,scoreboard)
        VALUES($1,$2,$3,$4,$5)`,[guild,seriesId,game,slot,scoreboard]);
    }
  }
  async function frame(reporter,time,guest,enemy,delayed=false) {
    const cars=[[0,1,{X:0,Y:0}],[2,0,{X:0,Y:1000}],[16,1,guest],[24,0,enemy]];
    for(const [slot,TeamNum,Location] of cars) {
      const table=slot>=16?"gameplay_anonymous_frames":"gameplay_player_frames";
      await client.query(`INSERT INTO norm_stats.${table}(guild_id,series_id,game_key,slot,reporter,source,at,recorded_at,data,game)
        VALUES($1,$2,$3,$4,$5,'replay',$6,$7,$8,'{}')`,
      [guild,seriesId,first,slot,reporter,at(time),at(time+(delayed && slot>=16 ? 20 : 0)),{TeamNum,Location}]);
    }
  }
  await frame(members[0],0,{X:300,Y:400},{X:0,Y:600});
  await frame(members[0],1000,{X:-300,Y:-400},{X:600,Y:0});
  await frame(members[0],2000,{X:500,Y:0},{Y:300}); // Tied depth. One missing opponent coordinate.
  await frame(members[0],3000,{X:500,Y:0},{X:0,Y:600},true); // Different update within the same second.
  await frame(members[1],0,{X:0,Y:1000},{X:1000,Y:0}); // A duplicate reporter has fewer usable samples.
  const [report]=await readSeriesGameplay(client,guild,at(12000),{post:seriesId,members:[ids[0]]});
  const g=report.games[0], named=g.players.find(p=>p.slot===0);
  assert.deepEqual(named.context,{teammateSpacingSeconds:3,averageTeammateDistanceM:5,opponentDistanceSeconds:2,
    averageNearestOpponentM:6,rotationSeconds:3,lastBackSeconds:1,furthestForwardSeconds:1});
  assert.deepEqual(g.teams.blue,{anonymousPlayers:1,totals:{Shots:6,Goals:0},reported:{Shots:2,Goals:1}});
  assert.deepEqual(g.teams.orange,{anonymousPlayers:1,totals:{Shots:2,Goals:1},reported:{Shots:1,Goals:1}});
  assert.equal(report.games[1].teams.orange.totals.Goals,2);
  assert.equal(report.games[1].players.find(p=>p.slot===0).context,undefined);
  assert.deepEqual(report.roster.map(r=>r.id),ids);
  for (const game of report.games) {
    assert.equal(game.anonymous,undefined);
    assert.deepEqual(game.players.map(p=>p.slot),[0,2]);
  }
  assert.ok(!unlinked.some(id=>JSON.stringify(report).includes(id)));
  assert.deepEqual(await readSeriesGameplay(client,guild,at(12000),{post:seriesId,members:[unlinked[0]]}),[]);
  assert.deepEqual(await readSeriesGameplay(client,"other-guild",at(12000),{post:seriesId,members:[]}),[]);
}
