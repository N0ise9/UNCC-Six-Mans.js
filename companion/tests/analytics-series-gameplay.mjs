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
    console.info("Series Gameplay reports both rosters, observed score and a single source per measurement.");
  } finally {
    await client.query("ROLLBACK");
    client.release();
  }
}
