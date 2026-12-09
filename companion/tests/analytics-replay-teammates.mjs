import assert from "node:assert/strict";
import {randomUUID} from "node:crypto";
import {gzipSync} from "node:zlib";

export async function testReplayTeammateReview(pool, {indexReplayTeammates,readReplayTeammates}) {
  const db = await pool.connect();
  const member=randomUUID(), game=randomUUID(), capture=randomUUID(), guild="teammate-fixture", player="owner";
  const start=Date.UTC(2021,0,1);
  const at=second=>new Date(start+second*1000).toISOString();
  const frame=(second,stats)=>({kind:"playerContext",second,utc:at(second),selfTeam:1,teamSize:3,opponentSize:3,
    self:{car:{Goals:101}},opponents:[{car:{Goals:900}}],teammates:stats.map(car=>({car}))});
  const add=async (gameKey,recording,minute,frames)=>db.query(`INSERT INTO norm_stats.player_context_evidence
    (member_id,game_key,capture,source,minute,observations,gzip) VALUES($1,$2,$3,'replay',$4,$5,$6)
    ON CONFLICT(member_id,game_key,capture,source,minute) DO UPDATE SET gzip=excluded.gzip,observations=excluded.observations`,
  [member,gameKey,recording,minute,frames.length,gzipSync(JSON.stringify(frames))]);
  try {
    await db.query("BEGIN");
    await db.query("INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link) VALUES($1,$2,$3,'test',$4)",
      [member,guild,player,randomUUID()]);
    await add(game,capture,0,[frame(0,[{Goals:0,Shots:0,Saves:1},{Goals:1,Shots:2}]),
      frame(58,[{Goals:1,Shots:2},{Goals:1,Shots:3,Saves:0}])]);
    await add(game,capture,1,[frame(89,[{Goals:4,Assists:0}])]);
    const other=randomUUID();
    await add(game,other,0,[frame(58,[{Goals:1,Shots:2},{Goals:1,Shots:3}])]);
    const duel=randomUUID();
    await add(duel,duel,0,[{...frame(3,[]),teamSize:1,opponentSize:1}]);
    await indexReplayTeammates(db);
    const read=async()=> (await readReplayTeammates(db,guild,at(100),player)).get(player);
    const [report]=await read();
    assert.equal((await read()).length,1);
    assert.equal(report.teammates,2);
    assert.equal(report.format,3);
    assert.equal(report.at,at(0));
    assert.equal(report.averageTeammateDistanceM,null);
    assert.deepEqual(report.counters,{goals:{total:2,reported:2},shots:{total:5,reported:2},
      saves:{total:0,reported:1},assists:{total:0,reported:1}});
    assert.equal((await readReplayTeammates(db,guild,at(40))).size,0);
    await add(game,capture,1,[frame(89,[{Goals:2,Assists:1},{Goals:3,Assists:0}])]);
    assert.equal((await readReplayTeammates(db,guild,at(100))).size,0);
    await indexReplayTeammates(db);
    assert.deepEqual((await read())[0].counters.goals,{total:5,reported:2});
    await add(game,other,2,[{...frame(95,[]),finalScoreboard:{selfTeam:1,teamSize:3,opponentSize:3,
      self:{Goals:20},opponents:[{Goals:40},{}],teammates:[{Goals:2,Saves:0},{Goals:4}]}}]);
    await indexReplayTeammates(db);
    const completed=(await read())[0];
    assert.deepEqual(completed.counters.goals,{total:6,reported:2});
    assert.deepEqual(completed.counters.shots,{total:5,reported:2});
    assert.equal((await readReplayTeammates(db,"another-guild",at(100))).size,0);
    await db.query("UPDATE norm_stats.members SET link=NULL WHERE id=$1",[member]);
    assert.equal((await readReplayTeammates(db,guild,at(100))).size,0);
    console.info("Replay review recovers anonymous teammate scoreboards, including partial coverage and updated uploads.");
  } finally {
    await db.query("ROLLBACK");
    db.release();
  }
}
