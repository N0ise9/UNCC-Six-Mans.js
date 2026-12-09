import assert from "node:assert/strict";
import {randomUUID} from "node:crypto";

// Only called with the disposable fixture before the migration that backfills existing seconds.
export async function testContextRollup(pool,migrate,readContext) {
  const member=randomUUID(), game=randomUUID(), guild="140100000000000001", player="140100000000000002";
  const previous="2026-12-02T23:59:59Z", next="2026-12-03T00:00:02Z";
  const client=await pool.connect();
  try {
    await client.query(`INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link)
      VALUES($1,$2,$3,'Steam|context-test|0',$4)`,[member,guild,player,randomUUID()]);
    await client.query(`INSERT INTO norm_stats.player_context_frames(member_id,game_key,second,source,recorded_at,
      teammate_count,opponent_count,teammate_distance,opponent_distance,last_back,furthest_forward)
      VALUES($1,$2,0,'live',$3,1,2,100,200,true,false),($1,$2,1,'live',$3,1,2,0,0,false,false)`,[member,game,previous]);
    await migrate("14-player-context-days.sql");
    await migrate("14-player-context-days.sql");
    // All trigger work in a real ingest runs with the writer's privileges.
    await client.query("SET ROLE norm_stats_writer");
    const at=async instant=>(await readContext(client,guild,instant,player)).get(player)?.all;
    const backfilled=await at(previous);
    assert.equal(backfilled.teammateSpacingSeconds,2);
    assert.equal(backfilled.averageTeammateDistanceM,0.5);
    assert.equal(backfilled.lastBackSeconds,1);
    assert.equal(backfilled.games,1);
    // A single UPSERT updates one live second to its replay time on the next UTC day and adds one new second.
    await client.query(`INSERT INTO norm_stats.player_context_frames(member_id,game_key,second,source,recorded_at,
      teammate_count,opponent_count,teammate_distance,opponent_distance,last_back,furthest_forward)
      VALUES($1,$2,0,'replay',$3,1,2,800,1200,false,true),($1,$2,2,'replay',$3,1,2,NULL,300,NULL,NULL)
      ON CONFLICT(member_id,game_key,second) DO UPDATE SET source=excluded.source,recorded_at=excluded.recorded_at,
      teammate_distance=excluded.teammate_distance,opponent_distance=excluded.opponent_distance,
      last_back=excluded.last_back,furthest_forward=excluded.furthest_forward`,[member,game,next]);
    const beforeReplay=await at("2026-12-03T00:00:01Z");
    assert.equal(beforeReplay.teammateSpacingSeconds,1);
    assert.equal(beforeReplay.averageTeammateDistanceM,0);
    const after=await at(next);
    assert.equal(after.games,1);
    assert.equal(after.teammateSpacingSeconds,2);
    assert.equal(after.averageTeammateDistanceM,4);
    assert.equal(after.averageNearestOpponentM,5);
    assert.equal(after.lastBackSeconds,0);
    assert.equal(after.furthestForwardSeconds,1);
    // Retried no-op UPSERTs and concurrent chunks for different seconds in the same game preserve the daily count.
    const write=`INSERT INTO norm_stats.player_context_frames(member_id,game_key,second,source,recorded_at,
      teammate_count,opponent_count,ball_distance) VALUES($1,$2,$3,'replay',$4,0,1,500)
      ON CONFLICT DO NOTHING`;
    await Promise.all([3,4,5,6].map(second=>pool.query(write,[member,game,second,next])));
    await client.query(write,[member,game,3,next]);
    assert.equal((await at(next)).ballDistanceSeconds,4);
    await client.query("DELETE FROM norm_stats.player_context_frames WHERE member_id=$1 AND second IN (0,1)",[member]);
    const remaining=await at(next);
    assert.equal(remaining.teammateSpacingSeconds,0);
    assert.equal(remaining.averageTeammateDistanceM,null);
    assert.equal(remaining.opponentDistanceSeconds,1);
    assert.equal(remaining.averageNearestOpponentM,3);
    assert.equal((await client.query("SELECT frame_count FROM norm_stats.player_context_days WHERE member_id=$1",
      [member])).rows[0].frame_count,"5");
    assert.equal(await at(previous),undefined);
    await client.query("DELETE FROM norm_stats.members WHERE id=$1",[member]);
    assert.equal((await client.query("SELECT FROM norm_stats.player_context_days WHERE member_id=$1",[member])).rowCount,0);
    console.info("Context rollups backfill existing seconds, deduplicate replay upgrades, and honor UTC and unlink.");
  } finally {
    await client.query("RESET ROLE");
    await client.query("DELETE FROM norm_stats.members WHERE id=$1",[member]);
    client.release();
  }
}
