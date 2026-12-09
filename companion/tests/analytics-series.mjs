import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";

export async function testCoachSeries(pool, { closeReviewSeries, tagReviewGame }) {
  const guild = "181000000000000000",
    away = "182000000000000000",
    user = "183000000000000000",
    post = "184000000000000000";
  const member = randomUUID(),
    other = randomUUID(),
    capture = randomUUID(),
    otherCapture = randomUUID();
  const start = new Date(Date.now() - 600_000);
  try {
    for (const [id, server, replay] of [
      [member, guild, capture],
      [other, away, otherCapture],
    ]) {
      await pool.query("INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link) VALUES($1,$2,$3,$4,$5)", [
        id,
        server,
        user,
        "Steam|12345|0",
        randomUUID(),
      ]);
      await pool.query(
        "INSERT INTO norm_stats.replay_summaries(member_id,capture,started_at,scoreboard) VALUES($1,$2,$3,'{}')",
        [id, replay, new Date(start.getTime() + 30000)]
      );
    }
    await pool.query("INSERT INTO norm_stats.coach_series_rosters(member_id,series_id,opened_at) VALUES ($1,$2,$3)",
      [member, post, start]);
    await closeReviewSeries(pool, guild, post);
    assert.match(await tagReviewGame(pool, guild, user, 1, null, null), new RegExp(capture));
    assert.doesNotMatch(await tagReviewGame(pool, guild, user, 1, null, null), new RegExp(otherCapture));
    assert.match(await tagReviewGame(pool, away, user, 1, capture, post), /could not be linked/);
    assert.match(await tagReviewGame(pool, guild, user, 1, otherCapture, post), /could not be linked/);
    assert.match(await tagReviewGame(pool, guild, user, 1, capture, null), /linked to Game 1/);
    await Promise.all([
      tagReviewGame(pool, guild, user, 2, capture, post),
      tagReviewGame(pool, guild, user, 2, capture, post),
    ]);
    assert.deepEqual(
      (await pool.query("SELECT ordinal FROM norm_stats.coach_series_games WHERE member_id=$1", [member])).rows,
      [{ ordinal: 2 }]
    );
    await pool.query(`INSERT INTO norm_stats.gameplay_series(guild_id,series_id,match_id,opened_at,team_size,expected)
      VALUES($1,$2,'restored',now(),1,$3)`, [guild, post, [user, away]]);
    assert.match(await tagReviewGame(pool, guild, user, 1, null, null), /automatically/);
    assert.match(await tagReviewGame(pool, guild, user, 3, capture, post), /could not be linked/);
    await pool.query("DELETE FROM norm_stats.gameplay_series WHERE guild_id=$1", [guild]);
    await pool.query("UPDATE norm_stats.replay_summaries SET started_at=now()+interval '1 day' WHERE member_id=$1", [
      member,
    ]);
    assert.match(await tagReviewGame(pool, guild, user, 3, capture, post), /could not be linked/);
    await pool.query("DELETE FROM norm_stats.members WHERE id=$1", [member]);
    assert.equal(
      (await pool.query("SELECT 1 FROM norm_stats.coach_series_games WHERE member_id=$1", [member])).rowCount,
      0
    );
  } finally {
    await pool.query("DELETE FROM norm_stats.gameplay_series WHERE guild_id=$1", [guild]);
    await pool.query("DELETE FROM norm_stats.members WHERE id=ANY($1::uuid[])", [[member, other]]);
  }
}
