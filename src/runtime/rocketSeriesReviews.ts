import type { Pool, PoolClient } from "pg";
import { snowflake, uuid } from "../services/companionProtocol";

export async function closeReviewSeries(pool: Pool | PoolClient, guild: string, post: string) {
  await pool.query(
    `UPDATE norm_stats.coach_series_rosters r SET closed_at=now() FROM norm_stats.members m
    WHERE r.member_id=m.id AND m.guild_id=$1 AND r.series_id=$2 AND r.closed_at IS NULL`,
    [guild, post]
  );
}

export async function tagReviewGame(
  pool: Pool,
  guild: string,
  user: string,
  game: number,
  recording: string | null,
  post: string | null
) {
  if (
    !Number.isInteger(game) ||
    game < 1 ||
    game > 5 ||
    (post !== null && !snowflake(post)) ||
    (recording !== null && !uuid(recording))
  )
    return "Choose Game 1–5 and use the recording ID and series post ID shown by Norm.";
  // A player can label only a replay on their own account from a series whose Discord roster included them.
  const eligible = `WITH series AS (
    SELECT r.* FROM norm_stats.coach_series_rosters r JOIN norm_stats.members m ON r.member_id=m.id
    WHERE m.guild_id=$1 AND m.discord_id=$2 AND m.link IS NOT NULL AND ($3::text IS NULL OR r.series_id=$3)
      AND NOT EXISTS (SELECT 1 FROM norm_stats.gameplay_series s
        WHERE s.guild_id=m.guild_id AND s.series_id=r.series_id)
    ORDER BY opened_at DESC,series_id DESC LIMIT 1
  ), recordings AS (
    SELECT s.member_id,s.series_id,r.capture,r.started_at FROM series s JOIN norm_stats.replay_summaries r
    ON r.member_id=s.member_id AND r.started_at BETWEEN s.opened_at - interval '1 minute'
      AND coalesce(s.closed_at,s.opened_at + interval '3 hours') + interval '1 minute'
  )`;
  const args = [guild, user, post];
  if (!recording) {
    const { rows } = await pool.query<{
      series_id: string;
      capture: string | null;
      started_at: Date | null;
      ordinal: number | null;
    }>(
      eligible +
        ` SELECT s.series_id,r.capture,r.started_at,g.ordinal
        FROM series s LEFT JOIN recordings r USING(member_id,series_id)
        LEFT JOIN norm_stats.coach_series_games g ON g.member_id=r.member_id AND g.capture=r.capture
        ORDER BY r.started_at LIMIT 16`,
      args
    );
    if (!rows.length)
      return "No older series is available to link. New series appear automatically in Series Gameplay.";
    if (!rows[0].capture) return "There are no synced replays available for this older series.";
    return (
      "Choose your replay, then run `/rl seriesgame` again with its recording ID and series `" +
      rows[0].series_id +
      "`.\n" +
      rows
        .map(
          (row) =>
            "<t:" +
            Math.floor(row.started_at!.getTime() / 1000) +
            ":t> · `" +
            row.capture +
            "`" +
            (row.ordinal ? " · Game " + row.ordinal : "")
        )
        .join("\n")
    );
  }
  const client = await pool.connect();
  try {
    await client.query("BEGIN");
    await client.query(
      "SELECT id FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2 AND link IS NOT NULL FOR UPDATE",
      [guild, user]
    );
    const { rows } = await client.query<{ member_id: string; series_id: string }>(
      eligible + " SELECT member_id,series_id FROM recordings WHERE capture=$4",
      [...args, recording]
    );
    if (!rows.length) {
      await client.query("ROLLBACK");
      return "That replay could not be linked. Leave the recording ID blank to list replays from older series.";
    }
    const { member_id, series_id } = rows[0];
    // Repeating a command is harmless. Moving a mislabeled replay also frees its old ordinal.
    await client.query(
      `DELETE FROM norm_stats.coach_series_games WHERE member_id=$1 AND
      (capture=$2 OR (series_id=$3 AND ordinal=$4))`,
      [member_id, recording, series_id, game]
    );
    await client.query(
      "INSERT INTO norm_stats.coach_series_games(member_id,capture,series_id,ordinal) VALUES($1,$2,$3,$4)",
      [member_id, recording, series_id, game]
    );
    await client.query("COMMIT");
    return "Your replay is linked to Game " + game + " for series review.";
  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  } finally {
    client.release();
  }
}
