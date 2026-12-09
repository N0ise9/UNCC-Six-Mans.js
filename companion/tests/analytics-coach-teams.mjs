import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
require("tsx/cjs");
const { readAnalyticsCoachTeams } = require("../../src/runtime/analyticsCoachTeams.ts");

export async function testCoachTeammates(writer) {
  const guild = "170000000000000010",
    away = "170000000000000011";
  const a = "170000000000000012",
    b = "170000000000000013",
    c = "170000000000000014";
  const epoch = Date.UTC(2026, 1, 12, 12);
  const series = "170000000000000020";
  const ids = [];
  async function put(server, owner, offset) {
    const member = randomUUID(),
      capture = randomUUID();
    ids.push(member);
    await writer.query(
      `INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link)
      VALUES ($1,$2,$3,$4,$5)`,
      [member, server, owner, "Steam|" + owner + "|0", randomUUID()]
    );
    await writer.query(
      `INSERT INTO norm_stats.replay_summaries(member_id,capture,started_at,context,scoreboard)
      VALUES ($1,$2,$3,$4,'{}')`,
      [
        member,
        capture,
        new Date(epoch + offset),
        { arena: "Stadium_P", blue: 2, orange: 2, sharedGame: "c".repeat(64) },
      ]
    );
    const minutes = new Map();
    for (let seq = 0; seq <= 360; seq++) {
      const at = epoch + offset + 250 * seq,
        minute = Math.floor(at / 60000) * 60000;
      const t = seq * 0.25,
        x = 2400 * Math.sin(t * 0.63),
        y = 2600 * Math.sin(t * 0.47);
      let observations = minutes.get(minute);
      if (!observations) minutes.set(minute, (observations = { events: {}, frames: {} }));
      observations.frames[Math.floor((at - minute) / 250)] = {
        at,
        seq,
        source: "replay",
        side: 0,
        arena: "Stadium_P",
        segment: 1,
        blue: 2,
        orange: 2,
        car: [x + (owner === a ? 0 : 450), y + 500],
        ball: [x, y],
      };
    }
    for (const [minute, obs] of minutes)
      await writer.query(
        `INSERT INTO norm_stats.analytics_coach_minutes(member_id,capture,minute,observations) VALUES ($1,$2,$3,$4)`,
        [member, capture, new Date(minute), obs]
      );
    return { member, capture };
  }
  try {
    const owner = await put(guild, a, 0),
      teammate = await put(guild, b, 5000);
    await put(away, c, 0);
    await writer.query(
      `INSERT INTO norm_stats.coach_series_rosters(member_id,series_id,opened_at)
      VALUES($1,$2,$3)`,
      [owner.member, series, new Date(epoch - 1000)]
    );
    await writer.query(
      `INSERT INTO norm_stats.coach_series_games(member_id,series_id,ordinal,capture)
      VALUES($1,$2,4,$3)`,
      [owner.member, series, owner.capture]
    );
    for (let i = 1; i <= 13; i++)
      await writer.query(
        `INSERT INTO norm_stats.replay_summaries
      (member_id,capture,started_at,context,scoreboard) VALUES ($1,$2,$3,'{}','{}')`,
        [owner.member, randomUUID(), new Date(epoch + i * 100000)]
      );
    const result = await readAnalyticsCoachTeams(writer, guild, new Date(epoch + 2000000).toISOString());
    assert.equal(result.get(a).series[0].games[0].game, 4);
    assert.equal(result.get(a).series[0].games[0].seconds, 91);
    assert.deepEqual(
      result.get(a).partners.map((v) => v.id),
      [b]
    );
    assert.equal(result.get(a).partners[0].games[0].fullTeamSeconds, 91);
    assert.equal(result.has(c), false);
    await writer.query("UPDATE norm_stats.members SET link=NULL WHERE id=$1", [teammate.member]);
    const unlinked = await readAnalyticsCoachTeams(writer, guild, new Date(epoch + 2000000).toISOString());
    assert.equal(unlinked.get(a).partners.length, 0);
  } finally {
    await writer.query("DELETE FROM norm_stats.members WHERE id=ANY($1::uuid[])", [ids]);
  }
}
