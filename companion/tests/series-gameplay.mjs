import assert from "node:assert/strict";
import { createHash, randomUUID } from "node:crypto";
import { gzipSync } from "node:zlib";
import { captureSyncOutput } from "./batch-host.mjs";

export async function testSeriesHost(RocketStats, database, pool, origin, key) {
  const guild = "159100000000000000", series = "159200000000000000", match = "series-test";
  const discord = ["159300000000000001", "159300000000000002"];
  const teams = [["Steam|76561198000000041|0"], ["XboxOne|2533274891234567|0"]];
  const bindings = { [match]: series };
  const config = { getGuildConfigResult: () => ({ config: {
    enabled: true, matchMessageIds: bindings, rocketLeagueStats: true,
  } }) };
  const host = new RocketStats(config, { database, key, origin }, () => "Series Server");
  try {
    for (const [i, id] of discord.entries()) await host.authorize(guild, id, teams[i][0]);
    const code = (await host.pair(guild, discord[0])).split(" ")[1];
    const post = (route, data, token) => fetch(origin + route, { method: "POST",
      headers: { "Content-Type": "application/json", ...(token && { Authorization: "Bearer " + token }) },
      body: JSON.stringify(data),
    });
    const pair = await post("/v1/pair", { code, playerId: teams[0][0] });
    assert.equal(pair.status, 200);
    const { token } = await pair.json();
    const stamp = ms => new Date(Date.now() - ms).toISOString();
    const openedAt = stamp(60000);
    await host.recordSeriesRoster(guild, series, discord.map(id => [id]), new Date(openedAt), match);
    await host.syncOnce();
    const scopes = async () => (await (await fetch(origin + "/v2/series/scopes",
      { headers: { Authorization: "Bearer " + token } })).json()).scopes;
    assert.deepEqual(await scopes(), [{ series, openedAt, closedAt: null, teams }]);
    const digest = (domain, value) => createHash("sha256").update(domain+"\n"+series+"\n"+value).digest("hex");
    const record = { kind: "seriesFrame", match: digest("norm-series-game-v1", "1".repeat(32)), source: "live",
      series, startedAt: stamp(50000), utc: stamp(30000), game: { blueScore: 1, orangeScore: 0 },
      players: teams.flat().map((player, slot) => ({
        slot, id: digest("norm-series-player-v1", player), TeamNum: slot, Goals: 1 - slot,
      })),
    };
    const id = randomUUID(), body = gzipSync(JSON.stringify({ capture: randomUUID(), seq: 1, record }) + "\n");
    const put = () => fetch(origin + "/v7/series-batches/" + id, { method: "PUT",
      headers: { Authorization: "Bearer " + token, "Content-Type": "application/gzip" }, body,
    });
    assert.equal((await put()).status, 202);
    const receipts = async () => (await (await post("/v2/receipts", { ids: [id] }, token)).json()).committed;
    assert.deepEqual(await receipts(), []);
    const heartbeat = async () => (await pool.query(
      "SELECT confirmed_at::text,closed_at::text FROM norm_stats.gameplay_series WHERE guild_id=$1 AND series_id=$2",
      [guild, series])).rows[0];
    // A freshly restarted instance sees the Discord binding first. Prove it leaves the window, heartbeat and
    // queued batches alone until the independent queue database has corroborated that the series still exists.
    const recovered = new RocketStats(config, { database, key, origin });
    const before = await heartbeat();
    try {
      assert.deepEqual(await captureSyncOutput(async () => { assert.equal(await recovered.syncOnce(), 0); }), []);
      assert.deepEqual(await receipts(), []);
      assert.deepEqual(await heartbeat(), before);
    } finally { await recovered.dispose(); }
    // Keep the batch at the relay after the first SQL commit so the real v7 importer sees the redelivery.
    const original = globalThis.fetch;
    try {
      globalThis.fetch = (url, options) => String(url) === origin + "/v2/admin/ack"
        ? Promise.resolve(new Response("", { status: 503 })) : original(url, options);
      const logs = await captureSyncOutput(() => assert.rejects(host.syncOnce(), /relay is unavailable/));
      assert.deepEqual(logs, [`Series Server (${guild})\n${discord[0]} | 1 new record, 1 batch (${body.length} compressed bytes)`]);
    } finally { globalThis.fetch = original; }
    assert.deepEqual(await captureSyncOutput(async () => { assert.equal(await host.syncOnce(), 1); }), []);
    assert.deepEqual(await receipts(), [id]);
    assert.equal((await put()).status, 200);
    assert.deepEqual(await captureSyncOutput(async () => { assert.equal(await host.syncOnce(), 0); }), []);
    assert.deepEqual((await pool.query(`SELECT scoreboard FROM norm_stats.gameplay_player_summaries
      WHERE guild_id=$1 AND series_id=$2 ORDER BY slot`, [guild, series])).rows,
      [{ scoreboard: { Goals: 1 } }, { scoreboard: { Goals: 0 } }]);
    assert.equal((await pool.query(`SELECT FROM norm_stats.telemetry_batches b JOIN norm_stats.members m ON m.id=b.member_id
      WHERE m.guild_id=$1`, [guild])).rowCount, 0);
    const write = host.guildTransaction;
    const reported = Date.now();
    try {
      host.guildTransaction = async () => { throw new Error("writer offline"); };
      await assert.rejects(host.closeSeriesRoster(guild, series, match), /writer offline/);
    } finally { host.guildTransaction = write; }
    const acknowledged = Date.now();
    delete bindings[match];
    await host.syncOnce();
    const closed = Date.parse((await scopes())[0].closedAt);
    assert.ok(closed >= reported && closed <= acknowledged, "use the manual close time even when the writer was offline");
    const stalePost = "159200000000000001", staleMatch = "orphan-test";
    bindings[staleMatch] = stalePost;
    await host.recordSeriesRoster(guild, stalePost, discord.map(id => [id]), new Date(openedAt), staleMatch);
    await pool.query("UPDATE norm_stats.gameplay_series SET confirmed_at=$3 WHERE guild_id=$1 AND series_id=$2",
      [guild, stalePost, openedAt]);
    // The independent queue DB reported no active players despite a stale Discord binding on disk.
    await host.closeSeriesRoster(guild, stalePost, staleMatch, null);
    await host.syncOnce();
    assert.equal((await scopes()).find(s => s.series === stalePost).closedAt, openedAt);
    console.info("Series Gameplay passed device upload, host import, commit-before-receipt, silent redelivery and closure.");
  } finally {
    await host.dispose();
    await pool.query("DELETE FROM norm_stats.gameplay_series WHERE guild_id=$1", [guild]);
    await pool.query("DELETE FROM norm_stats.members WHERE guild_id=$1", [guild]);
  }
}

export async function testSeriesIngest(
  pool,
  { openGameplay, closeGameplay, inspectSeriesBatch, publishGameplayScopes, storeSeriesBatch },
  { validEntry, validSeriesEntry }
) {
  const guild = "186000000000000000",
    post = "187000000000000000";
  const members = [randomUUID(), randomUUID()],
    links = [randomUUID(), randomUUID()];
  const discord = ["188000000000000001", "188000000000000002"],
    ids = ["Steam|76561198000000001|0", "Epic|aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa|0"];
  const start = Date.now() - 60000;
  const stamp = (n) => new Date(start + n).toISOString();
  const digest = (domain, key) =>
    createHash("sha256")
      .update(domain + "\n" + post + "\n" + key)
      .digest("hex");
  const capture = randomUUID();
  const frame = (ms = 3000) => ({
    capture,
    seq: 20,
    record: {
      kind: "seriesFrame",
      series: post,
      match: digest("norm-series-game-v1", "a".repeat(32)),
      startedAt: stamp(1000),
      utc: stamp(ms),
      source: "live",
      game: { blueScore: 1, orangeScore: 2 },
      players: ids.map((p, i) => ({
        slot: i,
        id: digest("norm-series-player-v1", p),
        TeamNum: 1 - i,
        Goals: i + 1,
        Speed: 82.8,
      })),
    },
  });
  const batch = async (...records) =>
    inspectSeriesBatch(gzipSync(records.map((r) => JSON.stringify(r)).join("\n") + "\n").toString("base64"));
  const tx = async (work) => {
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const result = await work(client);
      await client.query("COMMIT");
      return result;
    } catch (e) {
      await client.query("ROLLBACK");
      throw e;
    } finally {
      client.release();
    }
  };
  const send = (reporter, id, ...entries) =>
    tx(async (db) => storeSeriesBatch(db, guild, reporter, id, await batch(...entries)));
  try {
    await pool.query(
      `INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link)
      VALUES ($1,$2,$3,$4,$5),($6,$2,$7,$8,$9)`,
      [members[0], guild, discord[0], ids[0], links[0], members[1], discord[1], ids[1], links[1]]
    );
    await tx((client) => openGameplay(client, guild, post, "game-1", [[discord[0]], [discord[1]]], new Date(start)));
    const scopes = [];
    await publishGameplayScopes(
      pool,
      () => true,
      async (scope) => {
        scopes.push(scope);
      }
    );
    assert.deepEqual(scopes[0], {
      guild,
      series: post,
      openedAt: stamp(0),
      closedAt: null,
      teams: [[ids[0]], [ids[1]]],
      links,
    });
    assert.equal(validEntry(frame()), false);
    assert.equal(validSeriesEntry(frame()), true);
    const invalid = frame();
    invalid.record.players[1].Name = "unrelated user";
    await assert.rejects(batch(invalid));
    const outsider = frame();
    outsider.record.players[1].id = "0".repeat(64);
    assert.equal(await send(members[0], randomUUID(), outsider), -1);
    const wrongSide = frame();
    wrongSide.record.players[1].TeamNum = 1;
    assert.equal(await send(members[0], randomUUID(), wrongSide), -1);
    const first = frame(),
      receipt = randomUUID();
    assert.equal(await send(members[0], receipt, first), 1);
    assert.equal(await send(members[0], receipt, first), 0);
    assert.equal(await send(members[0], receipt, frame(3100)), -1);
    await tx((client) => closeGameplay(client, guild, "game-1", new Date(start + 10000)));
    await publishGameplayScopes(
      pool,
      () => false,
      async (scope) => {
        scopes.push(scope);
      }
    );
    assert.equal(scopes[1].closedAt, stamp(10000));
    const before = frame();
    before.record.startedAt = stamp(-2);
    assert.equal(await send(members[0], randomUUID(), frame(10001), before), -1);
    const lateReplay = frame(7000);
    lateReplay.record.source = "replay";
    lateReplay.record.complete = true;
    lateReplay.record.players[0].Saves = 4;
    lateReplay.record.players[0].mechanics = { AirDribble: 1 };
    lateReplay.record.players[0].boostPickups = 0;
    assert.equal(await send(members[1], randomUUID(), lateReplay, frame(10005)), 1);
    const second = frame(9000);
    second.record.startedAt = stamp(8000);
    second.record.match = "b".repeat(64);
    assert.equal(await send(members[0], randomUUID(), second), 1);
    const rows = (
      await pool.query(
        "SELECT live,replay,complete,team_scores FROM norm_stats.gameplay_games WHERE guild_id=$1 ORDER BY started_at",
        [guild]
      )
    ).rows;
    assert.deepEqual(rows, [
      { live: true, replay: true, complete: true, team_scores: { blue: 2, orange: 1 } },
      { live: true, replay: false, complete: false, team_scores: { blue: 2, orange: 1 } },
    ]);
    const board = await pool.query(
      "SELECT scoreboard FROM norm_stats.gameplay_player_summaries WHERE guild_id=$1 AND game_key=$2 AND slot=0",
      [guild, first.record.match]
    );
    assert.deepEqual(board.rows[0].scoreboard, { Goals: 1, Saves: 4, AirDribble: 1, boostPickups: 0 });
    await pool.query("DELETE FROM norm_stats.members WHERE id=$1", [members[1]]);
    assert.equal(
      (await pool.query("SELECT FROM norm_stats.gameplay_player_frames WHERE guild_id=$1 AND slot=1", [guild]))
        .rowCount,
      0
    );
    assert.equal(await send(members[0], randomUUID(), first), -1);
  } finally {
    await pool.query("DELETE FROM norm_stats.gameplay_series WHERE guild_id=$1", [guild]);
    await pool.query("DELETE FROM norm_stats.members WHERE id=ANY($1::uuid[])", [members]);
  }
}
