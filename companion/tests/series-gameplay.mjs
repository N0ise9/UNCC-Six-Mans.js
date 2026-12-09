import assert from "node:assert/strict";
import { createHash, randomUUID } from "node:crypto";
import { gunzipSync, gzipSync } from "node:zlib";
import { captureSyncOutput } from "./batch-host.mjs";
import { validPlayerContext, validSeriesEntry as validFrame } from "../../src/services/companionProtocol.ts";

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
      { headers: { Authorization: "Bearer " + token, "X-Norm-Series-Version":"8" } })).json()).scopes;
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
    // Only one linked player in a private 2v2. The other three cars remain game-local context.
    const partialSeries = "159200000000000002", partialMatch = "private-two";
    const unlinked = ["159300000000000003","159300000000000004","159300000000000005"];
    bindings[partialMatch] = partialSeries;
    await host.recordSeriesRoster(guild,partialSeries,[[discord[0],unlinked[0]],[unlinked[1],unlinked[2]]],
      new Date(openedAt),partialMatch);
    await host.syncOnce();
    const manifest = () => scopes().then(rows => rows.find(s => s.series === partialSeries));
    assert.deepEqual((await manifest()).teams,[[teams[0][0],null],[null,null]]);
    const replay = { ...record, series:partialSeries, source:"replay", privateMatch:true,
      players:[0,1,2,3].map(slot => ({slot, TeamNum:slot < 2 ? 0 : 1, Goals:slot,
        id:slot===0 ? createHash("sha256").update("norm-series-player-v1\n"+partialSeries+"\n"+teams[0][0]).digest("hex") : null,
        Location:{X:100*slot,Y:1000,Z:17}})) };
    async function deliver(row, version=8, quiet=false) {
      const batch = randomUUID();
      const compressed = gzipSync(JSON.stringify({capture:randomUUID(),seq:0,record:row})+"\n");
      const response = await fetch(origin+"/v"+version+"/series-batches/"+batch,{method:"PUT",
        headers:{Authorization:"Bearer "+token,"Content-Type":"application/gzip"},body:compressed});
      assert.equal(response.status,202);
      const log = await captureSyncOutput(()=>host.syncOnce());
      if (quiet) assert.deepEqual(log,[]);
      const receipt = await (await post("/v2/receipts",{ids:[batch]},token)).json();
      return receipt.committed.includes(batch);
    }
    assert.equal(await deliver(replay),true);
    assert.equal(await deliver(replay,8,true),true);
    const valid = (row, version) => validFrame({capture:randomUUID(),seq:0,record:row},version);
    assert.equal(valid({...replay,privateMatch:false},8),false);
    assert.equal(valid({...replay,source:"live"},8),false);
    assert.equal(valid(replay,7),false);
    const named = structuredClone(replay);
    named.players[1].Name = "must not store";
    assert.equal(valid(named,8),false);
    const proof = structuredClone(replay);
    proof.players[1].id = "f".repeat(64);
    assert.equal(await deliver(proof),false);
    const anonymous = await pool.query(`SELECT slot,scoreboard FROM norm_stats.gameplay_anonymous_summaries
      WHERE guild_id=$1 AND series_id=$2 ORDER BY slot`, [guild,partialSeries]);
    assert.deepEqual(anonymous.rows,[{slot:16,scoreboard:{Goals:1}},{slot:24,scoreboard:{Goals:2}},{slot:25,scoreboard:{Goals:3}}]);
    const stored = await pool.query(`SELECT data FROM norm_stats.gameplay_anonymous_frames
      WHERE guild_id=$1 AND series_id=$2`,[guild,partialSeries]);
    assert.equal(stored.rowCount,3);
    assert.ok(stored.rows.every(r=>!Object.hasOwn(r.data,"id") && !Object.hasOwn(r.data,"slot")));
    assert.equal((await pool.query("SELECT FROM norm_stats.members WHERE guild_id=$1 AND discord_id=ANY($2::text[])",
      [guild,unlinked])).rowCount,0);
    await host.authorize(guild,unlinked[0],"Steam|76561198000000042|0");
    // Adding an eligible member while a series is open updates the grant with a per-slot effective time.
    host.nextSeriesPublish=0;
    await host.syncOnce();
    const expanded = await manifest();
    assert.equal(expanded.teams[0][1],"Steam|76561198000000042|0");
    assert.ok(Date.parse(expanded.linkedSince[0][1])>Date.parse(replay.utc));
    assert.equal(await deliver(replay),true,"an older game can still arrive after someone links");
    const newGame = structuredClone(replay);
    newGame.players[1].id = createHash("sha256").update("norm-series-player-v1\n"+partialSeries+"\n"+expanded.teams[0][1]).digest("hex");
    assert.equal(await deliver(newGame),false,"old play never acquires a new identity");
    newGame.startedAt = newGame.utc = new Date().toISOString();
    assert.equal(await deliver(newGame),false,"a changed start cannot attach new identities to a known game");
    newGame.match = "2".repeat(64);
    assert.equal(await deliver(newGame),true,"future games can use newly linked identities");
    // An ordinary paired player can contribute context with no series roster, including older saved replays.
    const outsider = "159300000000000090", playerId = "Steam|76561198000000090|0";
    await host.authorize(guild,outsider,playerId);
    const outsiderCode = (await host.pair(guild,outsider)).split(" ")[1];
    const outside = (await (await post("/v1/pair",{code:outsiderCode,playerId})).json()).token;
    const capture = randomUUID(), gameKey = randomUUID(), utc = new Date(Date.now()-604800000).toISOString();
    const sample = {kind:"playerContext",utc,gameKey,source:"live",second:5,selfTeam:0,teamSize:3,opponentSize:2,
      self:{X:0,Y:0,Z:1700},teammates:[{X:30,Y:40,Z:0},{X:0,Y:100,Z:200}],opponents:[{X:300,Y:400,Z:1000}],
      ball:{X:0,Y:10,Z:80}};
    const uploadContext = async (samples, rejection = false, wire = s => s, version = 9) => {
      const batch = randomUUID(), body = gzipSync(wire(samples.map(s=>JSON.stringify({capture,record:s})).join("\n")+"\n"));
      assert.equal((await fetch(origin+"/v"+version+"/context-batches/"+batch,{method:"PUT",headers:{
        Authorization:"Bearer "+outside,"Content-Type":"application/gzip"},body})).status,202);
      const logs = await captureSyncOutput(()=>host.syncOnce());
      const receipt = await (await post("/v2/receipts",{ids:[batch]},outside)).json();
      assert.deepEqual(receipt[rejection ? "rejected":"committed"],[batch]);
      return logs;
    };
    const readContext = async () => (await pool.query(`SELECT source,second,teammate_distance,opponent_distance,
      ball_distance,last_back,furthest_forward FROM norm_stats.player_context_frames f
      JOIN norm_stats.members m ON f.member_id=m.id WHERE m.discord_id=$1 ORDER BY second`, [outsider])).rows;
    assert.equal((await uploadContext([sample])).length,1);
    assert.deepEqual(await readContext(),[{source:"live",second:5,teammate_distance:75,opponent_distance:null,
      ball_distance:10,last_back:true,furthest_forward:false}]);
    const complete = {...sample,source:"replay",opponents:[...sample.opponents,{X:0,Y:20,Z:30}]};
    const tied = {...complete,second:6,selfTeam:1,teammates:[{X:3,Y:0,Z:0},{X:1,Y:2,Z:0}]};
    await uploadContext([complete,tied]);
    assert.deepEqual(await uploadContext([sample]),[]);
    const records = await readContext();
    assert.equal(records.length,2);
    assert.deepEqual(records[0],{source:"replay",second:5,teammate_distance:75,opponent_distance:20,
      ball_distance:10,last_back:true,furthest_forward:false});
    assert.equal(records[1].last_back,false);
    assert.equal(records[1].furthest_forward,false);
    const unsafe = {...sample,opponents:[{...sample.opponents[0],Name:"someone else"}]};
    assert.equal(validPlayerContext({capture,record:unsafe}),false);
    assert.equal(validPlayerContext({capture,record:{...sample,teamSize:2}}),false);
    await uploadContext([unsafe],true);
    assert.equal((await readContext()).length,2);
    const richer = structuredClone(complete);
    richer.opponents[0].slot = 0;
    richer.opponents[0].car = {Boost:31,Shots:2,Speed:50,bOnGround:true,Velocity:{X:10,Y:20,Z:0}};
    richer.opponents[1].slot = 1;
    assert.equal(validPlayerContext({capture,record:richer}),true);
    assert.equal(validPlayerContext({capture,record:{...richer,opponents:[richer.opponents[0],richer.opponents[0]]}}),false);
    assert.equal(validPlayerContext({capture,record:{...richer,self:{...richer.self,slot:0}}}),false);
    assert.equal(validPlayerContext({capture,record:{...richer,opponents:[{...richer.opponents[1],car:{id:playerId}}]}}),false);
    const boardOnly = {...complete,second:7,self:{car:{Saves:2}},teammates:[],opponents:[{slot:0,car:{Goals:1}}]};
    assert.equal(validPlayerContext({capture,record:boardOnly}),true);
    assert.equal(validPlayerContext({capture,record:{...boardOnly,opponents:[{slot:0}]}}),false);
    assert.equal(validPlayerContext({capture,record:{...boardOnly,opponents:[{slot:0,car:{}}]}}),false);
    assert.equal(validPlayerContext({capture,record:{...boardOnly,self:{Y:0,car:{Score:1}}}}),false);
    assert.equal((await uploadContext([richer,boardOnly],false,
      s=>s.replace('"car":{"Boost"', '"car":{"Name":"hidden-player"},"car":{"Boost"'))).length,1);
    assert.deepEqual(await uploadContext([complete,tied]),[]);
    const evidence = () => pool.query(`SELECT source,observations,gzip FROM norm_stats.player_context_evidence
      WHERE game_key=$1 ORDER BY source`,[gameKey]);
    const archived = (await evidence()).rows;
    assert.deepEqual(archived.map(r=>[r.source,r.observations]),[["live",1],["replay",3]]);
    const retained = gunzipSync(archived[1].gzip).toString("utf8");
    assert.ok(!retained.includes("hidden-player"));
    const decoded = JSON.parse(retained);
    assert.deepEqual(decoded.map(row=>row.second),[5,6,7]);
    assert.deepEqual(decoded[2].opponents,boardOnly.opponents);
    assert.equal((await readContext()).length,2,"scoreboard-only samples never imply a position");
    assert.deepEqual(decoded[0].opponents[0].car,richer.opponents[0].car);
    assert.equal(decoded[0].opponents[1].slot,1);
    const finalScoreboard = {selfTeam:0,teamSize:2,opponentSize:2,self:{Score:101,Shots:2},
      teammates:[{Score:85,Goals:0,Shots:1}],opponents:[{Goals:1},{Goals:0}]};
    const header = {kind:"playerContext",source:"replay",utc,gameKey,second:5,selfTeam:0,teamSize:2,opponentSize:2,
      self:{car:finalScoreboard.self},teammates:finalScoreboard.teammates.map(car=>({car})),
      opponents:finalScoreboard.opponents.map(car=>({car})),finalScoreboard};
    assert.equal(validPlayerContext({capture,record:header}),false);
    assert.equal(validPlayerContext({capture,record:header},10),true);
    assert.equal(validPlayerContext({capture,record:{...header,source:"live"}},10),false);
    const noOpponents = {...finalScoreboard,opponents:[]};
    delete noOpponents.opponentSize;
    assert.equal(validPlayerContext({capture,record:{...header,finalScoreboard:noOpponents}},10),true);
    assert.equal(validPlayerContext({capture,record:{...header,finalScoreboard:{...noOpponents,opponents:[{Goals:0}]}}},10),false);
    assert.equal(validPlayerContext({capture,record:{...header,finalScoreboard:{...noOpponents,teammates:[]}}},10),false);
    for (const bad of [{...finalScoreboard,teamSize:1},{...finalScoreboard,self:{Goals:-1}},
      {...finalScoreboard,teammates:[{Score:12,Name:"guest"}]}]) {
      assert.equal(validPlayerContext({capture,record:{...header,finalScoreboard:bad}},10),false);
    }
    assert.equal((await uploadContext([header,{...header,second:8}],false,undefined,10)).length,1);
    assert.deepEqual(await uploadContext([header],false,undefined,10),[],"re-import is silent");
    await uploadContext([{...richer,second:8}]);
    const merged = JSON.parse(gunzipSync((await evidence()).rows[1].gzip).toString());
    for (const second of [5,8]) {
      const actual = merged.find(f=>f.second===second);
      assert.deepEqual(actual.finalScoreboard,finalScoreboard);
      assert.deepEqual(actual.opponents,richer.opponents,"positions and stable slots survive either order");
    }
    await pool.query("DELETE FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2",[guild,outsider]);
    assert.equal((await evidence()).rowCount,0,"forgetting the linked player removes their anonymous match evidence");
    console.info("Ordinary context validated sparse coverage, team direction, live/replay deduplication and anonymous inputs.");
    console.info("Partial private replays persisted anonymous context with no account, public or live import, or retroactive identity.");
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
