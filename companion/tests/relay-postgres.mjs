import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { randomBytes, randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { once } from 'node:events';
import { setTimeout as wait } from 'node:timers/promises';
import pg from 'pg';
import { createRelay } from '../relay/server.mjs';
import { captureSyncOutput, testBatchHost } from './batch-host.mjs';
import { testClaimedHost, testUsernameBackfill, testVerifiedHost } from './verified-host.mjs';
import { testPlayerStatsStudio } from './player-stats-studio.mjs';
import { testAnalyticsScoreboards } from './analytics-scoreboards.mjs';
import { testAnalyticsHost } from './analytics-host.mjs';
import { testFieldAnalytics } from './analytics-field.mjs';
import { testCoachSeries } from './analytics-series.mjs';
import { testSeriesHost, testSeriesIngest } from './series-gameplay.mjs';
import { testCoachingGames } from './analytics-coach-games.mjs';
import { testCoachTeammates } from './analytics-coach-teams.mjs';
import { testGameplayProjection } from './analytics-series-gameplay.mjs';
import { testContextRollup } from './analytics-player-context.mjs';

const require = createRequire(import.meta.url);
require('tsx/cjs');
const { RocketStats } = require('../../src/runtime/RocketStats.ts');
const { analyticsPages, buildRocketAnalytics } = require('../../src/runtime/rocketAnalytics.ts');
const { indexAnalyticsPage } = require('../../src/runtime/analyticsTelemetry.ts');
const { readRocketPlaystyle } = require('../../src/runtime/rocketPlaystyle.ts');
const { PrismaStudioManager } = require('../../src/runtime/PrismaStudioManager.ts');
// This test only accepts the container ID it created and never consumes a configured database URL.
const adminPassword = randomBytes(24).toString('hex');
const writerPassword = randomBytes(24).toString('hex');
const key = randomBytes(32).toString('base64url');
const container = execFileSync('docker', ['run', '-d', '--rm', '--label', 'norm.test=private-stats',
  '-p', '127.0.0.1::5432', '-e', 'POSTGRES_PASSWORD=' + adminPassword, '-e', 'POSTGRES_DB=NormPlayerStats',
  '-e', 'NORM_STATS_PASSWORD=' + writerPassword, 'postgres:16'], {encoding: 'utf8'}).trim();
assert.match(container, /^[a-f0-9]{64}$/);
let host, pool, server, releaseDir;
try {
  const port = execFileSync('docker', ['port', container, '5432/tcp'], {encoding: 'utf8'}).trim().split(':').at(-1);
  const database = (user, pass) => 'postgresql://' + user + ':' + pass + '@127.0.0.1:' + port + '/NormPlayerStats';
  pool = new pg.Pool({connectionString: database('postgres', adminPassword), connectionTimeoutMillis: 1000});
  let ready = false;
  for (let i = 0; i < 80 && !ready; i++) {
    try { await pool.query('SELECT 1'); ready = true; } catch { await wait(250); }
  }
  assert.ok(ready, 'Postgres started');
  const migrate = async file => {
    execFileSync('docker', ['exec', '-i', container, 'psql', '-v', 'ON_ERROR_STOP=1', '-U', 'postgres', '-d', 'NormPlayerStats'],
      {input: await readFile(new URL('../database/' + file, import.meta.url)), stdio: ['pipe', 'pipe', 'pipe']});
  };
  for (const file of ['init.sql', '02-login.sql', '03-batches.sql', '04-verification.sql', '05-self-reported.sql']) {
    await migrate(file);
  }
  const historical = randomUUID(), link = randomUUID(), capture = randomUUID();
  await pool.query(`INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link)
    VALUES($1,'123456789012345670','123456789012345671','Steam|old-test|0',$2)`, [historical,link]);
  await pool.query("INSERT INTO norm_stats.records(member_id,capture,seq,payload) VALUES($1,$2,0,'{}')", [historical,capture]);
  await migrate('06-profile-names.sql');
  await migrate('06-profile-names.sql');
  await migrate('07-analytics.sql');
  await migrate('07-analytics.sql');
  await migrate('09-replay-scoreboards.sql');
  await migrate('09-replay-scoreboards.sql');
  await migrate('10-coaching.sql');
  await migrate('10-coaching.sql');
  await migrate('11-coach-series.sql');
  await migrate('11-coach-series.sql');
  await migrate('12-series-gameplay.sql');
  await migrate('12-series-gameplay.sql');
  await migrate('13-anonymous-series.sql');
  await migrate('13-anonymous-series.sql');
  await testContextRollup(pool,migrate,require('../../src/runtime/analyticsPlayerContext.ts').readPlayerContext);
  await migrate('15-player-context-evidence.sql');
  await migrate('15-player-context-evidence.sql');
  await migrate('16-replay-teammate-review.sql');
  await migrate('16-replay-teammate-review.sql');
  const unknownFinish=randomUUID(), upgradeStart=new Date();
  await pool.query(`INSERT INTO norm_stats.capture_summaries(member_id,capture,finished) VALUES ($1,$2,true),($1,$3,true)`,
    [historical,capture,unknownFinish]);
  const indexedEnd=Date.parse('2025-07-01T10:05:00Z');
  await pool.query(`INSERT INTO norm_stats.analytics_coach_minutes(member_id,capture,minute,observations)
    VALUES ($1,$2,'2025-07-01T10:05:00Z',$3)`,[historical,capture,{frames:{},events:{17:{kind:'end',at:indexedEnd}}}]);
  await migrate('17-capture-finish-time.sql');
  await migrate('17-capture-finish-time.sql');
  await migrate('18-walkthrough.sql');
  await migrate('18-walkthrough.sql');
  const memberBeforeVersion = (await pool.query("SELECT to_jsonb(m) AS row FROM norm_stats.members m WHERE id=$1",[historical])).rows[0].row;
  await migrate('19-companion-version.sql');
  await migrate('19-companion-version.sql');
  const memberAfterVersion = (await pool.query("SELECT to_jsonb(m) AS row FROM norm_stats.members m WHERE id=$1",[historical])).rows[0].row;
  assert.deepEqual(memberAfterVersion,{...memberBeforeVersion,companion_version:null,companion_version_reported_at:null});
  await migrate('20-companion-settings.sql');
  await migrate('20-companion-settings.sql');
  await migrate('21-walkthrough-learning.sql');
  await migrate('21-walkthrough-learning.sql');
  await migrate('22-pro-replay-training.sql');
  await migrate('22-pro-replay-training.sql');
  await migrate('23-training-sources.sql');
  await migrate('23-training-sources.sql');
  const memberAfterSettings = (await pool.query("SELECT to_jsonb(m) AS row FROM norm_stats.members m WHERE id=$1",[historical])).rows[0].row;
  assert.deepEqual(memberAfterSettings,{...memberAfterVersion,companion_settings:null,
    companion_settings_reported_at:null,companion_settings_launch_at:null});
  await pool.query("UPDATE norm_stats.members SET companion_settings=$2,companion_settings_reported_at=now(),companion_settings_launch_at=now() WHERE id=$1",
    [historical,{startWithWindows:true}]);
  await pool.query("UPDATE norm_stats.members SET companion_version='3.7.7',companion_version_reported_at=now() WHERE id=$1",[historical]);
  const rotatedLink = randomUUID();
  await pool.query("UPDATE norm_stats.members SET link=$2 WHERE id=$1",[historical,rotatedLink]);
  assert.deepEqual((await pool.query("SELECT companion_version,companion_version_reported_at FROM norm_stats.members WHERE id=$1",[historical])).rows[0],
    {companion_version:null,companion_version_reported_at:null});
  assert.deepEqual((await pool.query("SELECT companion_settings,companion_settings_reported_at,companion_settings_launch_at FROM norm_stats.members WHERE id=$1",[historical])).rows[0],
    {companion_settings:null,companion_settings_reported_at:null,companion_settings_launch_at:null});
  await pool.query("UPDATE norm_stats.members SET link=$2 WHERE id=$1",[historical,link]);
  const upgradedFinishes=(await pool.query('SELECT capture,finished_at FROM norm_stats.capture_summaries WHERE member_id=$1',
    [historical])).rows;
  assert.equal(+upgradedFinishes.find(r=>r.capture===capture).finished_at,indexedEnd+1,
    'Bound a millisecond-only historical finish at the end of that millisecond');
  assert.ok(+upgradedFinishes.find(r=>r.capture===unknownFinish).finished_at>=+upgradeStart-5000,
    'Preserve a confirmed historical finish without using an unverified game-clock time');
  assert.deepEqual((await pool.query(`SELECT discord_username,steam_name,link,capture FROM norm_stats.members m
    JOIN norm_stats.records r ON r.member_id=m.id WHERE m.id=$1`, [historical])).rows,
    [{discord_username:null,steam_name:null,link,capture}]);
  await pool.query('DELETE FROM norm_stats.members WHERE id=$1', [historical]);
  const spatialWriter = new pg.Pool({connectionString:database('norm_stats_app',writerPassword)});
  try {
    const {testReplayTeammateReview} = await import("./analytics-replay-teammates.mjs");
    await testReplayTeammateReview(spatialWriter, require("../../src/runtime/analyticsReplayTeammates.ts"));
    const {testWalkthrough} = await import("./analytics-walkthrough.mjs");
    await testWalkthrough(spatialWriter,require("../../src/runtime/walkthrough.ts"),
      require("../../src/runtime/analyticsReplayTeammates.ts").indexReplayTeammates);
    await testCoachSeries(spatialWriter,require('../../src/runtime/rocketSeriesReviews.ts'));
    await testSeriesIngest(spatialWriter,require('../../src/runtime/seriesGameplay.ts'),require('../../src/services/companionProtocol.ts'));
    await testFieldAnalytics({admin:pool,writer:spatialWriter,migrate,indexAnalyticsPage,buildRocketAnalytics,analyticsPages});
    await testCoachingGames(spatialWriter,indexAnalyticsPage,buildRocketAnalytics);
    await testCoachTeammates(spatialWriter);
    await testGameplayProjection(spatialWriter,require('../../src/runtime/analyticsSeriesGameplay.ts').readSeriesGameplay);
  } finally { await spatialWriter.end(); }
  releaseDir = await mkdtemp(path.join(os.tmpdir(), 'norm-relay-download-'));
  const expectedDownload = Buffer.from('companion release fixture');
  await writeFile(path.join(releaseDir, 'Norm Companion App.exe'), expectedDownload);
  server = createRelay({filename: ':memory:', adminKey: key, downloadFile: releaseDir});
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const origin = 'http://127.0.0.1:' + server.address().port;
  const user = '123456789012345678', guild = '222222222222222222', other = '333333333333333333';
  const player = 'Steam|12345|0';
  let enabled = true;
  const config = {getGuildConfigResult: id => ({config: {enabled: true, rocketLeagueStats: id === guild && enabled}})};
  host = new RocketStats(config, {database: database('norm_stats_app', writerPassword), key, origin}, () => 'Legacy Server');
  assert.ok(host.configured);
  assert.equal(new RocketStats(config, {database: 'invalid', origin, key}).configured, false);
  assert.equal(new RocketStats(config, {database: database('postgres', adminPassword), origin: 'http://example.org', key}).configured, false);
  const call = (route, body, token) => fetch(origin + route, {
    method: 'POST', body: JSON.stringify(body), headers: {'Content-Type': 'application/json', ...(token ? {Authorization: 'Bearer ' + token} : {})},
  });
  const pair = async () => {
    const [savedOrigin, code] = (await host.pair(guild, user)).split(' ');
    assert.equal(savedOrigin, origin);
    assert.equal((await call('/v1/pair', {code, playerId: 'Epic|2|0'})).status, 403);
    const result = await call('/v1/pair', {code, playerId: player});
    assert.equal(result.status, 200);
    assert.equal((await call('/v1/pair', {code, playerId: player})).status, 403);
    return (await result.json()).token;
  };
  await host.authorize(guild, user, player);
  await assert.rejects(host.authorize(guild, other, player));
  await assert.rejects(host.pair(guild, other));
  let token = await pair();
  const gameKey = randomUUID();
  const batch = (goals, partial) => {
    const capture = randomUUID(), utc = '2026-01-05T08:02:0' + goals + '.1234567Z';
    return [{kind: 'start', utc, session: capture, version: 1, gameKey}, {kind: 'sample', utc, self: {Goals: goals, Shots: 5}, game: {orangeScore: 4}},
      {kind: 'end', utc, partial, reason: partial ? 'disconnected' : 'match-ended'}].map((record, seq) => ({capture, seq, record}));
  };
  const records = batch(2, true);
  const upload = async (rows, credential = token) => (await call('/v1/records', {records: rows}, credential)).status;
  const replayUtc = records[0].record.utc;
  for (const [seq,record] of [
    [0,{kind:'replayPosition',utc:replayUtc,Arena:'Stadium_P',TeamNum:0,segment:0,Location:{X:0,Y:0,Z:0}}],
    [2147483647,{kind:'replaySummary',utc:replayUtc,self:{Goals:1}}],
    [2147483646,{kind:'replayMechanics',utc:replayUtc,counts:{Whiff:0}}],
    [2147483645,{kind:'replayBoost',utc:replayUtc,pickups:0,pads:[],Arena:'Unknown'}]
  ]) assert.equal(await upload([{capture:randomUUID(),seq,record}]),400,'Replays require a capable batch consumer');
  assert.equal(await upload(records, 'wrong'), 401);
  assert.equal((await call('/v1/admin/pull', {}, token)).status, 401);
  for (const injection of [{Name: 'another player'}, {self: {PrimaryId: 'Epic|456|0'}}, {game: {Arena: 'private server name'}}]) {
    const invalid = structuredClone(records);
    Object.assign(invalid[1].record, injection);
    assert.equal(await upload(invalid), 400);
  }
  assert.equal(await upload(records), 200);
  assert.equal(await upload(records), 200);
  const fresh = await captureSyncOutput(async () => { assert.equal(await host.syncOnce(), 3); });
  assert.deepEqual(fresh, [`Legacy Server (${guild})\n${user}`]);
  assert.equal(await upload(records), 200);
  const retry = await captureSyncOutput(async () => { assert.equal(await host.syncOnce(), 3); });
  assert.deepEqual(retry, [], 'legacy duplicates are acknowledged silently');
  assert.match(await host.stats(guild, user), /2 goals/);
  assert.match(await host.stats(guild, other), /No Rocket League stats have synced/);
  const legacyStyle = await host.playstyle(guild, user);
  assert.equal(legacyStyle.coverage.source, 'recent legacy records');
  assert.equal(legacyStyle.coverage.partialEndsSeen, 1);
  assert.equal(legacyStyle.coverage.observedPlaytime, '1 second');
  assert.deepEqual(legacyStyle.carSnapshots, {});
  await host.updateDiscordUsername(user, 'legacy_player');
  const getProfile = async () => {
    const result = await fetch(origin + '/v2/device/profile', {headers:{Authorization:'Bearer '+token}});
    assert.equal(result.status,200);
    return result.json();
  };
  assert.deepEqual(await getProfile(),{playerId:player,discordId:user,discordUsername:null,platformUsername:null});
  const finished = batch(3, false);
  assert.equal(await upload([records[0], finished[0]]), 200);
  assert.deepEqual(await captureSyncOutput(() => host.syncOnce()), [`Legacy Server (${guild})\nlegacy_player (${user})`]);
  assert.deepEqual(await getProfile(),{playerId:player,discordId:user,discordUsername:'legacy_player',platformUsername:null});
  assert.equal(await upload(finished), 200);
  assert.deepEqual(await captureSyncOutput(() => host.syncOnce()), [`Legacy Server (${guild})\nlegacy_player (${user})`]);
  assert.match(await host.stats(guild, user), /1 recordings · 1 with a recorded finish\n3 goals/);
  // /rl stats uses the database clock. A bad device clock on a reconnect cannot
  // replace the valid live scoreboard for the same game.
  const futureCapture=randomUUID();
  const owner=(await pool.query('SELECT id FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2',[guild,user])).rows[0].id;
  await pool.query(`INSERT INTO norm_stats.capture_summaries(member_id,capture,game_key,seq,sample_at,scoreboard,finished)
    VALUES ($1,$2,$3,8,now()+interval '1 day','{"Goals":99}',true)`,[owner,futureCapture,gameKey]);
  try {
    assert.match(await host.stats(guild,user), /1 recordings · 1 with a recorded finish\n3 goals/);
  } finally {
    await pool.query('DELETE FROM norm_stats.capture_summaries WHERE member_id=$1 AND capture=$2',[owner,futureCapture]);
  }
  assert.equal((await pool.query('SELECT count(*) FROM norm_stats.records')).rows[0].count, '6');
  await testPlayerStatsStudio(PrismaStudioManager, database('norm_stats_app', writerPassword), user, 'legacy_player');
  const download = await fetch(origin + '/companion');
  const page = await download.text();
  assert.ok(page.includes('<title>Norm Companion App</title>'));
  assert.ok(page.includes('href="normcompanion://open"'));
  assert.ok(page.includes('href="/download/Norm%20Companion%20App.exe"'));
  const manifestUrl = origin + '/download/update.json';
  assert.equal((await fetch(manifestUrl)).status, 404);
  const manifest = '{"build":42}';
  await writeFile(path.join(releaseDir, 'update.json'), manifest);
  const update = await fetch(manifestUrl);
  assert.equal(update.status, 200);
  assert.equal(update.headers.get('content-type'), 'application/json');
  assert.equal(update.headers.get('cache-control'), 'no-cache');
  assert.equal(await update.text(), manifest);
  const head = await fetch(manifestUrl, {method: 'HEAD'});
  assert.equal(head.headers.get('content-length'), String(manifest.length));
  assert.equal(await head.text(), '');
  for (const path of ['/download/Norm%20Companion%20App.exe', '/download/NormCompanion.exe']) {
    const exe = await fetch(origin + path);
    assert.equal(exe.status, 200);
    assert.equal(exe.headers.get('content-disposition'), 'attachment; filename="Norm Companion App.exe"');
    assert.deepEqual(Buffer.from(await exe.arrayBuffer()), expectedDownload);
  }
  enabled = false;
  assert.equal(await upload(batch(4, true)), 200);
  assert.deepEqual(await captureSyncOutput(() => host.syncOnce()), [], 'revoked grants create no sync log');
  assert.equal(await upload(records), 401);
  assert.equal((await pool.query('SELECT count(*) FROM norm_stats.records')).rows[0].count, '6');
  enabled = true;
  await assert.rejects(host.pair(guild, user));
  await host.authorize(guild, user, player);
  token = await pair();
  assert.match(await host.stats(guild, user), /3 goals/);
  await host.unlink(guild, user);
  await host.syncOnce();
  assert.equal(await upload(records), 401);
  assert.equal((await pool.query('SELECT count(*) FROM norm_stats.records')).rows[0].count, '0');
  // The standalone relay supports pairing codes when the one-click handoff endpoint is unavailable.
  const fallback = await host.claimEpicAccount(guild, user, 'c'.repeat(32));
  const [legacyOrigin, legacyCode] = fallback.code.split(' ');
  assert.equal(legacyOrigin, origin);
  assert.equal((await call('/v1/pair', {code: legacyCode, playerId: fallback.player})).status, 200);
  assert.equal((await pool.query('SELECT self_reported FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2',
    [guild, user])).rows[0].self_reported, true);
  await host.unlink(guild, user);
  await testSeriesHost(RocketStats, database('norm_stats_app', writerPassword), pool, origin, key);
  await testBatchHost(RocketStats, database('norm_stats_app', writerPassword), pool, origin, key);
  await testVerifiedHost(RocketStats, database('norm_stats_app', writerPassword), pool);
  await testClaimedHost(RocketStats, database('norm_stats_app', writerPassword), pool);
  await testUsernameBackfill(RocketStats, database('norm_stats_app', writerPassword), pool);
  await testAnalyticsScoreboards(pool, buildRocketAnalytics, analyticsPages, readRocketPlaystyle, indexAnalyticsPage);
  await testAnalyticsHost(RocketStats, database('norm_stats_app', writerPassword), pool, key,
    indexAnalyticsPage, buildRocketAnalytics, analyticsPages);
  console.info('Private relay and isolated Postgres integration passed.');
} finally {
  await host?.dispose();
  await pool?.end();
  if (server) { const closed = once(server, 'close'); server.close(); await closed; }
  execFileSync('docker', ['stop', '-t', '1', container], {stdio: 'pipe'});
  if (releaseDir) await rm(releaseDir, {recursive: true, force: true});
}
