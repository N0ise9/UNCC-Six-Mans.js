import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { randomBytes, randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { setTimeout as wait } from "node:timers/promises";
import { gzipSync, gunzipSync } from "node:zlib";
import { parse } from "dotenv";
import pg from "pg";

const require = createRequire(import.meta.url);
require("tsx/cjs");
const { RocketStats } = require("../../src/runtime/RocketStats.ts");
const mode = process.argv[2];
const epicClaim = process.argv[3] === "--epic-id";
if (!["--local", "--live"].includes(mode) || process.argv.length !== (epicClaim ? 4 : 3)) {
  throw new Error("Choose --local or --live. Add --epic-id to pair using a self-reported Epic Account ID.");
}

function syntheticGame() {
  const capture = randomUUID(), gameKey = randomUUID(), lines = [];
  const start = Date.UTC(2026, 0, 5, 9);
  const iso = ms => new Date(start + ms).toISOString().replace("Z", "0000Z");
  const add = record => lines.push(JSON.stringify({ capture, seq: lines.length, record }));
  let seed = 12060;
  const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  add({ kind: "start", utc: iso(0), session: capture, version: 1, gameKey });
  for (let i = 0; i < 36000; i++) {
    const elapsed = Math.floor(i / 120), utc = iso(i * 1000 / 120);
    const self = { TeamNum: 0, Score: elapsed, Goals: 2, Assists: 1, Saves: 3, Shots: 6,
      Touches: Math.floor(elapsed / 9), CarTouches: Math.floor(elapsed / 37), Demos: 1,
      bHasCar: true, bOnWall: false, bDemolished: false, bBoosting: rand() > 0.5,
      bOnGround: rand() > 0.5, bPowersliding: rand() > 0.5, bSupersonic: rand() > 0.5,
      Boost: Math.floor(rand() * 101), Speed: Math.round(rand() * 230000) / 100 };
    const game = { PlaylistId: 11, Arena: "Stadium_P", blueScore: 3, orangeScore: 1, TimeSeconds: 300 - elapsed,
      bReplay: false, bHasWinner: false, bOvertime: false, ballTeam: i % 2, ballSpeed: Math.round(rand() * 600000) / 100 };
    add({ kind: "sample", self, game, utc });
    if (i % 1200 === 0) add({ kind: "BallHit", utc, PreHitSpeed: 1291, PostHitSpeed: 1748 });
  }
  add({ kind: "end", utc: iso(300000), partial: false, reason: "match-ended", winnerTeam: 0 });
  const raw = Buffer.from(lines.join("\n") + "\n");
  const packed = gzipSync(raw, { level: 6 });
  assert.ok(packed.length >= 800000 && packed.length <= 1048576 && raw.length < 32 * 1048576);
  return { packed, raw, count: lines.length };
}

async function verify(origin, key, writerDatabase, pool) {
  const id = randomUUID();
  const snowflake = () => String(200000000000000000n + BigInt("0x" + randomBytes(7).toString("hex")));
  const guild = snowflake(), user = snowflake(), epicId = randomBytes(16).toString("hex"), player = "Epic|" + epicId + "|0";
  const config = { getGuildConfigResult: id => ({ config: { enabled: id === guild, rocketLeagueStats: true } }) };
  const host = new RocketStats(config, { database: writerDatabase, key, origin });
  const batch = syntheticGame();
  if (!host.configured) throw new Error("Disposable ingestion host could not initialize.");
  let link, token;
  const request = async (label, path, opts, expected = 200) => {
    const response = await fetch(origin + path, { redirect: "error", signal: AbortSignal.timeout(30000), ...opts });
    if (response.status !== expected) {
      await response.body?.cancel();
      throw new Error(label + " returned HTTP " + response.status + " (expected " + expected + ").");
    }
    console.log(label + " HTTP " + response.status);
    return response.json();
  };
  const post = (label, path, data, credential, status) => request(label, path, {
    method: "POST", headers: { "Content-Type": "application/json", ...(credential ? { Authorization: "Bearer " + credential } : {}) },
    body: JSON.stringify(data),
  }, status);
  try {
    await post("Health", "/v2/admin/health", {}, key);
    let claim;
    if (epicClaim) claim = await host.claimEpicAccount(guild, user, epicId.toUpperCase());
    else await host.authorize(guild, user, player);
    const member = await pool.query("SELECT link FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2", [guild, user]);
    link = member.rows[0].link;
    let device;
    if (epicClaim) {
      const launch = new URL(claim.url), handoff = launch.hash.slice(1);
      assert.ok(launch.origin === origin && launch.pathname === "/verify/epic-companion" && handoff.length === 43);
      assert.equal(claim.player, player);
      await assert.rejects(host.claimEpicAccount(guild, snowflake(), epicId), /already linked/);
      const screen = await request("Account link", "/verify/epic-claim", {method: "POST", headers: {
        Origin: origin, "Content-Type": "application/json" }, body: JSON.stringify({ticket:handoff})});
      assert.ok(screen.guild === guild && screen.user === user && screen.playerId === player);
      const input = {handoff, acceptSelfReported: true};
      await post("Older client", "/v2/verify/preview", {handoff}, null, 426);
      const preview = await post("Preview", "/v2/verify/preview", input);
      assert.ok(preview.source === "self-reported" && preview.playerId === player);
      device = await post("Pair", "/v2/verify/redeem", input);
      assert.ok(device.source === "self-reported" && device.playerId === player);
      await post("Reuse", "/v2/verify/redeem", input, null, 403);
    } else {
      const [pairOrigin, code] = (await host.pair(guild, user)).split(" ");
      assert.ok(pairOrigin === origin && code.length === 43);
      device = await post("Pair", "/v1/pair", { code, playerId: player });
    }
    assert.ok(device.protocol === 2 && typeof device.token === "string" && device.token.length === 43);
    token = device.token;
    const pending = await request("Upload", "/v2/batches/" + id, {
      method: "PUT", headers: { "Content-Type": "application/gzip", Authorization: "Bearer " + token }, body: batch.packed,
    }, 202);
    assert.ok(pending.status === "pending");
    const initial = await post("Pending receipt", "/v2/receipts", { ids: [id] }, token);
    assert.ok(initial.pending.includes(id) && !initial.committed.length);
    const page = await post("Pull", "/v2/admin/pull", {}, key);
    // Public pull is FIFO and read-only. Leave all other entries to the actual host.
    // syncOnce() is deliberately not used: a disposable database cannot authorize unrelated grants.
    const item = page.items.find(row => row.link === link && row.id === id);
    if (!item) throw new Error("Synthetic item was absent from the first page; all other items were left alone.");
    assert.ok(batch.packed.equals(Buffer.from(item.body, "base64")), "Worker round trip changed gzip payload");
    assert.equal(await host.importBatch(link, id, item.body), "committed");
    const { rows } = await pool.query("SELECT record_count,gzip FROM norm_stats.telemetry_batches WHERE id=$1", [id]);
    assert.equal(Number(rows[0].record_count), batch.count);
    assert.ok(gunzipSync(rows[0].gzip).equals(batch.raw), "Local filtered archive differs from original projection");
    const totals = await host.stats(guild, user);
    assert.ok(totals.includes("1 with a recorded finish") && totals.includes("2 goals") && totals.includes("6 shots") &&
      totals.includes("1 assists") && totals.includes("3 saves"));
    await post("Commit acknowledgement", "/v2/admin/ack", { items: [{ id, link, status: "committed" }] }, key);
    const confirmed = await post("Confirmed receipt", "/v2/receipts", { ids: [id] }, token);
    assert.ok(confirmed.committed.includes(id) && !confirmed.pending.length);
    console.log(JSON.stringify({ frames: 36000, validatedRecords: batch.count, uploadBytes: batch.packed.length,
      rawBytes: batch.raw.length, postgresArchiveBytes: rows[0].gzip.length, games: 1, goals: 2, shots: 6, assists: 1, saves: 3 }));
  } finally {
    try {
      if (link) {
        await post("Revoke synthetic grant", "/v1/admin/revoke", { link }, key);
        if (token) {
          const revoked = await post("Revoked receipt", "/v2/receipts", { ids: [id] }, token, 401);
          assert.ok(revoked.error === "invalid_device");
        }
      }
    } finally {
      await host.dispose();
    }
  }
}

let origin, key, emulator, container, pool;
const docker = args => execFileSync("docker", args, { encoding: "utf8", stdio: ["pipe", "pipe", "pipe"] }).trim();
try {
  if (mode === "--live") {
    const env = process.env.NORM_RELAY_URL && process.env.NORM_RELAY_KEY
      ? process.env : parse(await readFile(new URL("../../.env", import.meta.url)));
    const url = new URL(env.NORM_RELAY_URL);
    if (url.protocol !== "https:" || !url.hostname.endsWith(".workers.dev") || url.href !== url.origin + "/" ||
        !env.NORM_RELAY_KEY || env.NORM_RELAY_KEY.length < 32) throw new Error("A deployed workers.dev origin and relay key are required.");
    origin = url.origin; key = env.NORM_RELAY_KEY;
  } else {
    key = randomBytes(32).toString("base64url");
    const { startTestRelay } = await import("../cloudflare/test-fixture.mjs");
    emulator = await startTestRelay(key);
    origin = (await emulator.ready).origin;
  }
  const adminPassword = randomBytes(24).toString("hex"), writerPassword = randomBytes(24).toString("hex");
  container = docker(["run", "-d", "--rm", "--label", "norm.test=live-synthetic", "-p", "127.0.0.1::5432",
    "-e", "POSTGRES_PASSWORD=" + adminPassword, "-e", "NORM_STATS_PASSWORD=" + writerPassword, "-e", "POSTGRES_DB=NormPlayerStats", "postgres:16"]);
  assert.match(container, /^[a-f0-9]{64}$/);
  const mapped = docker(["port", container, "5432/tcp"]);
  assert.match(mapped, /^127\.0\.0\.1:\d+$/);
  const database = (login, password) => "postgresql://" + login + ":" + password + "@" + mapped + "/NormPlayerStats";
  pool = new pg.Pool({ connectionString: database("postgres", adminPassword), connectionTimeoutMillis: 1000 });
  let ready = false;
  for (let attempt = 0; attempt < 80 && !ready; attempt++) {
    try { await pool.query("SELECT 1"); ready = true; } catch { await wait(250); }
  }
  if (!ready) throw new Error("Disposable PostgreSQL startup timed out.");
  for (const file of ["init.sql", "02-login.sql", "03-batches.sql", "04-verification.sql", "05-self-reported.sql",
    "06-profile-names.sql", "07-analytics.sql", "08-field-analytics.sql", "09-replay-scoreboards.sql", "10-coaching.sql", "11-coach-series.sql", "12-series-gameplay.sql", "13-anonymous-series.sql",
    "14-player-context-days.sql","15-player-context-evidence.sql","16-replay-teammate-review.sql","17-capture-finish-time.sql","18-walkthrough.sql","19-companion-version.sql","20-companion-settings.sql",
    "21-walkthrough-learning.sql","22-pro-replay-training.sql","23-training-sources.sql"]) {
    execFileSync("docker", ["exec", "-i", container, "psql", "-v", "ON_ERROR_STOP=1", "-U", "postgres", "-d", "NormPlayerStats"],
      { input: await readFile(new URL("../database/" + file, import.meta.url)), stdio: ["pipe", "pipe", "pipe"] });
  }
  await verify(origin, key, database("norm_stats_app", writerPassword), pool);
} catch (error) {
  // Container launch/passwords and request bodies can appear in arbitrary tool errors.
  // Emit only the fixture's own nonsecret phase/status, never an exception object or command line.
  const safe = /^(Health|Account link|Older client|Preview|Pair|Reuse|Upload|Pending receipt|Pull|Commit acknowledgement|Confirmed receipt|Revoke synthetic grant|Revoked receipt) returned HTTP [0-9]+ \(expected [0-9]+\)\.$/;
  console.error(safe.test(error.message) ? error.message : "Synthetic relay verification failed (" + (error.code === "ERR_ASSERTION" ? "unexpected result" : "setup or processing error") + ").");
  process.exitCode = 1;
} finally {
  await pool?.end();
  if (container && /^[a-f0-9]{64}$/.test(container)) docker(["stop", "-t", "1", container]);
  await emulator?.dispose();
}
