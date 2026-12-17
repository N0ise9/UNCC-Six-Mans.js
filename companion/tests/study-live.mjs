import assert from "node:assert/strict";
import { mkdtempDisposableSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { gzipSync } from "node:zlib";
import { historyId } from "../../scripts/study-history.mjs";
import { readLive } from "../../scripts/study-live.mjs";

const utc = (ms) => new Date(Date.UTC(2026, 0, 1) + ms).toISOString();
const event = (ms, kind, props) => ({ kind, utc: utc(ms), ...props });
const start = event(0, "start", { session: "private-session", gameKey: "PRIVATE-Key", version: 1 });
const end = event(8000, "end", { reason: "match-ended", partial: false, winnerTeam: 1 });
const sample = (ms, self = {}, game = {}) => event(ms, "sample", { self, game });

test("player repeat hits require an observable window even after a quick follow-up", async (t) => {
  const hit = (ms, after) => event(ms, "BallHit", { PreHitSpeed: 50, PostHitSpeed: after });
  const samples = Array.from({ length: 36 }, (_, i) => sample(i * 200 + 10));
  const rows = [
    start,
    ...samples,
    hit(50, 35),
    hit(300, 50),
    hit(1850, 80),
    hit(1900, 80),
    hit(3800, 35),
    hit(4200, 50),
    event(4400, "GoalScored"),
    event(5500, "RoundStarted"),
    hit(6600, 90),
    hit(6900, 50),
    end,
  ].sort((a, b) => a.utc.localeCompare(b.utc));
  const result = await readLive(recording(t)(rows));
  assert.deepEqual([result.slowerTrials, result.slowerRepeat, result.fasterTrials, result.fasterRepeat], [1, 1, 1, 0]);
});

function recording(t) {
  const dir = mkdtempDisposableSync(path.join(os.tmpdir(), "norm-live-test-"));
  t.after(() => dir.remove());
  const file = path.join(dir.path, "capture.jsonl.gz");
  return (rows, truncate = 0) => {
    const bytes = gzipSync(rows.map((r) => JSON.stringify(r)).join("\r\n") + "\r\n");
    writeFileSync(file, bytes.subarray(0, bytes.length - truncate));
    return file;
  };
}

test("matches the history key without exporting identifiers or unknown fields", async (t) => {
  const save = recording(t);
  const f = { bOnGround: false, bOnWall: false, bBoosting: true };
  const data = await readLive(
    save([
      start,
      event(10, "RoundStarted"),
      sample(100, { ...f, Boost: 80, Speed: 70, Name: "private" }, { PlaylistId: 11, ballTeam: 0, Arena: "private" }),
      event(116, "BallHit", { Location: { Z: 300 } }),
      sample(200, { ...f, Boost: 20, Speed: 50 }, { ballTeam: 1 }),
      sample(500, { ...f, Boost: 0, Speed: 10 }, { ballTeam: 1 }),
      event(550, "BallHit"),
      sample(
        600,
        { Goals: 3, Shots: 5, Saves: 1, TeamNum: 1, Touches: 9, Score: 700 },
        { blueScore: 2, orangeScore: 3, bHasWinner: true }
      ),
      end,
    ])
  );
  assert.equal(data.id, historyId("private-key"));
  assert.equal(JSON.stringify(data).toLowerCase().includes("private"), false);
  assert.ok(Object.values(data).every((v) => v === null || typeof v !== "object"));
  assert.deepEqual([data.start, data.end, data.finished, data.partial], [utc(0), utc(8000), true, false]);
  assert.deepEqual([data.size, data.team, data.blueScore, data.orangeScore], [2, 1, 2, 3]);
  assert.deepEqual(
    [data.goals, data.shots, data.assists, data.saves, data.touches, data.score],
    [3, 5, null, 1, 9, 700]
  );
  assert.deepEqual([data.ballHits, data.ballHitHeights, data.highBallHits, data.teamSwitches], [2, 1, 1, 1]);
  assert.deepEqual([data.samples, data.boostSamples, data.speedSamples, data.seconds], [4, 3, 3, 0.4]);
  assert.deepEqual([data.meanBoost, data.meanSpeed, data.lowBoostPct], [20, 37.5, 87.5]);
  assert.deepEqual([data.boostingSeconds, data.airborneSeconds, data.powerslideSeconds], [0.4, 0.4, null]);
});

test("sparse controls and gaps do not invent flight time, boost use or possession changes", async (t) => {
  const save = recording(t);
  const active = (ms) => sample(ms, { bOnGround: true, Speed: 40 }, { ballTeam: 0, PlaylistId: 7 });
  const ignored = (ms) => sample(ms, { bBoosting: true, Speed: 70, Boost: 100 }, { ballTeam: 1 });
  const data = await readLive(
    save([
      { ...start, gameKey: null },
      active(100),
      active(300),
      event(350, "MatchPaused"),
      ignored(360),
      ignored(380),
      event(400, "MatchUnpaused"),
      active(500),
      sample(550, { bDemolished: true }),
      active(600),
      event(620, "GoalScored"),
      ignored(650),
      event(720, "CountdownBegin"),
      ignored(740),
      event(1200, "RoundStarted"),
      active(1300),
      sample(1400, {}, { bReplay: true, blueScore: 76 }),
      active(1500),
      sample(3000, { bBoosting: true }, { ballTeam: 1 }),
      end,
    ])
  );
  assert.equal(data.id, historyId(null, start.session));
  assert.deepEqual([data.size, data.seconds, data.teamSwitches, data.meanSpeed], [null, 0.2, 0, 40]);
  for (const key of ["blueScore", "meanBoost", "lowBoostPct", "boostingSeconds", "airborneSeconds", "highBallHits"])
    assert.equal(data[key], null, key);
});

test("only a clean gzip and explicit match finish can finalize a capture", async (t) => {
  const save = recording(t);
  const rows = [start, sample(100), sample(200)];
  for (const final of [[], [{ ...end, partial: true }], [{ ...end, reason: "player-left" }]]) {
    const file = save([...rows, ...final]);
    assert.equal(await readLive(file), null);
    const provisional = await readLive(file, { allowPartial: true });
    assert.equal(provisional.partial, true);
    assert.equal(provisional.finished, false);
  }
  const file = save([...rows, end], 4);
  assert.equal(await readLive(file), null);
  const partial = await readLive(file, { allowPartial: true });
  assert.ok(!partial || (partial.partial && !partial.finished));
});

test("rejects malformed, unordered and mixed-match recordings", async (t) => {
  const save = recording(t);
  for (const rows of [
    [sample(100), end],
    [start, end],
    [start, sample(200), sample(100), end],
    [start, sample(100), start, end],
    [start, sample(100), end, sample(9000)],
    [start, { kind: "sample", utc: "not-a-date" }, end],
  ])
    assert.equal(await readLive(save(rows), { allowPartial: true }), null);
});
