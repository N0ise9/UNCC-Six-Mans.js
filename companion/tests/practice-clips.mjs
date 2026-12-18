import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { replayClips, updateClips } from "../../scripts/practice-clips.mjs";
import { replayScenes, splitReplayFiles } from "../../scripts/practice-scenes.mjs";
import { decodeGroup, gameIndex } from "../../scripts/practice-library.mjs";

function game(size = 2, length = 8) {
  const players = Array.from({ length: size * 2 }, (_, i) => ({ id: "seat" + i, team: +(i >= size) }));
  const frames = Array.from({ length }, (_, i) => ({
    t: i * 125, observedMs: i * 125 - i % 30, blueScore: 1, clock: 280,
    ball: [100, i, 450], ballVelocity: [0, 400, 50], ballSpin: [0.1, 0.2, 0.3],
    cars: players.map(({ id }, j) => ({
      id, p: [300 * (j + 1), i, 17], v: [0, 20, 0], q: [0, 0, 0, 1], omega: [0, 0, 0], boost: 35,
      controls: { Steer: 128, Throttle: 255, Boosting: true, Powerslide: false, Jump: false },
    })).reverse(),
  }));
  return { size, players, frames, sampleMs: 125 };
}

test("library pass deduplicates, holds entire matches out and resumes from the model's index prefix", async t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "practice-clips-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const file = path.join(root, "library.keys");
  const files = ["a", "b", "a", "c", "d", "e"].map((s, i) => ({ bytes: Buffer.from(s), cursor: { entry: i + 1 } }));
  const rows = ["a", "b", "c", "e"].map((s, i) => ({
    file_sha256: createHash("sha256").update(s).digest("hex"),
    game_key: ["1", "5", "2", "3"][i].padStart(8, "0").padEnd(64, "0"),
    team_size: 2, training_source: ["ssl", "pro", "elite", "ssl"][i],
  }));
  const db = { query: async () => ({ rows }) };
  async function read(count, start, pass, legacyCursor) {
    const index = gameIndex(file, count);
    try {
      const output = [];
      for await (const rec of decodeGroup(files.slice(start), db, index, pass, bytes => {
        if (bytes.toString() === "e") throw Object.assign(Error("large"), {code:"ERR_CHILD_PROCESS_STDIO_MAXBUFFER"});
        return game(2, 1600);
      }, 1, legacyCursor)) output.push(rec);
      return output;
    } finally { index.close(); }
  }
  const first = await read(0, 0, 1);
  assert.deepEqual(first.map(r => r.kind), ["train", "held", "duplicates", "train", "unmatched", "invalid"]);
  assert.deepEqual(first[0].clips.map(c => c.frames.length).sort((a, b) => b - a), [128, ...Array(16).fill(8)]);
  assert.equal(first[0].cursor.sampling, 2);
  assert.equal(first[0].clips[0].source, "ssl");
  assert.equal(first[1].clips[0].source, "pro");
  assert.deepEqual(first.map(r => r.cursor.seen), [1, 2, 2, 3, 3, 4]);
  assert.deepEqual(await read(first[0].cursor.seen, 1, 1), first.slice(1));
  const pending = { entry: 1, seen: 1 };
  const legacy = await read(0, 0, 1, pending);
  assert.deepEqual(legacy[0].cursor, pending);
  assert.deepEqual(legacy[0].clips.map(c => c.frames.length), Array(32).fill(8));
  assert.deepEqual(legacy.slice(1), first.slice(1));
  assert.notDeepEqual((await read(0, 0, 2))[0].clips, first[0].clips);
  assert.equal(fs.statSync(file).size, 4 * 32);
  assert.throws(() => gameIndex(file, 5), /Incomplete/);
  assert.doesNotMatch(JSON.stringify(first), /game_key|file_sha256|seat|\.replay/);
});

test("one read-only query assigns whole games to separate cohorts and drops unverified recordings", async () => {
  let queried = 0;
  const bytes = ["a", "b", "c", "d", "e"].map(v => Buffer.from(v));
  const db = { async query(sql, [files]) {
    queried++;
    assert.match(sql, /^\s*SELECT /);
    assert.equal(files.length, bytes.length);
    const add = (file_sha256, game_key, training_source = "pro") =>
      ({ file_sha256, game_key, training_source, team_size: 2 });
    return { rows: [add(files[0], "f".repeat(64)), add(files[1], "00000001" + "b".repeat(56)),
      add(files[2], "f".repeat(64)), add(files[3], "broken"), add(files[4], "0".repeat(64), "unknown"),
      add("missing", "0".repeat(64))] };
  }};
  const row = bytes => ({ bytes, size: 2, source: "pro" });
  assert.deepEqual(await splitReplayFiles(db, [...bytes, bytes[1]]), {
    train: [row(bytes[1])], check: [row(bytes[0]), row(bytes[2])],
  });
  assert.equal(queried, 1);
});

test("clips alternate the teams and retain only observed channels for every seat", () => {
  const g = game();
  const [a, b, c] = g.frames[2].cars;
  a.controls = { Steer: 255, Throttle: 0, Boosting: false, Powerslide: true, Jump: true };
  b.controls = { Steer: 0, Throttle: 128, Dodge: true, DoubleJump: true, Yaw: 0.1, Roll: 0.2, Pitch: -0.5 };
  c.controls = { Steer: -1, Throttle: 256, Jump: 0, Boosting: "false" };
  const [clip] = replayClips(g, 2, "pro");
  assert.equal(clip.frames.length, 8);
  const { cars } = clip.frames[2];
  assert.deepEqual(cars.map(car => car.p[0]), [300, 900, 600, 1200]);
  assert.deepEqual(cars[0].controls, { steer: 0, throttle: 1, boost: true, handbrake: false, jump: false });
  assert.deepEqual(cars[1].controls, { steer: -1, throttle: 0 });
  assert.deepEqual(cars[2].controls, {});
  assert.deepEqual(cars[3].controls, { steer: 1, throttle: -1, boost: false, handbrake: true, jump: true });
  assert.equal(cars[3].boost, 35);
  assert.doesNotMatch(JSON.stringify(clip), /seat|clock|Score|observedMs|id|Pitch|Dodge|DoubleJump/);
  const [drill] = replayScenes(g, 2, "pro", () => 0);
  assert.ok(drill.cars.every(c => !Object.hasOwn(c, "controls")));
});

test("cuts, gaps, invalid movement and missing bodies never become adjacent samples", () => {
  for (const breakPlay of [
    f => f.cut = true, f => f.t += 125, f => f.observedMs -= 100, f => f.cars.pop(),
    f => f.cars[0].id = f.cars[1].id, f => f.cars[0].p[0] += 2000, f => f.ball[1] += 3000,
    f => f.cars[0].p = f.cars[1].p, f => f.cars[1].p = [893.03, 5132, 17], f => f.ball = f.cars[0].p,
    f => f.ballSpin = undefined, f => f.cars[0].q = [0, 0, 0, 0], f => f.cars[0].v = [0, NaN, 10],
  ]) {
    const g = game(3);
    breakPlay(g.frames[4]);
    assert.deepEqual(replayClips(g, 3, "ssl"), []);
  }
  const g = game(1, 480);
  g.frames[200].cut = true;
  const clips = replayClips(g, 1, "elite");
  assert.equal(clips.filter(c => c.frames.length === 128).length, 1);
  const frames = clips.flatMap(c => c.frames.map(f => f.ball[1]));
  assert.equal(new Set(frames).size, 24 * 8);
  assert.deepEqual(frames, frames.toSorted((a, b) => a - b));
  assert.ok(!frames.includes(200));
  assert.deepEqual(replayClips(g, 2, "elite"), []);
  assert.deepEqual(replayClips(g, 1, "unverified"), []);
});

test("the longest available history stops at discontinuities and includes no intervening gaps", () => {
  const g = game(3, 240);
  g.frames[63].cut = true;
  g.frames[136].cars[1].p[0] += 2000;
  for (const f of g.frames.slice(188)) f.blueScore++;
  const clips = replayClips(g, 3, "ssl");
  const extended = clips.filter(c => c.frames.length > 8);
  assert.equal(extended.length, 1);
  assert.deepEqual(extended[0].frames.map(f => f.ball[1]), Array.from({ length: 72 }, (_, i) => 64 + i));
  for (const { frames } of clips)
    assert.ok(frames.every((f, i) => f.ball[1] === frames[0].ball[1] + i));
});

test("long training and held-out sequences rotate by their frame cost", t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "norm-context-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const file = path.join(root, "neural-replays.json");
  const [clip] = replayClips(game(1, 128), 1, "ssl");
  const rows = Array.from({ length: 22 }, (_, i) => ({
    ...clip, frames: clip.frames.map(f => ({ ...f, ball: [i, f.ball[1], 200] })),
  }));
  assert.deepEqual(updateClips(file, { train: rows, check: rows }), { train: 20, check: 5 });
  const result = JSON.parse(fs.readFileSync(file, "utf8"));
  assert.equal(result.train[0].frames[0].ball[0], 2);
  assert.equal(result.check[0].frames[0].ball[0], 17);
  assert.equal(result.check[0].frames.length, 128);
  assert.ok(fs.statSync(file).size < 32_000_000);
});

test("anonymous cache rotates per mode and split, deduplicates and stays below 32 MB", t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "norm-clip-test-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const file = path.join(root, "neural-replays.json");
  const rows = n => [1, 2, 3].flatMap(size => {
    const [clip] = replayClips(game(size), size, "pro");
    return Array.from({ length: n }, (_, i) => ({
      ...clip, metadata: "not for storage", frames: clip.frames.map(f => ({ ...f, ball: [i, n, 200] })),
    }));
  });
  const additions = { train: rows(338), check: rows(87) };
  const expected = { train: 999, check: 249 };
  assert.deepEqual(updateClips(file, additions), expected);
  assert.deepEqual(updateClips(file, { train: additions.train.slice(-3), check: [] }), expected);
  assert.ok(fs.statSync(file).size < 32_000_000);
  const text = fs.readFileSync(file, "utf8");
  assert.doesNotMatch(text, /metadata|seat|clock|Score|player|observedMs/);
  const result = JSON.parse(text);
  assert.equal(result.version, 1);
  for (const size of [1, 2, 3]) {
    assert.equal(result.train.filter(c => c.size === size).length, 333);
    assert.equal(result.check.filter(c => c.size === size).length, 83);
  }
  assert.deepEqual(result.train[0].frames[0].ball, [5, 338, 200]);
  assert.deepEqual(result.check[0].frames[0].ball, [4, 87, 200]);
});
