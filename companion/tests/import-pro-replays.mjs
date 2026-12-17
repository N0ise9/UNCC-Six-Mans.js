import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { build as bundle } from "esbuild";
import { importProReplays } from "../../scripts/import-pro-replays.mjs";
import { importProReplays as importTraining, openCheckpoint } from "../../scripts/training-import.mjs";
import { checkpointVersion, priorWindowsVersion, trainingScan } from "../../scripts/training-scan.mjs";

// Exercise discovery, hashing, child-process settings and the database boundary
// without decoding a personal recording or connecting to any database.
function fixture(t) {
  const root = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "norm-training-test-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  function write(relative, data) {
    const file = path.join(root, relative);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, data);
    return file;
  }
  const calls = { builds: 0, decoded: [], prepared: [], opened: 0, saved: [], batches: [], closed: 0, messages: [], labels: [] };
  const reader = write("reader", "reader-v1");
  const saved = new Set(["existing"]);
  const runtime = {
    prepareProReplay(decoded, hash) {
      calls.prepared.push([decoded, hash]);
      if (typeof decoded === "object") decoded = decoded.id;
      if (decoded === "invalid") throw new Error("private preparation details");
      return { gameKey: decoded.split(":")[0], fileHash: hash, size: decoded.startsWith("duel") ? 1 : 3, observations: [1, 2],
        motion: { rows: [[8, 3, 1, 2, 5], [9, 4, 1, 0, 1]] } };
    },
    isTrainingRejection: error => error.message === "private preparation details",
    async trainingCheckpointKey() { return "test-target"; },
    async openTrainingPool() {
      calls.opened++;
      return { async end() { calls.closed++; } };
    },
    async saveProReplayBatch(_pool, records) {
      calls.batches.push(records.length);
      return records.map(record => {
        calls.saved.push(record.gameKey);
        calls.labels.push(record.source);
        const inserted = !saved.has(record.gameKey);
        saved.add(record.gameKey);
        return inserted;
      });
    },
  };
  const tools = {
    build() { calls.builds++; return reader; },
    checkpoint: path.join(root, "cache", "test.sqlite"),
    signals: new EventEmitter(),
    load: () => runtime,
    run(exe, args, options) {
      calls.decoded.push({ exe, args, options });
      return { status: 0, stdout: Buffer.from(JSON.stringify(fs.readFileSync(args[0], "utf8"))) };
    },
    log: line => calls.messages.push(line),
  };
  return { root, write, calls, runtime, tools, log: () => calls.messages.join("\n") };
}

test("dry-run scans nested folders deterministically, deduplicates bytes and games, and never opens a pool", async t => {
  const { root, write, calls, tools, log } = fixture(t);
  const last = write("z/third.REPLAY", "same:other-perspective");
  const first = write("first.replay", "same");
  const second = write("nested folder/second.replay", "duel");
  write("z/copy.replay", "duel");
  write("nested folder/replay.txt", "ignored");
  const inputs = [root, "--dry-run", first, path.dirname(second)];
  assert.equal(await importProReplays(inputs, tools), 0);
  assert.equal(calls.builds, 1);
  assert.deepEqual(calls.decoded.map(c => c.args), [[first], [second], [last]]);
  const { options } = calls.decoded[0];
  assert.deepEqual(JSON.parse(options.input), { training: true });
  assert.equal(options.timeout, 90_000);
  assert.equal(options.maxBuffer, 16 * 1024 * 1024);
  assert.deepEqual(options.stdio, ["pipe", "pipe", "ignore"]);
  assert.ok(Object.keys(options.env).every(name => ["SystemRoot", "PATH", "TEMP", "TMP"].includes(name)));
  assert.deepEqual(calls.prepared[0], ["same", createHash("sha256").update("same").digest("hex")]);
  assert.equal(calls.opened, 0);
  assert.ok(!fs.existsSync(tools.checkpoint));
  assert.deepEqual(calls.saved, []);
  assert.match(log(), /Ready 2 · duplicates 2 · skipped 0 · decisions 4 · movement samples 14 · 1v1 games 1 · 3v3 games 1/);
});

test("explicit paths retain their order and safely skip games already in storage", async t => {
  const { write, calls, tools, log } = fixture(t);
  const old = write("z.replay", "existing");
  const fresh = write("a.replay", "new");
  const duplicate = write("second.replay", "existing:alternate");
  assert.equal(await importProReplays([old, fresh, duplicate], tools), 0);
  assert.deepEqual(calls.saved, ["existing", "new", "existing"]);
  assert.equal(calls.opened, 1);
  assert.equal(calls.closed, 1);
  assert.match(log(), /Imported or upgraded 1 · duplicates 2 · skipped 0 · decisions 2 · movement samples 7/);
  assert.equal(await importProReplays([old], tools), 0);
  assert.match(log(), /resumed 1/);
});

test("the unverified finish count excludes duplicates and rejected recordings", async t => {
  const { write, tools, log } = fixture(t);
  const files = ["new", "existing", "invalid"].map(id => write(id + ".replay", id));
  tools.run = (_, [file]) => ({ status: 0, stdout: Buffer.from(JSON.stringify({
    id: fs.readFileSync(file, "utf8"), partial: true,
  })) });
  assert.equal(await importProReplays(files, tools), 0);
  assert.match(log(), /Imported or upgraded 1 · duplicates 1 · skipped 1/);
  assert.match(log(), /accepted without verified finish 1/);
});

test("a checkpoint skips bytes and decoding, is scoped to the active database, and stores no raw paths or IDs", async t => {
  const { write, calls, runtime, tools, log } = fixture(t);
  const file = write("sensitive-name.replay", "private-identifier");
  assert.equal(await importProReplays([file], tools), 0);
  const open = t.mock.method(fs, "openSync");
  assert.equal(await importProReplays([file], tools), 0);
  assert.equal(open.mock.calls.some(c => c.arguments[0] === file), false);
  open.mock.restore();
  assert.equal(calls.decoded.length, 1);
  assert.match(log(), /resumed 1/);
  assert.doesNotMatch(fs.readFileSync(tools.checkpoint).toString(), /sensitive-name|private-identifier|test-target/);
  runtime.trainingCheckpointKey = async () => "other-target";
  assert.equal(await importProReplays([file], tools), 0);
  write("reader", "reader-v2");
  assert.equal(await importProReplays([file], tools), 0);
  write("sensitive-name.replay", "updated");
  assert.equal(await importProReplays([file], tools), 0);
  assert.equal(await importProReplays([file, "--source", "elite"], tools), 0);
  assert.equal(await importProReplays([file, "--source", "elite", "--rescan"], tools), 0);
  assert.equal(calls.decoded.length, 6);
});

test("a dry run feeds anonymous reader output to the real training preparation step", async t => {
  const { root, write, tools, log } = fixture(t);
  const frames = Array.from({ length: 65 }, (_, i) => {
    const x = Math.round(1000 * Math.sin(i / 2));
    return { t: 1000 * i, ball: [x, 500, 93], cars: [
      { id: "a", p: [x, 300, 17] }, { id: "b", p: [-x, 3500, 17] },
    ] };
  });
  const decoded = { version: 1, startedAt: Date.UTC(2025, 0, 1), arena: "stadium_p", size: 1, frames,
    players: [{ id: "a", team: 0 }, { id: "b", team: 1 }], events: [] };
  write("match.replay", "fixture");
  delete tools.load;
  tools.run = () => ({ status: 0, stdout: Buffer.from(JSON.stringify(decoded)) });
  assert.equal(await importProReplays(["--dry-run", root], tools), 0, log());
  assert.match(log(), /Ready 1 .*movement samples [1-9]\d* · 1v1 games 1/);
  decoded.startedAt = null;
  assert.equal(await importProReplays(["--dry-run", root], tools), 1);
  assert.match(log(), /rejected \(unreliable date 1\)/);
});

test("help, missing files, and links in selected paths never start the build or database", async t => {
  const { root, write, calls, tools, log } = fixture(t);
  assert.equal(await importProReplays(["--help"], tools), 0);
  assert.match(log(), /Preview only/);
  assert.equal(await importProReplays(["--unexpected"], tools), 1);
  for (const args of [["--limit", "0"], ["--limit", "1.2"], ["--source", "unknown"], ["--source"]]) {
    assert.equal(await importProReplays(args, tools), 1);
  }
  assert.equal(await importProReplays([path.join(root, "missing")], tools), 1);
  assert.match(log(), /Replay Training/);
  const target = write("outside/a.replay", "unselected");
  const folder = path.join(root, "selected"), link = path.join(folder, "shortcut");
  fs.mkdirSync(folder);
  fs.symlinkSync(path.dirname(target), link, process.platform === "win32" ? "junction" : "dir");
  assert.equal(await importProReplays([folder, link, path.join(link, "a.replay")], tools), 1);
  assert.match(log(), /links and junctions/);
  assert.equal(calls.builds, 0);
  assert.equal(calls.opened, 0);
});

test("empty, oversized, changing, unreadable and unsupported matches stay out of training", async t => {
  const { root, write, calls, tools, log } = fixture(t);
  write("empty.replay", "");
  fs.truncateSync(write("large.replay", ""), 32 * 1024 * 1024 + 1);
  const outcomes = {
    timeout: { error: { code: "ETIMEDOUT" } },
    overflow: { error: { code: "ENOBUFS" } },
    malformed: { status: 0, stdout: Buffer.from("private decoder output") },
    unreadable: { status: 4, stderr: Buffer.from("private diagnostic") },
    missing: { status: 7 },
  };
  for (const name of [...Object.keys(outcomes), "changed", "invalid"]) write(name + ".replay", name);
  const run = tools.run;
  tools.run = (exe, args, options) => {
    const output = run(exe, args, options);
    const name = path.basename(args[0], ".replay");
    if (name === "changed") fs.appendFileSync(args[0], " more");
    return outcomes[name] ?? output;
  };
  assert.equal(await importProReplays([root], tools), 1);
  assert.equal(calls.decoded.length, 7);
  assert.equal(calls.prepared.length, 1);
  assert.equal(calls.saved.length, 0);
  assert.match(log(), /skipped 5 · deferred 4/);
  for (const detail of ["32 MiB", "16 MiB", "90 seconds", "File changed", "Could not verify the match"]) assert.ok(log().includes(detail));
  assert.doesNotMatch(log(), /private/);
});

test("a failed save stops the batch, closes the pool and withholds database details", async t => {
  const { root, write, calls, runtime, tools, log } = fixture(t);
  write("first.replay", "one");
  write("next.replay", "two");
  const save = runtime.saveProReplayBatch;
  runtime.saveProReplayBatch = async () => { throw Error("private connection data"); };
  assert.equal(await importProReplays([root], tools), 1);
  assert.equal(calls.decoded.length, 2);
  assert.equal(calls.closed, 1);
  assert.match(log(), /local setup/);
  assert.doesNotMatch(log(), /private/);
  runtime.saveProReplayBatch = save;
  assert.equal(await importProReplays([root], tools), 0);
  assert.deepEqual(calls.saved, ["one", "two"]);
});

test("an incomplete acknowledgement cannot mark an unsaved game as a duplicate", async t => {
  const { root, write, tools, calls, runtime } = fixture(t);
  write("one.replay", "one");
  const save = runtime.saveProReplayBatch;
  runtime.saveProReplayBatch = async () => new Array(1);
  assert.equal(await importProReplays([root], tools), 1);
  runtime.saveProReplayBatch = save;
  assert.equal(await importProReplays([root], tools), 0);
  assert.equal(calls.decoded.length, 2);
  assert.deepEqual(calls.saved, ["one"]);
});

test("auto checks metadata size, ranked status and match identity and never guesses a label from the name", async t => {
  const { root, write, tools, calls, log } = fixture(t);
  const guid = "a".repeat(32);
  const labels = new Map([
    ["a.replay", { source: "pro", size: 3, ranked: false, matchId: guid }],
    ["b.replay", { source: "ssl", size: 3, ranked: true }],
    ["c.replay", { source: "ssl", size: 2 }],
    ["d.replay", { source: "ssl", size: 3 }],
    ["e.replay", { source: "pro", size: 3 }],
    ["f.replay", { source: "pro", size: 3, matchId: "b".repeat(32) }],
  ]);
  let reads = 0;
  tools.metadata = async () => { reads++; return labels; };
  for (const id of ["a", "b", "c", "d", "e", "f", "pro-ssl"]) write(id + ".REPLAY", id);
  tools.run = (_reader, [file]) => {
    const id = path.basename(file, ".REPLAY");
    return { status: 0, stdout: Buffer.from(JSON.stringify({ id, ranked: ["b","c","e"].includes(id),
      size: 3, matchId: "AAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA" })) };
  };
  assert.equal(await importProReplays([root], tools), 0);
  assert.deepEqual(calls.labels, ["pro", "ssl", "elite", "elite", "elite", "elite", "elite"]);
  assert.match(log(), /Pro 1 · SSL 1 · Elite 5/);
  assert.equal(reads, 1);
  labels.set("f.replay", { source: "pro", size: 3, matchId: guid });
  assert.equal(await importProReplays(["--source", "auto", root], tools), 0);
  assert.equal(calls.saved.length, 8);
  assert.equal(calls.labels.at(-1), "pro");
  const first = path.join(root, "a.REPLAY"), second = path.join(root, "b.REPLAY");
  assert.equal(await importProReplays(["--source", "ssl", first], tools), 1);
  assert.equal(await importProReplays(["--source", "pro", second], tools), 1);
  assert.match(log(), /ranked status conflicts/);
  assert.equal(await importProReplays(["--source", "pro", first], tools), 0);
  assert.equal(await importProReplays(["--source", "ssl", second], tools), 0);
  assert.deepEqual(calls.labels.slice(-2), ["pro", "ssl"]);
  assert.equal(reads, 2);
});

test("bounded chunks progress past permanent skips and only retry transient errors by default", async t => {
  const { root, write, calls, tools, log } = fixture(t);
  write("a.replay", "invalid");
  write("b.replay", "usable");
  write("c.replay", "network");
  const run = tools.run;
  let timeout = true;
  tools.run = (reader, args, options) => {
    const result = run(reader, args, options);
    if (path.basename(args[0]) === "c.replay" && timeout) {
      timeout = false;
      return { error: { code: "ETIMEDOUT" } };
    }
    return result;
  };
  const next = () => importProReplays([root, "--limit", "1"], tools);
  assert.equal(await next(), 0);
  assert.match(log(), /Reached the file limit/);
  assert.equal(calls.decoded.length, 1);
  assert.equal(await next(), 0);
  assert.deepEqual(calls.saved, ["usable"]);
  assert.equal(await next(), 0);
  assert.equal(await next(), 0);
  assert.deepEqual(calls.saved, ["usable", "network"]);
  assert.equal(calls.decoded.length, 4);
  assert.equal(await importProReplays([root, "--retry-skipped"], tools), 0);
  assert.deepEqual(calls.decoded.map(x => path.basename(x.args[0])), ["a.replay","b.replay","c.replay","c.replay","a.replay"]);
  assert.equal(await importProReplays([root, "--dry-run"], tools), 0);
  assert.equal(calls.decoded.length, 8);
  assert.equal(calls.opened, 5);
});

test("bounded writes overlap decoding and a controlled stop finishes the partial batch", async t => {
  const { root, write, calls, runtime, tools } = fixture(t);
  for (let i = 0; i < 70; i++) write(String(i).padStart(3, "0") + ".replay", "game-" + i);
  const run = tools.run, save = runtime.saveProReplayBatch;
  let saving = false, overlapped = false;
  runtime.saveProReplayBatch = async (...args) => {
    saving = true;
    await new Promise(resolve => setImmediate(resolve));
    saving = false;
    return save(...args);
  };
  tools.run = (...args) => {
    if (saving) overlapped = true;
    if (calls.decoded.length === 35) tools.signals.emit("SIGINT");
    return run(...args);
  };
  assert.equal(await importProReplays([root], tools), 130);
  assert.equal(tools.signals.listenerCount("SIGINT"), 0);
  assert.ok(overlapped);
  assert.deepEqual(calls.batches, [32, 4]);
  assert.equal(await importProReplays([root], tools), 0);
  assert.deepEqual(calls.batches, [32, 4, 32, 2]);
  assert.equal(new Set(calls.saved).size, 70);
  assert.equal(calls.decoded.length, 70);
});

test("concurrent importers only acknowledge a file after the server confirms it", async t => {
  const { root, write, calls, tools, runtime } = fixture(t);
  write("a.replay", "match");
  const save = runtime.saveProReplayBatch;
  let allow;
  const wait = new Promise(resolve => { allow = resolve; });
  let first = true;
  runtime.saveProReplayBatch = async (...args) => {
    if (first) { first = false; await wait; }
    else allow();
    return save(...args);
  };
  const start = () => importProReplays([root], tools);
  assert.deepEqual(await Promise.all([start(), start()]), [0, 0]);
  assert.equal(calls.decoded.length, 2);
  assert.equal(await start(), 0);
  assert.equal(calls.decoded.length, 2);
});

test("ZIP members stream to stdin, resume before extraction, and share limits and source checks with loose files", async t => {
  const { root, write, calls, tools, log } = fixture(t);
  const archive = write("folder/matches.ZIP", "fixture");
  const extracted = [], versions = [5, 6, 7], auto = [];
  const payloads = ["first", "second", "third"].map(id => Buffer.from(id));
  tools.zip = async function* (file, info, options) {
    auto.push(options.auto);
    assert.equal(file, archive);
    assert.equal(typeof info.size, "bigint");
    for (let i = 0; i < payloads.length && !options.stopped(); i++) {
      yield {
        name: "private-folder/" + i + ".replay", crc: versions[i], size: payloads[i].length,
        meta: options.auto ? { source: i ? "ssl" : "pro", size: 3 } : undefined,
        async read() { extracted.push(i); return payloads[i]; },
      };
    }
  };
  tools.run = (reader, args, options) => {
    calls.decoded.push({ reader, args, options });
    const id = options.input.toString();
    return { status: 0, stdout: Buffer.from(JSON.stringify({ id, size: 3, ranked: id !== "first" })) };
  };
  assert.equal(await importProReplays([root, "--limit", "2"], tools), 0, log());
  assert.deepEqual(extracted, [0, 1]);
  assert.deepEqual(calls.labels, ["pro", "ssl"]);
  assert.deepEqual(calls.decoded[0].args, ["--training-stdin"]);
  assert.equal(calls.decoded[0].options.input, payloads[0]);
  assert.equal(calls.prepared[0][1], createHash("sha256").update(payloads[0]).digest("hex"));
  assert.equal(await importProReplays([archive, "--limit", "2"], tools), 0);
  assert.deepEqual(extracted, [0, 1, 2]);
  versions[1]++;
  assert.equal(await importProReplays([archive], tools), 0);
  assert.deepEqual(extracted, [0, 1, 2, 1]);
  assert.doesNotMatch(fs.readFileSync(tools.checkpoint).toString(), /matches\.ZIP|private-folder/);
  fs.appendFileSync(archive, "changed");
  assert.equal(await importProReplays([archive], tools), 0);
  assert.deepEqual(extracted.slice(4), [0, 1, 2]);
  assert.equal(await importProReplays([archive, "--source", "elite"], tools), 0);
  assert.deepEqual(calls.labels.slice(-3), ["elite", "elite", "elite"]);
  assert.deepEqual(auto, [true, true, true, true, false]);
});

test("damaged archives and transient member failures do not block other files or poison the checkpoint", async t => {
  const { root, write, tools, calls, log } = fixture(t);
  write("a.zip", "broken");
  write("b.zip", "interrupted");
  write("c.replay", "good");
  let attempts = 0;
  tools.zip = async function* (file) {
    if (file.endsWith("a.zip")) throw Error("private archive details");
    yield { name: "x.replay", size: 2, crc: 1, read: async () => { attempts++; throw Error("private read error"); } };
    yield { name: "huge.replay", size: 34 * 1024 * 1024, crc: 2, read: async () => { attempts++; } };
  };
  assert.equal(await importProReplays([root], tools), 0);
  assert.equal(await importProReplays([root], tools), 0);
  assert.deepEqual(calls.saved, ["good"]);
  assert.equal(attempts, 2);
  assert.match(log(), /Could not read this ZIP/);
  assert.match(log(), /Could not read this replay from the ZIP/);
  assert.doesNotMatch(log(), /private/);
});

test("a bundled CommonJS worker waits for settled files before reading archives, metadata or loose inputs", async t => {
  const { root, write, calls, tools } = fixture(t);
  const { metafile, outputFiles } = await bundle({
    entryPoints: [fileURLToPath(new URL("../../scripts/training-import.mjs", import.meta.url))],
    platform: "node", format: "cjs", target: "node26", bundle: true, write: false, metafile: true,
  });
  assert.doesNotMatch(Object.keys(metafile.inputs).join("\n"), /tsx|build-replay-reader|import-pro-replays|proReplayImport|node_modules[/\\]pg[/\\]/);
  const worker = createRequire(import.meta.url)(write("worker.cjs", outputFiles[0].contents));
  const dropRoot = path.join(root, "Incoming");
  write("Incoming/one.replay", "first");
  write("Incoming/two.zip", "second");
  let settled = false, openings = 0, reads = 0, indexes = 0;
  const scanned = [];
  const settings = {
    ...tools, dropRoot, version: "reader-1",
    build: () => path.join(root, "virtual-reader"),
    eligible(file, info) { scanned.push([path.basename(file), info.size]); return settled; },
    metadata: async () => { indexes++; return new Map(); },
    async *zip() {
      openings++;
      yield { name: "game.replay", size: 6, crc: 7, read: async () => { reads++; return Buffer.from("second"); } };
    },
    run(reader, args, options) {
      if (Buffer.isBuffer(options.input)) return { status: 0, stdout: Buffer.from('"second"') };
      return tools.run(reader, args, options);
    },
  };
  const scan = () => worker.importProReplays([dropRoot], settings);
  assert.equal(await scan(), 0);
  assert.deepEqual(scanned, [["one.replay", 5n], ["two.zip", 6n]]);
  assert.deepEqual([openings, reads, indexes, calls.opened, calls.decoded.length], [0, 0, 0, 0, 0]);
  assert.deepEqual(calls.messages, []);
  assert.equal(fs.existsSync(tools.checkpoint), false);
  settled = true;
  assert.equal(await scan(), 0);
  assert.deepEqual(calls.saved, ["first", "second"]);
  assert.equal(await scan(), 0);
  assert.equal(reads, 1);
  assert.equal(calls.decoded.length, 1);
  settings.version = "reader-2";
  assert.equal(await scan(), 0);
  assert.equal(reads, 2);
  assert.equal(calls.decoded.length, 2);
});

test("only physical first-level Pro and SSL drop folders set a label and automatic logs omit input names", async t => {
  const { root, write, calls, tools, log } = fixture(t);
  const dropRoot = path.join(root, "Training");
  write("Training/Pro/league/game.replay", "league");
  write("Training/Pro/league.zip", "collection");
  write("Training/SSL/ranked.replay", "ranked");
  write("Training/SSL/player-secret.replay", "private");
  write("Training/Other/Pro/game.replay", "nested");
  write("Training/ProCup/pro.replay", "ordinary");
  write("Training/other.zip", "neutral");
  const opened = [];
  const settings = {
    ...tools, dropRoot, version: "1",
    async *zip(file, info, { auto }) {
      opened.push([path.basename(file), auto]);
      const data = fs.readFileSync(file);
      yield { name: "Pro/inside.replay", size: data.length, crc: 12, read: async () => data };
    },
    run(_reader, [file], options) {
      const id = Buffer.isBuffer(options.input) ? options.input.toString() : fs.readFileSync(file, "utf8");
      return { status: 0, stdout: Buffer.from(JSON.stringify({ id, ranked: id === "ranked", size: 3 })) };
    },
  };
  assert.equal(await importTraining([dropRoot], settings), 0);
  assert.deepEqual(Object.fromEntries(calls.saved.map((id, i) => [id, calls.labels[i]])), {
    league: "pro", collection: "pro", ranked: "ssl", nested: "elite", neutral: "elite", ordinary: "elite",
  });
  assert.deepEqual(opened, [["other.zip", true], ["league.zip", false]]);
  assert.match(log(), /ranked status conflicts/);
  assert.doesNotMatch(log(), /player-secret|\.replay|\.zip|--source|NORM_HOME/);
  const outside = write("outside.replay", "unselected");
  assert.equal(await importTraining([outside], settings), 1);
  assert.equal(calls.saved.includes("unselected"), false);
});

// Exercise the same sequence as an inbox poll. Close SQLite between polls
// so a process restart cannot accidentally benefit from a resident cache.
function inbox(t) {
  const base = fixture(t);
  const { root, tools } = base;
  const dropRoot = path.join(root, "Training");
  const calls = { files: [], folders: [], archives: 0, metadata: 0 };
  const original = tools.run;
  tools.run = (exe, args, opts) => Buffer.isBuffer(opts.input)
    ? { status: 0, stdout: Buffer.from(JSON.stringify(opts.input.toString())) }
    : original(exe, args, opts);
  tools.metadata = async () => { calls.metadata++; return new Map(); };
  tools.zip = async function* (file) {
    calls.archives++;
    const data = fs.readFileSync(file);
    yield { name: "member.replay", size: data.length, crc: 1, read: async () => data };
  };
  let previous = new Map();
  async function poll({ target = "test-target", version = "reader", dirty = [], now, expected = 0 } = {}) {
    const cache = openCheckpoint(tools.checkpoint, target, version, priorWindowsVersion);
    try {
      const state = { previous, dirty: new Set(dirty), settling: new Map(), visited: new Set() };
      const scan = trainingScan(cache, dropRoot, state, now);
      const listed = scan.listed;
      scan.listed = (dir, entries) => { calls.folders.push(dir); listed(dir, entries); };
      const eligible = (file, info, source) => {
        calls.files.push(path.basename(file));
        return scan.eligible(file, info, source);
      };
      const code = await importTraining([dropRoot], { ...tools, scan, eligible, dropRoot, version });
      assert.equal(code, expected, base.log());
      if (!code) scan.finish();
      previous = state.settling;
    } finally {
      cache.close();
    }
  }
  return { ...base, dropRoot, scans: calls, poll, restart: () => { previous = new Map(); } };
}

test("folder and ZIP receipts skip unchanged files across restarts and detect changes under nested folders", async t => {
  const { write, scans, calls, poll, restart, tools } = inbox(t);
  write("Training/Private games/games.zip", "first");
  write("Training/Private games/loose/one.replay", "one");
  write("Training/Private games/loose/metadata.jsonl", "labels");
  await poll();
  assert.deepEqual(calls.saved, []);
  await poll();
  assert.deepEqual(calls.saved, ["first", "one"]);
  restart();
  scans.folders.length = scans.files.length = 0;
  await poll();
  await poll();
  assert.deepEqual(scans.folders, [], "no complete folder rechecked");
  assert.deepEqual(scans.files, ["games.zip", "games.zip"], "only archive attributes checked");
  assert.equal(scans.archives, 1, "archive index not reopened");
  assert.equal(scans.metadata, 1, "metadata not reread");
  assert.doesNotMatch(fs.readFileSync(tools.checkpoint).toString(), /games\.zip|Private games|one\.replay/);
  write("Training/Private games/loose/two.replay", "two");
  write("Training/Private games/games.zip", "changed");
  write("Training/new/nested/three.replay", "three");
  await poll();
  assert.deepEqual(calls.saved, ["first", "one"]);
  await poll();
  assert.deepEqual(calls.saved, ["first", "one", "changed", "two", "three"]);
  const metadata = scans.metadata;
  write("Training/Private games/loose/metadata.jsonl", "updated metadata");
  await poll();
  await poll();
  assert.equal(scans.metadata, metadata + 1, "metadata-only change invalidated the folder");
  assert.equal(scans.archives, 2);
  assert.equal(calls.saved.length, 5, "unchanged labels did not generate new records");
  for (const revision of [{ target: "second library" }, { version: "new model" }]) {
    restart();
    await poll(revision);
    await poll(revision);
  }
  assert.equal(scans.archives, 4);
  assert.equal(calls.saved.length, 13, "new database and decoder each see all four inputs");
});

test("changed-in-place notifications and periodic audits recover edits even when parent timestamps match", async t => {
  const { write, calls, poll, restart, dropRoot } = inbox(t);
  const file = write("Training/sample.replay", "one");
  await poll();
  await poll();
  fs.writeFileSync(file, "second");
  await poll({ dirty: [process.platform === "win32" ? dropRoot.toLowerCase() : dropRoot] });
  await poll();
  assert.deepEqual(calls.saved, ["one", "second"]);
  restart();
  fs.writeFileSync(file, "third");
  await poll({ now: Date.now() + 7 * 60 * 60 * 1000 });
  await poll();
  assert.deepEqual(calls.saved, ["one", "second", "third"]);
});

test("failed and interrupted ZIPs resume individually, preserving earlier completed archives", async t => {
  const { write, scans, calls, poll, restart, runtime, tools } = inbox(t);
  write("Training/first.zip", "first");
  write("Training/second.zip", "second");
  const save = runtime.saveProReplayBatch;
  runtime.saveProReplayBatch = async (...args) => {
    if (calls.saved.length) throw Error("No acknowledgement");
    return save(...args);
  };
  await poll();
  await poll({ expected: 1 });
  assert.deepEqual(calls.saved, ["first"]);
  runtime.saveProReplayBatch = save;
  restart();
  await poll();
  await poll();
  assert.equal(scans.archives, 3);
  assert.deepEqual(calls.saved, ["first", "second"]);
  const zip = tools.zip;
  write("Training/third.zip", "third");
  tools.zip = async function* (...args) {
    yield* zip(...args);
    throw Error("Archive read interrupted");
  };
  await poll();
  await poll();
  tools.zip = zip;
  restart();
  await poll();
  await poll();
  await poll();
  assert.equal(scans.archives, 5, "incomplete archive reopened on restart, then skipped");
  assert.deepEqual(calls.saved, ["first", "second", "third"], "entry acknowledged before failure reused");
});

test("only the matching Windows analysis and decoder carry forward pre-upgrade checkpoints", async t => {
  const decoder = "046a3bc14b97cc04061c8c261eed856a508da58479a257e620433a90ed19b111";
  const model = "183455ac8f4e708f77366103ed9b0a6873aeed91bed002f3825064963a6dc16f";
  const legacy = "5a5faf4405fdf21639f377868af009697719b9288c3d0483c745aa748364deb6";
  const version = checkpointVersion(decoder, model);
  assert.equal(version, legacy);
  assert.notEqual(checkpointVersion(decoder, "other"), legacy);
  assert.notEqual(checkpointVersion("other", model), legacy);
  const { write, dropRoot, tools, calls, scans, poll, restart } = inbox(t);
  write("Training/first.replay", "first");
  write("Training/second.zip", "second");
  assert.equal(await importTraining([dropRoot], { ...tools, dropRoot, version: legacy }), 0);
  await poll({ version });
  await poll({ version });
  restart();
  await poll({ version });
  await poll({ version });
  assert.deepEqual(calls.saved, ["first", "second"]);
  assert.equal(scans.archives, 2, "only one initial index pass on top of the legacy import");
});

function syntheticArchive({ tools, scans, write }, values) {
  write("Training/private.zip", "fixture");
  const reads = [];
  tools.zip = async function* () {
    scans.archives++;
    for (const [i, value] of values.entries()) {
      const data = Buffer.from(String(value));
      yield { name: "private-" + i + ".replay", size: data.length, crc: i,
        read: async () => { reads.push(value); return data; } };
    }
  };
  return reads;
}

test("the Windows recovery pass keeps confirmed imports and duplicates but retries old skips and missing entries once", async t => {
  const box = inbox(t);
  const { write, poll, restart, calls, scans, tools } = box;
  const members = ["accepted", "existing", "recover", "invalid"];
  const reads = syntheticArchive(box, members);
  write("Training/loose.replay", "loose");
  write("Training/missing.replay", "missing");
  const run = tools.run;
  tools.run = (exe, args, opts) => {
    if (opts.input.toString() === "recover") return { status: 7 };
    if (args[0].endsWith("missing.replay")) return { status: 9 }; // previously uncheckpointed
    return run(exe, args, opts);
  };
  const old = { version: priorWindowsVersion };
  await poll(old);
  await poll(old);
  assert.deepEqual(calls.saved, ["loose", "accepted", "existing"]);
  assert.deepEqual(reads, members);
  // Simulate the exact three-column local database from the prior release,
  // including a completed ZIP receipt that must be reopened once.
  const db = new DatabaseSync(tools.checkpoint);
  try {
    db.exec("ALTER TABLE replay_checks DROP COLUMN reason");
    assert.equal(db.prepare("SELECT COUNT(*) AS n FROM training_scans").get().n, 1);
  } finally { db.close(); }
  tools.run = run;
  reads.length = 0;
  restart();
  await poll();
  await poll();
  assert.deepEqual(reads, ["recover", "invalid"]);
  assert.deepEqual(calls.saved, ["loose", "accepted", "existing", "missing", "recover"]);
  restart();
  await poll();
  await poll();
  assert.equal(scans.archives, 2, "new completion persisted across restarts");
  assert.deepEqual(reads, ["recover", "invalid"]);
  const next = { version: "later unrelated model" };
  await poll(next);
  await poll(next);
  assert.deepEqual(reads.slice(2), members, "legacy compatibility does not override the next model revision");
  assert.deepEqual(calls.saved.slice(5), ["loose", "missing", "accepted", "existing", "recover"]);
});

test("an older success requires the original target, member, file attributes, source and metadata", t => {
  const { write, tools } = fixture(t);
  const file = write("games.zip", "fixture"), info = fs.lstatSync(file, { bigint: true });
  const meta = { source: "ssl", size: 3, ranked: true, matchId: "id" };
  const member = { name: "entry.replay", size: 120, crc: 9 };
  const old = openCheckpoint(tools.checkpoint, "db", priorWindowsVersion);
  try { old.mark(old.entry(file, info, "auto", meta, member), true); }
  finally { old.close(); }
  for (const target of ["different db", "db"]) {
    const cache = openCheckpoint(tools.checkpoint, target, "new", priorWindowsVersion);
    try {
      const check = (stats = info, source = "auto", labels = meta, entry = member) =>
        cache.lookup(cache.entry(file, stats, source, labels, entry));
      assert.equal(check({ ...info, size: 20n }), undefined);
      assert.equal(check(info, "pro"), undefined);
      assert.equal(check(info, "auto", { ...meta, ranked: false }), undefined);
      assert.equal(check(info, "auto", meta, { ...member, crc: 10 }), undefined);
      assert.equal(check(info, "auto", meta, { ...member, name: "other.replay" }), undefined);
      assert.equal(check()?.saved, target === "db" ? 1 : undefined);
    } finally { cache.close(); }
  }
});

test("permanent decoder and validation rejections finish a ZIP and report only safe reason counts", async t => {
  const box = inbox(t);
  const { poll, restart, scans, tools, calls, runtime, log } = box;
  const statuses = [4, 5, 7, 21, 22, 23, 24, 27, 28, 29, 30, 31, 33];
  const members = [...Array(101).fill(6), ...statuses, "continuity", "private-code"];
  const reads = syntheticArchive(box, members);
  tools.run = (_, args, { input }) => Number(input)
    ? { status: Number(input), stderr: Buffer.from("private decoder output") }
    : { status: 0, stdout: Buffer.from(JSON.stringify(input.toString())) };
  runtime.prepareProReplay = code => { throw Object.assign(Error("private error"), { code }); };
  runtime.isTrainingRejection = () => true;
  await poll();
  await poll();
  restart();
  await poll();
  await poll();
  assert.equal(scans.archives, 1);
  assert.deepEqual(reads, members);
  assert.deepEqual(calls.saved, []);
  assert.match(log(), /checked 100 .*rejected \(missing metadata 100\)/);
  const summary = calls.messages.at(-1);
  for (const reason of ["missing metadata 101", "invalid lineup 1", "missing roster 1", "short play 1",
    "score mismatch 1", "insufficient continuity 1", "verification 1"]) assert.ok(summary.includes(reason), reason);
  assert.doesNotMatch(log(), /private|\.replay|\.zip/);
  const db = new DatabaseSync(tools.checkpoint, { readOnly: true });
  try {
    const rows = db.prepare("SELECT reason FROM replay_checks WHERE saved=0").all();
    assert.equal(rows.length, members.length);
    assert.equal(rows.filter(row => row.reason === "missing_metadata").length, 101);
    assert.ok(rows.some(row => row.reason === "insufficient_continuity"));
    assert.ok(rows.every(row => row.reason && !row.reason.includes("private")));
  } finally { db.close(); }
});

test("unknown decoder and preparation failures retry without reopening rejected members after a restart", async t => {
  const box = inbox(t);
  const { poll, restart, scans, tools, calls, runtime, log } = box;
  const reads = syntheticArchive(box, [6, 25, 40, "prep"]);
  const run = tools.run, prepare = runtime.prepareProReplay;
  tools.run = (exe, args, opts) => Number(opts.input) ? { status: Number(opts.input) } : run(exe, args, opts);
  runtime.prepareProReplay = () => { throw Object.assign(Error("private error"), { code: "date" }); };
  await poll();
  await poll();
  assert.match(log(), /retryable \(reader failed 2, verification 1\)/);
  assert.doesNotMatch(log(), /private/);
  tools.run = run;
  runtime.prepareProReplay = prepare;
  restart();
  await poll();
  await poll();
  assert.match(log(), /previous rejections \(missing metadata 1\)/);
  restart();
  await poll();
  await poll();
  assert.equal(scans.archives, 2);
  assert.deepEqual(reads, [6, 25, 40, "prep", 25, 40, "prep"]);
  assert.deepEqual(calls.saved, ["25", "40", "prep"]);
});

test("transient reads back off without blocking new files or marking a folder complete", async t => {
  const { write, poll, calls, tools } = inbox(t);
  write("Training/busy.replay", "later");
  const original = tools.run;
  tools.run = () => ({ error: { code: "ETIMEDOUT" } });
  await poll();
  await poll();
  tools.run = original;
  write("Training/open.replay", "next");
  await poll();
  await poll();
  assert.deepEqual(calls.saved, ["next"]);
  await poll({ now: Date.now() + 310_000 });
  assert.deepEqual(calls.saved, ["next", "later"]);
});
