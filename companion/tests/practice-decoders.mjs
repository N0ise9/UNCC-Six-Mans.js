import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import test from "node:test";
import { setImmediate as turn } from "node:timers/promises";
import { ReplayDecoder, readerCount } from "../../scripts/practice-decoders.mjs";
import { decodeGroup } from "../../scripts/practice-library.mjs";

function fixture(t, timeout = 5000) {
  const child = Object.assign(new EventEmitter(), {
    stdin: new PassThrough(), stdout: new PassThrough(), exitCode: null,
    kill() { this.killed = true; },
  });
  const worker = new ReplayDecoder("library", timeout, () => child);
  t.after(() => worker.close());
  return { worker, child };
}

test("one reader reuses a framed pipe across rejected and fragmented games", async t => {
  const { worker, child } = fixture(t);
  const bad = worker.read(Buffer.from("bad"));
  await turn();
  assert.deepEqual(child.stdin.read(7), Buffer.from([3, 0, 0, 0, 98, 97, 100]));
  child.stdout.write(Buffer.alloc(4));
  assert.equal(await bad, undefined);
  const result = worker.read(Buffer.from("next"));
  await assert.rejects(worker.read(Buffer.from("busy")), { code: "EDECODER" });
  child.stdout.write(Buffer.from([2, 0]));
  child.stdout.write(Buffer.from([0, 0, 123]));
  child.stdout.write(Buffer.from([125]));
  assert.deepEqual(await result, {});
  worker.close();
  assert.ok(child.killed);
});

test("bad framing, abrupt EOF, worker failure and timeout abort the outstanding read", async t => {
  for (const fault of [
    child => child.stdout.write(Buffer.from([255, 255, 255, 255])),
    child => child.stdout.write(Buffer.from([1, 0, 0, 0, 123])),
    child => child.stdout.end(Buffer.from([2, 0, 0, 0, 123])),
    child => child.emit("error", Error("process failed")),
    child => child.stdin.emit("error", Error("pipe closed")),
    () => {},
  ]) {
    const { worker, child } = fixture(t, 40);
    const promise = worker.read(Buffer.from("data"));
    fault(child);
    await assert.rejects(promise, { code: "EDECODER" });
    assert.ok(child.killed);
  }
  assert.equal(readerCount(8, 20 * 1024 ** 3), 1);
  assert.equal(readerCount(16, 2 * 1024 ** 3), 1);
});

function group() {
  const files = ["a", "b", "a", "c", "d", "e"].map((file, i) => ({
    bytes: Buffer.from(file), cursor: { entry: i + 1 },
  }));
  const rows = files.map(({ bytes }) => ({
    file_sha256: createHash("sha256").update(bytes).digest("hex"),
    game_key: bytes.toString().repeat(64), team_size: 1, training_source: "ssl",
  }));
  const index = {
    keys: new Set(),
    get length() { return this.keys.size; },
    add(key) { if (this.keys.has(key)) return false; this.keys.add(key); return true; },
  };
  return [files, { query: async () => ({ rows }) }, index, 1];
}

test("parallel requests respect backpressure and keep the dedup prefix in file order", async () => {
  const started = [], busy = new Set();
  const gate = Promise.withResolvers();
  const run = async (bytes, slot) => {
    assert.ok(!busy.has(slot));
    busy.add(slot);
    started.push(bytes.toString());
    if (started.length === 1) await gate.promise;
    busy.delete(slot);
    return undefined;
  };
  const sequence = decodeGroup(...group(), run, 2);
  const first = sequence.next();
  await turn();
  assert.deepEqual(started, ["a", "b"]);
  gate.resolve();
  const records = [(await first).value];
  await turn();
  assert.deepEqual(started, ["a", "b"]);
  for await (const record of sequence) records.push(record);
  assert.deepEqual(records.map(x => x.cursor.entry), [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(records.map(x => x.cursor.seen), [1, 2, 2, 3, 4, 5]);
  assert.equal(records[2].kind, "duplicates");
  assert.deepEqual(started, ["a", "b", "c", "d", "e"]);
});

test("an interrupted speculative read never acknowledges its own or any later game", async () => {
  const run = async (_, slot) => {
    if (slot) throw Object.assign(Error("decoder unavailable"), { code: "EDECODER" });
    await turn();
  };
  const sequence = decodeGroup(...group(), run, 2);
  assert.equal((await sequence.next()).value.cursor.entry, 1);
  await assert.rejects(sequence.next(), { code: "EDECODER" });
  assert.ok((await sequence.next()).done);
});
