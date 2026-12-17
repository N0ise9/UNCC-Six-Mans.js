import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { crc32, deflateRawSync } from "node:zlib";
import yauzl from "yauzl";
import { archiveSampler } from "../../scripts/practice-archives.mjs";

function setup(t) {
  const home = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "norm-sample-"));
  t.after(() => fs.rmSync(home, { recursive: true, force: true }));
  const drop = path.join(home, "Replay Training");
  const source = path.join(home, "Other Drive");
  fs.mkdirSync(source);
  return { home, source, drop, sample: archiveSampler(home) };
}

function zip(rows) {
  const files = [], index = [];
  let offset = 0;
  for (const [name, data, options = {}] of rows) {
    const file = Buffer.from(name), raw = Buffer.from(data);
    const bytes = options.store ? raw : deflateRawSync(raw);
    const local = Buffer.alloc(30), central = Buffer.alloc(46);
    local.writeUInt32LE(0x04034b50);
    local.writeUInt16LE(options.encrypted ? 1 : 0, 6);
    local.writeUInt16LE(options.store ? 0 : 8, 8);
    local.writeUInt32LE((crc32(raw) ^ Number(!!options.corrupt)) >>> 0, 14);
    local.writeUInt32LE(bytes.length, 18);
    local.writeUInt32LE(options.size ?? raw.length, 22);
    local.writeUInt16LE(file.length, 26);
    central.writeUInt32LE(0x02014b50);
    local.copy(central, 6, 4);
    if (options.link) central.writeUInt16LE(0xa000, 40);
    central.writeUInt32LE(offset, 42);
    files.push(local, file, bytes);
    index.push(central, file);
    offset += local.length + file.length + bytes.length;
  }
  const end = Buffer.alloc(22), directory = Buffer.concat(index);
  end.writeUInt32LE(0x06054b50);
  end.writeUInt16LE(rows.length, 8);
  end.writeUInt16LE(rows.length, 10);
  end.writeUInt32LE(directory.length, 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...files, directory, end]);
}

test("discovery follows only the bot's source list and creates nothing", async t => {
  const { drop, source, home, sample } = setup(t);
  assert.deepEqual(await sample(), []);
  assert.equal(fs.existsSync(drop), false);
  fs.mkdirSync(drop);
  fs.writeFileSync(path.join(drop, "local.REPLAY"), "local");
  assert.deepEqual(await sample(), [Buffer.from("local")]);
  assert.deepEqual(fs.readdirSync(drop), ["local.REPLAY"]);
  const sources = path.join(drop, "Sources.txt");
  fs.writeFileSync(sources, ['# ignored', 'relative/path', '"' + source + '"', source].join("\r\n"));
  fs.writeFileSync(path.join(home, "other.replay"), "ignore");
  fs.writeFileSync(path.join(source, "Sources.txt"), home);
  const dir = path.join(source, "nested");
  fs.mkdirSync(dir);
  fs.writeFileSync(path.join(dir, "export.zip"), zip([["2v2/a.replay", "external"]]));
  assert.deepEqual((await sample()).map(b => b.toString()).sort(), ["external", "local"]);
  fs.writeFileSync(sources, "# Removed");
  assert.deepEqual(await sample(), [Buffer.from("local")]);
  assert.deepEqual(fs.readdirSync(dir), ["export.zip"]);
});

test("four draws per ZIP without replacement, caching only while unchanged", async t => {
  const { drop, sample } = setup(t);
  fs.mkdirSync(drop);
  const index = t.mock.method(yauzl.ZipFile.prototype, "eachEntry");
  for (let i = 0; i < 4; i++) {
    const rows = Array.from({ length: 12 }, (_, j) => [j + ".replay", i + "/" + j]);
    fs.writeFileSync(path.join(drop, i + ".zip"), zip(rows));
  }
  const distinct = new Set();
  assert.deepEqual(await sample(() => true), []);
  for (let round = 0; round < 2; round++) {
    const buffers = await sample();
    assert.equal(buffers.length, 16);
    for (const bytes of buffers) {
      assert.ok(Buffer.isBuffer(bytes));
      distinct.add(bytes.toString());
    }
    for (let i = 0; i < 4; i++) assert.equal(buffers.filter(b => b[0] === 48 + i).length, 4);
  }
  assert.equal(distinct.size, 32);
  assert.equal(index.mock.callCount(), 4);
  fs.writeFileSync(path.join(drop, "0.zip"), zip([["a.replay", "new"]]));
  const next = await sample();
  assert.equal(next.length, 13);
  assert.ok(next.some(b => b.toString() === "new"));
  assert.equal(index.mock.callCount(), 5);
});

test("a bad archive, encryption, links and bad lengths or checksums cannot feed the sampler", async t => {
  const { drop, sample } = setup(t);
  fs.mkdirSync(drop);
  fs.writeFileSync(path.join(drop, "broken.zip"), "not a zip");
  fs.writeFileSync(path.join(drop, "sample.ZIP"), zip([
    ["metadata.json", "ignore"], ["__MACOSX/x.replay", "ignore"],
    ["bad.replay", "bad", { corrupt: true }], ["empty.replay", ""],
    ["large.replay", "bad", { size: 32 * 1024 ** 2 + 1 }],
    ["short.replay", "bad", { size: 1 }],
    ["link.replay", "bad", { link: true }], ["secret.replay", "bad", { encrypted: true }],
    ["3v3/good.REPLAY", "ok", { store: true }],
  ]));
  assert.deepEqual(await sample(), [Buffer.from("ok")]);
});

test("stopping midway discards the unfinished index and leaves the archive readable", async t => {
  const { drop, sample } = setup(t);
  fs.mkdirSync(drop);
  const rows = Array.from({ length: 1100 }, (_, i) => [i + ".replay", String(i), { store: true }]);
  fs.writeFileSync(path.join(drop, "large.zip"), zip(rows));
  const index = t.mock.method(yauzl.ZipFile.prototype, "eachEntry");
  assert.deepEqual(await sample(() => index.mock.callCount() > 0), []);
  assert.equal((await sample()).length, 4);
  assert.equal((await sample()).length, 4);
  assert.equal(index.mock.callCount(), 2);
});

test("the byte limit applies to decompressed data across all sources", async t => {
  const { drop, sample } = setup(t);
  fs.mkdirSync(drop);
  const bytes = Buffer.alloc(14 * 1024 ** 2);
  const archive = zip([["one.replay", bytes], ["two.replay", bytes]]);
  fs.writeFileSync(path.join(drop, "a.zip"), archive);
  fs.writeFileSync(path.join(drop, "b.zip"), archive);
  const batch = await sample();
  assert.equal(batch.length, 2);
  assert.equal(batch.reduce((n, b) => n + b.length, 0), 2 * bytes.length);
});
