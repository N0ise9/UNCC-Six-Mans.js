import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { crc32, deflateRawSync } from "node:zlib";
import { importProReplays } from "../../scripts/import-pro-replays.mjs";
import { walkReplayFiles } from "../../scripts/practice-archives.mjs";
import { zipReplays } from "../../scripts/training-zip.mjs";

// Small ZIP64 fixtures use wide directory offsets and sizes even for short
// entries, exercising the same path as archives over 4 GiB or 65,535 files.
function zip64(files) {
  const parts = [], index = [];
  let offset = 0;
  for (const [name, body, corrupt = false, stored = false] of files) {
    const data = Buffer.from(body), file = Buffer.from(name);
    const bytes = stored ? data : deflateRawSync(data);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50);
    local.writeUInt16LE(45, 4);
    local.writeUInt16LE(stored ? 0 : 8, 8);
    local.writeUInt32LE((crc32(data) ^ Number(corrupt)) >>> 0, 14);
    local.writeUInt32LE(bytes.length, 18);
    local.writeUInt32LE(data.length, 22);
    local.writeUInt16LE(file.length, 26);
    const central = Buffer.alloc(46), extra = Buffer.alloc(28);
    central.writeUInt32LE(0x02014b50);
    local.copy(central, 6, 4, 30);
    central.fill(255, 20, 28);
    central.writeUInt16LE(extra.length, 30);
    central.fill(255, 42, 46);
    extra.writeUInt16LE(1);
    extra.writeUInt16LE(24, 2);
    extra.writeBigUInt64LE(BigInt(data.length), 4);
    extra.writeBigUInt64LE(BigInt(bytes.length), 12);
    extra.writeBigUInt64LE(BigInt(offset), 20);
    parts.push(local, file, bytes);
    index.push(central, file, extra);
    offset += local.length + file.length + bytes.length;
  }
  const directory = Buffer.concat(index);
  const wide = Buffer.alloc(56), locator = Buffer.alloc(20), end = Buffer.alloc(22);
  wide.writeUInt32LE(0x06064b50);
  wide.writeBigUInt64LE(44n, 4);
  wide.writeBigUInt64LE(BigInt(files.length), 24);
  wide.writeBigUInt64LE(BigInt(files.length), 32);
  wide.writeBigUInt64LE(BigInt(directory.length), 40);
  wide.writeBigUInt64LE(BigInt(offset), 48);
  locator.writeUInt32LE(0x07064b50);
  locator.writeBigUInt64LE(BigInt(offset + directory.length), 8);
  locator.writeUInt32LE(1, 16);
  end.writeUInt32LE(0x06054b50);
  end.fill(255, 8, 20);
  return Buffer.concat([...parts, directory, wide, locator, end]);
}

function fixture(t, rows) {
  const root = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "norm-zip-test-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const file = path.join(root, "games.zip");
  fs.writeFileSync(file, zip64(rows));
  return { file, root, entries: () => zipReplays(file, fs.statSync(file, { bigint: true })) };
}

test("neural replay passes resume at ZIP64 members and ignore trailing metadata", async t => {
  const { root, file } = fixture(t, [
    ["duels/a.replay", "first"], ["standard/b.replay", "second", false, true],
    ["metadata.json", "ignored"],
  ]);
  const home = path.join(root, "bot"), drop = path.join(home, "Replay Training");
  fs.mkdirSync(drop, { recursive: true });
  fs.copyFileSync(file, path.join(drop, "games.zip"));
  const walk = walkReplayFiles(home);
  const { value } = await walk.next();
  assert.equal(value.bytes.toString(), "first");
  await walk.return();
  const pending = await Array.fromAsync(walkReplayFiles(home, value.cursor));
  assert.deepEqual(pending.map(row => row.bytes.toString()), ["second"]);
  assert.equal(pending[0].cursor.entry, 2);
});

const id = "12345678-1234-4432-1234-567812345678";
const player = id => ({ id: { platform: "steam", id }, rank: { id: "supersonic-legend" } });
const metadata = JSON.stringify({ id, data: { playlist_id: "ranked-duels",
  blue: { players: [player("123")] }, orange: { players: [player("456")] } } });

test("ZIP64 with trailing metadata imports in place and resumes before inflating completed entries", async t => {
  const { file, root } = fixture(t, [
    ["1v1/" + id + ".replay", "first"], ["1v1/other.replay", "second", false, true],
    ["1v1/metadata.json", metadata], ["unrelated.exe", "ignored"],
  ]);
  const reader = path.join(root, "reader");
  fs.writeFileSync(reader, "dummy");
  const accepted = [], log = [], decoded = [];
  const tools = {
    log: s => log.push(s),
    build: () => reader, checkpoint: path.join(root, "progress.sqlite"),
    load: () => ({
      trainingCheckpointKey: async () => "test",
      openTrainingPool: async () => ({ end: async () => {} }),
      prepareProReplay: (game, hash) => ({ gameKey: hash, observations: [], size: 1 }),
      saveProReplayBatch: async (_, rows) => rows.map(row => { accepted.push(row.source); return true; }),
    }),
    run(_, args, options) {
      assert.deepEqual(args, ["--training-stdin"]);
      decoded.push(options.input.toString());
      return { status: 0, stdout: Buffer.from('{"size":1,"ranked":true}') };
    },
  };
  assert.equal(await importProReplays([file, "--limit", "1"], tools), 0, log.join("\n"));
  assert.deepEqual(decoded, ["first"]);
  assert.equal(await importProReplays([file], tools), 0, log.join("\n"));
  assert.deepEqual(accepted, ["ssl", "elite"]);
  assert.deepEqual(decoded, ["first", "second"]);
  assert.deepEqual(fs.readdirSync(root).sort(), ["games.zip", "progress.sqlite", "reader"]);
});

test("a damaged replay fails its checksum without breaking later members", async t => {
  const { entries } = fixture(t, [["a.replay", "a", true], ["b.replay", "b"]]);
  const names = [];
  for await (const member of entries()) {
    names.push(member.name);
    if (member.name === "a.replay") await assert.rejects(member.read(), /checksum/i);
    else assert.equal((await member.read()).toString(), "b");
  }
  assert.deepEqual(names, ["a.replay", "b.replay"]);
});

test("corrupt metadata, ambiguous names and unsafe paths cannot supply labels", async t => {
  for (const rows of [
    [["metadata.json", metadata, true], ["sample.replay", "a"]],
    [["a.replay", "a"], ["A.replay", "b"]],
    [["../a.replay", "a"]],
  ]) {
    const { entries } = fixture(t, rows);
    await assert.rejects(Array.fromAsync(entries()));
  }
});
