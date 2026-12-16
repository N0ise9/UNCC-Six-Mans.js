import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Readable } from "node:stream";
import test from "node:test";
import { readTrainingMetadata, readTrainingMetadataStream } from "../../scripts/training-metadata.mjs";

function fixture(t, mode = "2v2") {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "norm-metadata-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const dir = path.join(root, mode);
  fs.mkdirSync(dir);
  return {
    dir,
    write(lines, file = "metadata.json") {
      fs.writeFileSync(path.join(dir, file), lines.map(row =>
        typeof row === "string" ? row : JSON.stringify(row)).join("\r\n"));
    },
    read: () => readTrainingMetadata(dir),
  };
}

function replay(n, size = 2) {
  const id = "abcdef01-0000-4000-8000-" + String(n).padStart(12, "0");
  const players = Array.from({ length: size * 2 }, (_, index) => ({
    id: { platform: "steam", id: "000" + index },
    name: "private",
    rank: { id: "supersonic-legend", tier: 22 },
  }));
  return {
    id, players: players.map(p => "steam:" + p.id.id), gameplay_duration: 300, score: 0.99,
    data: {
      id, status: "ok", team_size: size,
      playlist_id: ["", "ranked-duels", "ranked-doubles", "ranked-standard"][size],
      title: "RLCS FINAL SSL", server: { name: "USE123" },
      blue: { players: players.slice(0, size) }, orange: { players: players.slice(size) },
    },
  };
}

test("each mode requires a full SSL lineup, retaining only the classification and game link", async t => {
  for (const size of [1, 2, 3]) {
    const { read, write } = fixture(t, size + "v" + size);
    const row = replay(size, size);
    row.data.match_guid = "FEDCBA98-1234-4567-8901-ABCDEF123456";
    const name = row.id + ".replay";
    row.id = name.toUpperCase();
    write([row]);
    assert.deepEqual([...await read()], [[name, {
      source: "ssl", size, ranked: true, matchId: "fedcba98123445678901abcdef123456",
    }]]);
  }
});

test("pro classification uses an RLCS server in private or tournament play", async t => {
  const { write, read } = fixture(t, "3v3");
  const rows = ["private", "tournament", "ranked-standard", "offline", "private", "private"].map((playlist, i) => {
    const row = replay(i, 3);
    row.data.playlist_id = playlist;
    row.data.match_type = i === 5 ? "Ranked" : "Private";
    row.data.server.name = i === 4 ? "USE-RLCS" : "rlcs-EU";
    return row;
  });
  write(rows);
  const map = await read();
  assert.deepEqual([...map.values()].map(x => x.source), ["pro", "pro", "elite", "elite", "elite", "elite"]);
  assert.equal(map.get(rows[0].id + ".replay").ranked, false);
});

test("score, title, a single SSL player or inconsistent evidence cannot elevate a replay", async t => {
  const { read, write } = fixture(t);
  const cases = [
    row => delete row.data.orange.players[1].rank,
    row => row.data.blue.players[0].rank.id = "grand-champion-3",
    row => row.data.orange.players[0].rank.tier = 18,
    row => row.data.blue.players[1].id.player_number = 1,
    row => row.data.blue.players[0].id = {},
    row => row.data.orange.players[1].id = row.data.blue.players[1].id,
    row => row.players.pop(),
    row => row.data.playlist_id = "ranked-duels",
    row => row.data.playlist_id = "ranked-hoops",
    row => row.data.playlist_id = "private",
    row => row.data.match_type = "Offline",
    row => row.data.match_type = "Private",
    row => row.data.team_size = 3,
    row => row.data.status = "pending",
    row => row.gameplay_duration = 10,
    row => row.data.match_guid = "invalid",
  ];
  write(cases.map((change, i) => { const row = replay(i); change(row); return row; }));
  const results = await read();
  assert.equal(results.size, cases.length);
  for (const item of results.values()) assert.equal(item.source, "elite");
});

test("bad IDs, duplicate UUIDs, unequal rosters, and wrong mode directories fail closed", async t => {
  const { read, write } = fixture(t);
  const mismatch = replay(1), uneven = replay(2), repeated = replay(3);
  mismatch.data.id = replay(9).id;
  uneven.data.orange.players.pop();
  write([mismatch, uneven, repeated, { ...repeated, id: repeated.id.toUpperCase() },
    repeated, replay(4, 1), { ...repeated, id: "../" + repeated.id }, { ...repeated, id: "SSL3v3" }]);
  assert.equal((await read()).size, 0);
});

test("corrupt or oversized lines do not consume their neighbors, including the final unterminated line", async t => {
  const { read, write } = fixture(t);
  assert.equal((await read()).size, 0);
  const long = replay(1);
  long.data.title = "x".repeat(1024 * 1024);
  const good = replay(2);
  good.data.title = "ü".repeat(100_000);
  write([long, "invalid", "null", "", good], "metadata.jsonl");
  assert.deepEqual([...(await read()).keys()], [good.id + ".replay"]);
  write(["broken"]);
  assert.equal((await read()).size, 0);
});

test("metadata lookup refuses linked mode directories", async t => {
  const { read, write, dir } = fixture(t);
  write([replay(1)]);
  const linked = path.join(path.dirname(dir), "linked");
  fs.symlinkSync(dir, linked, process.platform === "win32" ? "junction" : "dir");
  assert.equal((await readTrainingMetadata(linked)).size, 0);
  assert.equal((await read()).size, 1);
});

test("streaming labels match disk across chunk boundaries, UTF-8, CRLF and an unterminated last line", async t => {
  const { write, read } = fixture(t);
  const a = replay(1), b = replay(2);
  a.data.title = "🏆";
  b.data.orange.players[1].rank = null;
  const lines = [a, b, replay(3, 3), replay(4), replay(4)];
  write(lines);
  const input = Buffer.from(lines.map(row => JSON.stringify(row)).join("\r\n"));
  const chunks = Array.from(input, byte => Buffer.from([byte]));
  const actual = await readTrainingMetadataStream(Readable.from(chunks), "2v2");
  assert.deepEqual(actual, await read());
  assert.deepEqual([...actual.values()].map(row => row.source), ["ssl", "elite"]);
});

test("an archive read failure after valid lines rejects the entire result", async () => {
  const error = new Error("corrupt archive");
  async function* failing() {
    yield Buffer.from(JSON.stringify(replay(1)) + "\n");
    throw error;
  }
  await assert.rejects(readTrainingMetadataStream(failing(), "2v2"), e => e === error);
  await assert.rejects(readTrainingMetadataStream(["not a buffer"], "2v2"), TypeError);
});

test("streaming metadata enforces per-record and total row bounds", async () => {
  const large = Buffer.alloc(512 * 1024, 32);
  const row = Buffer.from(JSON.stringify(replay(1)));
  const input = [large, large, row, Buffer.from("\n"), Buffer.from(JSON.stringify(replay(2)))];
  const map = await readTrainingMetadataStream(input, "2v2");
  assert.deepEqual([...map.keys()], [replay(2).id + ".replay"]);
  await assert.rejects(readTrainingMetadataStream([Buffer.alloc(200_000, 10), row], "2v2"), RangeError);
});
