// Read the existing corpus in place. Only anonymous, bounded examples and an
// opaque restart position cross the pipe to the neural trainer.
import { createHash } from "node:crypto";
import { once } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildLibraryReader } from "./build-replay-reader.mjs";
import { walkReplayFiles } from "./practice-archives.mjs";
import { replayClips, sources } from "./practice-clips.mjs";
import { modes, reader, trainingGame } from "./practice-corpus.mjs";
import { ReplayDecoder, readerCount } from "./practice-decoders.mjs";

const project = fileURLToPath(new URL("../", import.meta.url));
const hash = input => createHash("sha256").update(input).digest("hex");
const digest = /^[a-f0-9]{64}$/;
const where = "FROM norm_stats.pro_replay_training WHERE model_version IN (1,2) " +
  "AND training_source IN ('pro','ssl','elite') AND team_size IN (1,2,3)";

// One anonymous digest per game. Read only the prefix acknowledged by the
// saved model. A reader can be several games ahead at a pause or crash.
export function gameIndex(file, count) {
  if (!Number.isSafeInteger(count) || count < 0 || count > 4_000_000) throw Error("Bad index length");
  const info = fs.lstatSync(file, { throwIfNoEntry: false });
  if (info && (!info.isFile() || info.nlink !== 1)) throw Error("Invalid game index");
  if ((info?.size ?? 0) < count * 32) throw Error("Incomplete game index");
  const fd = fs.openSync(file, info ? "r+" : "wx+", 0o600);
  const keys = new Set();
  try {
    const block = Buffer.alloc(32 * 4096);
    for (let i = 0; i < count; i += 4096) {
      const n = Math.min(block.length, (count - i) * 32);
      if (fs.readSync(fd, block, 0, n, 32 * i) !== n) throw Error("Incomplete game index");
      for (let j = 0; j < n; j += 32) keys.add(block.toString("hex", j, j + 32));
    }
    if (keys.size !== count) throw Error("Corrupt game index");
  } catch (error) { fs.closeSync(fd); throw error; }
  return {
    get length() { return keys.size; },
    add(key) {
      const anonymous = hash("norm-neural-pass/" + key);
      if (keys.has(anonymous)) return false;
      if (fs.writeSync(fd, Buffer.from(anonymous, "hex"), 0, 32, keys.size * 32) !== 32)
        throw Error("Could not index game");
      keys.add(anonymous);
      return true;
    },
    close() { fs.closeSync(fd); },
  };
}

function randomFor(key, pass) {
  // Identical windows when resuming a partial game, fresh windows next pass.
  let seed = parseInt(hash(key + "/" + pass).slice(0, 8), 16) || 1;
  return () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  };
}

export async function* decodeGroup(files, db, index, pass, decode, workers = 1, legacyCursor) {
  if (![1, 2].includes(workers)) throw Error("Unsupported decoder count");
  const hashes = files.map(({ bytes }) => bytes && hash(bytes));
  const { rows } = await db.query("SELECT file_sha256, game_key, team_size, training_source " +
    where + " AND file_sha256 = ANY($1::text[])", [hashes.filter(Boolean)]);
  const matches = new Map(rows.map(row => [row.file_sha256, row]));
  async function processFile(i) {
    const file = files[i];
    const row = matches.get(hashes[i]);
    const matched = row && digest.test(row.game_key) && modes.includes(row.team_size) &&
      sources.includes(row.training_source);
    // Record the deduplication prefix in input order, before any await.
    // A later worker may finish sooner or write ahead of the saved cursor.
    const fresh = matched && index.add(row.game_key);
    const cursor = { ...file.cursor, seen: index.length };
    // A partially consumed pre-memory game must keep the exact old windows
    // until the last pending row is used. New games use the longer sampler.
    const legacy = legacyCursor && ["file", "version", "entry", "seen"].every(k => legacyCursor[k] === cursor[k]);
    if (!legacy) cursor.sampling = 2;
    if (!matched) return { kind: file.bytes ? "unmatched" : "invalid", cursor };
    if (!fresh) return { kind: "duplicates", cursor };
    try {
      const game = await decode(file.bytes, i % workers);
      const clips = replayClips(game, row.team_size, row.training_source, randomFor(row.game_key, pass), 32, !legacy);
      const kind = !clips.length ? "invalid" : trainingGame(row.game_key) ? "train" : "held";
      return { kind, cursor, clips };
    } catch (error) {
      if (error.code === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") return { kind: "invalid", cursor };
      throw error;
    }
  }
  // Bound both the number of pending reads and decoded results. Observe
  // exceptions immediately, even while an earlier game waits on the trainer.
  const pending = [];
  let next = 0;
  for (let i = 0; i < files.length; i++) {
    while (pending.length < workers && next < files.length)
      pending.push(processFile(next++).then(value => ({ value }), error => ({ error })));
    const result = await pending.shift();
    if ("error" in result) throw result.error;
    yield result.value;
  }
}

async function emit(value) {
  if (!process.stdout.write(JSON.stringify(value) + "\n")) await once(process.stdout, "drain");
}

async function main() {
  os.setPriority(0, os.constants.priority.PRIORITY_BELOW_NORMAL);
  const [root, state] = process.argv.slice(2);
  const { cursor, pass, legacyCursor } = JSON.parse(state);
  const home = fs.readFileSync(path.join(root, "bot-home.txt"), "utf8").trim();
  const exe = buildLibraryReader(project);
  const workers = readerCount(), pool = [];
  const decode = (bytes, slot) => (pool[slot] ??= new ReplayDecoder(exe)).read(bytes);
  const closePool = () => { for (const worker of pool) worker?.close(); };
  // A broken trainer pipe can end Node without unwinding the async loop.
  process.once("exit", closePool);
  const db = reader(home);
  let failed = false;
  db.on("error", () => { failed = true; });
  const index = gameIndex(path.join(root, "neural", "library.keys"), cursor?.seen ?? 0);
  const stopped = () => failed || fs.existsSync(path.join(root, "training.paused")) ||
    fs.existsSync(path.join(root, "replays.stop"));
  try {
    await db.connect();
    const { rows } = await db.query("SELECT count(*)::integer AS total " + where);
    await emit({ kind: "start", eligible: rows[0].total });
    const files = [];
    let bytes = 0;
    async function flush() {
      for await (const record of decodeGroup(files, db, index, pass, decode, workers, legacyCursor)) {
        if (stopped()) return;
        await emit(record);
      }
      files.length = bytes = 0;
    }
    for await (const file of walkReplayFiles(home, cursor, stopped)) {
      if (stopped()) return;
      files.push(file);
      bytes += file.bytes?.length ?? 0;
      if (files.length >= 24 || bytes >= 32 * 1024 ** 2) await flush();
    }
    if (files.length && !stopped()) await flush();
    if (!stopped()) await emit({ kind: "end" });
  } finally {
    process.removeListener("exit", closePool);
    closePool();
    index.close();
    await db.end().catch(() => {});
  }
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  process.stdout.on("error", () => process.exit(1));
  main().catch(() => { console.error("Library pass interrupted. Retry from saved position."); process.exitCode = 1; });
}
