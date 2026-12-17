import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { setImmediate as yieldTurn } from "node:timers/promises";
import { readTrainingMetadata } from "./training-metadata.mjs";
import { zipReplays } from "./training-zip.mjs";

const maxReplay = 32 * 1024 * 1024;
const maxOutput = 16 * 1024 * 1024;

class ReplayProblem extends Error {}
class RejectedReplay extends ReplayProblem {}

// An explicitly selected file may sit below a junction or symbolic link.
function inspect(file) {
  const { root } = path.parse(file);
  let current = root, info;
  for (const part of file.slice(root.length).split(path.sep)) {
    current = path.join(current, part);
    info = fs.lstatSync(current, { bigint: true });
    if (info.isSymbolicLink()) throw new ReplayProblem("Symbolic links and junctions are skipped.");
  }
  return info;
}

// Configured locations must be physical directories, never individual files
// or paths through a junction. Probe them off the bot's main thread.
export function trainingDirectoryAvailable(directory) {
  try {
    return inspect(directory)?.isDirectory() === true;
  } catch {
    return false;
  }
}

function* discover(roots, skip, scan) {
  const visited = new Set();
  const supported = /\.(replay|zip)$/i;
  const explicit = new Set(roots.map(root => path.resolve(root)));
  function* visit(file, regular = false) {
    if (visited.has(file)) return;
    if (!regular || explicit.has(file)) visited.add(file);
    let info, entries;
    try {
      info = regular ? fs.lstatSync(file, { bigint: true }) : inspect(file);
      if (info.isSymbolicLink()) throw new ReplayProblem("Symbolic links and junctions are skipped.");
      if (info.isDirectory()) {
        const prior = scan?.folder(file, info);
        if (prior?.leaf) return;
        if (prior) entries = scan.children(file);
        else {
          entries = fs.readdirSync(file, { withFileTypes: true });
          scan?.listed(file, entries);
        }
      }
    } catch (error) {
      skip(file, error);
      return;
    }
    if (entries) {
      // Keep siblings together so even a large metadata file is read once.
      entries.sort((a, b) => Number(a.isDirectory()) - Number(b.isDirectory()) ||
        (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
      for (const e of entries) {
        if (e.isDirectory() || supported.test(e.name)) yield* visit(path.join(file, e.name), e.isFile());
      }
    } else if (info.isFile() && supported.test(file)) {
      yield { file, info };
    } else {
      skip(file, new ReplayProblem("Choose a folder, ZIP archive or .replay file."));
    }
  }
  for (const root of explicit) yield* visit(root);
}

function inside(root, file) {
  const rel = path.relative(root, file);
  return !path.isAbsolute(rel) && rel !== ".." && !rel.startsWith(".." + path.sep);
}

function dropSource(root, file) {
  // Only a real, first-level directory chosen by the operator can label an
  // entire set. A nested archive path or a filename cannot assign a tier.
  const [folder, leaf] = path.relative(root, file).split(path.sep, 2);
  return leaf && /^(pro|ssl)$/i.test(folder) ? folder.toLowerCase() : "auto";
}

async function* inputs(opts, skip, zip, stopped, log) {
  let candidates = 0;
  for (const { file, info } of discover(opts.roots, skip, opts.scan)) {
    // During the first settling pass even a very large folder can yield
    // nothing. Give the host a chance to request shutdown while scanning.
    if (++candidates % 256 === 0) await yieldTurn();
    if (stopped()) return;
    const source = opts.dropRoot ? dropSource(opts.dropRoot, file) : opts.source;
    if (opts.eligible && !opts.eligible(file, info, source)) continue;
    if (!/\.zip$/i.test(file)) {
      yield { file, info, source };
      if (stopped()) return;
      continue;
    }
    try {
      unchanged(info, inspect(file));
      if (!opts.dropRoot) log("Indexing ZIP entries" + (source === "auto" ? " and replay metadata" : "") + "…");
      for await (const member of zip(file, info, { auto: source === "auto", stopped })) {
        if (stopped()) return;
        yield { file, info, member, source };
        if (stopped()) return;
      }
    } catch {
      if (!stopped()) skip(file, new ReplayProblem("Could not read this ZIP archive. Check that the download is complete and readable."));
      continue;
    }
    if (opts.scan && !stopped()) yield { file, archiveEnd: true };
  }
}

export const attributes = info => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs, info.birthtimeNs].join("/");

function unchanged(before, after) {
  if (!after.isFile() || attributes(before) !== attributes(after)) {
    throw new ReplayProblem("File changed while reading. Retry after the download finishes.");
  }
}

function validateSize(size) {
  if (!size) throw new RejectedReplay("Empty file.");
  if (size > maxReplay) throw new RejectedReplay("File exceeds the 32 MiB replay limit.");
}

async function readMember(member) {
  validateSize(member.size);
  try {
    const data = await member.read();
    if (Buffer.isBuffer(data) && data.length === member.size) return data;
  } catch {
    // A partial download or a temporary read error should be retried.
  }
  throw new ReplayProblem("Could not read this replay from the ZIP archive.");
}

function fingerprint(file, info) {
  validateSize(info.size);
  const fd = fs.openSync(file, fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0));
  try {
    unchanged(info, fs.fstatSync(fd, { bigint: true }));
    const hash = createHash("sha256"), block = Buffer.allocUnsafe(64 * 1024);
    for (let left = Number(info.size); left > 0;) {
      const n = fs.readSync(fd, block, 0, Math.min(left, block.length));
      if (!n) throw new ReplayProblem("Incomplete replay. Retry after the download finishes.");
      hash.update(block.subarray(0, n));
      left -= n;
    }
    unchanged(info, fs.fstatSync(fd, { bigint: true }));
    return hash.digest("hex");
  } finally {
    fs.closeSync(fd);
  }
}

function runReader(reader, args, { input, ...options }) {
  return new Promise((resolve, reject) => {
    const child = execFile(reader, args, { ...options, encoding: "buffer" }, (error, stdout) => {
      if (error?.code === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") return resolve({ error: { code: "ENOBUFS" } });
      if (error?.killed) return resolve({ error: { code: "ETIMEDOUT" } });
      if (error && typeof error.code !== "number") return resolve({ error });
      resolve({ status: error?.code ?? 0, stdout });
    });
    child.stdin.on("error", error => { if (error.code !== "EPIPE") reject(error); });
    child.stdin.end(input);
  });
}

async function decode(reader, file, run, data) {
  // Isolate the parser from bot credentials. Do not forward untrusted replay
  // bytes or decoder diagnostics to the terminal, including on parse errors.
  const env = { TEMP: os.tmpdir(), TMP: os.tmpdir() };
  if (process.platform === "win32") {
    env.SystemRoot = process.env.SystemRoot;
    env.PATH = path.join(env.SystemRoot, "System32");
  }
  const result = await run(reader, data ? ["--training-stdin"] : [file], {
    cwd: path.dirname(reader), windowsHide: true, env, stdio: ["pipe", "pipe", "ignore"],
    input: data ?? '{"training":true}\n', timeout: 90_000, killSignal: "SIGKILL", maxBuffer: maxOutput,
  });
  if (result.error?.code === "ETIMEDOUT") throw new ReplayProblem("Reader timed out after 90 seconds.");
  if (result.error?.code === "ENOBUFS" || result.stdout?.length > maxOutput)
    throw new ReplayProblem("Reader output exceeds 16 MiB.");
  if (result.error) throw new ReplayProblem("Could not start the replay reader.");
  if (result.status === 5) throw new RejectedReplay("Replay exceeds the reader’s recording limits.");
  if (result.status === 7) throw new RejectedReplay("No usable match data for training.");
  if (result.status === 4) throw new RejectedReplay("Damaged or unsupported replay.");
  if (result.status !== 0) throw new ReplayProblem("Damaged or unsupported replay.");
  try {
    return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(result.stdout));
  } catch {
    throw new ReplayProblem("Invalid replay reader output.");
  }
}

const digest = value => createHash("sha256").update(value).digest();
export function openCheckpoint(file, target, version) {
  if (!target || !version) throw new Error("Missing target or reader identity.");
  const dir = path.dirname(file);
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  inspect(dir);
  for (const suffix of ["", "-wal", "-shm", "-journal"]) {
    const stat = fs.lstatSync(file + suffix, { throwIfNoEntry: false });
    if (stat && (!stat.isFile() || stat.nlink !== 1)) throw new Error("Unsafe checkpoint path.");
  }
  const db = new DatabaseSync(file, { timeout: 15000 });
  try {
    db.exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; CREATE TABLE IF NOT EXISTS replay_checks " +
      "(id BLOB PRIMARY KEY, stamp BLOB NOT NULL, saved INTEGER NOT NULL) WITHOUT ROWID");
    const lookup = db.prepare("SELECT saved FROM replay_checks WHERE id=? AND stamp=?");
    const write = db.prepare("INSERT INTO replay_checks VALUES(?,?,?) ON CONFLICT(id) DO UPDATE " +
      "SET stamp=excluded.stamp, saved=excluded.saved WHERE stamp<>excluded.stamp OR saved<excluded.saved");
    // These receipts summarize complete ZIPs or a folder's direct loose files.
    // No source paths, replay bytes or roster details go into the index.
    db.exec("CREATE TABLE IF NOT EXISTS training_scans " +
      "(id BLOB PRIMARY KEY, stamp BLOB NOT NULL, leaf INTEGER NOT NULL, checked INTEGER NOT NULL) WITHOUT ROWID");
    const scan = db.prepare("SELECT leaf,checked FROM training_scans WHERE id=? AND stamp=?");
    const invalidate = db.prepare("DELETE FROM training_scans WHERE id=? AND stamp=?");
    const finish = db.prepare("INSERT OR REPLACE INTO training_scans VALUES(?,?,?,?)");
    return {
      receipt(file, key) {
        return { id: digest(JSON.stringify([target, file])), stamp: digest(JSON.stringify([version, key])) };
      },
      completed: ({ id, stamp }) => scan.get(id, stamp),
      invalidate: ({ id, stamp }) => invalidate.run(id, stamp),
      complete: ({ id, stamp }, leaf) => finish.run(id, stamp, Number(leaf), Date.now()),
      entry(file, info, source, meta, member) {
        const id = digest(JSON.stringify([target, file, member?.name]));
        const stamp = digest(JSON.stringify([version, attributes(info), member?.size, member?.crc, source,
          meta?.source, meta?.size, meta?.ranked, meta?.matchId]));
        return { id, stamp };
      },
      lookup: ({ id, stamp }) => lookup.get(id, stamp)?.saved,
      mark: ({ id, stamp }, saved) => write.run(id, stamp, Number(saved)),
      close: () => db.close(),
    };
  } catch (error) {
    db.close();
    throw error;
  }
}

function classify(source, meta, game) {
  const matchesMode = label => label === "ssl" ? game.ranked === true :
    label === "pro" ? game.ranked === false : label === "elite";
  if (source !== "auto") {
    if (!matchesMode(source)) throw new RejectedReplay("The replay’s ranked status conflicts with the selected training source.");
    return source;
  }
  const guid = id => typeof id === "string" ? id.replaceAll("-", "").toLowerCase() : "";
  if (!meta || !matchesMode(meta.source) || (meta.size != null && meta.size !== game.size) ||
    (meta.ranked != null && meta.ranked !== game.ranked) ||
    (meta.matchId && game.matchId && guid(meta.matchId) !== guid(game.matchId))) return "elite";
  return meta.source;
}

// Each invocation receives an existing decoder and a storage adapter. In the
// packaged app only the host process knows how to connect to the database.
export async function importProReplays(roots, {
  build, load, checkpoint, version, signals = process, log = console.info,
  eligible, dropRoot, scan, source = "auto", dry = false, limit = Infinity, retry = false, rescan = false,
  run = runReader, metadata = readTrainingMetadata, zip = zipReplays,
} = {}) {
  if (!roots.length || (dropRoot && roots.some(root => !inside(dropRoot, root)))) return 1;
  const opts = { roots, dropRoot, eligible, scan, source };
  const formats = new Map(), sources = { pro: 0, ssl: 0, elite: 0 };
  // Dry runs compare only the selected files. Real imports let the server
  // deduplicate across chunks, without loading an entire library of hashes.
  const seen = new Map(), games = new Map();
  let reader, runtime, pool, cache, directory, labels;
  let accepted = 0, duplicates = 0, skipped = 0, observations = 0, movement = 0;
  let checked = 0, resumed = 0, previousSkips = 0, scanned = 0;
  let stopped = false, failed = false, pending = [], writing;
  const done = () => stopped || failed || checked >= limit;
  const stop = () => { stopped = true; };
  const fail = () => { failed = true; };
  const skip = (file, error) => {
    if (!(error instanceof RejectedReplay)) scan?.defer(file);
    skipped++;
    if (skipped > 20) return;
    const reason = error instanceof ReplayProblem ? error.message : "File or folder missing or unreadable.";
    const name = dropRoot ? "training input" : path.basename(file).replace(/[\x00-\x1f\x7f]/g, "?");
    log("Skipped " + name + " — " + reason);
    if (skipped === 20) log("Further skips will be counted in the summary.");
  };
  const report = () => log([(dry ? "Ready " : "Imported or upgraded ") + accepted,
    "duplicates " + duplicates, "skipped " + skipped, "decisions " + observations, "movement samples " + movement,
    ...[...formats].sort().map(([name, count]) => name + " games " + count),
    "Pro " + sources.pro, "SSL " + sources.ssl, "Elite " + sources.elite,
    "checked " + checked, "resumed " + resumed, "previously skipped " + previousSkips].join(" · "));
  function count(record) {
    accepted++;
    sources[record.source]++;
    observations += record.observations.length;
    for (const [, n] of record.motion?.rows ?? []) movement += n;
    const format = record.size + "v" + record.size;
    formats.set(format, (formats.get(format) ?? 0) + 1);
  }
  function duplicate(gameKey, label) {
    duplicates++;
    if (games.get(gameKey) === "elite" && label !== "elite") {
      games.set(gameKey, label);
      sources.elite--;
      sources[label]++;
    }
  }
  // Keep at most one database round trip in flight alongside the next batch.
  // A crash before local acknowledgement only causes an idempotent retry.
  async function save(batch) {
    const results = await runtime.saveProReplayBatch(pool, batch.map(item => item.record));
    if (!Array.isArray(results) || results.length !== batch.length || batch.some((_, i) => typeof results[i] !== "boolean"))
      throw new Error("Invalid training acknowledgement.");
    for (const [i, { record, entry }] of batch.entries()) {
      cache.mark(entry, true);
      if (results[i]) count(record);
      else duplicates++;
    }
  }
  async function flush() {
    await writing;
    if (failed || !pending.length) return;
    writing = save(pending).catch(fail);
    pending = [];
  }

  if (dry) log("Dry run. Checking duplicates within these inputs only. No database or checkpoint opened.");
  signals.on("SIGINT", stop);
  try {
    for await (const { file, info, member, source, archiveEnd } of inputs(opts, skip, zip, done, log)) {
      if (archiveEnd) {
        // A second archive can run for hours. Finish the first receipt as
        // soon as the archive closes and its last batch is acknowledged.
        await flush();
        await writing;
        if (!done()) scan.finishArchive(file);
        continue;
      }
      if (++scanned % 256 === 0) await yieldTurn();
      if (done()) break;
      if (!dropRoot && scanned % 10000 === 0) report();
      if (!reader) {
        if (!dropRoot) log("Building the local training reader…");
        try {
          reader = build();
          runtime = load();
        } catch {
          log("Could not load the training reader.");
          return 1;
        }
        if (!dry) {
          pool = await runtime.openTrainingPool();
          pool?.on?.("error", fail);
          const revision = typeof version === "function" ? version(reader) : version;
          cache = scan?.cache ?? openCheckpoint(checkpoint, await runtime.trainingCheckpointKey(pool), revision);
        }
      }
      const folder = !member && source === "auto" ? path.dirname(file) : undefined;
      if (directory !== folder) {
        directory = folder;
        labels = undefined;
        if (folder) labels = await metadata(folder);
      }
      if (done()) break;
      const meta = member ? member.meta : labels?.get(path.basename(file).toLowerCase());
      const entry = cache?.entry(file, info, source, meta, member);
      const saved = cache && !rescan ? cache.lookup(entry) : undefined;
      if (saved === 1) { resumed++; continue; }
      if (saved === 0 && !retry) { previousSkips++; continue; }
      if (checked && checked % 100 === 0) report();
      checked++;
      let record, hash;
      try {
        unchanged(info, inspect(file));
        const data = member && await readMember(member);
        hash = data ? digest(data).toString("hex") : fingerprint(file, info);
        const prior = seen.get(hash);
        if (prior) { duplicate(prior.gameKey, classify(source, meta, prior)); continue; }
        const decoded = await decode(reader, file, run, data).finally(() => unchanged(info, inspect(file)));
        const label = classify(source, meta, decoded);
        try {
          record = { ...runtime.prepareProReplay(decoded, hash), source: label };
        } catch (error) {
          const Problem = runtime.isTrainingRejection?.(error) ? RejectedReplay : ReplayProblem;
          throw new Problem("Could not verify the match, timing or movement needed for training.");
        }
        if (dry) seen.set(hash, { gameKey: record.gameKey, size: decoded.size, ranked: decoded.ranked, matchId: decoded.matchId });
      } catch (error) {
        skip(dropRoot ? file : member?.name ?? file, error);
        if (cache && error instanceof RejectedReplay && !stopped) cache.mark(entry, false);
        continue;
      }
      if (dry) {
        if (games.has(record.gameKey)) { duplicate(record.gameKey, record.source); continue; }
        games.set(record.gameKey, record.source);
        count(record);
      } else {
        pending.push({ record, entry });
        if (pending.length >= 32) await flush();
      }
    }
    await flush();
  } catch {
    failed = true;
  } finally {
    await writing;
    signals.off("SIGINT", stop);
    if (!scan) cache?.close();
    await pool?.end?.();
    pool?.off?.("error", fail);
    if (!dropRoot || checked || skipped) report();
  }
  if (failed) {
    log("Import stopped. Check the local checkpoint, metadata and training database. You can safely retry.");
    return 1;
  }
  if (stopped) {
    if (!dropRoot) log("Stopped after finishing pending work. Run again to continue.");
    return 130;
  }
  if (dropRoot) return 0;
  if (checked === limit && !dry) {
    log("Reached the file limit. Repeat this command to continue.");
    return 0;
  }
  if (!accepted && !duplicates && !resumed && !previousSkips) {
    log("No usable replays. Specify a ZIP archive, .replay file or folder.");
    return 1;
  }
  return 0;
}
