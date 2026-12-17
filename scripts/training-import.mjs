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

// Never persist decoder output, a replay name, or a thrown error's text.
// Only these fixed reason codes reach the checkpoint or the operator log.
const reasons = {
  link: "Symbolic links and junctions are skipped.",
  file_type: "Choose a folder, ZIP archive or .replay file.",
  unreadable: "File or folder missing or unreadable.",
  zip_read: "Could not read this ZIP archive. Check that the download is complete and readable.",
  member_read: "Could not read this replay from the ZIP archive.",
  file_changed: "File changed while reading. Retry after the download finishes.",
  incomplete_file: "Incomplete replay. Retry after the download finishes.",
  empty_file: "Empty file.",
  oversized_file: "File exceeds the 32 MiB replay limit.",
  reader_timeout: "Reader timed out after 90 seconds.",
  reader_overflow: "Reader output exceeds 16 MiB.",
  reader_failed: "The replay reader did not finish.",
  reader_output: "Invalid replay reader output.",
  unsupported_replay: "Damaged or unsupported replay.",
  recording_limit: "Replay exceeds the reader’s recording limits.",
  missing_metadata: "Required replay metadata is missing.",
  unusable_match: "No usable match data for training.",
  invalid_lineup: "Invalid or unbalanced lineup.",
  missing_roster: "Could not reconstruct the roster.",
  missing_arena: "Missing or invalid arena metadata.",
  bot_or_split_screen: "Bot or split-screen player detected.",
  conflicting_players: "Conflicting player identities or teams.",
  no_clock_progress: "Match clock did not advance.",
  unsupported_mode: "Unsupported playlist or mode.",
  short_play: "Too little tracked play.",
  event_limit: "Replay exceeds the training event limit.",
  score_mismatch: "Recorded scoring evidence disagrees.",
  source_mismatch: "The replay’s ranked status conflicts with the selected training source.",
  unreliable_date: "Replay has no reliable match date.",
  nonstandard_arena: "Expected a standard Soccar match.",
  incomplete_lineup: "Incomplete training lineup.",
  invalid_positions: "Invalid or insufficient positions.",
  invalid_events: "Invalid training events.",
  invalid_match_id: "Invalid match identifier.",
  invalid_digest: "Invalid replay digest.",
  insufficient_continuity: "Insufficient continuous match data.",
  no_examples: "No usable training examples.",
  verification: "Could not verify the match, timing or movement needed for training.",
};
const preparationRejections = new Map([
  ["date", "unreliable_date"], ["arena", "nonstandard_arena"], ["lineup", "incomplete_lineup"],
  ["positions", "invalid_positions"], ["events", "invalid_events"], ["match_id", "invalid_match_id"],
  ["digest", "invalid_digest"], ["continuity", "insufficient_continuity"], ["examples", "no_examples"],
]);
// Only known reader exits represent a permanent problem with the input.
// Keep these in sync with main.rs and the training-only reader in training.rs.
const readerRejections = new Map([
  [4, "unsupported_replay"], [5, "recording_limit"], [6, "missing_metadata"], [7, "unusable_match"],
  [21, "invalid_lineup"], [22, "missing_roster"], [23, "missing_arena"], [24, "bot_or_split_screen"],
  [27, "conflicting_players"], [28, "no_clock_progress"], [29, "unsupported_mode"], [30, "short_play"],
  [31, "event_limit"], [33, "score_mismatch"],
]);
class ReplayProblem extends Error {
  constructor(code) {
    super(reasons[code]);
    this.code = code;
  }
}
class RejectedReplay extends ReplayProblem {}

// An explicitly selected file may sit below a junction or symbolic link.
function inspect(file) {
  const { root } = path.parse(file);
  let current = root, info;
  for (const part of file.slice(root.length).split(path.sep)) {
    current = path.join(current, part);
    info = fs.lstatSync(current, { bigint: true });
    if (info.isSymbolicLink()) throw new ReplayProblem("link");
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
      if (info.isSymbolicLink()) throw new ReplayProblem("link");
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
      skip(file, new ReplayProblem("file_type"));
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
      if (!stopped()) skip(file, new ReplayProblem("zip_read"));
      continue;
    }
    if (opts.scan && !stopped()) yield { file, archiveEnd: true };
  }
}

export const attributes = info => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs, info.birthtimeNs].join("/");

function unchanged(before, after) {
  if (!after.isFile() || attributes(before) !== attributes(after)) {
    throw new ReplayProblem("file_changed");
  }
}

function validateSize(size) {
  if (!size) throw new RejectedReplay("empty_file");
  if (size > maxReplay) throw new RejectedReplay("oversized_file");
}

async function readMember(member) {
  validateSize(member.size);
  try {
    const data = await member.read();
    if (Buffer.isBuffer(data) && data.length === member.size) return data;
  } catch {
    // A partial download or a temporary read error should be retried.
  }
  throw new ReplayProblem("member_read");
}

function fingerprint(file, info) {
  validateSize(info.size);
  const fd = fs.openSync(file, fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0));
  try {
    unchanged(info, fs.fstatSync(fd, { bigint: true }));
    const hash = createHash("sha256"), block = Buffer.allocUnsafe(64 * 1024);
    for (let left = Number(info.size); left > 0;) {
      const n = fs.readSync(fd, block, 0, Math.min(left, block.length));
      if (!n) throw new ReplayProblem("incomplete_file");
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
  if (result.error?.code === "ETIMEDOUT") throw new ReplayProblem("reader_timeout");
  if (result.error?.code === "ENOBUFS" || result.stdout?.length > maxOutput)
    throw new ReplayProblem("reader_overflow");
  if (result.error) throw new ReplayProblem("reader_failed");
  const code = readerRejections.get(result.status);
  if (code) throw new RejectedReplay(code);
  if (result.status !== 0) throw new ReplayProblem("reader_failed");
  try {
    return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(result.stdout));
  } catch {
    throw new ReplayProblem("reader_output");
  }
}

const digest = value => createHash("sha256").update(value).digest();
export function openCheckpoint(file, target, version, previousAcceptedVersion) {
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
    db.exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; BEGIN IMMEDIATE; CREATE TABLE IF NOT EXISTS replay_checks " +
      "(id BLOB PRIMARY KEY, stamp BLOB NOT NULL, saved INTEGER NOT NULL, reason TEXT) WITHOUT ROWID");
    if (!db.prepare("PRAGMA table_info(replay_checks)").all().some(col => col.name === "reason"))
      db.exec("ALTER TABLE replay_checks ADD COLUMN reason TEXT");
    db.exec("COMMIT");
    const lookup = db.prepare("SELECT stamp,saved,reason FROM replay_checks WHERE id=?");
    const migrate = db.prepare("UPDATE replay_checks SET stamp=? WHERE id=? AND stamp=? AND saved=1");
    const write = db.prepare("INSERT INTO replay_checks(id,stamp,saved,reason) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE " +
      "SET stamp=excluded.stamp, saved=excluded.saved, reason=excluded.reason " +
      "WHERE stamp<>excluded.stamp OR saved<excluded.saved OR (saved=0 AND reason IS NOT excluded.reason)");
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
        const fingerprint = [attributes(info), member?.size, member?.crc, source,
          meta?.source, meta?.size, meta?.ranked, meta?.matchId];
        const stamp = revision => digest(JSON.stringify([revision, ...fingerprint]));
        return { id, stamp: stamp(version), previous: previousAcceptedVersion && stamp(previousAcceptedVersion) };
      },
      lookup({ id, stamp, previous }) {
        const row = lookup.get(id);
        if (!row || stamp.equals(row.stamp)) return row;
        // Only migrate an acknowledged insert/duplicate for the same target,
        // path, ZIP member, file attributes and labels. Never reuse a skip or
        // a whole scan across revisions. Promote the stamp once so future
        // analysis or reader changes invalidate it normally.
        if (row.saved === 1 && previous?.equals(row.stamp) && migrate.run(stamp, id, previous).changes)
          return { saved: 1, stamp, reason: null };
      },
      mark: ({ id, stamp }, saved, reason = null) => write.run(id, stamp, Number(saved), reason),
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
    if (!matchesMode(source)) throw new RejectedReplay("source_mismatch");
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
  let accepted = 0, partials = 0, duplicates = 0, skipped = 0, observations = 0, movement = 0;
  let checked = 0, resumed = 0, previousSkips = 0, scanned = 0, retryable = 0;
  let stopped = false, failed = false, pending = [], writing;
  const done = () => stopped || failed || checked >= limit;
  const stop = () => { stopped = true; };
  const fail = () => { failed = true; };
  const rejected = new Map(), deferred = new Map(), previous = new Map();
  const tally = (counts, code) => counts.set(code, (counts.get(code) ?? 0) + 1);
  const breakdown = (label, counts) => counts.size ? [label + " (" + [...counts]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([code, count]) => code.replaceAll("_", " ") + " " + count).join(", ") + ")"] : [];
  const skip = (file, error) => {
    const permanent = error instanceof RejectedReplay;
    const code = error instanceof ReplayProblem ? error.code : "unreadable";
    if (!permanent) scan?.defer(file);
    tally(permanent ? rejected : deferred, code);
    if (permanent) skipped++;
    else retryable++;
    if (skipped + retryable > 20) return;
    log((permanent ? "Skipped" : "Deferred") + " training input — " + reasons[code]);
    if (skipped + retryable === 20) log("Further issues will be counted in the summary.");
  };
  const report = () => log([(dry ? "Ready " : "Imported or upgraded ") + accepted,
    "duplicates " + duplicates, "skipped " + skipped, ...(retryable ? ["deferred " + retryable] : []),
    "decisions " + observations, "movement samples " + movement,
    ...[...formats].sort().map(([name, count]) => name + " games " + count),
    "Pro " + sources.pro, "SSL " + sources.ssl, "Elite " + sources.elite,
    "checked " + checked, "resumed " + resumed, "previously skipped " + previousSkips,
    ...(partials ? ["accepted without verified finish " + partials] : []),
    ...breakdown("rejected", rejected), ...breakdown("retryable", deferred),
    ...breakdown("previous rejections", previous)].join(" · "));
  function count(record, partial) {
    accepted++;
    if (partial) partials++;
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
    for (const [i, { record, entry, partial }] of batch.entries()) {
      cache.mark(entry, true);
      if (results[i]) count(record, partial);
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
      const priorCheck = cache && !rescan ? cache.lookup(entry) : undefined;
      if (priorCheck?.saved === 1) { resumed++; continue; }
      if (priorCheck?.saved === 0 && !retry) {
        previousSkips++;
        const { reason } = priorCheck;
        tally(previous, typeof reason === "string" && Object.hasOwn(reasons, reason) ? reason : "unknown");
        continue;
      }
      if (checked && checked % 100 === 0) report();
      checked++;
      let record, hash, partial;
      try {
        unchanged(info, inspect(file));
        const data = member && await readMember(member);
        hash = data ? digest(data).toString("hex") : fingerprint(file, info);
        const prior = seen.get(hash);
        if (prior) { duplicate(prior.gameKey, classify(source, meta, prior)); continue; }
        const decoded = await decode(reader, file, run, data).finally(() => unchanged(info, inspect(file)));
        const label = classify(source, meta, decoded);
        partial = decoded.partial === true;
        try {
          record = { ...runtime.prepareProReplay(decoded, hash), source: label };
        } catch (error) {
          if (runtime.isTrainingRejection?.(error))
            throw new RejectedReplay(preparationRejections.get(error?.code) ?? "verification");
          throw new ReplayProblem("verification");
        }
        if (dry) seen.set(hash, { gameKey: record.gameKey, size: decoded.size, ranked: decoded.ranked, matchId: decoded.matchId });
      } catch (error) {
        skip(file, error);
        if (cache && error instanceof RejectedReplay && !stopped) cache.mark(entry, false, error.code);
        continue;
      }
      if (dry) {
        if (games.has(record.gameKey)) { duplicate(record.gameKey, record.source); continue; }
        games.set(record.gameKey, record.source);
        count(record, partial);
      } else {
        pending.push({ record, entry, partial });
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
    if (!dropRoot || checked || skipped || retryable) report();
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
