// Read-only replay access. No extraction, import checkpoint or metadata scan.
import { createHash } from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { setImmediate as yieldTurn } from "node:timers/promises";
import yauzl from "yauzl";
import { trainingDirectoryAvailable } from "./training-import.mjs";
import { checkArchive, content, maxEntries, maxReplay, zipReplays } from "./training-zip.mjs";

const require = createRequire(import.meta.url);
require("tsx/cjs");
const { parseTrainingSources, sourcesFile } = require("../src/runtime/trainingSources.ts");
const readOnly = fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0);
const fingerprint = info => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join("/");
const stat = file => fs.lstatSync(file, { bigint: true });

function readFile(file, limit, config = false, info = stat(file)) {
  if (!info.isFile() || info.size < 1 || info.size > limit || (config && info.nlink !== 1n)) return;
  const fd = fs.openSync(file, readOnly);
  try {
    checkArchive(fd, info);
    const bytes = Buffer.allocUnsafe(Number(info.size));
    if (fs.readSync(fd, bytes) !== bytes.length) throw new Error("Interrupted replay source read.");
    checkArchive(fd, info);
    return bytes;
  } finally {
    fs.closeSync(fd);
  }
}

function roots(drop, strict = false) {
  if (!trainingDirectoryAvailable(drop)) {
    if (strict) throw new Error("Replay training folder unavailable.");
    return [];
  }
  try {
    // readTrainingSources would create a template when none exists.
    const file = path.join(drop, sourcesFile), info = fs.lstatSync(file, { bigint: true, throwIfNoEntry: false });
    if (!info) return [drop];
    if (info.size === 0n && info.isFile()) return [drop];
    const bytes = readFile(file, 65536, true, info);
    if (!bytes) throw new Error("Invalid replay folder list.");
    const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    const { sources } = parseTrainingSources(text, drop);
    const available = sources.filter(trainingDirectoryAvailable);
    if (strict && available.length !== sources.length) throw new Error("Replay drive unavailable.");
    return [drop, ...available];
  } catch {
    // Random sampling can use a partial library. An exhaustive pass must
    // not advance its checkpoint past a temporarily disconnected drive.
    if (strict) throw new Error("Replay source list or drive unavailable.");
  }
  return [drop];
}

// Reservoir sampling covers every folder in a large archive, even when
// different modes are grouped together. Keep at most 1,024 draws per source.
function deck() {
  return { values: [], seen: 0, left: 0 };
}

function offer(pool, value) {
  pool.seen++;
  const i = pool.seen <= 1024 ? pool.seen - 1 : Math.floor(Math.random() * pool.seen);
  if (i < 1024) pool.values[i] = value;
}

function draw(pool) {
  const i = Math.floor(Math.random() * pool.left);
  const value = pool.values[i];
  pool.values[i] = pool.values[--pool.left];
  pool.values[pool.left] = value;
  return value;
}

function discover(drop, stopped) {
  const folders = new Set(roots(drop)), archives = new Set(), loose = deck();
  for (const dir of folders) {
    if (stopped()) break;
    try {
      if (!stat(dir).isDirectory()) continue;
      for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        const file = path.join(dir, e.name);
        if (e.isDirectory() && folders.size < 1024) folders.add(file);
        else if (e.isFile() && /\.zip$/i.test(e.name)) archives.add(file);
        else if (e.isFile() && /\.replay$/i.test(e.name)) offer(loose, file);
      }
    } catch { /* A source drive can disconnect between samples. */ }
  }
  return { archives, loose };
}

function readableEntry(zip, e) {
  const kind = e.externalFileAttributes >>> 16 & 0xf000;
  return (!kind || kind === 0x8000) && !e.isEncrypted() && [0, 8].includes(e.compressionMethod) &&
    Number.isSafeInteger(e.uncompressedSize) && e.uncompressedSize > 0 && e.uncompressedSize <= maxReplay &&
    Number.isSafeInteger(e.compressedSize) && e.compressedSize >= 0 && e.compressedSize <= maxReplay + 1024 ** 2 &&
    Number.isSafeInteger(e.relativeOffsetOfLocalHeader) && e.relativeOffsetOfLocalHeader >= 0 &&
    e.relativeOffsetOfLocalHeader < zip.fileSize;
}

async function index(zip, stopped) {
  if (!Number.isSafeInteger(zip.entryCount) || zip.entryCount > maxEntries) return;
  const pool = deck();
  let count = 0;
  for await (const e of zip.eachEntry()) {
    // The stop check may hit disk. Poll once per block of directory records.
    if (++count % 512 === 0 && stopped()) return;
    if (e.fileName.startsWith("__MACOSX/") || !/\.replay$/i.test(e.fileName) || !readableEntry(zip, e)) continue;
    // yauzl has resolved ZIP64 offsets. Cache no names, comments or extra data.
    e.fileName = e.fileNameRaw = e.extraFields = e.fileComment = e.fileCommentRaw =
      e.extraFieldRaw = e.comment = undefined;
    offer(pool, e);
  }
  return pool;
}

// Keep sampling logic outside the fingerprinted importer so existing
// training receipts stay valid when practice changes.
async function readReplayMember(zip, entry, stopped) {
  const buffer = Buffer.allocUnsafe(entry.uncompressedSize);
  let offset = 0;
  for await (const chunk of content(zip, entry, maxReplay, stopped)) {
    chunk.copy(buffer, offset);
    offset += chunk.length;
  }
  return buffer;
}

const digest = text => createHash("sha256").update(text).digest("hex");
const canonical = file => process.platform === "win32" ? file.toLowerCase() : file;

// Exhaustive mode keeps one path per loose file or archive in memory, never
// a table of archive members or replay payloads. Sort by the same opaque key
// used for resuming so directory enumeration order does not affect a pass.
async function catalogue(drop, after, stopped) {
  const dirs = new Set(roots(drop, true)), files = [];
  let count = 0;
  const visited = new Set();
  for (const dir of dirs) {
    if (stopped()) return [];
    const key = canonical(dir);
    if (visited.has(key)) continue;
    visited.add(key);
    if (!stat(dir).isDirectory()) throw new Error("Replay directory changed.");
    for await (const item of await fs.promises.opendir(dir)) {
      if (++count % 512 === 0) {
        await yieldTurn();
        if (stopped()) return [];
      }
      const file = path.join(dir, item.name);
      if (item.isDirectory()) dirs.add(file);
      else if (item.isFile() && /\.(zip|replay)$/i.test(item.name)) {
        const id = digest(canonical(file));
        if (!after || id >= after) files.push({ file, id });
      }
    }
  }
  return files.sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
}

async function* walkZip(file, info, key, after, stopped) {
  const fd = fs.openSync(file, readOnly);
  let zip;
  try {
    checkArchive(fd, info);
    zip = await yauzl.fromFdPromise(fd, { autoClose: false, validateEntrySizes: true });
    if (!Number.isSafeInteger(zip.entryCount) || zip.entryCount > maxEntries || zip.entryCount < after)
      throw new Error("Unsupported ZIP entry count.");
    let entry = 0;
    for await (const member of zip.eachEntry()) {
      // Count every central-directory record, including metadata. Resume
      // without opening any prior payload or parsing per-game metadata.
      if (++entry % 512 === 0 && stopped()) return;
      if (entry <= after || member.fileName.startsWith("__MACOSX/") || !/\.replay$/i.test(member.fileName)) continue;
      if (stopped()) return;
      checkArchive(fd, info);
      let bytes;
      if (readableEntry(zip, member)) {
        try {
          bytes = await readReplayMember(zip, member, stopped);
        } catch (error) {
          // Bad data or a failed CRC concerns this member alone. An I/O
          // failure must leave the checkpoint before the unread payload.
          if (stopped()) return;
          if (error.syscall || error.code?.startsWith("E")) throw error;
        }
      }
      checkArchive(fd, info);
      if (stopped()) return;
      const cursor = { ...key, entry };
      yield bytes ? { bytes, cursor } : { skipped: true, cursor };
    }
    checkArchive(fd, info);
  } finally {
    if (zip) zip.close();
    else fs.closeSync(fd);
  }
}

// A cursor belongs to the consumer. Commit it only after accepting the
// corresponding recording or recording a known rejection. A changed file
// always starts at its first entry. No paths or member names leave the walker.
export async function* walkReplayFiles(home, cursor, stopped = () => false, withLabels = false) {
  if (stopped()) return;
  const hash = value => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
  if (cursor != null && (!hash(cursor.file) || !hash(cursor.version) || !Number.isSafeInteger(cursor.entry) ||
      cursor.entry < 1 || cursor.entry > maxEntries)) throw new Error("Invalid replay cursor.");
  try {
    const files = await catalogue(path.resolve(home, "Replay Training"), cursor?.file, stopped);
    for (const { file, id } of files) {
      if (stopped()) return;
      const info = stat(file);
      if (!info.isFile()) throw new Error("Replay source changed.");
      // The metadata reader groups members by folder, so its cursors must
      // never be mistaken for the original central-directory positions.
      const key = { file: id, version: digest((withLabels ? "labels/" : "") + fingerprint(info)) };
      const after = cursor?.file === id && cursor.version === key.version ? cursor.entry : 0;
      if (withLabels && /\.zip$/i.test(file)) {
        let entry = 0;
        for await (const member of zipReplays(file, info, { stopped })) {
          if (++entry <= after) continue;
          const cursor = { ...key, entry };
          let bytes;
          try { bytes = await member.read(); }
          catch (error) {
            if (error.syscall || error.code?.startsWith("E")) throw error;
          }
          if (stopped()) return;
          yield bytes ? { bytes, cursor, meta: member.meta } : { skipped: true, cursor };
        }
      } else if (/\.zip$/i.test(file)) {
        yield* walkZip(file, info, key, after, stopped);
      } else if (!after) {
        const bytes = readFile(file, maxReplay, false, info);
        const next = { ...key, entry: 1 };
        yield bytes ? { bytes, cursor: next } : { skipped: true, cursor: next };
      }
    }
  } catch {
    if (!stopped()) throw new Error("Replay source unreadable or changed. Retry from the last checkpoint.");
  }
}

async function sampleZip(file, cache, remaining, slots, stopped) {
  const info = stat(file), key = fingerprint(info);
  if (!info.isFile()) return [];
  const fd = fs.openSync(file, readOnly);
  let zip;
  try {
    checkArchive(fd, info);
    zip = await yauzl.fromFdPromise(fd, { autoClose: false, validateEntrySizes: true });
    let pool = cache.get(file);
    if (pool?.key !== key || (!pool.left && pool.seen > pool.values.length)) {
      pool = await index(zip, stopped);
      if (!pool) return [];
      checkArchive(fd, info);
      pool.key = key;
      if (!cache.has(file) && cache.size >= 32) cache.delete(cache.keys().next().value);
      cache.set(file, pool);
    }
    if (!pool.left) pool.left = pool.values.length;
    const batch = [];
    for (let n = 0; n < 12 && pool.left && batch.length < Math.min(slots, 4) && !stopped(); n++) {
      const entry = draw(pool);
      if (entry.uncompressedSize > remaining) continue;
      try {
        const bytes = await readReplayMember(zip, entry, stopped);
        remaining -= bytes.length;
        batch.push(bytes);
      } catch { /* Skip damaged members independently. */ }
    }
    checkArchive(fd, info);
    return batch;
  } finally {
    if (zip) zip.close();
    else fs.closeSync(fd);
  }
}

export function archiveSampler(home) {
  const drop = path.resolve(home, "Replay Training"), cache = new Map();
  return async (stopped = () => false) => {
    if (stopped()) return [];
    const { archives, loose } = discover(drop, stopped);
    for (const file of cache.keys()) if (!archives.has(file)) cache.delete(file);
    const choices = deck(), batch = [];
    for (const file of archives) offer(choices, file);
    choices.left = choices.values.length;
    loose.left = loose.values.length;
    let remaining = 40 * 1024 ** 2;
    function addLoose(limit) {
      while (loose.left && batch.length < limit && remaining > 0 && !stopped()) {
        try {
          const bytes = readFile(draw(loose), Math.min(maxReplay, remaining));
          if (bytes) {
            remaining -= bytes.length;
            batch.push(bytes);
          }
        } catch { /* Skip an unavailable loose replay. */ }
      }
    }
    // Four ZIPs can fill every slot. Reserve one for uncompressed replays
    // and randomize which archive gets the shorter draw.
    if (archives.size >= 4) addLoose(1);
    while (choices.left && batch.length < 16 && remaining > 0 && !stopped()) {
      const file = draw(choices);
      try {
        for (const bytes of await sampleZip(file, cache, remaining, 16 - batch.length, stopped)) {
          remaining -= bytes.length;
          batch.push(bytes);
        }
      } catch { /* Missing, incomplete or replaced ZIP. */ }
    }
    addLoose(16);
    return stopped() ? [] : batch;
  };
}
