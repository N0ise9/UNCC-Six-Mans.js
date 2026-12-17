// Read-only sampling. No extracted files, import checkpoint or metadata scan.
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import yauzl from "yauzl";
import { trainingDirectoryAvailable } from "./training-import.mjs";
import { checkArchive, content, maxEntries, maxReplay } from "./training-zip.mjs";

const require = createRequire(import.meta.url);
require("tsx/cjs");
const { parseTrainingSources, sourcesFile } = require("../src/runtime/trainingSources.ts");
const readOnly = fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0);
const fingerprint = info => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join("/");
const stat = file => fs.lstatSync(file, { bigint: true });

function readFile(file, limit, config = false) {
  const info = stat(file);
  if (!info.isFile() || info.size < 1 || info.size > limit || (config && info.nlink !== 1n)) return;
  const fd = fs.openSync(file, readOnly);
  try {
    checkArchive(fd, info);
    const bytes = Buffer.allocUnsafe(Number(info.size));
    if (fs.readSync(fd, bytes) !== bytes.length) return;
    checkArchive(fd, info);
    return bytes;
  } finally {
    fs.closeSync(fd);
  }
}

function roots(drop) {
  if (!trainingDirectoryAvailable(drop)) return [];
  try {
    // readTrainingSources would create a template when none exists.
    const bytes = readFile(path.join(drop, sourcesFile), 65536, true);
    if (bytes) {
      const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
      return [drop, ...parseTrainingSources(text, drop).sources.filter(trainingDirectoryAvailable)];
    }
  } catch { /* A missing or unreadable list leaves the drop folder available. */ }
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

async function index(zip, stopped) {
  if (!Number.isSafeInteger(zip.entryCount) || zip.entryCount > maxEntries) return;
  const pool = deck();
  let count = 0;
  for await (const e of zip.eachEntry()) {
    // The stop check may hit disk. Poll once per block of directory records.
    if (++count % 512 === 0 && stopped()) return;
    const kind = e.externalFileAttributes >>> 16 & 0xf000;
    if ((kind && kind !== 0x8000) || e.fileName.startsWith("__MACOSX/") || !/\.replay$/i.test(e.fileName) ||
        e.isEncrypted() || ![0, 8].includes(e.compressionMethod) || e.uncompressedSize < 1 ||
        e.uncompressedSize > maxReplay || e.compressedSize > maxReplay + 1024 ** 2 ||
        !Number.isSafeInteger(e.relativeOffsetOfLocalHeader) || e.relativeOffsetOfLocalHeader >= zip.fileSize) continue;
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
