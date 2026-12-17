import fs from "node:fs";
import path from "node:path";
import { crc32 } from "node:zlib";
import yauzl from "yauzl";
import { readTrainingMetadataStream } from "./training-metadata.mjs";

export const maxReplay = 32 * 1024 ** 2;
const maxMetadata = 12 * 1024 ** 3;
export const maxEntries = 500_000;

export function checkArchive(fd, info) {
  const now = fs.fstatSync(fd, { bigint: true });
  if (!now.isFile() || ["dev", "ino", "size", "mtimeNs", "ctimeNs"].some(key => now[key] !== info[key]))
    throw new Error("The ZIP changed while importing.");
}

// Read only regular ZIP members. No member name ever becomes an output path.
// Verify the CRC in addition to the decoder's size and structure checks.
export async function* content(zip, entry, limit, stopped) {
  if (entry.isEncrypted() || !Number.isSafeInteger(entry.uncompressedSize) ||
      entry.uncompressedSize < 1 || entry.uncompressedSize > limit ||
      !Number.isSafeInteger(entry.compressedSize) || entry.compressedSize > limit + 1024 ** 2)
    throw new Error("Encrypted or invalid ZIP member.");
  const stream = await zip.openReadStreamPromise(entry);
  let checksum = 0, bytes = 0;
  for await (const chunk of stream) {
    bytes += chunk.length;
    if (bytes > entry.uncompressedSize || stopped()) throw new Error("Interrupted ZIP read.");
    checksum = crc32(chunk, checksum);
    yield chunk;
  }
  if (bytes !== entry.uncompressedSize || checksum !== entry.crc32) throw new Error("ZIP checksum mismatch.");
}

// The exporter's metadata can appear after the last replay. Index only the
// central directory first, then process one mode's labels and one replay at
// a time. Seek past acknowledged entries without inflating their contents.
export async function* zipReplays(file, info, { auto = true, stopped = () => false } = {}) {
  const fd = fs.openSync(file, fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0));
  let zip;
  try {
    checkArchive(fd, info);
    zip = await yauzl.fromFdPromise(fd, { autoClose: false, validateEntrySizes: true });
    if (!Number.isSafeInteger(zip.entryCount) || zip.entryCount > maxEntries)
      throw new Error("Unsupported ZIP entry count.");
    const groups = new Map();
    let nameBytes = 0;
    for await (const entry of zip.eachEntry()) {
      if (stopped()) return;
      const name = entry.fileName;
      if (name.endsWith("/") || name.startsWith("__MACOSX/")) continue;
      const kind = (entry.externalFileAttributes >>> 16) & 0xf000;
      if (kind && kind !== 0x8000) continue;
      const leaf = path.posix.basename(name).toLowerCase();
      if (!leaf.endsWith(".replay") && !["metadata.json", "metadata.jsonl"].includes(leaf)) continue;
      nameBytes += name.length;
      if (nameBytes > 64 * 1024 ** 2 || name.length > 4096 || /[\x00-\x1f]/.test(name) ||
          name.split("/").some(part => !part || part === "." || part === "..")) throw new Error("Invalid ZIP index.");
      // Raw filename, comment and extra buffers are unnecessary after parsing ZIP64 offsets.
      entry.fileNameRaw = entry.extraFields = entry.fileComment = entry.fileCommentRaw =
        entry.extraFieldRaw = entry.comment = undefined;
      const folder = path.posix.dirname(name);
      const group = groups.get(folder) ?? new Map();
      if (group.has(leaf)) throw new Error("Ambiguous ZIP entry.");
      group.set(leaf, entry);
      groups.set(folder, group);
    }
    checkArchive(fd, info);
    for (const [folder, entries] of groups) {
      if (stopped()) return;
      const meta = entries.get("metadata.json") ?? entries.get("metadata.jsonl");
      entries.delete("metadata.json");
      entries.delete("metadata.jsonl");
      if (!entries.size) continue;
      let labels;
      if (auto && meta) {
        labels = await readTrainingMetadataStream(content(zip, meta, maxMetadata, stopped), path.posix.basename(folder));
        checkArchive(fd, info);
      }
      for (const [leaf, entry] of entries) {
        if (stopped()) return;
        const size = entry.uncompressedSize;
        yield {
          name: entry.fileName, size, crc: entry.crc32, meta: labels?.get(leaf),
          async read() {
            checkArchive(fd, info);
            if (!(size > 0 && size <= maxReplay)) throw new Error("Invalid replay size.");
            const buffer = Buffer.allocUnsafe(size);
            let offset = 0;
            // A yielded entry already counts toward --limit. Finish its read.
            for await (const chunk of content(zip, entry, maxReplay, () => false)) {
              chunk.copy(buffer, offset);
              offset += chunk.length;
            }
            checkArchive(fd, info);
            return buffer;
          },
        };
      }
      entries.clear();
    }
  } finally {
    if (zip) zip.close();
    else fs.closeSync(fd);
  }
}
