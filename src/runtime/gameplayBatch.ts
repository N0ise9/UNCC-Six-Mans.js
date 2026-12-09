import { createHash } from "node:crypto";
import { setImmediate as yieldToBot } from "node:timers/promises";
import { promisify } from "node:util";
import { gunzip } from "node:zlib";
import { maxBatchBytes } from "./telemetryBatch";

const unzip = promisify(gunzip);

export async function readGameplayBatch(encoded: unknown, consume: (entry: unknown) => void) {
  if (
    typeof encoded !== "string" ||
    !encoded.length ||
    encoded.length > 4 * Math.ceil(maxBatchBytes / 3) ||
    encoded.length % 4 !== 0 ||
    !/^[A-Za-z0-9+/]+={0,2}$/.test(encoded)
  )
    throw new Error("Invalid gameplay batch.");
  const gzip = Buffer.from(encoded, "base64");
  if (gzip.length > maxBatchBytes) throw new Error("Invalid gameplay batch.");
  const raw = await unzip(gzip, { maxOutputLength: 32 * 1024 * 1024 });
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let offset = 0,
    count = 0;
  while (offset < raw.length) {
    const end = raw.indexOf(10, offset);
    if (end <= offset || end - offset > 16384 || ++count > 50000) throw new Error("Invalid gameplay frame.");
    consume(JSON.parse(decoder.decode(raw.subarray(offset, end))));
    offset = end + 1;
    if (count % 128 === 0) await yieldToBot();
  }
  if (!count) throw new Error("Empty gameplay batch.");
  return { compressedBytes: gzip.length, hash: createHash("sha256").update(gzip).digest() };
}
