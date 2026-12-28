// Read-only producer for the post-Academy trainer. Each request consumes one
// recording, never writes a replay or legacy index, and returns anonymous
// windows only. The consumer owns the checkpoint, including the end of a pass.
import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { createInterface } from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";
import { readReview } from "./build-replay-reader.mjs";
import { walkReplayFiles } from "./practice-archives.mjs";
import { replayClips } from "./practice-clips.mjs";
import { trainingGame } from "./practice-corpus.mjs";
import { ReplayDecoder } from "./practice-decoders.mjs";

const require = createRequire(import.meta.url);
const { standardArenas } = require("../src/runtime/analyticsField.ts");
const hash = value => createHash("sha256").update(value).digest("hex");
const guid = id => typeof id === "string" ? id.replaceAll("-", "").toLowerCase() : "";

// Exactly the same identity and train/check split as prepareTrainingReplay.
// A hash of the file alone could place two POVs of one game on opposite sides.
export function gameKey(id, bytes) {
  const match = guid(id);
  return hash(/^[a-f0-9]{32}$/.test(match) && !/^0+$/.test(match) ? "match/" + match : "file/" + hash(bytes));
}

export function sourceFor(meta, game) {
  if (!meta || meta.size !== game.size || meta.ranked !== game.ranked ||
      (meta.matchId && guid(meta.matchId) !== guid(game.matchId))) return "elite";
  if (game.ranked === false && meta.source === "pro") return "pro";
  if (game.ranked === true && meta.source === "ssl") return "ssl";
  return "elite";
}

async function sample(item, pass, reader, library) {
  const { cursor, bytes, meta } = item;
  if (!bytes) return { cursor };
  // The fast anonymous decoder intentionally omits match GUIDs. Verify the
  // match with the importer first, before sampling any controller frames.
  let game;
  try {
    game = await readReview(reader, ["--training-stdin"], bytes, 10000);
  } catch (error) {
    if (typeof error.code === "number" && !error.killed) return { cursor };
    throw error;
  }
  if (!standardArenas.has(game.arena?.toLowerCase())) return { cursor };
  const key = gameKey(game.matchId, bytes);
  if (!trainingGame(key)) return { cursor, held: true };
  const recording = await library.read(bytes);
  if (!recording || recording.size !== game.size) return { cursor };
  let seed = parseInt(hash(key + "/" + pass).slice(0, 8), 16);
  const random = () => ((seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 2 ** 32);
  // One long run for pass reception plus short windows across the game.
  return { cursor, clips: replayClips(recording, game.size, sourceFor(meta, game), random, 32, true) };
}

async function serve(home, position) {
  const input = createInterface({ input: process.stdin });
  const { cursor, passes } = JSON.parse(position);
  const win = process.platform === "win32";
  const exe = (folder, name) => fileURLToPath(new URL("../release/" + folder +
    (win ? "/x86_64-pc-windows-msvc" : "") + "/release/" + name + (win ? ".exe" : ""), import.meta.url));
  const reader = exe("pro-reader", "norm-replay-reader");
  const library = new ReplayDecoder(exe("neural-reader", "examples/library"), 10000);
  const files = walkReplayFiles(home, cursor, () => input.closed, true);
  try {
    for await (const request of input) {
      if (request !== "next") break;
      const { done, value } = await files.next();
      const reply = done ? { done } : await sample(value, passes, reader, library);
      process.stdout.write(JSON.stringify(reply) + "\n");
      if (done) break;
    }
  } finally {
    input.close();
    library.close();
    await files.return();
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  serve(...process.argv.slice(2)).catch(() => { process.exitCode = 1; });
}
