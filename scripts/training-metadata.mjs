import { constants } from "node:fs";
import { lstat, open } from "node:fs/promises";
import path from "node:path";

// The upstream exporter writes JSON Lines beside each mode's UUID.replay
// files. The selection score estimates skill from encounters, not rank.
// https://github.com/Rolv-Arild/rl-high-level-dataset
const rankedSizes = new Map([
  ["ranked-duels", 1], ["ranked-doubles", 2], ["ranked-standard", 3], ["ranked-solo-standard", 3],
]);
const privatePlaylists = new Set(["private", "tournament", "local-lobby"]);
const rankedTypes = new Set(["Online", "Ranked"]);
const privateTypes = new Set(["Online", "Private", "Tournament", "LAN", "Lan"]);
const uuid = /^[a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12}$/i;
const maxRows = 200_000;
const maxRecord = 1024 * 1024;
const maxFile = 12 * 1024 ** 3;

function replayName(id) {
  if (typeof id !== "string") return;
  const stem = id.replace(/\.replay$/i, "");
  if (uuid.test(stem) && /[1-9a-f]/i.test(stem)) return stem.toLowerCase() + ".replay";
}

function matchId(value) {
  if (typeof value !== "string" || !(uuid.test(value) || /^[a-f\d]{32}$/i.test(value))) return;
  if (/[1-9a-f]/i.test(value)) return value.replaceAll("-", "").toLowerCase();
}

function validRoster(players, listed) {
  // Match Ballchasing platform:id entries within this row only. Empty IDs
  // indicate bots and a nonzero player number represents a split-screen seat.
  const unique = new Set();
  for (const player of players) {
    const id = player?.id;
    if (typeof id?.platform !== "string" || !id.platform.trim() ||
        typeof id.id !== "string" || !id.id.trim() ||
        (id.player_number ?? 0) !== 0 || (player.player_number ?? 0) !== 0 ||
        player.bot || player.is_bot) return false;
    unique.add((id.platform + ":" + id.id).toLowerCase());
  }
  if (unique.size !== players.length) return false;
  if (listed === undefined) return true;
  return Array.isArray(listed) && listed.length === players.length &&
    listed.every(id => typeof id === "string" && unique.delete(id.toLowerCase()));
}

function classify(row, name, folderSize) {
  const data = row.data;
  if (!data || (data.id !== undefined && replayName(data.id) !== name)) return;
  const blue = data.blue?.players, orange = data.orange?.players;
  if (!Array.isArray(blue) || !Array.isArray(orange) || blue.length !== orange.length ||
      blue.length < 1 || blue.length > 3 || (folderSize && blue.length !== folderSize)) return;
  const size = blue.length;
  const result = { source: "elite", size };
  const guid = matchId(data.match_guid);
  if (guid) result.matchId = guid;
  const expected = rankedSizes.get(data.playlist_id);
  if (expected === size) result.ranked = true;
  else if (privatePlaylists.has(data.playlist_id)) result.ranked = false;
  else return result;

  const players = [...blue, ...orange];
  if ((data.match_type !== undefined && !(result.ranked ? rankedTypes : privateTypes).has(data.match_type)) ||
      (data.team_size !== undefined && data.team_size !== size) ||
      (data.status !== undefined && data.status !== "ok") ||
      (data.match_guid && !guid) ||
      (row.gameplay_duration !== undefined &&
        (!Number.isFinite(row.gameplay_duration) || row.gameplay_duration < 90)) ||
      !validRoster(players, row.players)) return result;

  const server = data.server?.name;
  const rlcs = typeof server === "string" && /^rlcs/i.test(server);
  if (!result.ranked && rlcs) result.source = "pro";
  if (result.ranked && !rlcs && players.every(({ rank }) =>
    rank?.id === "supersonic-legend" && (rank.tier === undefined || rank.tier === 22))) {
    result.source = "ssl";
  }
  return result;
}

// Bound even a missing newline. Reading line-by-line with readline alone
// would buffer the entire remainder of a damaged multi-gigabyte file.
export async function readTrainingMetadataStream(iterable, directoryName) {
  const mode = /^([123])v\1$/i.exec(directoryName);
  const folderSize = mode && Number(mode[1]);
  const result = new Map();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const record = Buffer.allocUnsafe(maxRecord);
  let length = 0, rows = 0, bytes = 0;
  function consume() {
    if (++rows > maxRows) throw new RangeError("Too many metadata rows.");
    if (!length || length > maxRecord) return;
    let row;
    try {
      row = JSON.parse(decoder.decode(record.subarray(0, length)));
    } catch {
      return;
    }
    const name = replayName(row?.id);
    if (!name) return;
    // A second conflicting record or a malformed same-ID row invalidates
    // the label permanently, independent of ordering or later repetitions.
    result.set(name, result.has(name) ? undefined : classify(row, name, folderSize));
  }
  // Count decompressed bytes independently of any size in the ZIP header.
  // Iterator and integrity errors must reach the archive caller, even after
  // the last parsed line. Never return a partial index on a stream error.
  for await (const part of iterable) {
    if (!Buffer.isBuffer(part)) throw new TypeError("Expected binary metadata.");
    bytes += part.length;
    if (bytes > maxFile) throw new RangeError("Metadata exceeds the size limit.");
    let start = 0;
    while (start < part.length) {
      const newline = part.indexOf(10, start);
      const end = newline < 0 ? part.length : newline;
      if (length + end - start <= maxRecord) part.copy(record, length, start, end);
      length += end - start;
      if (newline < 0) break;
      consume();
      length = 0;
      start = end + 1;
    }
  }
  if (length) consume();
  for (const [name, metadata] of result) if (!metadata) result.delete(name);
  return result;
}

// Only the replay key, format, match GUID and classification leave this
// reader. Any file error falls back to the caller's unclassified policy.
export async function readTrainingMetadata(directory) {
  let file;
  try {
    if (!(await lstat(directory)).isDirectory()) return new Map();
    for (const filename of ["metadata.json", "metadata.jsonl"]) {
      const candidate = path.join(directory, filename);
      const before = await lstat(candidate).catch(error => {
        if (error.code !== "ENOENT") throw error;
      });
      if (!before) continue;
      if (!before.isFile() || !before.size || before.size > maxFile) break;
      file = await open(candidate, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
      const unchanged = stat => stat.isFile() && stat.dev === before.dev && stat.ino === before.ino &&
        stat.size === before.size && stat.mtimeMs === before.mtimeMs && stat.ctimeMs === before.ctimeMs;
      if (!unchanged(await file.stat())) break;
      const stream = file.createReadStream({ autoClose: false, end: before.size - 1, highWaterMark: 128 * 1024 });
      const result = await readTrainingMetadataStream(stream, path.basename(directory));
      if (stream.bytesRead === before.size && unchanged(await file.stat()) && unchanged(await lstat(candidate))) return result;
      break;
    }
  } catch {
    // No raw metadata or parser errors are sent to the console.
  } finally {
    if (file) await file.close().catch(() => {});
  }
  return new Map();
}
