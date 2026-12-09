// Pending rows from older Workers and Docker relays store the format in three separate flags.
export const queuedFormat = `coalesce(format_version, CASE
  WHEN replay_mechanics=1 THEN 4 WHEN replay_summary=1 THEN 3 WHEN replay_only=1 THEN 2 ELSE 1 END)`;

export function uploadFormat(path) {
  if (path.startsWith("/v2/batches/")) return 1;
  if (path.startsWith("/v7/series-batches/")) return 7;
  if (path.startsWith("/v8/series-batches/")) return 8;
  if (path.startsWith("/v9/context-batches/")) return 9;
  if (path.startsWith("/v10/context-batches/")) return 10;
  if (path.startsWith("/v11/context-batches/")) return 11;
  const match = /^\/v([2-6])\/replay-batches\//.exec(path);
  return match ? Number(match[1]) : 0;
}

export function supportedFormats(capabilities) {
  return ["replayPositions", "replaySummaries", "replayMechanics", "replayBoost", "replayCoaching", "seriesGameplay", "anonymousSeries", "playerContext", "replayContextScoreboards", "walkthroughPlayers"]
    .map((capability, index) => capabilities[capability] === true ? index + 2 : 0);
}
