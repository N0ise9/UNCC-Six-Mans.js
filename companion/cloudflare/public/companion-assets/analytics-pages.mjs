// A comparison is shown only after all players belong to the same completed server snapshot.
export async function readSnapshot(first, fetchPage) {
  if (first?.snapshot?.version !== 1 || !Array.isArray(first.snapshot.players)) throw new Error("Invalid snapshot");
  const players = [...first.snapshot.players];
  const series = [...(first.snapshot.seriesGameplay ?? [])];
  const seriesIds = new Set(series.map(s => s.id));
  if (seriesIds.size !== series.length) throw new Error("Duplicate series");
  const seen = new Set(players.map(player => player.id));
  if (seen.size !== players.length) throw new Error("Duplicate player");
  if (first.parts === undefined) {
    if (first.snapshot.seriesCount !== undefined && first.snapshot.seriesCount !== series.length) throw new Error("Incomplete series");
    return first;
  }
  if (!Number.isSafeInteger(first.parts) || first.parts < 1 || first.parts > 128 || first.part !== 0 || typeof first.request !== "string")
    throw new Error("Invalid pages");
  for (let part = 1; part < first.parts; part++) {
    const page = await fetchPage(part,first.parts,first.request);
    if (page.part !== part || page.parts !== first.parts || page.request !== first.request || page.viewer !== first.viewer ||
      page.snapshot?.version !== first.snapshot.version || page.snapshot.guild?.id !== first.snapshot.guild.id ||
      page.snapshot.generatedAt !== first.snapshot.generatedAt || page.snapshot.playerCount !== first.snapshot.playerCount ||
      page.snapshot.indexing !== first.snapshot.indexing || page.snapshot.seriesCount !== first.snapshot.seriesCount ||
      !Array.isArray(page.snapshot.players)) throw new Error("Mismatched page");
    for (const player of page.snapshot.players) {
      if (seen.has(player.id)) throw new Error("Duplicate player");
      players.push(player);
      seen.add(player.id);
    }
    for (const entry of page.snapshot.seriesGameplay ?? []) {
      if (seriesIds.has(entry.id)) throw new Error("Duplicate series");
      seriesIds.add(entry.id);
      series.push(entry);
    }
  }
  if (first.snapshot.seriesCount !== undefined && first.snapshot.seriesCount !== series.length) throw new Error("Incomplete series");
  return {viewer:first.viewer,snapshot:{...first.snapshot,players,seriesGameplay:series}};
}
