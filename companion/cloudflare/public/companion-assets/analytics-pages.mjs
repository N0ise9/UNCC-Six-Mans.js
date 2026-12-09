// A comparison is shown only after all players belong to the same completed server snapshot.
export async function readSnapshot(first, fetchPage) {
  if (first?.snapshot?.version !== 1 || !Array.isArray(first.snapshot.players)) throw new Error("Invalid snapshot");
  const players = [...first.snapshot.players];
  const seen = new Set(players.map(player => player.id));
  if (seen.size !== players.length) throw new Error("Duplicate player");
  if (first.parts === undefined) return first;
  if (!Number.isSafeInteger(first.parts) || first.parts < 1 || first.parts > 128 || first.part !== 0 || typeof first.request !== "string")
    throw new Error("Invalid pages");
  for (let part = 1; part < first.parts; part++) {
    const page = await fetchPage(part,first.parts,first.request);
    if (page.part !== part || page.parts !== first.parts || page.request !== first.request || page.viewer !== first.viewer ||
      page.snapshot?.version !== first.snapshot.version || page.snapshot.guild?.id !== first.snapshot.guild.id ||
      page.snapshot.generatedAt !== first.snapshot.generatedAt || page.snapshot.playerCount !== first.snapshot.playerCount ||
      page.snapshot.indexing !== first.snapshot.indexing || !Array.isArray(page.snapshot.players)) throw new Error("Mismatched page");
    for (const player of page.snapshot.players) {
      if (seen.has(player.id)) throw new Error("Duplicate player");
      players.push(player);
      seen.add(player.id);
    }
  }
  return {viewer:first.viewer,snapshot:{...first.snapshot,players}};
}
