// Only numbers and known opponent names may reach the dashboard. Score
// snapshots are rolling windows, never extra matches in the per-game stream.
const count = v => Number.isSafeInteger(v) && v >= 0;
const score = v => count(v) && v <= 12000;
const rivals = ["Nexto", "protected", "standard", "self"];

function windows(list, start, until, limit) {
  if (!Array.isArray(list) || list.length > 64) return [];
  const result = [];
  for (const item of list) {
    if (!Array.isArray(item) || item.length !== 3) continue;
    const [generation, ordinal, pairs] = item;
    if (!count(generation) || generation < start || generation > until ||
        !count(ordinal) || !ordinal || ordinal > limit || ordinal <= (result.at(-1)?.[1] ?? 0) ||
        !Array.isArray(pairs) || pairs.length !== Math.min(ordinal, 20) ||
        !pairs.every(pair => Array.isArray(pair) && pair.length === 2 && pair.every(score))) continue;
    result.push(item);
    start = generation;
  }
  return result;
}

export function projectTrends(row, start, generation) {
  const t = row.trends;
  if (t?.version !== 1 || !count(t.started) || t.started < start || t.started > generation ||
      !Array.isArray(t.games) || t.games.length > Math.min(row.games, 1200)) return;
  let previous = t.started;
  const seen = Object.fromEntries(rivals.map(key => [key, 0]));
  for (const game of t.games) {
    if (!Array.isArray(game) || game.length !== 16) return;
    // match_competition.DETAIL follows generation, mode, opponent and final score.
    const [g, mode, rival, gf, ga, , , , , own, ours, theirs, wins, attempts, converted, tracked] = game;
    if (!count(g) || g <= t.started || g < previous || g > generation ||
        ![1, 2, 3].includes(mode) || !rivals.includes(rival) || ++seen[rival] > row.opponents[rival] ||
        !score(gf) || !score(ga) || game.slice(5).some(v => v !== null && (!count(v) || v > 40000)) ||
        (own !== null && own > ga) || (ours === null) !== (theirs === null) ||
        (wins === null) !== (attempts === null) || wins > attempts ||
        (converted === null) !== (tracked === null) || converted > tracked || converted > gf) return;
    previous = g;
  }
  return { started: t.started, games: t.games, windows: windows(t.windows, start, generation, row.opponents.Nexto) };
}

export function historicWindows(saved, play) {
  if (!play || saved?.version !== 1 || saved.started !== play.started) return;
  const result = {};
  for (const name of ["autonomous", "assisted"]) {
    const row = play[name];
    if (!row?.trends) return;
    result[name] = windows(saved[name], play.started, row.trends.started, row.opponents.Nexto);
  }
  return result;
}
