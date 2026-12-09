export const periods = { all: 0, week: 7, month: 30, quarter: 90 };
export const counters = { goals: "Goals", shots: "Shots", assists: "Assists", saves: "Saves", touches: "Touches", demos: "Demos", score: "Score" };
export const styleMetrics = [
  { key: "boostAverage", title: "Average boost", source: "boostSamples", unit: "/100" },
  { key: "lowBoostPercent", title: "Time below 25 boost", source: "boostSamples", unit: "%" },
  { key: "speedAverage", title: "Car speed", source: "speedSamples", unit: " game units" },
  { key: "supersonicPercent", title: "Supersonic", flag: "supersonic", unit: "%" },
  { key: "groundPercent", title: "On the ground", flag: "ground", unit: "%" },
  { key: "wallPercent", title: "On the wall", flag: "wall", unit: "%" },
  { key: "boostingPercent", title: "Using boost", flag: "boosting", unit: "%" },
  { key: "powerslidePercent", title: "Powersliding", flag: "powerslide", unit: "%" },
  { key: "contactSpeedAverage", title: "Post-hit ball speed", source: "contactSpeedSamples", unit: " game units" },
  { key: "highContactPercent", title: "Touches at 300+ units high", source: "contactHeightSamples", unit: "%" },
];

export function ratio(numerator, denominator) {
  return Number.isFinite(numerator) && denominator > 0 ? numerator / denominator : null;
}

// Pool observations using only players/games that actually reported both the measurement and denominator.
export function measurement(players, period, metric) {
  let sum = 0, samples = 0;
  for (const player of players) {
    const window = player.windows?.[period];
    if (!window) continue;
    const value = metric === "conversion" ? window.shooting?.goals : window.totals?.[metric];
    const count = metric === "conversion" ? window.shooting?.shots : window.reported?.[metric];
    if (Number.isFinite(value) && (count > 0 || (metric === "conversion" && count === 0 && window.shooting?.games > 0))) {
      sum += value;
      samples += count;
    }
  }
  const average = ratio(sum, samples);
  return { sum, samples, value: average === null ? null : average * (metric === "conversion" ? 100 : 1) };
}

export function styleReading(players, period, spec) {
  let sum = 0, samples = 0;
  for (const player of players) {
    const style = player.styles?.[period];
    const value = style?.[spec.key];
    const count = spec.flag ? style?.flagSamples?.[spec.flag] : style?.[spec.source];
    if (Number.isFinite(value) && count > 0) {
      sum += value * count;
      samples += count;
    }
  }
  return { samples, value: ratio(sum, samples) };
}

export function recentGames(player, period, generatedAt) {
  const date = new Date(generatedAt);
  const today = Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate());
  const cutoff = periods[period] ? today - (periods[period] - 1) * 86400000 : -Infinity;
  return (player.recent ?? []).filter(game => {
    const at = Date.parse(game.at);
    return Number.isFinite(at) && at >= cutoff && at <= date.getTime();
  });
}

export function monthlySeries(player, generatedAt, metric) {
  const at = new Date(generatedAt);
  const data = new Map((player.months ?? []).map(row => [row.month, row]));
  return Array.from({length:12}, (_, i) => {
    const date = new Date(Date.UTC(at.getUTCFullYear(), at.getUTCMonth() - 11 + i, 1));
    const month = date.toISOString().slice(0, 7);
    const row = data.get(month);
    return { at: date.toISOString(), value: ratio(row?.[metric], row?.reported?.[metric]), count: row?.reported?.[metric] ?? 0 };
  });
}

export function focusAreas(player, peers, period) {
  const options = [
    { key:"goals", label:"Goals per game", drill:"Take a first touch away from the defender and finish on the next touch. In the replay, check which setups gave you a clear shooting lane." },
    { key:"assists", label:"Assists per game", drill:"Review your last attacking possession. Try placing the next pass where a teammate can reach it before the defender." },
    { key:"saves", label:"Saves per game", drill:"Review the shots your team faced. Practise approaching from the back post and directing a save into the corner." },
    { key:"conversion", label:"Shot conversion", drill:"Practise near-post and far-post finishes from the same setup. Check which target your next defender leaves open." },
  ];
  const eligible = options.map(option => {
    const own = measurement([player], period, option.key);
    const peer = measurement(peers, period, option.key);
    const min = option.key === "conversion" ? 12 : 3;
    if (own.samples < min || peer.samples < min || peer.value <= 0) return null;
    return { ...option, own, peer, gap: (own.value - peer.value) / peer.value };
  }).filter(Boolean).sort((a,b) => b.gap - a.gap);
  return { strength: eligible.find(row => row.gap >= .1), practice: [...eligible].reverse().find(row => row.gap <= -.1) };
}

export function finishingProjection(shooting, extraShots, percentagePoints, games) {
  const baseline = ratio(shooting?.goals, shooting?.shots);
  const volume = ratio(shooting?.shots, shooting?.games);
  if (baseline === null || baseline > 1 || volume === null || volume <= 0 || games <= 0) return null;
  const conversion = Math.max(0, Math.min(1, baseline + percentagePoints / 100));
  const shots = Math.max(0, volume + extraShots);
  return { baseline: baseline * volume * games, projected: conversion * shots * games, conversion, shots, observedConversion: baseline, observedShots: volume };
}

export function boostProjection(style, target) {
  if (!Number.isFinite(style?.lowBoostPercent) || !(style.boostSamples > 0) || !Number.isFinite(target)) return null;
  return { baseline: style.boostSamples * style.lowBoostPercent / 100, projected: style.boostSamples * Math.min(100, Math.max(0,target)) / 100 };
}
