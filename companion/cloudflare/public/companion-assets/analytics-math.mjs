import { formatDistance, formatDuration, formatSpeedKmh } from "./analytics-units.mjs";

const highContactHeight = formatDistance(300);
export const periods = { all: 0, week: 7, month: 30, quarter: 90 };
export const counters = { goals: "Goals", shots: "Shots", assists: "Assists", saves: "Saves", touches: "Touches", demos: "Demos", score: "Score" };
export const styleMetrics = [
  { key: "boostAverage", title: "Average boost", source: "boostSamples", format: value => Number.isFinite(value) ? number(value) + "/100" : "—" },
  { key: "lowBoostPercent", title: "Time below 25 boost", source: "boostSamples", count: "lowBoostSeconds", format: pct },
  { key: "speedAverage", title: "Average car speed", source: "speedSamples", format: formatSpeedKmh },
  { key: "supersonicPercent", title: "Supersonic", flag: "supersonic" },
  { key: "groundPercent", title: "Wheels in contact", flag: "ground" },
  { key: "wallPercent", title: "On the wall", flag: "wall" },
  { key: "boostingPercent", title: "Using boost", flag: "boosting" },
  { key: "powerslidePercent", title: "Powersliding", flag: "powerslide" },
  { key: "contactSpeedAverage", title: "Average ball speed after contact", source: "contactSpeedSamples", format: formatSpeedKmh },
  { key: "highContactPercent", title: "Touches at or above " + highContactHeight, source: "contactHeightSamples", count: "highContactCount", format: pct },
];

export const number = (value, digits = 1) => Number.isFinite(value) ? value.toLocaleString(undefined, {maximumFractionDigits:digits}) : "—";
export function pct(value) {
  if (!Number.isFinite(value)) return "—";
  if (value > 0 && value < .05) return "<0.1%";
  if (value >= 99.95 && value < 100) return ">99.9%";
  return number(value) + "%";
}
export const plural = (n, word, pluralWord = word + "s") => number(n,0) + " " + (n === 1 ? word : pluralWord);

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
    if (metric === "conversion" && (value > count || !window.shooting?.games)) continue;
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
      const hits = style?.[spec.count];
      sum += Number.isSafeInteger(hits) && hits >= 0 && hits <= count ? 100 * hits : value * count;
      samples += count;
    }
  }
  return { samples, value: ratio(sum, samples) };
}

// Older snapshots contain percentages rounded to two decimals. Below 10,000 samples the
// original integer count is recoverable. Larger snapshots can only support an estimate.
function countFromShare(exact, percent, samples) {
  if (Number.isSafeInteger(exact) && exact >= 0 && exact <= samples) return {count:exact, exact:true};
  return {count:Math.round(samples * percent / 100), exact:samples < 10000};
}

export function carStateReading(players, period, spec) {
  let active = 0, known = 0, observed = 0, exact = true;
  for (const player of players) {
    const style = player.styles?.[period];
    if (!style) continue;
    const samples = style.flagSamples?.[spec.flag];
    observed += Math.max(style.observedSeconds ?? 0, samples ?? 0);
    if (!(samples > 0) || !Number.isFinite(style[spec.key])) continue;
    const count = countFromShare(style.flagTrueSeconds?.[spec.flag], style[spec.key], samples);
    active += count.count;
    known += samples;
    exact = exact && count.exact;
  }
  return {active, known, observed, exact};
}

export function onFieldHabits({player, peers, peerLabel, period}) {
  const style = player.styles?.[period];
  const cards = [];
  if (style?.boostSamples > 0 && Number.isFinite(style.lowBoostPercent)) {
    const seconds = style.boostSamples;
    const own = countFromShare(style.lowBoostSeconds,style.lowBoostPercent,seconds);
    const low = own.exact ? own.count * 100 / seconds : style.lowBoostPercent;
    const sample = formatDuration(seconds) + " of observed play";
    let body = own.exact && own.count === 0 ? player.name + " had at least 25 boost throughout " + sample + "." :
      player.name + " spent " + (own.exact ? pct(100*own.count/seconds) : "about " + pct(low)) + " of " + sample + " below 25 boost.";
    const peersLow = styleReading(peers,period,styleMetrics.find(spec => spec.key === "lowBoostPercent"));
    const peerTime = peers.reduce((sum,p) => sum + (p.styles?.[period]?.observedSeconds ?? p.styles?.[period]?.boostSamples ?? 0),0);
    const comparable = peersLow.samples >= 120 && peersLow.samples >= peerTime * .8;
    if (comparable) body += " For " + peerLabel + ", time below 25 was " + pct(peersLow.value) + ".";
    const enough = seconds >= 120 && seconds >= (style.observedSeconds ?? seconds) * .8;
    const practice = enough && comparable && low >= 25 && low - peersLow.value >= 10;
    let title = "Boost in this sample";
    if (enough && low <= 10) {
      title = "Boost stayed available";
      const bands = style.boostBands;
      if (Array.isArray(bands) && bands.length === 4 && bands.reduce((a,b) => a+b,0) === seconds && bands[3] >= seconds * .6) {
        title = "Usually at 75 boost or more";
        body += " Time in the 75–100 range totaled " + formatDuration(bands[3]) + ".";
      }
    } else if (practice) {
      title = "Review low-boost rotations";
      body += " Find a return to defense below 25 boost and check which small pads were on your route.";
    } else if (enough && low >= 25) title = "Time spent low on boost";
    cards.push({tag:"Boost management", title, body, practice});
  }
  if (style?.contactHeightSamples > 0 && Number.isFinite(style.highContactPercent)) {
    const samples = style.contactHeightSamples;
    const hits = countFromShare(style.highContactCount,style.highContactPercent,samples);
    const high = hits.exact ? hits.count * 100 / samples : style.highContactPercent;
    const measured = plural(samples,"measured contact");
    let body = player.name + " made " + (hits.exact ? number(hits.count,0) + " of " + measured : "about " + pct(high) + " of " + measured) +
      " at least " + highContactHeight + " above the field.";
    if (hits.exact && hits.count === 0) body = player.name + "’s " + measured + (samples === 1 ? " was" : " were all") + " below " + highContactHeight + ".";
    let title = "Contact height in this sample";
    if (samples >= 12) {
      if (high <= 20) title = "Mostly lower touches";
      else if (high >= 60) title = "Mostly higher touches";
      else title = "A mix of contact heights";
      const example = high >= 60 ? "higher" : "lower";
      body += " Watch a " + example + " touch and see who reached the ball next.";
    }
    cards.push({tag:"Ball contact", title, body, practice:false});
  }
  return cards;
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

export function monthlyComparison(players, generatedAt, metric) {
  let total = 0, games = 0;
  for (const player of players) {
    for (const month of monthlySeries(player, generatedAt, metric)) {
      if (month.value === null) continue;
      total += month.value * month.count;
      games += month.count;
    }
  }
  return ratio(total, games);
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
    if (own.samples < min || peer.samples < min) return null;
    const gap = peer.value > 0 ? (own.value - peer.value) / peer.value : own.value > 0 ? Infinity : 0;
    return { ...option, own, peer, gap };
  }).filter(Boolean).sort((a,b) => b.gap - a.gap);
  return { compared: eligible.length, strength: eligible.find(row => row.gap >= .1),
    practice: [...eligible].reverse().find(row => row.gap <= -.1) };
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
  if (!Number.isFinite(style?.lowBoostPercent) || !(style.boostSamples > 0) ||
      (target !== undefined && !Number.isFinite(target))) return null;
  const own = countFromShare(style.lowBoostSeconds,style.lowBoostPercent,style.boostSamples);
  const baseline = own.exact ? own.count : style.boostSamples * style.lowBoostPercent / 100;
  const projected = target === undefined ? baseline : style.boostSamples * Math.min(100,Math.max(0,target)) / 100;
  return {baseline,projected};
}
