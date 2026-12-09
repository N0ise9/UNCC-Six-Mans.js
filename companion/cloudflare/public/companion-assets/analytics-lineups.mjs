const dimensions = [
  {label:"Scoring", key:"goals"},
  {label:"Setup", key:"assists"},
  {label:"Saves", key:"saves"},
];
const establishedGames = 3, poolLimit = 4096, searchBudget = 20000;
const rounded = value => Math.round(value * 10) / 10;
const compareIds = (a,b) => a < b ? -1 : a > b ? 1 : 0;

function profiles(players, period, minimumGames) {
  const roster = [], seen = new Set();
  for (const player of players) {
    const win = player?.windows?.[period], games = win?.totals?.games;
    if (typeof player?.id !== "string" || seen.has(player.id) || !Number.isSafeInteger(games) || games < minimumGames)
      continue;
    seen.add(player.id);
    const roles = dimensions.map(({key}) => {
      const n = win.reported?.[key], total = win.totals[key];
      if (!Number.isSafeInteger(n) || n < minimumGames || n > games || !Number.isSafeInteger(total) || total < 0)
        return null;
      return {reported:n, rate:total / n, value:0};
    });
    if (roles.filter(Boolean).length >= 2)
      roster.push({id:player.id, name:player.name || player.id, games, roles, strength:0,
        provisional:roles.filter(m=>m && m.reported >= establishedGames).length < 2});
  }
  roster.sort((a,b) => compareIds(a.id,b.id));
  for (let role = 0; role < dimensions.length; role++) {
    const measured = roster.map(p => p.roles[role]).filter(Boolean).sort((a,b) => a.rate - b.rate);
    for (let first = 0; first < measured.length;) {
      let end = first + 1;
      while (end < measured.length && measured[end].rate === measured[first].rate) end++;
      // Mid-rank makes equal rates equal. One- and two-game samples get a stronger neutral prior.
      const percentile = measured.length === 1 ? 50 : 50 * (first + end - 1) / (measured.length - 1);
      for (let i = first; i < end; i++) {
        const m = measured[i];
        const prior = 5 + 3.5 * Math.max(0,establishedGames - m.reported);
        m.value = 50 + (percentile - 50) * m.reported / (m.reported + prior);
      }
      first = end;
    }
  }
  for (const p of roster) {
    const known = p.roles.filter(Boolean);
    p.strength = known.reduce((sum,m) => sum + m.value,0) / known.length;
  }
  return roster;
}

// Three distinct responsibilities. A pair can share three jobs; larger teams must use three different players.
function assignments(size) {
  const result = [];
  for (let a = 0; a < size; a++) for (let b = 0; b < size; b++) for (let c = 0; c < size; c++) {
    if (new Set([a,b,c]).size === Math.min(size,3)) result.push([a,b,c]);
  }
  return result;
}

function fit(team, allowed) {
  const average = team.reduce((sum,p) => sum + p.strength,0) / team.length;
  let max = -1, assignment;
  for (const jobs of allowed) {
    const a = team[jobs[0]].roles[0]?.value, b = team[jobs[1]].roles[1]?.value, c = team[jobs[2]].roles[2]?.value;
    if (a === undefined || b === undefined || c === undefined) continue;
    const score = 0.45 * (a+b+c) / 3 + 0.30 * Math.min(a,b,c) + 0.25 * average;
    if (score > max) { max = score; assignment = jobs; }
  }
  return assignment && {score:max, assignment, team};
}

function combinations(n,k) {
  if (n < k) return 0;
  let result = 1;
  for (let i = 1; i <= k; i++) result = result * (n - i + 1) / i;
  return Math.round(result);
}

// Recover the r-th lexicographic group without enumerating all its predecessors on large servers.
function atRank(roster, k, rank) {
  const n = roster.length, team = [];
  let start = 0;
  for (let remaining = k; remaining; remaining--) {
    const span = combinations(n - start,remaining);
    let lo = start, hi = n - remaining;
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (span - combinations(n - mid,remaining) <= rank) lo = mid;
      else hi = mid - 1;
    }
    rank -= span - combinations(n - lo,remaining);
    team.push(roster[lo]);
    start = lo + 1;
  }
  return team;
}

function describe({team,assignment,score},precision) {
  const roles = dimensions.map(({key,label},i) => {
    const p = team[assignment[i]], m = p.roles[i];
    return {key,label,playerId:p.id,name:p.name,rate:rounded(m.rate),reported:m.reported,value:rounded(m.value)};
  });
  const ordered = [...roles].sort((a,b) => b.value - a.value);
  const [strong] = ordered, weak = ordered[2];
  const roleEvidence = r => r.name + " averaged " + r.rate + " " + (r.rate === 1 ? r.key.slice(0,-1) : r.key) +
    " per game across " + r.reported + (r.reported === 1 ? " game reporting " : " games reporting ") + r.key + ".";
  const reasons = [strong.value === weak.value
    ? "The three assigned roles have the same relative rating. " + roleEvidence(strong)
    : strong.label + " is the strongest measured role in this lineup. " + roleEvidence(strong)];
  if (strong.value !== weak.value)
    reasons.push(weak.label + " is the lowest-rated role in this lineup. " + roleEvidence(weak));
  if (team.length === 2) {
    const shared = team[assignment[0] === assignment[1] || assignment[0] === assignment[2] ? assignment[0] : assignment[1]];
    const jobs = roles.filter(r => r.playerId === shared.id).map(r => r.label.toLowerCase()).join(" and ");
    reasons.push(shared.name + " covers both " + jobs + " in the model.");
  } else if (team.length === 4) {
    const extra = team.find(p => !roles.some(r => r.playerId === p.id));
    const bestRole = dimensions.map(({key,label},i) => ({key,label,m:extra.roles[i]})).filter(r=>r.m)
      .sort((a,b)=>b.m.value-a.m.value)[0];
    reasons.push(extra.name + " adds depth in " + bestRole.label.toLowerCase() + ", their strongest measured role. " +
      roleEvidence({name:extra.name,key:bestRole.key,rate:rounded(bestRole.m.rate),reported:bestRole.m.reported}));
  }
  const provisional = team.filter(p=>p.provisional).length;
  const thin = roles.filter(r=>r.reported < establishedGames);
  if (thin.length) {
    reasons.push(thin.map(r=>r.label).join(" and ") + (thin.length === 1 ? " has" : " have") +
      " fewer than three reporting games for the assigned player. Those ratings are pulled closer to the roster midpoint.");
  }
  return {ids:team.map(p=>p.id),names:team.map(p=>p.name),score:Number(score.toFixed(precision)),roles,reasons,provisional,
    games:team.reduce((sum,p)=>sum+p.games,0),minGames:Math.min(...team.map(p=>p.games))};
}

// Input must be a single server snapshot. Period is the dashboard's UTC window, size is a proposed team size.
// Role ratings use the full eligible roster even when the caller restricts the selectable pool.
export function rankLineups(players, period, size, {ids,provisional=false} = {}) {
  const minimumGames = provisional ? 1 : establishedGames;
  const roster = profiles(players,period,minimumGames);
  const selected = ids == null ? undefined : new Set(ids);
  const pool = selected ? roster.filter(p => selected.has(p.id)) : roster;
  const validSize = [2,3,4].includes(size);
  const totalCombinations = validSize ? combinations(pool.length,size) : 0;
  const result = {best:[],worst:[],dimensions:dimensions.map(d=>d.label),eligible:roster.length,
    eligibleIds:roster.map(p=>p.id),totalPlayers:players.length,poolSize:pool.length,minimumGames,poolLimit,
    examined:0,ranked:0,totalCombinations,limited:totalCombinations > searchBudget,requiresPool:pool.length > poolLimit,
    tied:false,provisional,scorePrecision:1};
  if (!totalCombinations || result.requiresPool) return result;

  const allowed = assignments(size), best = [], worst = [];
  const count = Math.min(totalCombinations,searchBudget);
  // Equal-score ties follow stable IDs, including when input pages or filters arrive in a different order.
  const high = (a,b) => b.score - a.score || a.index - b.index;
  const low = (a,b) => a.score - b.score || b.index - a.index;
  for (let i = 0; i < count; i++) {
    const rank = count === totalCombinations ? i : Math.floor((totalCombinations - 1) * (i / (count - 1)));
    const match = fit(atRank(pool,size,rank),allowed);
    result.examined++;
    if (!match) continue;
    result.ranked++;
    match.index = rank;
    if (best.length < 3 || high(match,best[2]) < 0) { best.push(match); best.sort(high); best.splice(3); }
    if (worst.length < 3 || low(match,worst[2]) < 0) { worst.push(match); worst.sort(low); worst.splice(3); }
  }
  if (!result.ranked) return result;
  const spread = best[0].score - worst[0].score;
  result.tied = result.ranked > 1 && spread < 1e-9;
  // Rank on the full-precision measure, displaying an extra decimal when a narrow spread would otherwise disappear.
  if (!result.tied && spread > 0) {
    while (result.scorePrecision < 9 &&
      best[0].score.toFixed(result.scorePrecision) === worst[0].score.toFixed(result.scorePrecision)) result.scorePrecision++;
  }
  const card = match => describe(match,result.scorePrecision);
  result.best = best.slice(0,result.tied ? 3 : Math.ceil(result.ranked/2)).map(card);
  if (!result.tied) result.worst = worst.slice(0,Math.floor(result.ranked/2)).map(card);
  return result;
}
