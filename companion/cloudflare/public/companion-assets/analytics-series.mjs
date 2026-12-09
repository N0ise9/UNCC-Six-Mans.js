import { number, pct, plural, recentGames } from "./analytics-math.mjs";
import { formatDuration, formatSpeedKmh } from "./analytics-units.mjs";
import { renderSeriesContext } from "./analytics-series-context.mjs";

const $ = id => document.getElementById(id);
const node = (tag, text) => {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
};
const stamp = at => new Date(at).toLocaleString(undefined, {
  month:"short", day:"numeric", year:"numeric", hour:"numeric", minute:"2-digit", timeZone:"UTC"
}) + " UTC";
const ratio = (value, total) => total > 0 ? pct(100 * value / total) : "—";
const stats = ["Score", "Goals", "Shots", "Assists", "Saves", "Touches", "Demos"];
const mechanics = [
  ["boostPickups","Boost pickups"],["AirDribble","Air dribbles"],["DoubleTouch","Double touches"],["Flick","Flicks"],
  ["Wavedash","Wavedashes"],["HalfFlip","Half flips"],["SpeedFlip","Speed flips"],["FlipReset","Flip resets"],
  ["Whiff","Likely whiffs"],["OwnGoal","Possible own goals"]
];

function table(headers, rows) {
  const scroll = document.createElement("div"), grid = document.createElement("table");
  scroll.className = "table-scroll";
  const head = grid.createTHead().insertRow();
  for (const text of headers) {
    const th = node("th", text);
    th.scope = "col";
    head.append(th);
  }
  const body = grid.createTBody();
  for (const cells of rows) {
    const tr = body.insertRow(), th = node("th", cells[0]);
    th.scope = "row";
    tr.append(th);
    for (const text of cells.slice(1)) tr.insertCell().textContent = text;
  }
  scroll.append(grid);
  return scroll;
}

// Retain the historical, player-linked reviews even on older bot snapshots.
export function seriesForPeriod(snapshot, period) {
  const found = new Map((snapshot.seriesGameplay ?? []).map(s => [s.id, {...s, at:s.opened, reviews:[]}]));
  for (const player of snapshot.players) {
    for (const entry of player.coachTeams?.series ?? []) {
      if (!entry.games?.length) continue;
      let series = found.get(entry.id);
      if (!series) {
        series = { id:entry.id, at:entry.games[0].at, historical:true, games:[], roster:[], reviews:[] };
        found.set(entry.id,series);
      }
      series.reviews.push({ id:player.id, games:entry.games });
      if (series.historical) {
        for (const game of entry.games) if (game.at < series.at) series.at = game.at;
      }
    }
  }
  return recentGames({recent:[...found.values()]}, period, snapshot.generatedAt)
    .sort((a,b) => Date.parse(b.at) - Date.parse(a.at) || b.id.localeCompare(a.id));
}

// A missing stat stays unknown. A partial total states the number of reporting player-games.
function formatTotal(total, count, expected) {
  if (!count) return "—";
  const printed = number(total,0);
  return count === expected ? printed : printed + " (" + count + "/" + expected + ")";
}
function totalCell(boards, key) {
  const readings = boards.map(b => b?.[key]).filter(Number.isFinite);
  return formatTotal(readings.reduce((a,b) => a + b,0),readings.length,boards.length);
}
const boardsFor = (games, slot) => games.map(game => game.players.find(p => p.slot === slot)?.scoreboard);
function teamCounter(games, teamSize, side, key) {
  let total=0, count=0;
  for (const g of games) {
    const team = g.teams?.[side===0 ? "blue" : "orange"];
    if (team) {
      total += team.totals[key] ?? 0;
      count += team.reported[key] ?? 0;
    } else {
      // Earlier snapshots carry individual linked scoreboards only.
      for (const p of g.players) if (Math.floor(p.slot/teamSize)===side && Number.isFinite(p.scoreboard?.[key])) {
        total += p.scoreboard[key]; count++;
      }
    }
  }
  return {total,count};
}
function teamCell(games, teamSize, side, key) {
  const {total,count}=teamCounter(games,teamSize,side,key);
  return formatTotal(total,count,games.length*teamSize);
}

function renderShotPressure(series) {
  const host = $("series-pressure");
  host.replaceChildren();
  for (const [i,g] of series.games.entries()) {
    const shots = [0,1].map(side=>teamCounter([g],series.teamSize,side,"Shots"));
    if (shots.some(s=>s.count!==series.teamSize)) continue;
    const [blue,orange] = shots.map(s=>s.total);
    const row = document.createElement("div"), bar = document.createElement("div");
    row.className = "series-pressure-row";
    bar.className = "series-pressure-bar";
    const share = blue+orange ? 100 * blue / (blue+orange) : 0;
    if (blue+orange) {
      for (const [value,color] of [[share,"blue"],[100-share,"orange"]]) {
        const segment = document.createElement("span");
        segment.className = color;
        segment.style.width = value+"%";
        bar.append(segment);
      }
    }
    bar.setAttribute("aria-hidden","true");
    row.append(node("strong","Game "+(i+1)),bar,node("span","Blue "+blue+" · Orange "+orange));
    host.append(row);
  }
  $("series-pressure-panel").hidden = !host.childElementCount;
}

function renderScores(series, games, name) {
  const host = $("series-scoreboards");
  host.replaceChildren();
  for (const [side, color] of ["Blue", "Orange"].entries()) {
    const slots = series.roster.filter(r => Math.floor(r.slot / series.teamSize) === side);
    const boardRows = slots.map(r => {
      const boards = boardsFor(games,r.slot);
      return [name(r.id), ...stats.map(k => totalCell(boards,k))];
    });
    boardRows.push(["Team total", ...stats.map(k => teamCell(games,series.teamSize,side,k))]);
    host.append(node("h3", color + " team"), table(["Player", ...stats], boardRows));
  }
}

const sum = (items,key) => items.reduce((total,m) => total + (m[key] ?? 0),0);
function weighted(metrics, key, weight) {
  const reporting = metrics.filter(m => Number.isFinite(m[key]) && m[weight] > 0);
  const count = sum(reporting,weight);
  return count ? reporting.reduce((n,m) => n + m[key]*m[weight],0) / count : null;
}
function renderPositions(series, games, name) {
  const rows = [];
  for (const r of series.roster) {
    const metrics = games.map(g => g.players.find(p => p.slot === r.slot)?.movement).filter(Boolean);
    const positions = sum(metrics,"positionSeconds"), boosts = sum(metrics,"boostSeconds"), speeds = sum(metrics,"speedSeconds");
    if (!positions && !boosts && !speeds) continue;
    rows.push([name(r.id), r.slot < series.teamSize ? "Blue" : "Orange",
      ratio(sum(metrics,"aheadSeconds"),positions), positions ? formatDuration(positions) : "—",
      formatSpeedKmh(weighted(metrics,"averageSpeedKmh","speedSeconds")), speeds ? formatDuration(speeds) : "—",
      number(weighted(metrics,"averageBoost","boostSeconds")), boosts ? formatDuration(boosts) : "—"]);
  }
  $("series-position-panel").hidden = !rows.length;
  $("series-position-note").textContent = "Ahead of ball is the share of measured time spent farther upfield than the ball. Each measure uses its best-covered recording per player and game.";
  $("series-positions").replaceChildren(table(["Player","Team","Ahead of ball","Position time","Average speed","Speed time","Average boost / 100","Boost time"],rows));
}

function renderMechanics(series, games, name) {
  const measured = mechanics.filter(([key]) => [0,1].some(side=>teamCounter(games,series.teamSize,side,key).count>0));
  $("series-mechanics-panel").hidden = !measured.length;
  if (!measured.length) return;
  const rows = series.roster.map(r => {
    const boards = boardsFor(games,r.slot);
    return [name(r.id),r.slot < series.teamSize ? "Blue" : "Orange",...measured.map(([key]) => totalCell(boards,key))];
  });
  for (const [side,color] of ["Blue","Orange"].entries()) {
    rows.push(["Team total",color,...measured.map(([key])=>teamCell(games,series.teamSize,side,key))]);
  }
  $("series-mechanics").replaceChildren(table(["Player","Team",...measured.map(([,heading])=>heading)],rows));
}

function renderTrend(series, name) {
  const rows = [];
  for (const r of series.roster) {
    const movement = series.games.map(g => g.players.find(p => p.slot === r.slot)?.movement);
    const first = movement[0], later = movement.slice(1).filter(m => m?.positionSeconds > 0);
    if (!first?.positionSeconds || !later.length) continue;
    const laterTime = sum(later,"positionSeconds"), ahead = sum(later,"aheadSeconds");
    const change = 100 * (ahead / laterTime - first.aheadSeconds / first.positionSeconds);
    rows.push([name(r.id),ratio(first.aheadSeconds,first.positionSeconds),ratio(ahead,laterTime),
      (change > 0 ? "+" : "") + number(change) + " pp",formatDuration(first.positionSeconds),formatDuration(laterTime)]);
  }
  $("series-trend-panel").hidden = !rows.length;
  $("series-trend").replaceChildren(table(["Player","First game","Later games","Change","First game observed","Later play observed"],rows));
}

function renderReviews(series, name) {
  const panel = $("series-history-panel"), host = $("series-history");
  panel.hidden = !series.reviews.length;
  host.replaceChildren();
  for (const member of series.reviews) {
    const games = [...member.games].sort((a,b) => a.game-b.game);
    host.append(node("h3",name(member.id)),table(["Game","Observed play","Ahead of ball","Median recovery","First kickoff shot by your team"],
      games.map(g => [g.game, formatDuration(g.seconds), ratio(g.aheadSeconds,g.seconds),
        Number.isFinite(g.medianRecoverySeconds) ? formatDuration(g.medianRecoverySeconds)+" ("+g.recoveryCount+")" : "—",
        ratio(g.nextKickoffShotsFor,g.kickoffs)])));
    const first = games.find(g => g.game === 1), later = games.filter(g => g.game > 1 && g.seconds > 0);
    if (first?.seconds > 0 && later.length) host.append(node("p","Ahead of ball changed from " +
      ratio(first.aheadSeconds,first.seconds) + " in Game 1 to " + ratio(sum(later,"aheadSeconds"),sum(later,"seconds")) +
      " across the later linked games."));
  }
}

export function seriesView() {
  const picker = $("series-select"), gamePicker = $("series-game");
  let draw, chooseGame, guild;
  picker.addEventListener("change", () => draw?.());
  gamePicker.addEventListener("change", () => chooseGame?.());
  return (snapshot,period,label) => {
    const sameGuild = guild === snapshot.guild.id;
    guild = snapshot.guild.id;
    const byId = new Map(snapshot.players.map(p => [p.id,label(p)]));
    const name = id => byId.get(id) ?? id;
    const options = seriesForPeriod(snapshot,period), previous = sameGuild ? picker.value : "";
    picker.replaceChildren(...options.map(s => new Option(stamp(s.at) + (s.teamSize ? " · "+s.teamSize+"v"+s.teamSize : "") +
      " · " + (s.historical ? "Linked replays" : s.closed ? "Closed" : "Active") + " · " + s.id.slice(-6),s.id)));
    if (options.some(s => s.id === previous)) picker.value = previous;
    picker.disabled = !options.length;
    draw = () => {
      const series = options.find(s => s.id === picker.value);
      const detail = $("series-detail"), timeline = $("series-timeline"), status = $("series-status");
      timeline.replaceChildren();
      detail.hidden = !series;
      if (!series) {
        status.textContent = "No series in this time range. Once linked players enter a Norm series together, their recognized games will appear here as recordings sync.";
        return;
      }
      const games = series.games;
      if (series.historical) status.textContent = "Historical series with player-linked replays.";
      else {
        status.textContent = (series.closed ? "Closed " + stamp(series.closed) : "Active series") + " · " +
          plural(games.length,"recognized game") + ". Games are ordered by recorded start time. " +
          (snapshot.seriesCount === snapshot.seriesHistoryLimit ? "Showing the latest " + snapshot.seriesHistoryLimit + " series. " : "") +
          "Official results are reported in Discord.";
        if (games.length) timeline.append(table(["Recorded game","Started","Blue goals","Orange goals","Recording","Coverage"],
          games.map((g,i) => [i+1,stamp(g.started),number(g.scores?.blue,0),number(g.scores?.orange,0),
            g.live && g.replay ? "Live + replay" : g.replay ? "Replay" : "Live",
            g.complete ? "End observed" : "Partial"])));
        else if (!series.closed && series.roster.length < series.teamSize * 2)
          timeline.append(node("p",series.roster.length + " of " + series.teamSize * 2 +
            " rostered players have linked accounts. Eligible series replays can include the other cars in team totals and positioning."));
        else timeline.append(node("p",series.closed ? "No matching game has synced for this series." :
          "Waiting for a companion to sync a game with this series roster."));
      }
      const previousGame = gamePicker.value;
      gamePicker.replaceChildren(new Option("Whole series",""),...games.map((g,i) => new Option("Recorded game "+(i+1),g.key)));
      if (games.some(g => g.key === previousGame)) gamePicker.value = previousGame;
      gamePicker.closest("section").hidden = series.historical;
      gamePicker.disabled = !games.length;
      chooseGame = () => {
        const selected = gamePicker.value ? games.filter(g => g.key === gamePicker.value) : games;
        const hasGuests=selected.some(g => g.teams?.blue.anonymousPlayers || g.teams?.orange.anonymousPlayers);
        $("series-coverage").textContent = selected.length ?
          "Totals cover " + plural(selected.length,"recognized game") + ". Partial totals show reporting player-games in parentheses. A dash means the stat was unavailable." :
          "Player stats appear when a matching recording arrives.";
        if (hasGuests) $("series-coverage").textContent += " Team totals and linked players’ positioning include anonymous replay contributions.";
        renderScores(series,selected,name);
        renderPositions(series,selected,name);
        renderMechanics(series,selected,name);
        renderSeriesContext(series,selected,name);
      };
      chooseGame();
      renderShotPressure(series);
      renderTrend(series,name);
      renderReviews(series,name);
    };
    draw();
  };
}
