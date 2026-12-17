import { counters, styleMetrics, measurement, styleReading, carStateReading, onFieldHabits, number, pct, plural,
  recentGames, monthlySeries, monthlyComparison, focusAreas, finishingProjection, boostProjection } from "./analytics-math.mjs";
import { readSnapshot } from "./analytics-pages.mjs";
import { formatDuration } from "./analytics-units.mjs";
import { boostBandChart, fieldView } from "./analytics-field.mjs";
import { teamView } from "./analytics-teams.mjs";
import { seriesView } from "./analytics-series.mjs";
import { renderPlayerContext } from "./analytics-series-context.mjs";
import { coachView } from "./analytics-coach.mjs";
import { walkthroughView } from "./walkthrough.mjs";
import { trainingView } from "./analytics-training.mjs";
import { loadWalkthroughPage, loadWalkthroughMatch } from "./walkthrough-transport.mjs";

const $ = id => document.getElementById(id);
const date = (value, options = {month:"short",day:"numeric",year:"numeric"}) => new Date(value).toLocaleDateString(undefined,{...options,timeZone:"UTC"});
const node = (tag, text, css) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (css) el.className = css;
  return el;
};
const option = (value, name) => new Option(name,value);
const renderField = fieldView();
const renderTeams = teamView();
const renderSeries = seriesView();
const renderCoach = coachView();
const walkthrough = walkthroughView({loadPage:loadWalkthroughPage,loadMatch:loadWalkthroughMatch});
const training = trainingView({card,watch:example=>{showView("walkthrough");walkthrough.showPro(example);}});
let snapshot, viewer, selectedView = "overview", chart, loadSequence = 0, retryTimer;
let duplicateNames = new Set(), rosterLimit = 10;
const requestOptions = {credentials:"same-origin",cache:"no-store",redirect:"error"};
const scopeKey = "norm.analytics.guild";
let guild;
try { guild = sessionStorage.getItem(scopeKey); } catch { /* Storage may be disabled. */ }

function gate(title, message, retry = false, guide = false) {
  walkthrough.hide();training.hide();
  $("dashboard").hidden = true;
  $("gate").hidden = false;
  $("gate-title").textContent = title;
  $("gate-message").textContent = message;
  $("retry").hidden = !retry;
  $("guide").hidden = !guide;
}
function signIn() {
  snapshot = null;
  document.title = "Player analytics · Norm Companion";
  $("guild-name").textContent = "Server stats";
  $("server-meta").textContent = "Explore player form, compare play styles and plan your next practice session.";
  gate("Open your server’s analytics","Run /rl analytics in your Discord server and open Norm’s link, or choose Open server analytics in your paired companion.",false,true);
}
async function request(path, options = {}) {
  return fetch("/v2/analytics/" + path,{...requestOptions, ...options, signal:AbortSignal.timeout(20000)});
}
async function load(ticket, refresh = false) {
  clearTimeout(retryTimer);
  const sequence = ++loadSequence;
  gate("Opening your server","Checking your analytics session…");
  try {
    if (ticket) {
      const response = await request("session",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({ticket})});
      if (sequence !== loadSequence) return;
      if ([400,401,403,404,410].includes(response.status)) return signIn();
      if (!response.ok) throw new Error("link");
      const session = await response.json();
      if (sequence !== loadSequence) return;
      guild = session.guild;
      try { sessionStorage.setItem(scopeKey,guild); } catch { /* Keep this session in memory. */ }
    }
    async function poll(attempt, restarts = 0) {
      try {
        if (sequence !== loadSequence) return;
        const headers = guild ? {"X-Analytics-Guild":guild} : {};
        if (refresh && attempt === 0 && restarts === 0) headers["X-Analytics-Refresh"] = "1";
        const response = await request("data", {headers});
        if (sequence !== loadSequence) return;
        if (response.status === 401 || response.status === 403) return signIn();
        if (response.status === 202) {
          if (attempt >= 18) return gate("Still waiting for Norm","The bot is preparing your server’s recordings. Try again when Norm is online.",true);
          gate("Preparing your analytics","Norm is gathering the server’s scoreboards and telemetry. This page will update automatically.");
          const delay = Math.max(3,Math.min(20,Number(response.headers.get("Retry-After")) || 6));
          retryTimer = setTimeout(() => poll(attempt + 1,restarts),delay * 1000);
          return;
        }
        if (!response.ok) throw new Error("load");
        const first = await response.json();
        if (guild && first.snapshot?.guild?.id !== guild) throw new Error("scope");
        const payload = await readSnapshot(first, async (part, parts, requestId) => {
          if (sequence !== loadSequence) throw new Error("superseded");
          gate("Loading your server","Loading player profiles · page " + (part + 1) + " of " + parts + ".");
          const next = await request("data",{headers:{"X-Analytics-Guild":first.snapshot.guild.id,
            "X-Analytics-Part":String(part),"X-Analytics-Request":requestId}});
          if (!next.ok || next.status === 202) throw Object.assign(new Error("page unavailable"),{status:next.status});
          return next.json();
        });
        if (sequence !== loadSequence) return;
        if (payload.snapshot?.version !== 1 || !Array.isArray(payload.snapshot.players)) throw new Error("format");
        if (guild && payload.snapshot.guild.id !== guild) throw new Error("scope");
        guild = payload.snapshot.guild.id;
        try { sessionStorage.setItem(scopeKey,guild); } catch { /* Keep this session in memory. */ }
        show(payload.snapshot,payload.viewer);
      } catch (error) {
        if (sequence !== loadSequence) return;
        if (error.status === 401 || error.status === 403) return signIn();
        if ((error.status === 409 || error.status === 202) && restarts < 2) return poll(0,restarts + 1);
        gate("Analytics unavailable","Norm could not load this server’s stats. Check that Rocket League stats are enabled and try again.",true);
      }
    }
    await poll(0);
  } catch {
    if (sequence === loadSequence) gate("Couldn’t open this link","Open a fresh analytics link from Discord or your paired companion.",false,true);
  }
}

function show(data, user) {
  const sameGuild = snapshot?.guild.id === data.guild.id;
  const sameSnapshot = sameGuild && snapshot.generatedAt === data.generatedAt;
  const previous = sameGuild ? $("player").value : null;
  snapshot = data;
  viewer = user;
  duplicateNames = new Set();
  const names = new Set();
  for (const p of data.players) {
    if (names.has(p.name)) duplicateNames.add(p.name);
    names.add(p.name);
  }
  $("guild-name").textContent = data.guild.name || "Discord server";
  const recorded = data.players.reduce((sum,player) => sum + player.windows.all.totals.games,0);
  $("server-meta").textContent = plural(data.playerCount,"linked player") + " · " + plural(recorded,"individual game record") +
    (data.playerCount > data.players.length ? " in the profiles shown" : "");
  if (!data.players.length) return gate("No players to explore yet","Link a companion with /rl verify in this server and sync a game. Player profiles appear here as Norm receives data.",true,true);
  const sorted = [...data.players].sort((a,b) => a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
  $("player").replaceChildren(...sorted.map(p => option(p.id, label(p) + (p.id === viewer ? " (you)" : ""))));
  $("player").value = sorted.find(p => p.id === previous)?.id ?? sorted.find(p => p.id === viewer)?.id ??
    sorted.find(p => p.windows.all.totals.games > 0)?.id ?? sorted[0].id;
  resetPeers(sameGuild ? $("peer").value : "");
  const notes = [];
  if (data.playerCount > data.players.length) notes.push("Showing " + data.players.length + " of " + data.playerCount + " linked players. The server comparison uses the players shown.");
  if (data.indexing) notes.push("Norm is still indexing historical recordings. The dashboard shows the scoreboards and telemetry processed so far.");
  $("scope-note").textContent = notes.join(" ");
  $("scope-note").hidden = !notes.length;
  $("updated").textContent = (sameSnapshot ? "Checked again. " : "") + "Snapshot from " +
    new Date(data.generatedAt).toLocaleString() + ". Refresh once a minute. Periods use UTC. Walkthroughs use Eastern time.";
  $("gate").hidden = true;
  $("dashboard").hidden = false;
  const walkTab = document.querySelector('[data-view="walkthrough"]');
  walkTab.hidden = data.walkthrough !== true;
  for (const link of document.querySelectorAll("[data-walkthrough-link]")) link.hidden = walkTab.hidden;
  showView(walkTab.hidden && selectedView === "walkthrough" ? "overview" : selectedView);
}
function label(player) {
  return duplicateNames.has(player.name)
    ? player.name + " · " + player.id : player.name;
}
function resetPeers(current = $("peer").value) {
  const peers = snapshot.players.filter(p => p.id !== $("player").value).sort((a,b) => a.name.localeCompare(b.name));
  $("peer").replaceChildren(option("","Server peers"),...peers.map(p => option(p.id,label(p))));
  if (peers.some(p => p.id === current)) $("peer").value = current;
}
function selection() {
  const player = snapshot.players.find(p => p.id === $("player").value);
  const chosen = snapshot.players.find(p => p.id === $("peer").value);
  return { player, peers:chosen ? [chosen] : snapshot.players.filter(p => p.id !== player.id),
    peerLabel:chosen ? label(chosen) : "Server peers", period:$("period").value };
}
function render(requested) {
  if (!snapshot) return;
  const state = selection();
  const {player,period} = state;
  const teams = selectedView === "teams";
  const series = selectedView === "series";
  const walking = selectedView === "walkthrough";
  const library = selectedView === "training";
  $("player").closest(".filters").hidden = walking || library;
  $("scope-note").hidden = library || !$("scope-note").textContent;
  if (!library) training.hide();
  if (walking) {
    $("profile-identity").hidden = true;
    $("selection-summary").textContent = "Match walkthrough for " + snapshot.guild.name + ".";
    const roster=snapshot.players.map(p=>({name:p.name,id:p.id,label:label(p)})).sort((a,b)=>a.label.localeCompare(b.label));
    walkthrough.open(snapshot.guild.id,snapshot.generatedAt,player?.name,roster,requested);
    document.title = "Match walkthrough" + " · " + snapshot.guild.name + " · Norm analytics";
    return;
  }
  walkthrough.hide();
  if (library) {
    $("profile-identity").hidden = true;
    $("selection-summary").textContent = "Replay training library.";
    training.open(snapshot,walkthrough.current(snapshot.guild.id,snapshot.generatedAt));
    document.title = "Training · Norm analytics";
    return;
  }
  $("player").closest("label").hidden = teams || series;
  $("peer").closest("label").hidden = teams || series || selectedView === "coaching" || selectedView === "scenarios";
  document.querySelector(".filters .review-link").hidden = teams || series || snapshot.walkthrough!==true;
  $("dashboard").classList.toggle("team-view", teams || series);
  if (series) {
    $("profile-identity").hidden = true;
    $("selection-summary").textContent = "Series Gameplay, " + $("period").selectedOptions[0].text + ".";
    renderSeries(snapshot, period, label);
    document.title = "Series Gameplay · " + snapshot.guild.name + " · Norm analytics";
    return;
  }
  if (teams) {
    $("profile-identity").hidden = true;
    $("selection-summary").textContent = "Team combinations, " + $("period").selectedOptions[0].text + ".";
    renderTeams(snapshot,period,label);
    document.title = "Team combinations · " + snapshot.guild.name + " · Norm analytics";
    return;
  }
  const identity = [];
  if (player.steamName && player.steamName !== player.name) identity.push(player.name + " · Steam profile " + player.steamName);
  if (!player.windows[period].totals.games) identity.push("No recorded scoreboards for " + player.name + " in this period.");
  $("profile-identity").textContent = identity.join(" · ");
  $("profile-identity").hidden = !identity.length;
  $("selection-summary").textContent = label(player) + ", " + $("period").selectedOptions[0].text + ", compared with " + state.peerLabel + ".";
  if (selectedView === "overview") overview(state);
  if (selectedView === "playstyle") playstyle(state);
  if (selectedView === "field") renderField(state);
  if (selectedView === "scenarios") scenarios(state);
  if (selectedView === "coaching") {
    $("selection-summary").textContent = "Replay review for " + label(player) + ", " + $("period").selectedOptions[0].text + ".";
    renderCoach(player, period, snapshot, label);
  }
  document.title = player.name + " · " + snapshot.guild.name + " · Norm analytics";
}
function showView(name,requested) {
  selectedView = name;
  for (const button of document.querySelectorAll("[data-view]")) {
    const selected = button.dataset.view === name;
    button.setAttribute("aria-pressed",String(selected));
    $(button.dataset.view).hidden = !selected;
  }
  render(requested);
}
function card(title,value,detail) {
  const item = node("div",undefined,"scorecard");
  item.append(node("p",title,"metric-label"),node("strong",value,"metric-number"),node("small",detail));
  return item;
}
function overview(state) {
  const {player,peers,peerLabel,period} = state;
  const {totals,shooting} = player.windows[period];
  const goals = measurement([player],period,"goals");
  const saves = measurement([player],period,"saves");
  const conversion = measurement([player],period,"conversion");
  $("scorecards").replaceChildren(
    card("Recorded games",number(totals.games),number(totals.finished) + " finished"),
    card("Goals / game",number(goals.value,2),plural(goals.samples,"reporting game")),
    card("Shot conversion",pct(conversion.value),shooting.games && shooting.goals <= shooting.shots ?
      number(shooting.goals) + " goals / " + plural(shooting.shots,"shot") : "No comparable goals and shots reported"),
    card("Saves / game",number(saves.value,2),plural(saves.samples,"reporting game"))
  );
  const totalsView = $("basis").value === "total";
  const rows = [comparisonRow(totalsView ? "Recorded totals" : "Per reporting game",label(player),peerLabel,true)];
  for (const [key,name] of Object.entries(counters)) {
    const format = value => number(totalsView && value.samples ? value.sum : value.value,2);
    rows.push(comparisonRow(name,format(measurement([player],period,key)),format(measurement(peers,period,key))));
  }
  rows.push(comparisonRow("Shot conversion",pct(conversion.value),pct(measurement(peers,period,"conversion").value)));
  $("comparison").replaceChildren(...rows);
  $("comparison-caption").textContent = (totalsView ? "Totals add the reported stats across games, including partial games. " :
    "Each rate uses games that reported that stat, including partial games. ") +
    (peers.length ? (peers.length === 1 ? "Comparing one other player." : "Server peers pool the other " + peers.length + " players’ reporting games.") : "A comparison appears when another player has synced.");
  renderTrend(state);
  const areas = focusAreas(player,peers,period);
  const notes = [];
  for (const [kind,area] of [["Strength",areas.strength],["Practice focus",areas.practice]]) {
    if (!area) continue;
    const fmt = area.key === "conversion" ? pct : value => number(value,2);
    const sample = area.key === "conversion" ? "shot" : "reporting game";
    const evidence = fmt(area.own.value) + " over " + plural(area.own.samples,sample) + " · " +
      peerLabel + " averaged " + fmt(area.peer.value) + " over " + plural(area.peer.samples,sample) + ". ";
    notes.push(insight(kind,area.label,evidence + (kind === "Practice focus" ? area.drill :
      ""),kind !== "Strength"));
  }
  if (!notes.length) {
    const enough = areas.compared > 0;
    notes.push(insight("Match review",enough ? "Look beyond the scoreboard" : "Build a comparison baseline",
      enough ? "No clear difference emerged on the reported scoring measures. Use Play style to check how often you move at supersonic speed, play on the wall or run low on boost." :
      "Scoring, assists and saves each need three games reporting that stat on each side. Shot conversion needs 12 comparable shots per side."));
  } else {
    notes.push(node("p","Position, game length and the chances you faced can affect these comparisons.","caption"));
  }
  $("insights").replaceChildren(...notes);
  renderRoster();
}
function renderRoster() {
  const period=$("period").value, metric=$("rank-metric").value, search=$("roster-search").value.trim().toLowerCase();
  const limit = metric === "conversion" ? 12 : 3;
  const ranked = snapshot.players.filter(p => !search || [p.id,p.name,p.steamName].some(name => name?.toLowerCase().includes(search)))
    .map(player => ({player,reading:measurement([player],period,metric)}))
    .sort((a,b) => {
      const left=a.reading.samples >= limit ? a.reading.value : -1;
      const right=b.reading.samples >= limit ? b.reading.value : -1;
      return right-left || a.player.name.localeCompare(b.player.name);
    });
  const entries = ranked.slice(0,rosterLimit).map(({player,reading}) => {
    const row=node("div",undefined,"rank-row"),open=node("button",label(player));
    open.type="button";open.addEventListener("click",() => {
      $("player").value=player.id;resetPeers();render();
      $("player").focus();$("player").scrollIntoView({block:"center"});
    });
    const shown = reading.samples >= limit ? (metric === "conversion" ? pct(reading.value) : number(reading.value,2)) : "—";
    row.append(open,node("strong",shown),node("span",plural(reading.samples,metric === "conversion" ? "shot" : "game")));
    return row;
  });
  $("roster-ranks").replaceChildren(...(entries.length ? entries : [node("p","No players match this search.","empty")]));
  $("more-players").hidden=ranked.length<=rosterLimit;
}
function comparisonRow(a,b,c,isHeading = false) {
  const row = node("div",undefined,"comparison-row" + (isHeading ? " column-head" : ""));
  row.append(node("span",a),node("span",b),node("span",c)); return row;
}
function insight(tag,title,body,practice = false) {
  const el = node("article",undefined,"insight" + (practice ? " practice" : ""));
  el.append(node("span",tag,"insight-tag"),node("h3",title),node("p",body)); return el;
}
function renderTrend({player,peers,peerLabel,period}) {
  const group = $("trend-group");
  group.disabled = period !== "all";
  if (period !== "all") group.value = "games";
  const months = group.value === "months";
  const metric = $("trend-metric").value;
  const recent = recentGames(player,period,snapshot.generatedAt);
  const series = months ? monthlySeries(player,snapshot.generatedAt,metric) :
    [...recent].reverse().map(game => ({at:game.at,value:game[metric],count:Number.isFinite(game[metric]) ? 1 : 0}));
  const field = counters[metric];
  $("trend-description").textContent = months ? field + " per game · Last 12 months (UTC)" :
    field + " per game · Up to 12 recent games";
  const reference = months ? monthlyComparison(peers,snapshot.generatedAt,metric) : measurement(peers,period,metric).value;
  $("trend-legend").replaceChildren(node("span",label(player) + (months ? " · monthly rate" : " · per game")));
  if (reference !== null) $("trend-legend").append(node("span",peerLabel + (months ? " · 12-month average " : " · period average ") + number(reference,2)));
  const any = series.some(row => Number.isFinite(row.value));
  $("chart-space").hidden = !any;
  $("chart-empty").hidden = any;
  $("chart-empty").textContent = "No " + field.toLowerCase() + " measurements in this chart window.";
  const rows = recent.map(game => {
    const tr = node("tr");
    const source = game.source === "replay" ? "Saved replay" : game.source === "both" ? "Live + replay" : "";
    const status = game.finished ? "Finished" : "Finish unknown";
    const coverage = [source,status].filter(Boolean);
    const replay = game.replay;
    if (replay?.blue && replay.orange) coverage.push(replay.blue + "v" + replay.orange + " observed");
    if (Number.isFinite(replay?.durationMs) && replay.durationMs >= 0)
      coverage.push(formatDuration(replay.durationMs / 1000) + " saved");
    tr.append(node("td",date(game.at)),node("td",coverage.join(" · ")));
    for (const key of Object.keys(counters)) tr.append(node("td",number(game[key])));
    return tr;
  });
  $("games").replaceChildren(...rows);
  $("match-details").hidden = !rows.length;
  chart = {series,reference,months,field,active:-1};
  $("chart-inspect").textContent = "Select a bar or use the chart’s arrow keys for exact values.";
  $("chart-inspect").hidden = !any;
  if (any) drawChart();
}
function drawChart() {
  if (!chart || $("overview").hidden || $("dashboard").hidden || $("chart-space").hidden) return;
  const canvas = $("trend-chart");
  const {width,height} = canvas.getBoundingClientRect();
  if (width < 1 || height < 1) return;
  const dpr = Math.min(devicePixelRatio || 1,2);
  canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(dpr,dpr);
  const {series,months,reference,field,active} = chart;
  const left = width > 500 ? 44 : 33, right = width - 8, top = 16, bottom = height - 34;
  const max = Math.max(1, reference ?? 0, ...series.map(row => row.value ?? 0));
  const order = 10 ** Math.floor(Math.log10(max));
  const ceiling = Math.ceil(max / order) * order;
  const y = value => bottom - value / ceiling * (bottom - top);
  ctx.font = '11px Inter, sans-serif'; ctx.fillStyle = "#b1bdb2"; ctx.lineWidth=1;
  for (let i = 0; i <= 4; i++) {
    const mark = ceiling * i / 4, level=y(mark);
    ctx.strokeStyle="#354138"; ctx.beginPath();ctx.moveTo(left,level);ctx.lineTo(right,level);ctx.stroke();
    ctx.textAlign="right";ctx.fillText(number(mark,2),left-6,level+3);
  }
  const slot=(right-left)/series.length, bar=Math.min(48,slot*.62);
  const gradient=ctx.createLinearGradient(0,top,0,bottom);gradient.addColorStop(0,"#c8f363");gradient.addColorStop(1,"#769e4b");
  const skip = Math.max(1,Math.ceil(series.length / (width < 490 ? 4 : 8)));
  const description = [];
  series.forEach((row,i) => {
    const x=left+(i+.5)*slot, label=date(row.at,months ? {month:"short",year:"2-digit"} : {month:"short",day:"numeric"});
    if (Number.isFinite(row.value)) {
      ctx.fillStyle=gradient;ctx.fillRect(x-bar/2,Math.min(y(row.value),bottom-2),bar,Math.max(2,bottom-y(row.value)));
    } else {
      ctx.fillStyle="#89958b";ctx.textAlign="center";ctx.fillText("–",x,bottom-3);
    }
    if (i === active) {
      ctx.strokeStyle="#eff3eb";ctx.strokeRect(x-bar/2-2,top,bar+4,bottom-top);
    }
    if (i % skip === 0 || i === series.length-1 && (i % skip) > 1) {
      ctx.fillStyle="#b1bdb2";ctx.textAlign="center";ctx.fillText(label,Math.min(right-19,Math.max(left+10,x)),bottom+18);
    }
    description.push(label + " " + (Number.isFinite(row.value) ? number(row.value,2) : "unreported"));
  });
  if (reference !== null) {
    ctx.strokeStyle="#89cbd0";ctx.lineWidth=2;ctx.setLineDash([5,5]);ctx.beginPath();
    ctx.moveTo(left,y(reference));ctx.lineTo(right,y(reference));ctx.stroke();
  }
  canvas.setAttribute("aria-label",field + (months ? " per reporting game by month. " : " by recent game. ") + description.join("; "));
}

function inspectPoint(index) {
  if (!chart?.series.length) return;
  chart.active = Math.max(0,Math.min(chart.series.length - 1,index));
  const row = chart.series[chart.active];
  $("chart-inspect").textContent = date(row.at,chart.months ? {month:"long",year:"numeric"} : undefined) + " · " +
    (Number.isFinite(row.value) ? number(row.value,2) + " " + chart.field.toLowerCase() +
      (chart.months ? " per game across " + plural(row.count,"reporting game") : "") : "No reported value");
  drawChart();
}

function carStateText({active, known, observed, exact}) {
  if (!known) return "—";
  const prefix = exact ? "" : "≈";
  if (known === observed) return prefix + pct(active * 100 / known);
  return prefix + formatDuration(active);
}

const mechanicLabels = {
  AirDribble:"Air dribbles", DoubleTouch:"Double touches", FlipReset:"Flip resets", Flick:"Flicks",
  Wavedash:"Wavedashes", HalfFlip:"Half flips", SpeedFlip:"Speed flips", Whiff:"Likely whiffs", OwnGoal:"Possible own goals"
};

function mechanicsComparison({player,peers,peerLabel,period}) {
  const reading = (players,key) => {
    let count = 0, games = 0;
    for (const profile of players) {
      const metric = profile.mechanics?.[period]?.[key];
      if (metric && Number.isSafeInteger(metric.count) && metric.count >= 0 && Number.isSafeInteger(metric.games) && metric.games > 0) {
        count += metric.count;
        games += metric.games;
      }
    }
    return {count,games};
  };
  const cell = ({count,games}, pooled = false) => {
    const el = node("td");
    if (games) {
      const rate = count > 0 && count/games < .01 ? "<0.01" : number(count/games,2);
      el.append(node("strong",rate + " / game"),node("small",number(count,0) + " in " + plural(games,pooled ? "player-game" : "game")));
    } else { el.textContent = "—"; el.setAttribute("aria-label","No measured games"); }
    return el;
  };
  $("mechanics-player").textContent = label(player);
  $("mechanics-peer").textContent = peerLabel;
  let measured = false;
  const rows = Object.entries(mechanicLabels).map(([key,title]) => {
    const own = reading([player],key), peer = reading(peers,key);
    if (own.games || peer.games) measured = true;
    const row = node("tr"), name = node("th",title);
    name.scope = "row";
    row.append(name,cell(own),cell(peer,peers.length > 1));
    return row;
  });
  $("mechanics-results").replaceChildren(...rows);
  $("mechanics-table").hidden = !measured;
  $("mechanics-coverage").textContent = measured ?
    "Estimated from saved replay frames. Each rate uses only games with enough data for that mechanic. A dash means no measured games." :
    "No replay mechanics were measured for these players in this period. Sync a saved replay with the updated companion to see counts for moves and missed attempts.";
}

function playstyle({player,peers,peerLabel,period}) {
  renderPlayerContext(player, peers, peerLabel, period);
  mechanicsComparison({player,peers,peerLabel,period});
  boostBandChart({player,peers,peerLabel,period});
  const style = player.styles?.[period];
  const covered = style?.observedSeconds ?? 0;
  const stamp = style?.from && style?.to ? " · " + date(style.from) + " – " + date(style.to) : "";
  $("style-coverage").textContent = covered ? formatDuration(covered) + " of live-feed play across " + plural(style.recordings,"recording segment") + stamp +
    ". For car states with gaps, cards show the recorded time active. Saved replay paths appear in Field map." :
    "No live car samples for this player in the selected period. Saved replays can still contribute mechanics, scoreboards and field maps.";
  $("style-metrics").replaceChildren(...styleMetrics.map(spec => {
    const item = node("section",undefined,"style-card");
    item.append(node("h3",spec.title,"metric-label"));
    if (spec.flag) {
      const own = carStateReading([player],period,spec), other = carStateReading(peers,period,spec);
      const peerShare = other.known && other.known < other.observed ?
        "seen in " + pct(other.active*100/other.observed) + " of " + formatDuration(other.observed) : carStateText(other);
      const coverage = (own.known && own.observed > own.known ? "Seen in " + pct(own.active*100/own.observed) + " of " : "") +
        formatDuration(own.observed) + " observed" + (own.observed > own.known ? " · " + formatDuration(own.observed-own.known) + " unreported" : "");
      item.append(node("strong",carStateText(own),"metric-number"),node("small",peerLabel + " · " + peerShare),
        node("small",coverage));
    } else {
      const own = styleReading([player],period,spec), other = styleReading(peers,period,spec);
      const count = spec.source.startsWith("contact") ? plural(own.samples,"measured contact") :
        formatDuration(own.samples) + " measured" + (covered > own.samples ? " · " + formatDuration(covered-own.samples) + " unreported" : "");
      item.append(node("strong",spec.format(own.value),"metric-number"),node("small",peerLabel + " · " + spec.format(other.value)),
        node("small",count + " for " + player.name));
    }
    return item;
  }));
  const habits = onFieldHabits({player,peers,peerLabel,period}).map(card => insight(card.tag,card.title,card.body,card.practice));
  if (!habits.length) habits.push(node("p","No boost readings or measured touch heights for this player in this period.","empty"));
  $("habits").replaceChildren(...habits);
  const counts = {...style?.events};
  const pickups = style?.field?.boostPickups;
  if (Number.isSafeInteger(pickups?.observed) && pickups.observed >= 0) counts.BoostPickup = pickups.observed;
  const events = Object.entries(counts).filter(([name,count]) => Number.isFinite(count) &&
    (count > 0 || (name === "BoostPickup" && pickups?.replayGames > 0 && count === 0)))
    .sort(([nameA,countA],[nameB,countB]) => countB-countA || nameA.localeCompare(nameB));
  if (!events.length) {
    $("events").replaceChildren(node("p","No player events were recorded in this period.","empty"));
  } else {
    const list = node("ul",undefined,"event-list");
    for (const [name,count] of events) {
      const term = name.replace(/([a-z0-9])([A-Z])/g,"$1 $2");
      const item=node("li",term);item.append(node("strong",number(count)));list.append(item);
    }
    $("events").replaceChildren(list);
  }
}

function slider(id,title,min,max,step,value,format) {
  const label = node("label",title,"slider"); label.htmlFor=id;
  const output = node("output",format(value));output.setAttribute("for",id);
  const control = document.createElement("input");
  control.type="range";control.id=id;control.min=min;control.max=max;control.step=step;control.value=value;
  control.addEventListener("input",() => { output.value=format(Number(control.value)); });
  label.append(output,control);return label;
}
function projection(label,value,detail,baseline) {
  const result=$("scenario-result"), numbers=node("div",undefined,"projection-numbers");
  numbers.append(node("strong",value));
  result.replaceChildren(node("span",label,"projection-label"),numbers,node("p",detail),node("p",baseline,"subtext"));
}
function scenarios({player,period}) {
  const shooting=player.windows[period].shooting, style=player.styles?.[period], finishing=$("scenario").value==="finishing";
  const boost = boostProjection(style);
  const available=finishing ? finishingProjection(shooting,0,0,1) !== null : boost !== null;
  $("scenario-work").hidden=!available;
  $("scenario-missing").hidden=available;
  if (!available) {
    $("scenario-inputs").replaceChildren();$("scenario-result").replaceChildren();
    $("scenario-missing").textContent=finishing ?
      "This scenario needs games with both goals and shots, at least one reported shot, and a conversion rate between 0% and 100%. Try another player or time range." :
      "Choose a player and period with recorded boost samples to model low-boost time.";
    return;
  }
  const inputs=$("scenario-inputs");
  const change=value => (value>0 ? "+" : "")+number(value,2);
  let update;
  if (finishing) {
    inputs.replaceChildren(
      slider("extra-shots","Change in shots per game",-2,5,.25,1,change),
      slider("accuracy","Conversion change",-25,25,1,5,value => change(value)+" pp"),
      slider("game-count","Games to model",1,30,1,5,value => number(value)));
    update=() => {
      const games=Number($("game-count").value);
      const result=finishingProjection(shooting,Number($("extra-shots").value),Number($("accuracy").value),games);
      const difference=result.projected-result.baseline;
      projection("Expected goals over "+plural(games,"game"),number(result.projected,2),
        number(result.shots,2)+" shots per game × "+pct(result.conversion*100)+" conversion × "+games+
        " games. The observed baseline gives "+number(result.baseline,2)+" goals ("+change(difference)+" projected change).",
        "Baseline uses "+plural(shooting.games,"game")+" with comparable goal and shot counts. Chance quality and match conditions are held constant.");
    };
  } else {
    const observed = boost.baseline * 100 / style.boostSamples;
    inputs.replaceChildren(slider("target-boost","Target time below 25 boost",0,100,"any",observed,pct));
    update=() => {
      const target=Number($("target-boost").value), result=boostProjection(style,target);
      projection("Projected low-boost time",formatDuration(result.projected),
        "Over the same "+formatDuration(style.boostSamples)+" with reported boost, the observed "+pct(observed)+
        " corresponds to about "+formatDuration(result.baseline)+". Your target is "+pct(target)+".",
        "Move the slider to explore how a different share would change the time spent below 25 boost.");
    };
  }
  for (const input of inputs.querySelectorAll("input")) input.addEventListener("input",update);
  update();
}

for (const key of ["goals","shots","assists","saves"]) $("trend-metric").append(option(key,counters[key]));
$("player").addEventListener("change",() => {resetPeers();render();});
for (const id of ["peer","period","scenario","trend-group","trend-metric","basis"]) $(id).addEventListener("change",render);
for (const id of ["roster-search","rank-metric"]) $(id).addEventListener(id === "roster-search" ? "input" : "change",() => {rosterLimit=10;renderRoster();});
$("more-players").addEventListener("click",() => {rosterLimit+=20;renderRoster();});
$("trend-chart").addEventListener("keydown",event => {
  if (!["ArrowLeft","ArrowRight","Home","End"].includes(event.key)) return;
  event.preventDefault();
  inspectPoint(event.key === "Home" ? 0 : event.key === "End" ? chart.series.length - 1 :
    chart.active + (event.key === "ArrowLeft" ? -1 : 1));
});
$("trend-chart").addEventListener("pointerdown",event => {
  const rect=event.currentTarget.getBoundingClientRect(), left=rect.width>500 ? 44 : 33;
  inspectPoint(Math.floor((event.clientX-rect.left-left)/(rect.width-8-left)*chart.series.length));
});
for (const button of document.querySelectorAll("[data-view]")) button.addEventListener("click",() => showView(button.dataset.view));
for (const link of document.querySelectorAll("[data-walkthrough-link]")) link.addEventListener("click",() => {
  showView("walkthrough",link.dataset.walkthroughLink==="player" ? {playerId:$("player").value} : undefined);
  $("walk-match").closest("section").scrollIntoView({block:"start"});
});
$("open-match-context").addEventListener("click",() => {
  showView("playstyle");
  $("match-context-heading").focus();
  $("match-context-heading").scrollIntoView({block:"center"});
});
for (const id of ["context-all-time","replay-all-time"]) $(id).addEventListener("click",() => {
  $("period").value="all";
  render();
  $(id === "context-all-time" ? "match-context-heading" : "teammate-replay").focus();
});
$("retry").addEventListener("click",() => load());
$("refresh").addEventListener("click",() => load(undefined,true));
new ResizeObserver(drawChart).observe($("chart-space"));
// A one-time ticket is exchanged only in the request body. Remove it before any navigation or retry.
function takeTicket() {
  const fragment=location.hash.slice(1);
  if (!/^[A-Za-z0-9_-]{43}$/.test(fragment)) return null;
  history.replaceState(null,"",location.pathname + location.search);
  return fragment;
}
window.addEventListener("hashchange",() => {
  const ticket=takeTicket();
  if (ticket) load(ticket);
});
window.addEventListener("pagehide",() => {walkthrough.hide();clearTimeout(retryTimer);++loadSequence;});
window.addEventListener("pageshow",event => {if (event.persisted) load();});
load(takeTicket());
