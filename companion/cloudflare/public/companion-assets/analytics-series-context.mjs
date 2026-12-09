import { pct } from "./analytics-math.mjs";
import { formatDistance, formatDuration } from "./analytics-units.mjs";

export function summarizeContext(games, slot) {
  const records = games.map(game => game.players.find(player => player.slot === slot)?.context).filter(Boolean);
  return summarizeReadings(records);
}

export function summarizeReadings(records) {
  function mean(valueKey, secondsKey) {
    let sum = 0, seconds = 0;
    for (const record of records) {
      const value = record[valueKey], count = record[secondsKey];
      if (Number.isFinite(value) && value >= 0 && Number.isFinite(count) && count > 0) {
        sum += value * count;
        seconds += count;
      }
    }
    return {meters:seconds ? sum / seconds : null, seconds};
  }
  let rotationSeconds = 0, deepest = 0, forward = 0;
  for (const {rotationSeconds:seconds, lastBackSeconds, furthestForwardSeconds} of records) {
    if (Number.isFinite(seconds) && seconds > 0 && Number.isFinite(lastBackSeconds) && lastBackSeconds >= 0 &&
        Number.isFinite(furthestForwardSeconds) && furthestForwardSeconds >= 0 && lastBackSeconds + furthestForwardSeconds <= seconds) {
      rotationSeconds += seconds;
      deepest += lastBackSeconds;
      forward += furthestForwardSeconds;
    }
  }
  return {teammates:mean("averageTeammateDistanceM","teammateSpacingSeconds"),
    opponent:mean("averageNearestOpponentM","opponentDistanceSeconds"), rotationSeconds, deepest, forward,
    ball:mean("averageBallDistanceM","ballDistanceSeconds"),
    teammateBall:mean("averageNearestTeammateBallM","teammateBallDistanceSeconds"),
    opponentBall:mean("averageNearestOpponentBallM","opponentBallDistanceSeconds")};
}

function element(tag, text) {
  const item = document.createElement(tag);
  item.textContent = text;
  return item;
}

function addCard(host, title, detail, data) {
  const metrics = [["Average teammate spacing",data.teammates],["Distance to nearest opponent",data.opponent],
    ["Distance to ball",data.ball],["Closest teammate to ball",data.teammateBall],["Closest opponent to ball",data.opponentBall]];
  if (!metrics.some(([,reading]) => reading.seconds) && !data.rotationSeconds) return;
  const card = document.createElement("article");
  const header = document.createElement("header");
  header.append(element("h3",title),element("small",detail));
  card.append(header);

  const distances = document.createElement("dl");
  for (const [label,reading] of metrics) {
    if (!reading.seconds) continue;
    const field = document.createElement("div");
    field.append(element("dt",label),element("dd",formatDistance(reading.meters * 100)));
    field.lastElementChild.append(element("small",formatDuration(reading.seconds)+" observed"));
    distances.append(field);
  }
  if (distances.childElementCount) card.append(distances);
  if (data.rotationSeconds) {
    const rotation = document.createElement("div");
    rotation.className = "series-rotation";
    for (const [label,seconds] of [["Deepest back",data.deepest],["Furthest forward",data.forward]]) {
      const row = document.createElement("div"), bar = document.createElement("progress");
      bar.max = data.rotationSeconds;
      bar.value = seconds;
      bar.setAttribute("aria-hidden","true");
      row.append(element("span",label),bar,element("strong",pct(100*seconds/data.rotationSeconds)));
      rotation.append(row);
    }
    rotation.append(element("small",formatDuration(data.rotationSeconds)+" with the whole team located"));
    card.append(rotation);
  }
  host.append(card);
}

const method = "Distances are averages measured across the pitch. Comparisons use seconds when the whole side being measured was located. Deepest back and furthest forward count time strictly behind or ahead of every teammate along the length of the pitch.";

export function renderSeriesContext(series, games, name) {
  const host = document.getElementById("series-context");
  host.replaceChildren();
  for (const member of series.roster) {
    const side = member.slot < series.teamSize ? "Blue" : "Orange";
    addCard(host,name(member.id),side+" team",summarizeContext(games, member.slot));
  }
  document.getElementById("series-context-panel").hidden = !host.childElementCount;
  document.getElementById("series-context-note").textContent = method;
}

export function renderPlayerContext(player, peers, peerLabel, period) {
  const host = document.getElementById("match-context");
  host.replaceChildren();
  let playerCovered = false;
  for (const [title,players] of [[player.name,[player]],[peerLabel,peers]]) {
    const records = players.map(p => p.context?.[period]).filter(Boolean);
    const games = records.reduce((sum,r) => sum+r.games,0);
    const detail = games + (players.length > 1 ? " player-game records" : games === 1 ? " game" : " games");
    addCard(host,title,detail,summarizeReadings(records));
    if (players[0] === player) playerCovered = host.childElementCount > 0;
  }
  const note = playerCovered ? method : player.name + " has no positioning samples in this period. " + method;
  const hasOlder = !playerCovered && period !== "all" && player.context?.all?.games > 0;
  document.getElementById("context-all-time").hidden = !hasOlder;
  document.getElementById("match-context-note").textContent = hasOlder ?
    player.name + " has positioning data from older matches. " + method : host.childElementCount ? note :
    "No positioning samples for this selection yet. In the paired companion, open More options → Saved replays and enable Include other cars in match analysis.";
}
