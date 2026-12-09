import { rankLineups } from "./analytics-lineups.mjs";

const $ = id => document.getElementById(id);
const count = n => n.toLocaleString();
const plural = (n,word) => count(n) + " " + word + (n === 1 ? "" : "s");
function element(tag, text, className) {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = text;
  if (className) result.className = className;
  return result;
}

function lineupCard(team, labels) {
  const item = element("li"), header = element("div",undefined,"team-card-title");
  const names = team.ids.map((id,i) => labels.get(id) ?? team.names[i]);
  const score = element("span",String(team.score),"team-score");
  score.append(element("small"," / 100"));
  score.setAttribute("aria-label","Roster fit score " + team.score + " out of 100");
  header.append(element("h3",names.join(" + ")),score);
  item.append(header);
  const roles = element("div",undefined,"team-roles");
  for (const [i,id] of team.ids.entries()) {
    const assigned = team.roles.filter(role => role.playerId === id).map(role => role.label);
    const entry = element("span");
    entry.append(element("strong",names[i])," · ",assigned.length ? assigned.join(" + ") : "Team depth");
    roles.append(entry);
  }
  item.append(roles);
  for (const reason of team.reasons) item.append(element("p",reason,"team-reason"));
  item.append(element("p",plural(team.games,"individual game record") +
    " · Smallest player sample " + plural(team.minGames,"game") +
    (team.provisional ? " · " + plural(team.provisional,"provisional player") : ""),"team-sample"));
  return item;
}

export function teamView() {
  let snapshot, period, nameFor, allowed = new Set(), chosen = null, guild;
  const pool = $("pool-choices"), search = $("pool-search"), sizeSelect = $("team-size"), provisional = $("team-provisional");
  function searchPool() {
    const query = search.value.trim().toLowerCase();
    let visible = 0;
    for (const option of pool.children) {
      if (option.tagName !== "LABEL") continue;
      option.hidden = !option.dataset.search.includes(query);
      if (!option.hidden) visible++;
    }
    $("pool-no-match").hidden = visible > 0;
  }
  function createChoices() {
    const legend = element("legend","Players to include in the combinations","sr-only");
    const nodes = [legend];
    const sorted = [...snapshot.players].sort((a,b) => Number(allowed.has(b.id))-Number(allowed.has(a.id)) ||
      a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
    for (const player of sorted) {
      const row = element("label");
      row.dataset.search = [player.name,player.steamName,player.id].filter(Boolean).join(" ").toLowerCase();
      const box = element("input");
      box.type = "checkbox"; box.value = player.id; box.disabled = !allowed.has(player.id);
      const text = element("span",nameFor(player));
      if (box.disabled) text.append(element("small","Needs more recorded data"));
      row.append(box,text); nodes.push(row);
    }
    pool.replaceChildren(...nodes);
    searchPool();
  }
  function update(rebuildPool = false) {
    if (!snapshot) return;
    const size = Number(sizeSelect.value);
    const result = rankLineups(snapshot.players,period,size,{ ids:chosen, provisional:provisional.checked });
    allowed = new Set(result.eligibleIds);
    if (rebuildPool) createChoices();
    for (const box of pool.querySelectorAll("input")) {
      box.checked = allowed.has(box.value) && (chosen === null || chosen.has(box.value));
    }
    $("pool-count").textContent = "· " + result.poolSize + " of " + result.eligible + " eligible";
    $("pool-all").disabled = result.poolSize === result.eligible;
    $("pool-none").disabled = result.poolSize === 0;
    const eligibility = result.eligible + " of " + plural(result.totalPlayers,"player") +
      " eligible in this time range.";
    const searchSummary = result.requiresPool || result.totalCombinations === 0 ? "" :
      " " + count(result.examined) + " of " + plural(result.totalCombinations,"combination") +
      " examined" + (result.limited ? " in a bounded sample" : "") + ".";
    $("team-coverage").textContent = eligibility + searchSummary + (result.ranked ? " Fit scores range from 0 to 100." : "");
    $("team-method-detail").textContent = "Eligibility requires " + plural(result.minimumGames,"reporting game") +
      " for at least two of the three roles. A role score of 50 is the midpoint among eligible server players. Short samples are pulled toward that midpoint. " +
      "The fit score combines the assigned roles’ average (45%), the weakest assigned role (30%) and the whole lineup’s average contribution (25%).";
    const hasTeams = result.best.length > 0;
    $("team-results").hidden = !hasTeams;
    $("team-missing").hidden = hasTeams;
    if (!hasTeams) {
      let title = "No combination has enough role coverage";
      let detail = "Select more players or widen the time range to include recorded scoring, setup and saves.";
      if (result.requiresPool) {
        title = "Narrow the player pool";
        detail = "Select up to " + count(result.poolLimit) + " players to compare combinations.";
      } else if (result.poolSize < size) {
        title = "Choose " + plural(size,"player") + " for " + size + "v" + size;
        detail = result.eligible >= size ? "Open Choose player pool and select at least " + size + " eligible players." :
          "This time range has " + plural(result.eligible,"eligible player") + ". " +
          (!provisional.checked && snapshot.players.some(p => p.windows?.[period]?.totals?.games > 0 && !allowed.has(p.id))
            ? "Turn on Include players with 1–2 games above to try provisional ratings, or widen the time range." :
            "Try a wider period or return after more players sync games.");
      }
      $("team-missing-title").textContent = title;
      $("team-missing-detail").textContent = detail;
      return;
    }
    const labels = new Map(snapshot.players.map(p => [p.id,nameFor(p)]));
    const bestTitle = result.tied ? "Tied combinations" : result.ranked === 1 ? "Available combination" : "Highest fit";
    $("best-teams").querySelector("h2").textContent = bestTitle;
    $("best-list").replaceChildren(...result.best.map(team => lineupCard(team,labels)));
    $("worst-teams").hidden = !result.worst.length || result.tied;
    $("worst-list").replaceChildren(...result.worst.map(team => lineupCard(team,labels)));
    if (result.tied && result.ranked > 1) $("team-coverage").textContent += " Every ranked lineup earned the same score.";
  }
  pool.addEventListener("change",event => {
    const box = event.target;
    if (box.type !== "checkbox" || !allowed.has(box.value)) return;
    if (chosen === null) chosen = new Set(allowed);
    if (box.checked) chosen.add(box.value); else chosen.delete(box.value);
    update();
  });
  $("pool-all").addEventListener("click",() => { chosen = null; update(); });
  $("pool-none").addEventListener("click",() => { chosen = new Set(); update(); });
  search.addEventListener("input",searchPool);
  sizeSelect.addEventListener("change",() => update());
  provisional.addEventListener("change",() => update(true));
  return (data,windowKey,label) => {
    if (guild !== data.guild.id) { chosen = null; guild = data.guild.id; search.value = ""; provisional.checked = false; }
    const rebuild = data !== snapshot || period !== windowKey;
    snapshot = data; period = windowKey; nameFor = label; update(rebuild);
  };
}
