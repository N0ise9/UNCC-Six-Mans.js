import { pct, recentGames } from "./analytics-math.mjs";
import { formatDistance, formatDuration } from "./analytics-units.mjs";

const $ = (id) => document.getElementById(id);
const n = (tag, text, css) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (css) el.className = css;
  return el;
};
const types = {
  recovery: "Defensive recoveries",
  clearance: "First touches and clearances",
  boost: "Boost routes",
  kickoff: "Kickoffs",
  shot: "Shot selection",
};
const roles = { taker: "Taker", cheat: "Cheat up", boost: "Go for boost", unknown: "Unclassified" };
const num = (value) => (Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: 1 }) : "—");
const sum = (rows, key) => rows.reduce((s, r) => s + (r[key] ?? 0), 0);
const ratio = (value, total) => (total ? pct((100 * value) / total) + " (" + value + "/" + total + ")" : "—");
const stamp = (when) =>
  new Date(when).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
    timeZone: "UTC",
  }) + " UTC";
// Players seek to these timestamps on the in-game clock or replay timeline.
function timer(seconds) {
  const whole = Math.floor(seconds);
  const minutes = Math.floor(whole / 60);
  const tail = String(whole % 60).padStart(2, "0");
  return minutes < 60 ? minutes + ":" + tail :
    Math.floor(minutes / 60) + ":" + String(minutes % 60).padStart(2, "0") + ":" + tail;
}
const formatName = (size) => (size ? size + "v" + size : "Unknown team size");
const inScope = (games, period, at, size) =>
  recentGames({ recent: games }, period, at).filter((g) => !size || g.format === size);
const observed = (player, period, at, size) => inScope(player.coaching?.games ?? [], period, at, size);
const sumAt = (rows, key, weight) => {
  const valid = rows.filter((r) => Number.isFinite(r[key]) && r[weight] > 0);
  const count = sum(valid, weight);
  return count ? valid.reduce((s, r) => s + r[key] * r[weight], 0) / count : null;
};
export function median(values) {
  const data = values.filter(Number.isFinite).sort((a, b) => a - b),
    mid = Math.floor(data.length / 2);
  return !data.length ? null : data.length % 2 ? data[mid] : (data[mid - 1] + data[mid]) / 2;
}
function group(rows, key) {
  const groups = new Map();
  for (const r of rows) {
    const k = key(r);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  }
  return groups;
}

export function reviewExamples(games, topic) {
  const seen = new Set(),
    plays = [];
  for (const game of games)
    for (const play of game.review ?? []) {
      const key = game.at + "/" + play.at + "/" + play.kind;
      if (play.kind !== topic || seen.has(key)) continue;
      seen.add(key);
      plays.push({ game, play });
    }
  if (topic === "recovery") {
    const ordered = plays
      .filter((p) => Number.isFinite(p.play.seconds))
      .sort((a, b) => b.play.seconds - a.play.seconds);
    if (ordered.length >= 3) return [ordered[0], ordered[1], ordered.at(-1)];
    return [...ordered, ...plays.filter((p) => !Number.isFinite(p.play.seconds))].slice(0, 3);
  }
  const groups = [...group(plays, (p) => p.play.outcome).values()].sort((a, b) => b.length - a.length);
  if (!groups.length) return [];
  const picks = groups[0].slice(0, 2);
  if (groups.length > 1) picks.push(groups[1][0]);
  return [...picks, ...plays.filter((p) => !picks.includes(p))].slice(0, 3);
}

function opportunityCount(games, topic) {
  if (topic === "recovery") return games.reduce((s, g) => s + (g.recovery?.opportunities ?? 0), 0);
  if (topic === "shot") return games.reduce((s, g) => s + (g.shots?.length ?? 0) + (g.shotsOmitted ?? 0), 0);
  const key = { clearance: "clearances", boost: "boostRoutes", kickoff: "kickoffs" }[topic];
  return sum(
    games.flatMap((g) => g[key] ?? []),
    "count"
  );
}
export function coachPreview(player, period, at) {
  const games = observed(player, period, at);
  for (const [kind, title] of Object.entries(types)) {
    const count = opportunityCount(games, kind);
    if (count && reviewExamples(games, kind).length)
      return title + " · " + count + " observed across the reviewed games in this period.";
  }
  return "Explore recoveries, first touches and teammate spacing as recordings become available.";
}
const withinPitch = (p) => Array.isArray(p) && p.length === 2 && p.every((v) => Number.isFinite(v) && v >= 0 && v <= 1);
function drawPitch(label, paths = [], shots = []) {
  const canvas = n("canvas", undefined, "coach-pitch");
  canvas.width = 420;
  canvas.height = 315;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", label);
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  const px = (p) => [10 + 400 * p[1], 9 + 296 * p[0]];
  ctx.fillStyle = "#192e23";
  ctx.fillRect(0, 0, 420, 315);
  ctx.strokeStyle = "#67816d";
  ctx.lineWidth = 2;
  ctx.strokeRect(10, 9, 400, 296);
  ctx.beginPath();
  ctx.moveTo(210, 9);
  ctx.lineTo(210, 305);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(210, 157, 35, 0, Math.PI * 2);
  ctx.stroke();
  for (const x of [2, 410]) ctx.strokeRect(x, 130, 8, 55);
  for (const [points, color, dashed] of paths) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 4;
    ctx.setLineDash(dashed ? [6, 5] : []);
    let last = null,
      previous = null;
    ctx.beginPath();
    for (const p of points ?? []) {
      if (!withinPitch(p)) {
        last = null;
        previous = null;
        continue;
      }
      const xy = px(p);
      if (last) ctx.lineTo(...xy);
      else ctx.moveTo(...xy);
      if (!last || Math.hypot(xy[0] - last[0], xy[1] - last[1]) > 1) {
        previous = last;
        last = xy;
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);
    if (last) {
      ctx.beginPath();
      if (previous) {
        const angle = Math.atan2(last[1] - previous[1], last[0] - previous[0]);
        ctx.moveTo(...last);
        for (const turn of [-0.5, 0.5])
          ctx.lineTo(last[0] - 11 * Math.cos(angle + turn), last[1] - 11 * Math.sin(angle + turn));
        ctx.closePath();
      } else ctx.arc(...last, 5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  for (const shot of shots) {
    const [x, y] = px([shot.x, shot.y]);
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.lineWidth = 2;
    ctx.strokeStyle = shot.goal === true ? "#c8f363" : shot.goal === false ? "#edb986" : "#b1bdb2";
    ctx.stroke();
    if (shot.goal === true) {
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fill();
    }
    if (shot.goal === false) {
      ctx.beginPath();
      ctx.moveTo(x - 3, y - 3);
      ctx.lineTo(x + 3, y + 3);
      ctx.stroke();
    }
  }
  return canvas;
}
function reviewCards(games, topic) {
  const holder = $("coach-plays"),
    choices = reviewExamples(games, topic);
  holder.replaceChildren();
  if (!choices.length) {
    holder.append(n("p", "No timestamped examples for this finding in the selection.", "caption"));
    return;
  }
  const total = opportunityCount(games, topic);
  holder.append(
    n(
      "p",
      "Showing " +
        choices.length +
        " of " +
        total +
        " observed opportunities. Attack is to the right. The solid line tracks the player and the dashed line tracks the ball.",
      "coach-key"
    )
  );
  for (const { game, play } of choices) {
    const box = n("article", undefined, "coach-play");
    const when = Number.isFinite(play.clock)
      ? (play.ot ? "OT +" : "Game clock ") + timer(play.clock)
      : Number.isFinite(play.elapsedMs)
        ? "Replay +" + timer(play.elapsedMs / 1000)
        : stamp(play.at);
    box.append(n("h3", when), n("p", stamp(game.at) + " · " + formatName(game.format), "caption"));
    if (play.path?.length || play.ballPath?.length)
      box.append(
        drawPitch(play.description, [
          [play.path, "#c8f363", false],
          [play.ballPath, "#89cbd0", true],
        ])
      );
    box.append(
      n(
        "p",
        play.description +
          (topic === "recovery" && Number.isFinite(play.seconds)
            ? " Measured return took " + formatDuration(play.seconds) + "."
            : "")
      )
    );
    holder.append(box);
  }
}
function table(headers, rows) {
  const scroll = n("div", undefined, "table-scroll"),
    t = n("table"),
    head = n("thead"),
    header = n("tr"),
    body = n("tbody");
  for (const h of headers) {
    const th = n("th", h);
    th.scope = "col";
    header.append(th);
  }
  head.append(header);
  for (const cells of rows) {
    const row = n("tr");
    for (const cell of cells) row.append(n("td", String(cell)));
    body.append(row);
  }
  t.append(head, body);
  scroll.append(t);
  return scroll;
}

function drawReplayTeammates(player, period, snapshot, size) {
  const picker = $("teammate-replay"), stats = $("teammate-replay-stats"), note = $("teammate-replay-note");
  const entries = inScope(player.replayTeammates, period, snapshot.generatedAt, size);
  const previous = picker.value;
  picker.replaceChildren(...entries.map(g => new Option(stamp(g.at) + " · " + formatName(g.format), g.game)));
  if (entries.some(g => g.game === previous)) picker.value = previous;
  picker.closest("label").hidden = !entries.length;
  const hasOlder = period !== "all" && !entries.length &&
    inScope(player.replayTeammates, "all", snapshot.generatedAt, size).length > 0;
  $("replay-all-time").hidden = !hasOlder;
  $("open-match-context").hidden = !(player.context?.[period]?.games > 0);
  const draw = () => {
    stats.replaceChildren();
    const game = entries.find(g => g.game === picker.value);
    if (!game) {
      note.textContent = hasOlder ? "Older replays with teammate data are available for this team size." :
        player.replayTeammates?.length ? "None of the recent replays with teammate data match this date range and team size." :
        player.replayTeammates ?
          "No teammate data is available from saved replays for this player yet. To include other cars, turn on Include other cars in match analysis under More options → Saved replays in the companion." :
          "This snapshot has no per-replay teammate breakdown. An updated Norm host can provide it after a replay with teammate data has synced.";
      return;
    }
    const slots = game.teammates + (game.teammates === 1 ? " teammate slot" : " teammate slots");
    note.textContent = "Showing up to 12 recent replays with teammate data. " + slots + " alongside " +
      player.name + ". Totals use the final replay scoreboard when available. Other stats use the reading with the most teammates reporting. Unlinked cars stay anonymous.";
    const rows = [];
    for (const [key,title] of [["goals","Goals"],["shots","Shots"],["assists","Assists"],["saves","Saves"],["score","Score"]]) {
      const stat = game.counters?.[key];
      const measured = Number.isSafeInteger(stat?.total) && stat.total >= 0 &&
        Number.isSafeInteger(stat.reported) && stat.reported > 0 && stat.reported <= game.teammates;
      rows.push([title, measured ? num(stat.total) : "—", measured ? stat.reported + " / " + game.teammates : "Unreported"]);
    }
    stats.append(table(["Scoreboard","Observed total","Teammates reporting"],rows));
    const hasSpacing = game.teammateSpacingSeconds > 0 && Number.isFinite(game.averageTeammateDistanceM);
    stats.append(n("p", hasSpacing ?
      "Average teammate spacing was " + formatDistance(game.averageTeammateDistanceM * 100) + " across " +
        formatDuration(game.teammateSpacingSeconds) + " with the full team located." :
      "Spacing is unavailable. It needs simultaneous positions for the player and their teammates.", "caption"));
  };
  picker.onchange = draw;
  draw();
}
const closeShotRange = 2500, midShotRange = 5000;
export function shotSector(s) {
  const forward = (1 - s.y) * 10240,
    lateral = Math.abs(s.x - 0.5) * 8192;
  const range = Math.hypot(forward, lateral);
  return (
    (range <= closeShotRange ? "Close" : range <= midShotRange ? "Mid-range" : "Long") +
    " · " +
    (Math.atan2(lateral, forward) > Math.PI / 4 ? "wide angle" : "central angle")
  );
}
function renderFindings(player, games, period, snapshot, size, label, choose) {
  const holder = $("coach-findings");
  holder.replaceChildren();
  const section = (title, description, kind) => {
    const box = n("section", undefined, "panel"),
      heading = n("div", undefined, "panel-heading");
    heading.append(n("h2", title));
    if (kind && games.some((g) => g.review?.some((p) => p.kind === kind))) {
      const button = n("button", "Review plays", "subtle");
      button.type = "button";
      button.setAttribute("aria-label", "Review plays for " + title.toLowerCase());
      button.onclick = () => choose(kind);
      heading.append(button);
    }
    box.append(heading, n("p", description, "caption"));
    holder.append(box);
    return box;
  };
  const empty = (box, text) => box.append(n("p", text, "empty"));
  const r = games.flatMap((g) => (g.recovery ? [g.recovery] : [])),
    times = r.flatMap((x) => x.seconds);
  const rec = section(
    "Defensive recoveries",
    "How long it took to get between the ball and your goal after play turned back toward your half.",
    "recovery"
  );
  if (times.length)
    rec.append(
      n("strong", formatDuration(median(times)), "coach-value"),
      n(
        "p",
        "Median time back goal-side. " +
          sum(r, "completed") +
          " of " +
          sum(r, "opportunities") +
          " observed transitions had a measured recovery."
      )
    );
  else
    empty(
      rec,
      sum(r, "opportunities")
        ? "Transitions were seen, but none had a measured return to goal-side."
        : "Needs a continuous stretch with the car and ball located during a defensive transition."
    );
  if (times.length >= 3 && Math.max(...times) - Math.min(...times) >= 1)
    rec.append(
      n(
        "p",
        "Open the recovery plays to compare your first turn on a quicker return with the route you took on a slower one.",
        "coach-note"
      )
    );
  const c = games.flatMap((g) => g.clearances ?? []);
  const clear = section(
    "First touches and clearances",
    "Compare the lane the ball occupied one second after your defensive touch. Field exits and returns use five seconds of follow-through.",
    "clearance"
  );
  if (c.length)
    clear.append(
      table(
        ["Direction", "Touches", "Left third", "Exited then returned", "Next touch by your team"],
        [...group(c, (r) => r.direction)].map(([k, v]) => [
          k === "wall" ? "Wide lane" : "Middle lane",
          sum(v, "count"),
          ratio(sum(v, "exited"), sum(v, "tracked")),
          ratio(sum(v, "returned"), sum(v, "tracked")),
          ratio(sum(v, "retained"), sum(v, "retained") + sum(v, "opponent")),
        ])
      )
    );
  else empty(clear, "Needs a credited defensive touch with ball movement and team side.");
  const b = games.flatMap((g) => g.boostRoutes ?? []);
  const boost = section(
    "Boost-route tradeoffs",
    "Compare recorded return routes from similar starting lanes. Net boost includes what you spent along the way.",
    "boost"
  );
  if (b.length)
    boost.append(
      table(
        ["Starting lane", "Pickup route", "Returns", "Time back", "Net boost"],
        [...group(b, (r) => r.start + "/" + r.route)].map(([, v]) => {
          const avg = sumAt(v, "meanGain", "gainSamples");
          const seconds = v.flatMap((r) => r.seconds ?? []);
          return [
            v[0].start === "wide" ? "Wide" : "Central",
            v[0].route === "corner" ? "Corner pad" : "Small pads",
            sum(v, "count"),
            seconds.length ? formatDuration(median(seconds)) + " (median)" : "—",
            avg === null ? "—" : (avg > 0 ? "+" : "") + num(avg),
          ];
        })
      )
    );
  else empty(boost, "Needs a measured defensive recovery with pickups along the return route.");
  const k = games.flatMap((g) => g.kickoffs ?? []);
  const kick = section(
    "Kickoff outcomes",
    "Compare the next observed touch and the first credited shot within eight seconds of kickoff contact.",
    "kickoff"
  );
  if (k.length)
    kick.append(
      table(
        [
          "Role",
          "Kickoffs",
          "Your team touched next",
          "First shot by your team",
          "Ball in own / middle / attacking third at 5 s",
        ],
        [...group(k, (r) => r.role)].map(([role, v]) => {
          const thirds = ["endOwn", "endMid", "endAttack"].map((key) => sum(v, key));
          return [
            roles[role],
            sum(v, "count"),
            ratio(sum(v, "ourNext"), sum(v, "ourNext") + sum(v, "theirNext")),
            ratio(sum(v, "ourShot"), sum(v, "ourShot") + sum(v, "theirShot")),
            thirds.some(Boolean) ? thirds.join(" / ") : "—",
          ];
        })
      )
    );
  else empty(kick, "Needs a kickoff with a recognizable start and a timestamped contact.");
  const s = games.flatMap((g) => g.shots ?? []).filter((x) => withinPitch([x.x, x.y]));
  const shot = section(
    "Shot selection and finishing",
    "Close shots are within " + formatDistance(closeShotRange) + " of the goal center. Mid-range extends to " +
      formatDistance(midShotRange) + ". Filled dots are goals, crossed circles are misses and open circles have unknown outcomes.",
    "shot"
  );
  if (s.length) {
    if (games.some((g) => g.shotsOmitted > 0))
      shot.append(n("p", "The map and table include the first 256 located shots per game.", "caption"));
    shot.append(drawPitch("Shot locations, attacking toward the right. Totals follow in the table.", [], s));
    shot.append(
      table(
        ["Shot location", "Attempts", "Conversion on known outcomes"],
        [...group(s, shotSector)].map(([sector, v]) => [
          sector,
          v.length,
          ratio(v.filter((r) => r.goal === true).length, v.filter((r) => typeof r.goal === "boolean").length),
        ])
      )
    );
  } else empty(shot, "Needs a credited shot with a usable location. Scoreboard totals alone have no shot locations.");
  const unlocated = sum(games, "unlocatedShots");
  if (unlocated) shot.append(n("p", num(unlocated) + " additional credited " +
    (unlocated === 1 ? "shot had" : "shots had") + " no usable location for this map.", "caption"));
  const chemistry = section(
    "Chemistry with linked teammates",
    "Spacing and goal coverage during overlapping seconds when paired teammates played on the same side."
  );
  const partners = (player.coachTeams?.partners ?? [])
    .filter((p) => !size || p.format === size)
    .map((p) => ({ ...p, games: inScope(p.games, period, snapshot.generatedAt) }))
    .filter((p) => p.games.length);
  if (partners.length)
    chemistry.append(
      table(
        [
          "Partner",
          "Format",
          "Games",
          "Overlap",
          "Mean spacing",
          "Both ahead of ball",
          "Goal-side at partner touch",
          "Whole team ahead",
        ],
        partners.map((p) => {
          const v = p.games,
            other = snapshot.players.find((x) => x.id === p.id);
          return [
            other ? label(other) : "Paired teammate",
            formatName(p.format),
            v.length,
            formatDuration(sum(v, "seconds")),
            formatDistance(sumAt(v, "averageSpacing", "seconds")),
            ratio(Math.round(sum(v, "bothAheadSeconds")), Math.round(sum(v, "seconds"))),
            ratio(sum(v, "coveredPartnerTouches"), sum(v, "partnerTouches")),
            ratio(Math.round(sum(v, "exposedSeconds")), Math.round(sum(v, "fullTeamSeconds"))),
          ];
        })
      )
    );
  else
    empty(
      chemistry,
      "Named partner comparisons need overlapping recordings from both linked teammates. A single player’s replay can supply the teammate totals above."
    );
}
export function coachView() {
  let draw;
  function choose(kind) {
    $("coach-topic").value = kind;
    draw?.();
    $("coach-topic").focus();
    $("coach-topic").scrollIntoView({ block: "center" });
  }
  $("coach-topic").addEventListener("change", () => draw?.());
  $("coach-format").addEventListener("change", () => draw?.());
  return (player, period, snapshot, label) => {
    draw = () => {
      const size = Number($("coach-format").value),
        games = observed(player, period, snapshot.generatedAt, size);
      $("coach-coverage").textContent =
        player.coaching?.version === 1
          ? player.name +
            " · " +
            games.length +
            " reviewed " +
            (games.length === 1 ? "game" : "games") +
            " in this selection. Review covers up to 12 recent games per player." +
            (games.some((g) => g.truncated) ? " Longer recordings show their first 45 minutes." : "")
          : "Replay review data will appear after the updated Norm host processes this player's recordings.";
      reviewCards(games, $("coach-topic").value);
      drawReplayTeammates(player, period, snapshot, size);
      renderFindings(player, games, period, snapshot, size, label, choose);
    };
    draw();
  };
}
