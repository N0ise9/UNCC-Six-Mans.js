import type { WalkthroughSuggestion } from "./walkthroughCoaching";
import type { Choice, MatchSample, Observation, Scenario } from "./walkthroughLearningSamples";
import type { ReplayRole } from "./walkthroughRoles";
import type { CounterSample } from "./walkthroughCounterLearning";
import { buildupDistance } from "./walkthroughBuildup";

export type LearnedGame = { at: number; duration: number; source: string; size: number; samples: MatchSample[] };
type Pattern = { title: string; detail: string; next: string };
type Review = {
  playerId: string;
  games: number;
  counterGames: number;
  counterSummary?: string;
  currentSummary?: string;
  liveGames: number;
  replayGames: number;
  seriesGames: number;
  pending: boolean;
  level?: string;
  focus?: string;
  progression?: Pattern;
  validation?: string;
  patterns: Pattern[];
};
type Entry = MatchSample & { at: number; duration: number; source: string };
type History = Entry[];
const sampleQuality = (s: MatchSample) =>
  s.observations.reduce((sum, o) => sum + (o.confirmed ? 1.5 : 1), s.tempo == null ? 0 : 1);

// Choose one set of spatial observations and one set of counters. The best
// positional record and the most complete scoreboard may come from different
// uploads. Combining their totals would count the same touches twice.
export function combineSamples<T extends MatchSample>(primary: T, other: T): T {
  const quality = (s?: CounterSample) => (s ? 1 + s.touches + s.followUps * 2 + s.boostSamples / 10 : 0);
  const best = sampleQuality(other) > sampleQuality(primary) ? other : primary;
  const counters = quality(other.counters) > quality(primary.counters) ? other.counters : primary.counters;
  return counters ? { ...best, counters } : best;
}
type Bucket = {
  choice: Choice;
  role: ReplayRole;
  scenario: Scenario;
  total: number;
  good: number;
  bad: number;
  games: number;
  later: { games: number; total: number; positive: number; negative: number };
  recent: number;
  value: number;
};
type Profile = { pace: number | null; performance: number | null; groups: Map<string, Bucket> };

const situationNames = {
  onBall: "Room on the ball",
  pressure: "Defending a ball carrier",
  support: "Supporting a teammate",
  teammatePush: "A teammate pushing up",
};
const actions = {
  closeDown: "closed the gap",
  cover: "kept cover",
  hold: "held the goal side",
  keepClose: "kept the ball close",
  push: "moved forward",
  release: "played the ball ahead",
};
const roleNames = { first: "first player", last: "last defender", solo: "solo", support: "middle support" };
const key = (o: Pick<Observation, "role" | "scenario" | "choice">) => [o.role, o.scenario, o.choice].join("/");
const practice = {
  onBall: [
    "Practice a first touch you can reach again. Look up for the closest opponent before the next touch.",
    "Vary the weight of your first touch with the defender's approach and keep a second route open.",
  ],
  pressure: [
    "Stay between the ball and your goal. Practice closing space when the attacker takes a heavy touch.",
    "Match the attacker's speed, show a challenge and recover toward the lane they can still shoot through.",
  ],
  support: [
    "Stay one pass away from your teammate and keep a route back to goal.",
    "Adjust your distance to the likely block. Angle your car to receive a pass or turn with a lost challenge.",
  ],
  teammatePush: [
    "When a teammate moves in, check who is still behind the ball before joining them.",
    "Read the last defender's turn before committing. If cover moves up, take the lane behind the challenge.",
  ],
};

function profile(history: History, comparable?: Observation): Profile {
  const groups = new Map<string, Bucket>();
  const only = comparable && key(comparable);
  const pace: number[] = [];
  let decisions = 0,
    score = 0;
  // Keep the whole history, giving recent games more influence as the
  // player's execution changes. Never infer an official rank from speed.
  const spatial = history.filter((s) => s.tempo !== null || s.observations.length);
  for (const [index, sample] of spatial.entries()) {
    const weight = 0.25 + 0.75 * 2 ** (-index / 20);
    if (index < 20 && sample.tempo != null) pace.push(sample.tempo);
    const seen = new Set<string>();
    const later = new Set<string>();
    for (const o of sample.observations) {
      const k = key(o),
        { scenario, role, choice } = o;
      if (comparable && (k !== only || buildupDistance(comparable.buildup, o.buildup) > 1.5)) continue;
      const bucket = groups.get(k) ?? {
        bad: 0,
        choice,
        games: 0,
        good: 0,
        later: { games: 0, negative: 0, positive: 0, total: 0 },
        recent: 0,
        role,
        scenario,
        total: 0,
        value: 0,
      };
      if (!seen.has(k)) bucket.games++;
      seen.add(k);
      bucket.total++;
      const value = o.outcome === "positive" ? 1 : o.outcome === "negative" ? 0 : 0.5;
      if (value === 1) bucket.good++;
      if (value === 0) bucket.bad++;
      if (o.followUp) {
        if (!later.has(k)) bucket.later.games++;
        later.add(k);
        bucket.later.total++;
        if (o.followUp.outcome !== "neutral") bucket.later[o.followUp.outcome]++;
      }
      // A timed contact or credited outcome strengthens this one observation.
      // The raw totals still count every episode exactly once.
      const evidence = weight * (o.confirmed ? 1.25 : 1);
      bucket.value += evidence * value;
      bucket.recent += evidence;
      if (index < 20) {
        decisions++;
        score += value;
      }
      groups.set(k, bucket);
    }
  }
  pace.sort((a, b) => a - b);
  return {
    groups,
    pace: pace.length >= 5 ? pace[Math.floor(pace.length / 2)] : null,
    performance: decisions >= 16 && spatial.length >= 5 ? score / decisions : null,
  };
}

function similar(a: Profile, b: Profile) {
  return (
    a.pace !== null &&
    b.pace !== null &&
    a.performance !== null &&
    b.performance !== null &&
    Math.abs(a.pace - b.pace) <= Math.max(120, a.pace * 0.2) &&
    Math.abs(a.performance - b.performance) <= 0.15
  );
}

// Estimate the balance of favorable and adverse follow-ups. Four neutral
// examples temper sparse data. Each similar peer gets one vote, collectively
// worth at most four more examples. The counts shown below are always raw.
function estimate(bucket: Bucket, peers: Profile[]) {
  const pool = peers.flatMap((p) => {
    const other = p.groups.get(key(bucket));
    return other && other.games >= 3 && other.total >= 6 ? [other.value / other.recent] : [];
  });
  const weight = pool.length >= 3 ? 4 : 0;
  const baseline = weight ? pool.reduce((sum, n) => sum + n, 0) / pool.length : 0;
  return (bucket.value + 2 + weight * baseline) / (bucket.recent + 4 + weight);
}

function supported(b: Bucket) {
  return b.total >= 8 && b.games >= 4 && b.good + b.bad >= 4;
}

function practiceTip(b: Bucket, score: number) {
  const advanced = score >= 0.56 && b.games >= 6 && b.good >= b.bad + 4;
  return practice[b.scenario][advanced ? 1 : 0];
}

function summarize(b: Bucket) {
  const neutral = b.total - b.good - b.bad;
  const follow = b.later;
  const extended = follow.games >= 4 && follow.total >= 8 && follow.positive + follow.negative >= 4;
  return (
    `You ${actions[b.choice]} ${b.total} times across ${b.games} games. In the next three seconds, ` +
    `${b.good} ${b.good === 1 ? "play" : "plays"} went your team's way, ${b.bad} went against you` +
    (neutral ? ` and ${neutral} had no clear advantage.` : ".") +
    (extended
      ? ` Of ${follow.total} plays tracked further, ${follow.positive} developed into pressure, a shot or ` +
        `a goal for your side and ${follow.negative} for the other side between 3 and 15 seconds.`
      : "")
  );
}

// Compare the player's own execution of one repeated action. Each match
// gets equal weight, so a burst of plays in one game cannot establish a trend.
function development(history: History, own: Profile): Pattern | undefined {
  const value = (o: Observation) => (o.outcome === "positive" ? 1 : o.outcome === "negative" ? -1 : 0);
  const average = (ns: number[]) => ns.reduce((sum, n) => sum + n, 0) / ns.length;
  let best: Pattern | undefined,
    priority = 0;
  for (const [name, b] of own.groups) {
    if (b.games < 8 || b.total < 12 || b.good + b.bad < 6) continue;
    const games = history.map((s) => s.observations.filter((o) => key(o) === name)).filter((os) => os.length);
    const split = Math.min(10, Math.floor(games.length / 2));
    const recent = games.slice(0, split),
      earlier = games.slice(split, 2 * split);
    if (Math.min(recent.flat().length, earlier.flat().length) < 6) continue;
    const rates = (period: Observation[][]) => period.map((os) => average(os.map(value)));
    const was = average(rates(earlier)),
      now = average(rates(recent)),
      delta = now - was;
    const consistent = rates(recent).filter((n) => (n - was) * delta > 0).length >= Math.ceil(split * 0.7);
    if (!consistent || Math.abs(delta) < 0.3 || Math.abs(delta) <= priority) continue;
    const counts = (os: Observation[]) =>
      `${os.filter((o) => value(o) > 0).length} favorable and ${os.filter((o) => value(o) < 0).length} ` +
      `adverse outcomes in ${os.length} plays`;
    const long = recent.flat().filter((o) => o.followUp);
    const setbacks = long.filter((o) => o.outcome === "positive" && o.followUp?.outcome === "negative");
    const continuation = long.length >= 6 && setbacks.length >= 3;
    best = {
      detail:
        `When you ${actions[b.choice]}, your team had ${counts(recent.flat())} across the latest ${split} ` +
        `matches with that read, compared with ${counts(earlier.flat())} in the previous ${split}. ` +
        "These results cover the first three seconds." +
        (continuation
          ? ` In ${setbacks.length} of ${long.length} recent plays with longer coverage, ` +
            "an early advantage turned into pressure, a shot or a goal against your side within 15 seconds."
          : ""),
      next: continuation
        ? "After winning the next ball, check the recovery route before committing again."
        : practice[b.scenario][delta > 0 && now >= 0.3 ? 1 : 0],
      title: situationNames[b.scenario] + " · " + roleNames[b.role],
    };
    priority = Math.abs(delta);
  }
  return best;
}

// Similar outcomes are evidence for a practice focus, never proof of what
// would have happened under another action. Compare only like roles and reads.
function patterns(own: Profile, peers: Profile[], current: MatchSample | undefined) {
  const options = [...own.groups.values()].filter(supported);
  const ranked = options
    .map((b) => {
      const score = estimate(b, peers);
      const match = current?.observations.some((o) => key(o) === key(b));
      const weight = Math.abs(score - 0.5) * Math.min(1, b.games / 10) + (match ? 0.08 : 0);
      return { b, score, weight };
    })
    .sort((a, b) => b.weight - a.weight);
  const results: Pattern[] = [];
  const included = new Set<string>();
  for (const { b, score } of ranked) {
    const group = b.scenario + "/" + b.role;
    if (included.has(group)) continue;
    included.add(group);
    const alternative = options.find((a) => a.scenario === b.scenario && a.role === b.role && a.choice !== b.choice);
    let detail = summarize(b);
    if (alternative && Math.abs(score - estimate(alternative, peers)) >= 0.12) {
      detail +=
        ` When you ${actions[alternative.choice]}, ${alternative.good} of ${alternative.total} ` +
        `went your way and ${alternative.bad} went against you. The same choice can play out differently.`;
    }
    results.push({
      detail,
      next: practiceTip(b, score),
      title: situationNames[b.scenario] + " · " + roleNames[b.role],
    });
    if (results.length === 3) break;
  }
  return results;
}

export function personalize(
  games: LearnedGame[],
  current: MatchSample[],
  identities: Map<string, string>,
  suggestions: WalkthroughSuggestion[],
  pending: boolean
): Review[] {
  const byMember = new Map<string, History>();
  for (const game of [...games].sort((a, b) => b.at - a.at)) {
    for (const sample of game.samples) {
      const history = byMember.get(sample.playerId) ?? [];
      // Personal and series reports use different game keys. A player cannot
      // play two matches at once. Keep one perspective for overlapping games.
      const last = history.at(-1);
      const entry = { ...sample, at: game.at, duration: game.duration, source: game.source };
      const overlap = last && Math.min(last.at + last.duration, game.at + game.duration) - last.at;
      if (last && overlap && overlap > Math.min(last.duration, game.duration) / 2) {
        history[history.length - 1] =
          last.source === "series" ? combineSamples(entry, last) : combineSamples(last, entry);
      } else history.push(entry);
      byMember.set(sample.playerId, history);
    }
  }
  const profiles = new Map([...byMember].map(([id, history]) => [id, profile(history)]));
  return [...identities].map(([playerId, member]) => {
    const previous = byMember.get(member) ?? [];
    const review: Review = {
      counterGames: previous.filter((s) => s.counters && !s.observations.length && s.tempo === null).length,
      games: previous.length,
      liveGames: previous.filter((s) => s.source === "live").length,
      patterns: [],
      pending,
      playerId,
      replayGames: previous.filter((s) => s.source === "both" || s.source === "replay").length,
      seriesGames: previous.filter((s) => s.source === "series").length,
    };
    const sample = current.find((s) => s.playerId === playerId);
    if (sample?.counters && !sample.observations.length && sample.tempo === null)
      review.currentSummary = describeCounters([sample.counters], true);
    const own = profiles.get(member);
    if (!own) return review;
    const peers = [...profiles].filter(([id, p]) => id !== member && similar(own, p)).map(([, p]) => p);
    if (own.pace !== null) {
      const recent = previous.filter((s) => s.tempo !== null || s.observations.length).slice(0, 20);
      const count = recent.filter((s) => s.tempo !== null).length;
      const reads = recent.flatMap((s) => s.observations);
      const favorable = reads.filter((o) => o.outcome === "positive").length;
      const adverse = reads.filter((o) => o.outcome === "negative").length;
      review.level = `Your typical pace across ${count} recent games was about ${Math.round(own.pace * 0.036)} km/h.`;
      if (own.performance !== null) {
        review.level +=
          ` Of ${reads.length} recent decisions, ${favorable} led into a shot, goal, safe clear or ` +
          `a follow-up for your team. The opposition had a shot, goal or dangerous possession after ${adverse}.`;
      }
    }
    review.patterns = patterns(own, peers, sample);
    review.progression = development(previous, own);
    reviewCounters(previous, review);
    review.focus = review.progression?.next ?? review.patterns[0]?.next;
    for (const note of suggestions) {
      if (note.playerId !== playerId || note.kind !== "decision") continue;
      const observed = sample?.observations.find((o) => o.t <= note.t && note.t - o.t <= 550 &&
        o.role === note.context?.role);
      if (!observed) continue;
      const name = key(observed);
      let prior = own.groups.get(name);
      if (!prior || !supported(prior)) continue;
      // A player's overall practice summary still covers all games. At a
      // specific moment, exclude unlike buildups from the personal comparison.
      if (observed.buildup) prior = profile(previous, observed).groups.get(name);
      if (!prior || !supported(prior)) continue;
      note.pattern = `You ${actions[prior.choice]} ${prior.total} times in ${prior.games} earlier games. ` +
        `Your team had a favorable follow-up within three seconds on ${prior.good} of those plays.`;
      note.history =
        situationNames[prior.scenario] + ". " + summarize(prior) + " " + practiceTip(prior, estimate(prior, peers));
    }
    return review;
  });
}

const total = (rows: CounterSample[], key: keyof CounterSample) => rows.reduce((sum, row) => sum + row[key], 0);
function describeCounters(counters: CounterSample[], current: boolean) {
  const touches = total(counters, "touches");
  const plural = (n: number, word: string) => n + " " + word + (n === 1 ? "" : "s");
  const start = current
    ? "In the tracked portions of this match"
    : `Across ${plural(counters.length, "game")} with recorded stats`;
  let summary =
    `${start}, you recorded ${touches} ball ${touches === 1 ? "touch" : "touches"}, ` +
    `${plural(total(counters, "shots"), "shot")}, ${plural(total(counters, "goals"), "goal")} ` +
    `and ${plural(total(counters, "saves"), "save")}.`;
  const follow = total(counters, "followUps");
  if (follow)
    summary +=
      ` Your team made the next touch in ${total(counters, "retained")} of ` +
      `${follow} plays with a clear follow-up within three seconds.`;
  return summary;
}

function reviewCounters(history: History, review: Review) {
  const counters = history.flatMap((s) => (s.counters ? [s.counters] : []));
  if (!counters.length) return;
  const count = counters.length;
  review.counterSummary = describeCounters(counters, false);
  // Compare to the player's own earlier baseline. Small samples and isolated
  // cold streaks should not trigger a practice recommendation. A clear or pass
  // can be the right choice even when the opposition makes the next contact.
  if (count < 8 || review.patterns.length >= 3) return;
  const split = Math.min(10, Math.floor(count / 2));
  const recent = counters.slice(0, split),
    earlier = counters.slice(split);
  function shift(key: "retained" | "lowBoost", of: "followUps" | "boostSamples", min: number) {
    if ([recent, earlier].some((rows) => total(rows, of) < min || rows.filter((r) => r[of] > 0).length < 4)) return;
    const rate = (rows: CounterSample[]) => total(rows, key) / total(rows, of);
    const was = rate(earlier),
      now = rate(recent);
    const consistent = recent.filter((r) => r[of] && (r[key] / r[of] - was) * (now - was) > 0);
    if (consistent.length < Math.ceil(recent.length * 0.7)) return;
    return { delta: now - was, from: Math.round(was * 100), to: Math.round(now * 100) };
  }
  const next = shift("retained", "followUps", 30),
    boost = shift("lowBoost", "boostSamples", 120);
  if (next && Math.abs(next.delta) >= 0.15) {
    review.patterns.push({
      detail:
        `Your team's share of clear next touches after yours went from ${next.from}% across ` +
        `${earlier.length} games to ${next.to}% in the latest ${split}. A useful clear may still reach an opponent.`,
      next:
        next.delta < 0
          ? "Practice a soft touch you can follow. Use a longer clear when you need time to recover."
          : "Practice changing pace after the first touch. Check the defender before you go for the second.",
      title: "Who reaches the next ball?",
    });
  } else if (boost && boost.delta >= 0.1) {
    review.patterns.push({
      detail:
        `You had under 15 boost in ${boost.from}% of active samples across ${earlier.length} earlier games ` +
        `and ${boost.to}% in the latest ${split}.`,
      next: "Practice a recovery route over small pads. Check that you can still reach the next play.",
      title: "More time on low boost",
    });
  }
}
