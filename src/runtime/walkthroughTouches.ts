import type { CoachEvent, CoachFrame, Side, XY } from "./analyticsCoachIndex";

type Credit = "scoring shot" | "save" | "shot";
type Contact = {
  t: number;
  side?: Side;
  xy?: XY;
  nextTeam?: Side;
  credit?: Credit;
  since?: number;
  count?: number;
  seq?: number;
};
type BallSample = { t: number; xy?: XY; segment?: number; cut?: boolean };
type Row = { t: number; score: number | null; detail: string; nextTeam?: Side; approximate?: true };
type Source = "replay" | "live" | "counters";
type Ledger = {
  source: Source;
  contacts: Map<number, Contact>;
  credits: { t: number; credit: Credit; xy?: XY; seq?: number }[];
  ball: BallSample[];
  phases: { seq: number; kind: string }[];
  start: number;
  end: number;
};
export type TouchReview = {
  playerId: string;
  observed: number;
  scored: number;
  average: number | null;
  touches: Row[];
};

// Find the first observation strictly after an elapsed match time.
function after<T extends { t: number }>(rows: T[], t: number) {
  let lo = 0,
    hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid].t <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function territory(ball: BallSample[], hit: Contact, side: Side, stop: number) {
  if (!hit.xy) return;
  const i = after(ball, hit.t),
    origin = hit.xy;
  const previous = ball[i - 1];
  if (
    !previous?.xy ||
    previous.cut ||
    hit.t - previous.t > 350 ||
    Math.hypot(previous.xy[0] - origin[0], previous.xy[1] - origin[1]) > 160 + 6.2 * (hit.t - previous.t)
  )
    return;
  let last = { t: hit.t, xy: origin },
    velocity: XY | undefined;
  for (let j = i; j < ball.length; j++) {
    const b = ball[j],
      dt = b.t - last.t;
    if (b.t >= stop || b.t - hit.t > 1000 || !b.xy || b.cut || b.segment !== previous.segment || dt <= 0 || dt > 350)
      break;
    const dx = b.xy[0] - last.xy[0],
      dy = b.xy[1] - last.xy[1];
    if (Math.hypot(dx, dy) > (j === i ? 160 : 30) + 6.2 * dt) break;
    // The contact point is on the hitbox. Use only ball-centre samples to detect subsequent deflections.
    if (j > i) {
      const v: XY = [(dx * 1000) / dt, (dy * 1000) / dt];
      if (velocity && Math.hypot(v[0] - velocity[0], v[1] - velocity[1]) > 650) break;
      velocity = v;
    }
    last = { t: b.t, xy: b.xy };
  }
  if (last.t - hit.t < 500) return;
  const dir = side === 0 ? 1 : -1;
  const start = origin[1] * dir,
    end = last.xy[1] * dir,
    gain = end - start;
  if (start < -1707 && gain >= 900)
    return { points: 24, text: `The ball moved ${Math.round(gain / 100)} m upfield from your defensive third.` };
  if (start < -3000 && Math.abs(origin[0]) < 1000 && Math.abs(last.xy[0]) >= 1800 && gain > -200)
    return { points: 18, text: "The ball moved wide from the middle of your goal area." };
  if (hit.nextTeam === side && gain >= 900)
    return { points: 10, text: `The ball advanced ${Math.round(gain / 100)} m upfield.` };
  if (hit.nextTeam !== undefined && hit.nextTeam !== side && end < -3000 && Math.abs(last.xy[0]) < 1100 && gain <= -900)
    return { points: -16, text: "The ball traveled back into the central lane in front of your goal." };
}

function outcome(hit: Contact, side: Side | null, value: ReturnType<typeof territory>): Row {
  const t = hit.t;
  if (hit.credit === "scoring shot") return { detail: "The replay credited this shot with a goal.", score: 100, t };
  if (hit.credit === "save") return { detail: "The game credited a save on this touch.", score: 85, t };
  if (hit.credit === "shot") return { detail: "The game credited a shot on this touch.", score: 75, t };
  const next = side !== null && hit.nextTeam !== undefined;
  if (!next && !value) return { detail: "Contact recorded. Its outcome is unknown.", score: null, t };
  const retained = hit.nextTeam === side;
  const detail = [
    value?.text,
    next ? (retained ? "Your team made the next touch." : "The other team made the next touch.") : undefined,
  ];
  return {
    detail: detail.filter(Boolean).join(" "),
    nextTeam: hit.nextTeam,
    score: 50 + (value?.points ?? 0) + (next ? (retained ? 12 : -8) : 0),
    t,
  };
}

function crossesStop(stops: { t: number }[], a: number, b: number) {
  return (stops[after(stops, Math.min(a, b))]?.t ?? Infinity) <= Math.max(a, b);
}

function gradeLedger(ledger: Ledger, stops: { t: number }[]) {
  let kickoff = false,
    paused = false;
  const phases = ledger.phases
    .sort((a, b) => a.seq - b.seq)
    .map((e) => {
      if (e.kind === "MatchPaused") paused = true;
      else if (e.kind === "MatchUnpaused") paused = false;
      else kickoff = e.kind !== "RoundStarted";
      return { blocked: kickoff || paused, t: e.seq };
    });
  const active = (seq?: number) => seq === undefined || !phases[after(phases, seq) - 1]?.blocked;
  const unique = new Map<number, Contact>();
  for (const h of ledger.contacts.values()) if (active(h.seq)) unique.set(h.t, { ...h });
  const contacts = [...unique.values()].sort((a, b) => a.t - b.t);
  for (const c of ledger.credits) {
    if (!active(c.seq)) continue;
    let hit: Contact | undefined;
    if (ledger.source === "replay") {
      // The replay decoder stamps a shot with the exact contact time and location only when it can link them.
      const candidate = contacts[after(contacts, c.t) - 1];
      if (c.xy && candidate?.t === c.t && candidate.xy && c.xy[0] === candidate.xy[0] && c.xy[1] === candidate.xy[1])
        hit = candidate;
    } else {
      // Live BallHit and the player's official stat are separate packets. Require a unique coincident hit.
      const i = after(contacts, c.t - 101);
      if (
        contacts[i] &&
        Math.abs(contacts[i].t - c.t) <= 100 &&
        (!contacts[i + 1] || contacts[i + 1].t > c.t + 100) &&
        !crossesStop(stops, contacts[i].t, c.t)
      )
        hit = contacts[i];
    }
    if (hit && (!hit.credit || c.credit === "scoring shot" || (c.credit === "save" && hit.credit === "shot")))
      hit.credit = c.credit;
  }
  return contacts;
}

const livePhases = new Set(["GoalScored", "CountdownBegin", "RoundStarted", "MatchPaused", "MatchUnpaused"]);

export class WalkthroughTouches {
  private readonly ledgers = new Map<string, Map<string, Ledger>>();

  private ledger(player: string, scope: string, source: Source, t: number) {
    let sources = this.ledgers.get(player);
    if (!sources) this.ledgers.set(player, (sources = new Map()));
    const key = source + "/" + scope;
    let ledger = sources.get(key);
    if (!ledger)
      sources.set(key, (ledger = { ball: [], contacts: new Map(), credits: [], end: t, phases: [], source, start: t }));
    ledger.start = Math.min(t, ledger.start);
    ledger.end = Math.max(t, ledger.end);
    return ledger;
  }

  frame(t: number, f: CoachFrame, id: string, scope: string) {
    const ledger = this.ledger(id, scope, f.source, t);
    if (f.source === "replay") ledger.ball.push({ cut: f.barrier, segment: f.segment, t, xy: f.ball });
  }

  event(t: number, e: CoachEvent, id: string, scope: string) {
    const ledger = this.ledger(id, scope, e.kind === "replayCoach" ? "replay" : "live", t);
    if (e.kind === "replayCoach" && e.event === "touch") {
      ledger.contacts.set(t, { nextTeam: e.nextTeam, side: e.side, t, xy: e.xy });
    } else if (e.kind === "replayCoach" && e.event === "shot" && e.xy) {
      ledger.credits.push({ credit: e.scored ? "scoring shot" : "shot", t, xy: e.xy });
    } else if (e.kind === "BallHit") {
      ledger.contacts.set(e.seq, { seq: e.seq, t, xy: e.xy });
    } else if (e.kind === "StatfeedEvent" && (e.stat === "Shot" || e.stat === "Save" || e.stat === "EpicSave")) {
      ledger.credits.push({ credit: e.stat === "Shot" ? "shot" : "save", seq: e.seq, t });
    } else if (livePhases.has(e.kind)) {
      ledger.phases.push({ kind: e.kind, seq: e.seq });
    }
  }

  counter(t: number, id: string, scope: string, count: number, since: number, credit?: Credit) {
    const ledger = this.ledger(id, scope, "counters", t);
    ledger.start = Math.min(since, ledger.start);
    ledger.contacts.set(t, { count, credit: count === 1 ? credit : undefined, since, t });
  }

  finish(
    players: { id: string; linked: boolean; team: Side | null }[],
    breaks: { t: number }[],
    standard: boolean
  ): TouchReview[] {
    const rank: Record<Source, number> = { counters: 0, live: 1, replay: 2 };
    const stops = breaks.slice().sort((a, b) => a.t - b.t);
    const selected = players
      .filter((p) => p.linked)
      .map((p) => {
        const sources = [...(this.ledgers.get(p.id)?.values() ?? [])]
          .filter((l) => l.contacts.size)
          .sort((a, b) => rank[b.source] - rank[a.source] || b.contacts.size - a.contacts.size || a.start - b.start);
        const spans: Ledger[] = [];
        const hits = sources
          .flatMap((source) => {
            const available = gradeLedger(source, stops);
            // Keep nonoverlapping live/reconnect coverage. Within overlapping clocks count only one source.
            const fresh = available.filter(
              (h) => !spans.some((s) => (h.since ?? h.t) <= s.end + 500 && h.t >= s.start - 500)
            );
            if (available.length) spans.push(source);
            source.ball.sort((a, b) => a.t - b.t);
            return fresh.map((hit) => ({ hit, source }));
          })
          .sort((a, b) => a.hit.t - b.hit.t);
        return { hits, p };
      });
    const knownHits = selected
      .flatMap(({ hits }) => hits.flatMap(({ hit, source }) => (source.source === "counters" ? [] : [hit])))
      .sort((a, b) => a.t - b.t);
    return selected.map(({ hits, p }) => {
      const touches = hits
        .filter(({ hit }) => (hit.count ?? 1) === 1)
        .map(({ hit, source }) => {
          const side = hit.side ?? p.team;
          const stop = Math.min(
            knownHits[after(knownHits, hit.t)]?.t ?? Infinity,
            stops[after(stops, hit.t - 1)]?.t ?? Infinity
          );
          const value = standard && side !== null ? territory(source.ball, hit, side, stop) : undefined;
          const row = outcome(
            hit.since !== undefined && crossesStop(stops, hit.since, hit.t) ? { ...hit, credit: undefined } : hit,
            side,
            value
          );
          // A change in a one-second counter cannot date contact to the frame.
          if (hit.since !== undefined) row.approximate = true;
          return row;
        });
      const scored = touches.flatMap((r) => (r.score === null ? [] : [r.score]));
      return {
        average: scored.length ? Math.round(scored.reduce((a, b) => a + b) / scored.length) : null,
        observed: hits.reduce((total, { hit }) => total + (hit.count ?? 1), 0),
        playerId: p.id,
        scored: scored.length,
        touches,
      };
    });
  }
}
