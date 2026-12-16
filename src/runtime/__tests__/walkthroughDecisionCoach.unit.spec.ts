import type {
  WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player,
  WalkthroughSuggestion as Note,
} from "../walkthroughCoaching";
import { coachDecisions } from "../walkthroughDecisionCoach";
import { measuredPlay } from "../walkthroughMeasuredPlay";
import { explainRoles, reviewContext } from "../walkthroughRoles";

const players: Player[] = [
  { id: "driver", linked: true, team: 0 }, { id: "partner", linked: true, team: 0 },
  { id: "defender", linked: false, team: 1 }, { id: "other", linked: false, team: 1 },
];
const time = 36000;

// The ball rolls back toward Blue. The nearest defender turns out while
// the first player collects it. The second player is 16 m behind the ball.
function collection(sampleMs = 250): Frame[] {
  return Array.from({ length: 2000 / sampleMs + 1 }, (_, i) => {
    const t = time - 1000 + i * sampleMs, s = (t - time) / 1000;
    const y = -2200 + (s < 0 ? -700 : 500) * s;
    return { ball: [0, y, 93], cars: [
      { boost: 42, id: "driver", p: [0, y - 150 + 600 * Math.min(0, s), 17] },
      { id: "partner", p: [-350, -3800, 17] },
      { id: "defender", p: [1450 + 800 * s, y, 17] },
      { id: "other", p: [-3000, 2000, 17] },
    ], t };
  });
}

function marker(frames: Frame[], roster = players, playerId = "driver"): Note {
  const i = frames.findIndex(f => f.t === time), frame = frames[i];
  const byId = new Map(roster.map(p => [p.id, p])), side = byId.get(playerId)!.team!;
  const read = measuredPlay(frames, [], byId, 2, frame.t - frames[i - 1].t).at(i, playerId, side);
  const context = reviewContext(frame, byId, playerId, side, 2);
  const roleWorkup = explainRoles(frame, byId, playerId, side, 2, read);
  const tip = context?.role && roleWorkup?.[context.role];
  return {
    context, detail: tip?.cue ?? "", kind: "decision", options: [], playerId,
    roleWorkup, t: time, title: tip?.title ?? "",
  };
}

function read(frames: Frame[], note = marker(frames), events: Event[] = [], roster = players) {
  coachDecisions(roster, frames, events, 2, frames[1].t - frames[0].t, [note]);
  return note.coach;
}

describe("coaching for a specific player and decision", () => {
  it.each([250, 1000])("reads the 0:36 collection and the defender's retreat at %i ms", sampleMs => {
    const frames = collection(sampleMs), note = marker(frames);
    expect(note.context?.role).toBe("first");
    expect(note.roleWorkup?.first?.decision).toBe("control");
    const coach = read(frames, note)!;
    expect(coach.why).toMatch(/6\.5 m.*14\.5 m.*1 s/);
    expect(coach.why).toContain("16 m");
    expect(coach.action).toMatch(/touch.*upfield/i);
    expect(coach.action).not.toMatch(/goal line|near post/i);
    expect(coach.observed).toContain("5 m");
    expect(coach.observed).toContain("1.7 m");
    expect(coach.checkpoint).toMatch(/touch/i);
  });

  it("makes the same read from the opposite end of the pitch", () => {
    const blue = collection(), orange = structuredClone(blue);
    const flipped = players.map(p => ({ ...p, team: (1 - p.team!) as 0 | 1 }));
    for (const f of orange) for (const p of [f.ball!, ...f.cars.map(c => c.p)]) {
      p[0] *= -1;
      p[1] *= -1;
    }
    expect(read(orange, marker(orange, flipped), [], flipped)).toEqual(read(blue));
  });

  it("changes the action when the partner has already moved up or boost is scarce", () => {
    const frames = collection(), open = read(frames)!;
    for (const f of frames) f.cars[1].p = [-1100, -700, 17];
    const exposed = read(frames)!;
    expect(exposed.why).toMatch(/no teammate|no cover/i);
    expect(exposed.action).not.toBe(open.action);
    expect(exposed.action).toMatch(/counter|block/i);
    const low = collection();
    for (const f of low) f.cars[0].boost = 7;
    const conserve = read(low)!;
    expect(conserve.title + conserve.why).toContain("7 boost");
    expect(conserve.action).toMatch(/throttle|pad/i);
  });

  it("sees another opponent cutting in while the first backs off", () => {
    const frames = collection();
    for (const f of frames) f.cars[3].p = [-1000 + 1200 * Math.min(0, (f.t - time) / 1000), f.ball![1], 17];
    const coach = read(frames)!;
    expect(coach.why).toMatch(/22 m.*10 m/);
    expect(coach.action).toMatch(/block|challenger/i);
    expect(coach.action).not.toEqual(read(collection())!.action);
  });

  it("changes only the observed response when the player loses contact or follow-up is missing", () => {
    const frames = collection();
    const { observed, ...plan } = read(frames)!;
    const separated = structuredClone(frames);
    for (const f of separated) if (f.t > time) f.cars[0].p[1] = -2350 - (f.t - time) * 0.5;
    const { observed: loss, ...samePlan } = read(separated)!;
    expect(samePlan).toEqual(plan);
    expect(loss).not.toBe(observed);
    expect(loss).toContain("11.5 m");
    expect(read(frames.filter(f => f.t <= time))).toEqual(plan);
    expect(read(frames, marker(frames), [{ label: "Orange goal", t: time + 200 }])).toEqual(plan);
  });

  it("uses the mapped target for a reachable cover route and the recording to measure progress", () => {
    const frames = collection();
    for (const f of frames) {
      const s = (f.t - time) / 1000;
      f.ball = [0, -3120 - 1000 * s, 93];
      f.cars[0].p = [1200 - 600 * s, -3740 - 450 * s, 17];
      f.cars[1].p = [-1200, -1200, 17];
    }
    const note = marker(frames);
    note.tactic = "cover";
    note.options.push({ label: "Cover", outcome: "", path: [], target: { label: "Goal line", p: [0, -4640, 17] } });
    const coach = read(frames, note)!;
    expect(coach.why).toContain("2 s");
    expect(coach.action).toContain("15 m");
    expect(coach.observed).toMatch(/7\.5 m.*closer/);
  });

  it("links comparable moments in chronological order for the same player only", () => {
    const original = collection(), swapped = collection();
    for (const f of swapped) [f.cars[0].id, f.cars[1].id] = [f.cars[1].id, f.cars[0].id];
    const earlier = marker(original), partner = marker(swapped, players, "partner"), later = marker(original);
    partner.t += 6000;
    later.t += 12000;
    const frames = [original, swapped, original].flatMap((run, i) => run.map(f => ({ ...f, t: f.t + i * 6000 })));
    const notes = [later, earlier, partner], before = structuredClone(frames);
    coachDecisions(players, frames, [], 2, 250, notes);
    expect(notes.map(n => n.t)).toEqual([48000, 36000, 42000]);
    expect(later.coach?.relatedAt).toBe(time);
    expect(partner.coach).toBeDefined();
    expect(partner.coach?.relatedAt).toBeUndefined();
    expect(earlier.coach?.relatedAt).toBeUndefined();
    expect(frames).toEqual(before);
    expect(JSON.stringify(later.coach)).not.toMatch(/"driver"|"partner"/);
  });

  it("leaves the original cue alone without reliable, authorized measurements", () => {
    const frames = collection(), note = marker(frames), original = structuredClone(note);
    const missing = structuredClone(frames);
    missing[3].cars.pop();
    const cut = structuredClone(frames);
    cut[4].cut = true;
    const sparse = frames.filter(f => f.t >= time - 250);
    const anonymous = players.map(p => ({ ...p, linked: false }));
    expect(read(missing, note)).toBeUndefined();
    expect(read(cut, note)).toBeUndefined();
    expect(read(sparse, note)).toBeUndefined();
    expect(read(frames, note, [{ label: "Kickoff", t: time - 150 }])).toBeUndefined();
    expect(read(frames, note, [], anonymous)).toBeUndefined();
    coachDecisions(players, frames, [], null, 250, [note]);
    coachDecisions(players, frames, [], 3, 250, [note]);
    coachDecisions(players, frames, [], 2, 2000, [note]);
    expect(note).toEqual(original);
  });
});
