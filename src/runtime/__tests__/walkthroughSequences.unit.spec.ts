import type {
  WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player, WalkthroughSuggestion,
} from "../walkthroughCoaching";
import { learnMatch, type MatchSample, type Observation } from "../walkthroughLearningSamples";
import { reviewSequences } from "../walkthroughSequences";

const players: Player[] = [
  { id: "blue", team: 0, linked: true }, { id: "ally", team: 0, linked: false },
  { id: "orange", team: 1, linked: true }, { id: "foe", team: 1, linked: false },
];

// A Blue carry, the teammate taking the closer position, then an Orange
// counter. No touch or possession event is implied by the measured distances.
function play(duration = 21, sampleMs = 1000): Frame[] {
  return Array.from({ length: 1 + Math.floor(duration * 1000 / sampleMs) }, (_, i) => {
    const seconds = i * sampleMs / 1000;
    const y = seconds < 7 ? -600 + 360 * seconds : Math.max(-4900, 1920 - (seconds - 7) * 530);
    const change = (at: number) => Math.max(0, Math.min(1, seconds - at + 1));
    return {
      ball: [0, y, 93],
      cars: [
        { id: "blue", p: [0, Math.max(-4800, y - 170 - 1060 * change(6)), 17] },
        { id: "ally", p: [150, y - 1480 + 1280 * change(6) + 1130 * change(9), 17] },
        { id: "orange", p: [0, y + 1770 - 1630 * change(9), 17] },
        { id: "foe", p: [-1850, Math.min(4400, y + 2800), 17] },
      ],
      t: i * sampleMs,
    };
  });
}
const review = (playerId = "blue", t = 1000): MatchSample => ({
  playerId, tempo: null, observations: [
    { t, role: "first", scenario: "onBall", choice: "keepClose", outcome: "positive" },
  ],
});
const note = (playerId: string, t: number): WalkthroughSuggestion => ({
  detail: "Keep the ball close.", kind: "decision", options: [], playerId, t, title: "Take the space",
});
type Event = Parameters<typeof reviewSequences>[2][number];
const goal = (t: number): Event => ({ label: "Orange goal", t });
const shot = (t: number, playerId: string, since?: number): Event => ({ label: "Shot", playerId, since, t });
function outcome(frames: Frame[], events: Event[], sampleMs = 1000) {
  const s = review();
  const clips = reviewSequences(players, frames, events, 2, sampleMs, [s], [], true);
  expect(clips).toEqual([]);
  return s.observations[0].followUp;
}

// Constant speed and unchanged spacing make the only intervening events
// the ones introduced by each test. Blue gains sustained pressure at 27 s.
function carry(sampleMs = 1000): Frame[] {
  return Array.from({ length: 40000 / sampleMs + 1 }, (_, i) => {
    const t = i * sampleMs, y = -1000 + t / 10;
    return { t, ball: [0, y, 93], cars: [
      { id: "blue", p: [0, y - 150, 17] }, { id: "ally", p: [100, y - 1350, 17] },
      { id: "orange", p: [800, y + 800, 17] }, { id: "foe", p: [-600, y + 1500, 17] },
    ] };
  });
}
function focused(frames: Frame[], events: Event[] = [], t = 20000, sampleMs = 1000) {
  const n = note("blue", t);
  reviewSequences(players, frames, events, 2, sampleMs, [], [n], false);
  return n.sequence!;
}

describe("decision-centered walkthrough sequences", () => {
  it("adds the later result to role evidence only within the same continuous play", () => {
    const example = (events: Event[]) => {
      const evidence = { before: "Had cover.", at: "Close.", after: "Kept the ball." };
      reviewSequences(players, carry(), events, 2, 1000, [], [], false, [{ playerId: "blue", t: 20000, evidence }]);
      return evidence;
    };
    expect(example([goal(34500)])).toEqual({
      before: "Had cover.", at: "Close.", after: "Kept the ball. After 14.5 s, the other team scored.",
    });
    expect(example([goal(35500)]).after).toMatch(/After 15 s, you were closest/);
    expect(example([{ label: "Pause", t: 22000 }, goal(25000)]).after).toBe("Kept the ball.");
  });

  it.each([250, 1000])("keeps both 15 s windows through shots and sustained pressure at %i ms", sampleMs => {
    const frames = carry(sampleMs);
    for (const f of frames) if (f.t > 30000) f.ball![2] = 500;
    const sequence = focused(frames, [shot(4800, "ally"), shot(9300, "ally"), shot(22600, "orange"),
      shot(28800, "blue"), goal(35500)], 20000, sampleMs);
    expect(sequence).toMatchObject({ start: 5000, decisionAt: 20000, end: 35000 });
    expect(sequence.steps.length).toBeLessThanOrEqual(9);
    expect(sequence.steps).toEqual(expect.arrayContaining([
      { t: 9300, text: "Build-up · Your team took a shot." },
      { t: 20000, text: expect.stringMatching(/^Decision · /) },
      { t: 22600, text: "Afterward · The other team took a shot." },
      { t: 28800, text: "Afterward · Your team took a shot." },
      { t: 30000, text: expect.stringMatching(/^Afterward · .*two seconds/) },
    ]));
    expect(sequence.steps[0].t).toBe(5000);
    expect(sequence.steps.at(-1)?.t).toBe(35000);
    expect(sequence.steps.some(s => s.text.includes("scored"))).toBe(false);
  });

  it("keeps the same advice and build-up when the future changes or the recording ends at the decision", () => {
    const untilDecision = (sequence: ReturnType<typeof focused>) => ({
      title: sequence.title, lesson: sequence.lesson, steps: sequence.steps.filter(s => s.t <= 20000),
    });
    const early = [shot(6500, "orange"), shot(11500, "blue")];
    const truncated = focused(carry().slice(0, 21), early);
    const turnover = carry();
    for (const f of turnover.slice(21)) [f.cars[0].p, f.cars[1].p] = [f.cars[1].p, f.cars[0].p];
    const full = focused(turnover, [...early, shot(23000, "orange"), goal(23700)]);
    expect(untilDecision(full)).toEqual(untilDecision(truncated));
    expect(full.steps.at(-1)).toEqual({ t: 23700, text: "Afterward · The other team scored." });
    expect(truncated.end).toBe(20000);
    expect(truncated.steps.at(-1)?.text).toMatch(/^Decision · /);
    expect(truncated.lesson).not.toMatch(/teammate moves in/);
  });

  it("does not backdate a rotation that only becomes established after the decision", () => {
    const frames = carry();
    for (const f of frames.slice(20)) [f.cars[0].p, f.cars[1].p] = [f.cars[1].p, f.cars[0].p];
    const decision = (t: number) => focused(frames, [], t).steps.find(s => s.t === t)!.text;
    expect(decision(20000)).not.toContain("last in rotation");
    expect(decision(22000)).toContain("last in rotation");
    expect(focused(frames.slice(0, 21)).steps.at(-1)?.text).toBe(decision(20000));
  });

  it("uses only measured play on each side of a pause, freeze, cut or broken track", () => {
    const paused = [{ t: 12000, label: "MatchPaused" }, { t: 18000, label: "Play resumed" },
      { t: 26000, label: "Demolition" }, goal(26800)];
    expect(focused(carry(), paused)).toMatchObject({ start: 18000, end: 25000 });
    expect(focused(carry(), paused, 15000)).toBeUndefined();
    for (const issue of ["cut", "freeze", "gap", "invalid"]) {
      const frames = carry();
      for (const i of [28, 12]) {
        if (issue === "cut") frames[i].cut = true;
        if (issue === "freeze") frames[i] = { ...frames[i - 1], t: frames[i].t };
        if (issue === "gap") frames.splice(i, 1);
        if (issue === "invalid") frames[i].cars.pop();
      }
      const sequence = focused(frames, [shot(10000, "orange"), goal(31000)]);
      expect(sequence.start).toBeGreaterThanOrEqual(12000);
      expect(sequence.end).toBeLessThan(28000);
      expect(sequence.steps.some(s => /shot|scored/.test(s.text))).toBe(false);
    }
  });

  it("includes short partial phases and never places a delayed shot across the decision", () => {
    const clipped = focused(carry().slice(19, 22), [shot(20500, "orange", 19500)]);
    expect(clipped).toMatchObject({ start: 19000, decisionAt: 20000, end: 21000 });
    expect(clipped.steps.map(s => s.t)).toEqual([19000, 20000, 21000]);
    expect(clipped.steps.some(s => s.text.includes("shot"))).toBe(false);
    const known = focused(carry(), [shot(20800, "orange", 20000)]);
    expect(known.steps.find(s => s.t === 20800)?.text).toMatch(/^Afterward · .*recorded by this point/);
  });
});

describe("whole-play walkthrough sequences", () => {
  it("shows the measured buildup, intervening shot and both perspectives of a goal", () => {
    const frames = play(), notes = [note("blue", 5000), note("orange", 10000)];
    const events = [goal(18000), shot(15500, "orange")];
    const original = JSON.stringify({ frames, events });
    const clips = reviewSequences(players, frames, events, 2, 1000, [], notes, false);
    const [blue] = clips.filter(c => c.playerId === "blue" && c.end === 18000);
    const [orange] = clips.filter(c => c.playerId === "orange" && c.end === 18000);
    expect(blue).toMatchObject({ start: 3000, title: "Before the other side scored" });
    expect(orange).toMatchObject({ start: 3000, title: "Before your side scored" });
    expect(blue.steps[0].text).toContain("You were closest");
    expect(blue.steps[0].text).toContain("first in rotation");
    expect(blue.steps.some(s => s.text.includes("teammate"))).toBe(true);
    expect(blue.steps.some(s => s.text.includes("last in rotation"))).toBe(true);
    expect(blue.steps).toContainEqual({ t: 15500, text: "The other team took a shot." });
    expect(blue.steps.at(-1)).toEqual({ t: 18000, text: "The other team scored." });
    expect(orange.steps.at(-1)).toEqual({ t: 18000, text: "Your team scored." });
    for (const n of notes) {
      expect(n.sequence).toMatchObject({ playerId: n.playerId, end: 18000 });
      expect(n.sequence!.steps.some(s => s.t === n.t)).toBe(true);
      expect(n.sequence!.steps.every((s, i, steps) => i === 0 || s.t > steps[i - 1].t)).toBe(true);
      expect(n.detail).toBe("Keep the ball close.");
    }
    expect(JSON.stringify({ frames, events })).toBe(original);
  });

  it("preserves a good immediate outcome when a later counter ends in a goal", () => {
    const frames = play(), events = [goal(15400), shot(10500, "blue")];
    const samples = learnMatch(players, frames, events, 2, 1000, []);
    const [blue] = samples.find(s => s.playerId === "blue")!.observations;
    const before: Observation = { ...blue };
    expect(before).toMatchObject({ t: 1000, outcome: "positive" });
    const orange = review("orange");
    reviewSequences(players, frames, events, 2, 1000, [samples[0], orange], [], true);
    expect(blue).toEqual({ ...before, followUp: { kind: "goal", seconds: 14.4, outcome: "negative" } });
    expect(orange.observations[0].followUp).toEqual({ kind: "goal", seconds: 14.4, outcome: "positive" });
    expect(outcome(frames, [goal(4000)])).toBeUndefined();
  });

  it("requires the entire horizon for nonterminal events and handles shots from either team", () => {
    expect(outcome(play(15), [shot(12000, "orange")])).toBeUndefined();
    expect(outcome(play(), [shot(12000, "blue")])).toEqual({ kind: "shot", outcome: "positive", seconds: 15 });
    expect(outcome(play(), [shot(12000, "foe")])).toEqual({ kind: "shot", outcome: "negative", seconds: 15 });
    expect(outcome(play(), [shot(12000, "ally"), shot(15500, "orange")]))
      .toEqual({ kind: "shot", outcome: "neutral", seconds: 15 });
    expect(outcome(play(), [shot(4000, "ally"), shot(16001, "blue")])?.kind).toBe("pressure");
    expect(outcome(play(), [shot(10000, "unknown")])).toBeUndefined();
  });

  it("keeps the last shot on each side through the final fraction of a scoring second", () => {
    const events = [shot(8400, "ally"), shot(13400, "orange"), goal(13900)];
    const [blue] = reviewSequences(players, play(), events, 2, 1000, [], [], false)
      .filter(c => c.end === 13900 && c.playerId === "blue");
    expect(blue.steps).toEqual(expect.arrayContaining([
      { t: 8400, text: "Your team took a shot." }, { t: 13400, text: "The other team took a shot." },
    ]));
    expect(blue.steps.at(-1)?.t).toBe(13900);
  });

  it("does not keep old annotations when a corrected recording removes the measured context", () => {
    const frames = play(), sample = review(), n = note("blue", 6000);
    reviewSequences(players, frames, [goal(14500)], 2, 1000, [sample], [n], false);
    expect(n.sequence).toBeDefined();
    expect(sample.observations[0].followUp).toBeDefined();
    frames[6].cut = true;
    reviewSequences(players, frames, [goal(14500)], 2, 1000, [sample], [n], false);
    expect(n.sequence).toBeUndefined();
    expect(sample.observations[0].followUp).toBeUndefined();
  });

  it("only uses bounded counter intervals and does not invent the exact time of a kick", () => {
    const bounded = shot(12000, "foe", 11000);
    expect(outcome(play(), [bounded])).toMatchObject({ kind: "shot", outcome: "negative" });
    const clips = reviewSequences(players, play(), [bounded], 2, 1000, [], [], false);
    const clip = clips.find(c => c.playerId === "blue" && c.end === 12000);
    expect(clip?.steps.at(-1)?.text).toMatch(/recorded by this point/);
    for (const e of [shot(4500, "foe", 3500), shot(11000, "foe", 8000), shot(13000, "foe", 13000)])
      expect(outcome(play(), [e])?.kind).not.toBe("shot");
    const exact = reviewSequences(players, play(), [bounded, shot(11500, "foe")], 2, 1000, [], [], false);
    expect(exact.some(c => c.end === 11500)).toBe(true);
    expect(exact.some(c => c.end === 12000)).toBe(false);
  });

  it("requires sustained close access in the attacking third, not territory or one frame", () => {
    for (const sampleMs of [1000, 250]) {
      const frames = play(18, sampleMs);
      expect(outcome(frames, [], sampleMs)).toEqual({ kind: "pressure", outcome: "negative", seconds: 15 });
      const orange = review("orange");
      reviewSequences(players, frames, [], 2, sampleMs, [orange], [], true);
      expect(orange.observations[0].followUp).toEqual({ kind: "pressure", outcome: "positive", seconds: 15 });
      frames.find(f => f.t === 15000)!.ball![2] = 850;
      expect(outcome(frames, [], sampleMs)).toEqual({ kind: "settled", outcome: "neutral", seconds: 15 });
    }
  });

  it("never carries evidence across a demo, pause, kickoff, roster change, missing sample or teleport", () => {
    for (const label of ["Demolition", "Pause", "Kickoff", "Goal", "Countdown", "Play resumed", "Respawn"])
      expect(outcome(play(), [{ label, t: 7900 }, goal(14000)])).toBeUndefined();
    const reserve = [...players, { ...players[1], id: "substitute" }];
    for (const issue of ["cut", "missing", "gap", "height", "sub", "teleport"]) {
      const frames = play();
      if (issue === "cut") frames[8].cut = true;
      if (issue === "missing") frames[8].cars.pop();
      if (issue === "gap") frames.splice(8, 1);
      if (issue === "height") frames[8].ball![2] = null;
      if (issue === "sub") frames[8].cars[1].id = "substitute";
      if (issue === "teleport") frames[8].cars[2].p[0] = -3950;
      const sample = review(), n = note("blue", 1000);
      const clips = reviewSequences(reserve, frames, [goal(15000)], 2, 1000, [sample], [n], false);
      expect(sample.observations[0].followUp).toBeUndefined();
      expect(n.sequence?.end ?? 0).toBeLessThan(8000);
      expect(clips.some(c => c.start < 8000 && c.end > 8000)).toBe(false);
      expect(clips.some(c => c.start > 8000 && c.end === 15000)).toBe(true);
    }
  });

  it("rejects late or ambiguous terminal events, stopped play and incomplete lineups", () => {
    expect(outcome(play(8), [goal(11000)])).toBeUndefined();
    expect(outcome(play(), [goal(11000), { t: 11000, label: "Blue goal" }])).toBeUndefined();
    const frames = play();
    frames[10].cut = true;
    expect(outcome(frames, [goal(10000)])).toBeUndefined();
    for (const size of [null, 0, 1, 3, 5])
      expect(reviewSequences(players, play(), [goal(12000)], size, 1000, [], [], false)).toEqual([]);
    const unstable = players.map(p => ({ ...p, tracked: p.id !== "foe" }));
    expect(reviewSequences(unstable, play(), [goal(12000)], 2, 1000, [], [], false)).toEqual([]);
    expect(reviewSequences(players, play(), [{ t: 0, label: "Pause" }, goal(12000)], 2, 1000, [], [], false))
      .toEqual([]);
  });

  it("limits highlights per linked player across the whole match and never asks a solo player for cover", () => {
    const roster = [players[0], { ...players[2], linked: false }];
    const frames = Array.from({ length: 8 }, (_, i) => play(14).map(f => ({
      ...f, t: f.t + 20000 * i, cars: [f.cars[0], f.cars[2]],
    }))).flat();
    const events = Array.from({ length: 8 }, (_, i) => goal(14000 + 20000 * i));
    const clips = reviewSequences(roster, frames, events, 1, 1000, [], [], false);
    expect(clips).toHaveLength(6);
    for (const c of clips) {
      expect(c.playerId).toBe("blue");
      expect(c.end - c.start).toBeLessThanOrEqual(15000);
      expect([c.lesson, ...c.steps.map(s => s.text)].join(" ")).not.toMatch(/teammate|your cover/i);
    }
  });
});
