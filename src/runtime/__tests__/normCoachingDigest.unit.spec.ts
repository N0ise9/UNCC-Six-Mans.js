import { coachingDigest } from "../normCoachingDigest";
import type { WalkthroughSuggestion } from "../walkthroughCoaching";
import { WalkthroughTimeline } from "../walkthroughTimeline";

const playerId = "selected-handle";
const other = "other-handle";
const reference = "In high-level matches, players kept the ball close in 13 of 15 similar 2v2 plays.";
const forecast = "The closest opponent may back off.";
const advice = { title: "Take the space", cue: "The opponent turned away.", compare: "Keep it close." };
const evidence = { before: "They were closing.", at: "You touched the ball.", after: "They turned away." };

function note(overrides: Partial<WalkthroughSuggestion> = {}): WalkthroughSuggestion {
  return {
    t: 36000, playerId, kind: "decision", title: "Control the ball", detail: "Control it.", options: [],
    context: { role: "first", zone: "midfield" }, evidence,
    roleWorkup: { first: advice, last: { ...advice, title: "Advice for another role" } },
    ...overrides,
  };
}

function match(): Parameters<typeof coachingDigest>[0] {
  const timeline = new WalkthroughTimeline(300000, 1000, 2);
  timeline.arena = "Stadium_P";
  timeline.player(playerId, "private name", 0, true);
  timeline.player(other, "private teammate", 0, true);
  timeline.player("guest", "anonymous", 1, false);
  const prior = { games: 5, counterGames: 1, liveGames: 3, replayGames: 2, seriesGames: 0, pending: true, patterns: [] };
  return {
    ...timeline.finish(),
    startedAt: "2026-12-15T16:59:20.000Z", durationMs: 300000, id: "internal-key", recorder: "private recorder",
    source: "both", learning: [{ ...prior, playerId, focus: "Practice a soft touch." },
      { ...prior, playerId: other, focus: "Teammate history" }],
    suggestions: [note({ playerId: other, detail: "Teammate advice" }), note({
      insight: { forecast, reference, basis: "Similar earlier plays." },
      sequence: { playerId, start: 34000, end: 37000, title: "Development", lesson: "Generic lesson",
        steps: [{ t: 37000, text: "Your team advanced." }] },
    })],
    roles: [{ playerId, rotations: [{ t: 35000, from: "last", role: "first", settleMs: 1000 }],
      spans: [{ t: 30000, end: 34000, role: "last" }, { t: 35000, end: 40000, role: "first" },
        { t: 299750, end: 300750, role: "last" }] }],
  };
}

function trackedMatch() {
  const report = match();
  report.suggestions = [];
  report.players = [
    { id: playerId, name: "private name", team: 0, linked: true, tracked: true },
    { id: other, name: "private teammate", team: 0, linked: true, tracked: true },
    ...["a", "b"].map(id => ({ id, name: "unknown", team: 1 as const, linked: false, tracked: true })),
  ];
  report.frames = Array.from({ length: 35 }, (_, i) => {
    const y = -1700 + (i - 17) * 90;
    return {
      t: 19000 + i * 1000, ball: [0, y, 93],
      cars: [
        { id: playerId, p: [0, y - 200, 17] },
        { id: other, p: [1200, -3900, 17] },
        { id: "a", p: [i < 17 ? 500 : 1100, -1700, 17] },
        { id: "b", p: [0, 2500, 17] },
      ],
    };
  });
  return report;
}

describe("walkthrough evidence for /norm", () => {
  it("keeps the player's own evidence and separates a learned comparison from the local forecast", () => {
    const report = match();
    expect(coachingDigest(report, "guest")).toBeUndefined();
    expect(coachingDigest(report, "missing")).toBeUndefined();
    const result = coachingDigest(report, playerId)!;
    expect(result).toMatchObject({
      startedAt: report.startedAt, durationSeconds: 300, source: "both", teamSize: 2, team: "blue",
      learning: { games: 5, pending: true, focus: "Practice a soft touch." },
      rotations: { handoffs: 1, secondsByRole: { first: 5, last: 4.25 } },
      moments: [{ elapsedSeconds: 36, role: "first", forecast, reference, evidence, ...advice }],
      sequence: { steps: [{ elapsedSeconds: 37, text: "Your team advanced." }] },
    });
    expect(JSON.stringify(result)).not.toMatch(/private|handle|anonymous|internal-key|Teammate|another role|lesson/);
  });

  it("does not apply nearby advice across a goal or track cut, or substitute a distant moment", () => {
    const report = match();
    expect(coachingDigest(report, playerId, 36)?.moments[0].elapsedSeconds).toBe(36);
    expect(coachingDigest(report, playerId, 36)?.roleAtRequestedSecond).toBe("first");
    expect(coachingDigest(report, playerId, 33)).toMatchObject({ moments: [], roleAtRequestedSecond: "last" });
    expect(coachingDigest(report, playerId, 0)?.sequence).toBeUndefined();
    expect(coachingDigest(report, playerId, 300.1)?.roleAtRequestedSecond).toBeUndefined();
    report.suggestions = [note({ t: 35000 })];
    report.roles[0].spans[0].end = 34900;
    expect(coachingDigest(report, playerId, 34.5)).toMatchObject({ moments: [], roleAtRequestedSecond: "last" });
    report.suggestions = [note()];
    report.events = [{ t: 35500, label: "Blue goal" }];
    expect(coachingDigest(report, playerId, 35)?.moments).toEqual([]);
    report.events = [];
    report.frames = [{ t: 35500, cut: true, ball: null, cars: [] }];
    expect(coachingDigest(report, playerId, 35)?.moments).toEqual([]);
    expect(coachingDigest(report, playerId, 36.5)?.moments).toHaveLength(1);
  });

  it("reads an unmarked decision only with a continuous field and a stable role", () => {
    const report = match();
    report.suggestions = [];
    report.players = [
      { id: playerId, name: "private name", team: 0, linked: true, tracked: true },
      { id: other, name: "private teammate", team: 0, linked: true, tracked: true },
      ...["a","b"].map(id => ({ id, name: "unknown", team: 1 as const, linked: false, tracked: true })),
    ];
    report.frames = [500, 1100, 1800, 2200].map((x, i) => ({
      t: 35000 + i * 1000, ball: [0, -2000 + i * 300, 93],
      cars: [
        { id: playerId, p: [0, -2200 + i * 300, 17] },
        { id: other, p: [1200, -3800, 17] },
        { id: "a", p: [x, -1700, 17] },
        { id: "b", p: [0, 2500, 17] },
      ],
    }));
    const result = coachingDigest(report, playerId, 36)!;
    expect(result.moments).toMatchObject([{
      elapsedSeconds: 36, role: "first", title: "Take the space with the ball",
      cue: expect.stringMatching(/backed off/), evidence: { before: expect.any(String), after: expect.any(String) },
    }]);
    report.frames[2].cut = true;
    const cut = coachingDigest(report, playerId, 36)!.moments[0];
    expect(cut.title).toBe(result.moments[0].title);
    expect(cut.cue).toBe(result.moments[0].cue);
    expect(cut.evidence?.after).toBeUndefined();
    expect(cut.sequence?.after).toEqual([]);
    report.frames[2].cut = undefined;
    report.frames[0].cars.pop();
    expect(coachingDigest(report, playerId, 36)?.moments).toEqual([]);
  });

  it("looks up the requested second before a neighboring highlight and keeps both sides of the play", () => {
    const report = trackedMatch();
    report.suggestions = [note({ t: 37000, insight: { reference } })];
    const evidence = [
      { t: 25000, label: "Shot", playerId: "a" }, { t: 46000, label: "Shot", playerId },
    ];
    const result = coachingDigest(report, playerId, 36, report.frames, evidence)!;
    expect(result.moments).toHaveLength(1);
    const moment = result.moments[0], sequence = moment.sequence!;
    expect(moment.elapsedSeconds).toBe(36);
    expect(moment.reference).toBeUndefined();
    expect(sequence.before[0].elapsedSeconds).toBe(21);
    expect(sequence.before).toContainEqual({ elapsedSeconds: 25, text: "The other team took a shot." });
    expect(sequence.decision).toEqual([{ elapsedSeconds: 36, text: expect.stringMatching(/^The ball/) }]);
    expect(sequence.after).toContainEqual({ elapsedSeconds: 46, text: "Your team took a shot." });
    expect(sequence.after.at(-1)?.elapsedSeconds).toBe(51);
    expect(result.sequence).toBeUndefined();
    expect(JSON.stringify(result)).not.toMatch(/private|handle|unknown|Build-up ·|Decision ·|Afterward ·/);
    expect(report.suggestions[0].sequence).toBeUndefined();
  });

  it("uses the measured buildup at an unmarked time even when later samples cannot confirm a role span", () => {
    const report = trackedMatch();
    report.frames = report.frames.filter(f => f.t <= 36000);
    report.roles = [];
    const moment = coachingDigest(report, playerId, 36)!.moments[0];
    expect(moment).toMatchObject({ elapsedSeconds: 36, role: "first", title: "Take the space with the ball" });
    expect(moment.sequence?.before[0].elapsedSeconds).toBe(21);
    expect(moment.sequence?.after).toEqual([]);
  });

  it("does not infer advice from a paused or frozen lead-in, or use a later challenge to choose a cue", () => {
    const report = trackedMatch();
    const read = () => coachingDigest(report, playerId, 36)!.moments[0];
    const first = read();
    report.frames[18].cars[2].p = [100, -1610, 17];
    report.frames[18].ball = [0, -2400, 93];
    const changed = read();
    expect([changed.title, changed.cue, changed.compare]).toEqual([first.title, first.cue, first.compare]);
    expect(changed.evidence?.after).not.toBe(first.evidence?.after);
    report.events.push({ t: 18000, label: "Pause" });
    expect(read()).toBeUndefined();
    report.suggestions = [note()];
    expect(read().sequence).toBeUndefined();
    report.suggestions = [];
    report.events = [];
    report.frames[16] = { ...report.frames[17], t: 35000 };
    expect(read()).toBeUndefined();
  });

  it("keeps separate windows for each example and never substitutes an unrelated highlight", () => {
    const report = trackedMatch();
    report.suggestions = [
      note({ insight: { reference, forecast: reference } }),
      note({ t: 43000, title: "Switch sides", roleWorkup: undefined, insight: { reference } }),
    ];
    report.sequences = [{ playerId, title: "Unrelated", start: 1000, end: 2000,
      lesson: "Other decision", steps: [{ t: 1000, text: "Earlier." }] }];
    const result = coachingDigest(report, playerId)!;
    expect(result.moments.map(m => m.sequence?.decision[0].elapsedSeconds)).toEqual([36, 43]);
    expect(result.sequence).toBeUndefined();
    expect(JSON.stringify(result).split(reference)).toHaveLength(2);
  });

  it("reserves the full focused window before allocating space to history or secondary decisions", () => {
    const report = match();
    report.learning[0].focus = "Older advice. ".repeat(300);
    const text = "Complete observation. ".repeat(6);
    const steps = [21, 25, 28, 31, 36, 40, 43, 47, 51].map(t => ({ t: t * 1000, text: t + " " + text }));
    report.suggestions = [note({ insight: { reference }, sequence: {
      playerId, title: "Focused", start: 21000, end: 51000, decisionAt: 36000, steps, lesson: "Generic lesson",
    } }), note({ t: 78000, title: "Second", roleWorkup: undefined, detail: "Other cue. ".repeat(400) })];
    const result = coachingDigest(report, playerId)!;
    expect(result.moments).toHaveLength(1);
    const { before, decision, after } = result.moments[0].sequence!;
    expect([...before, ...decision, ...after]).toEqual(steps.map(s => ({ elapsedSeconds: s.t / 1000, text: s.text })));
    expect(result.moments[0].reference).toBe(reference);
    expect(Buffer.byteLength(JSON.stringify(result))).toBeLessThanOrEqual(6144);
  });

  it("preserves team adaptations and simulated alternatives without exposing the projected route", () => {
    const report = match();
    report.suggestions = [
      note({ t: 5000, title: "Protect the counter", decision: "adapt", detail: "Cover while your teammate attacks.",
        recordedChoice: "You also pushed up." }),
      note({ t: 76000, title: "Move wider", options: [{ label: "Support", outcome: "A pass could be open.",
        path: [{ car: [1234, 100, 17], ball: [100, 250, 93], t: 76000 }] }] }),
    ];
    const result = coachingDigest(report, playerId)!;
    expect(result.moments).toMatchObject([
      { title: "Protect the counter", recordedChoice: "You also pushed up.", cue: "Cover while your teammate attacks." },
      { title: "Move wider", alternatives: [{ action: "Support", detail: "A pass could be open." }] },
    ]);
    expect(JSON.stringify(result)).not.toMatch(/1234|path|reference|Take the space/);
  });

  it("retains measured role examples when no highlight was selected and preserves sparse counter-only coverage", () => {
    const report = match();
    report.suggestions = [];
    report.roleAnalysis = [{ playerId, groups: [{
      role: "first", scenario: "onBall", opportunities: 1, choices: { advancedWithBall: 1 },
      outcomes: { ballAdvanced: 1 }, afterChoice: { advancedWithBall: { ballAdvanced: 1 } },
      examples: [{ t: 36000, choice: "advancedWithBall", outcome: "ballAdvanced", outcomeMs: 2200, evidence,
        roleWorkup: { first: advice } }],
    }] }];
    expect(coachingDigest(report, playerId, 36)?.moments).toMatchObject([{
      recordedChoice: "advancedWithBall", observedFollowUp: { outcome: "ballAdvanced", seconds: 2.2 }, ...advice,
    }]);
    expect(coachingDigest(report, playerId, 5)?.moments).toEqual([]);
    const tracked = trackedMatch();
    tracked.roleAnalysis = report.roleAnalysis;
    const clip = coachingDigest(tracked, playerId)?.moments[0];
    expect(clip?.observedFollowUp?.seconds).toBe(2.2);
    expect(clip?.sequence?.before[0].elapsedSeconds).toBe(21);
    expect(clip?.sequence?.after.at(-1)?.elapsedSeconds).toBe(51);
    report.standardPitch = false;
    report.learning[0].currentSummary = "Two saves in the measured period.";
    const sparse = coachingDigest(report, playerId)!;
    expect(sparse.learning?.currentSummary).toBe(report.learning[0].currentSummary);
    expect(sparse.rotations).toBeUndefined();
    expect(sparse.moments).toEqual([]);
  });

  it("prioritizes reference evidence without reordering the report or truncating individual observations", () => {
    const report = match();
    const long = "Complete sentence. ".repeat(140);
    report.suggestions.unshift(...Array.from({ length: 10 }, (_, i) =>
      note({ t: (i + 1) * 1000, title: "Other " + i, detail: long, roleWorkup: undefined })));
    const result = coachingDigest(report, playerId)!;
    expect(result.moments[0].reference).toBe(reference);
    expect(result.moments[1].cue).toBe(long);
    expect(Buffer.byteLength(JSON.stringify(result))).toBeLessThanOrEqual(6144);
    expect(report.suggestions[0].t).toBe(1000);
  });
});
