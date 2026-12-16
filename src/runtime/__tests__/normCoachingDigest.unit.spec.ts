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
    expect(coachingDigest(report, playerId, 36)?.moments).toEqual([]);
    report.frames[2].cut = undefined;
    report.frames[0].cars.pop();
    expect(coachingDigest(report, playerId, 36)?.moments).toEqual([]);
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
