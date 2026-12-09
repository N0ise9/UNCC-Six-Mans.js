import { summarizeTeamReplays, type TeamReplay } from "../analyticsCoachTeams";
import type { CoachFrame } from "../analyticsCoachIndex";

const epoch = Date.UTC(2026, 10, 20, 15);
const shared = "a".repeat(64);
function track(id: string, format = 2, offset = 0, side: 0 | 1 = 0, carLead = 300): TeamReplay {
  const frames: CoachFrame[] = [];
  for (let ms = 0; ms <= 90000; ms += 250) {
    const t = ms / 1000;
    const x = 2400 * Math.sin(t * 0.63),
      y = 2800 * Math.sin(t * 0.47);
    frames.push({
      seq: frames.length,
      at: epoch + ms + offset,
      source: "replay",
      arena: "Stadium_P",
      side,
      segment: 1,
      blue: format,
      orange: format,
      car: [x + (id === "a" ? 0 : 400), y + carLead],
      ball: [x, y],
    });
  }
  return {
    id,
    member: id,
    capture: id,
    format,
    at: epoch + offset,
    arena: "stadium_p",
    shared,
    series: null,
    ordinal: null,
    frames,
    events: [],
  };
}

describe("observed teammate spacing and linked series games", () => {
  it("aligns separately timed teammates and keeps pair coverage distinct from full-team exposure", () => {
    const a = track("a", 3),
      b = track("b", 3, 3000),
      c = track("c", 3, -2000, 0, -350);
    b.events.push({ kind: "replayCoach", event: "touch", at: epoch + 30000 + 3000, seq: 1, side: 0 });
    const partial = summarizeTeamReplays([a, b]).get("a")!.partners[0].games[0];
    expect(partial).toMatchObject({
      seconds: 91,
      averageSpacing: 400,
      bothAheadSeconds: 91,
      coveredSeconds: 0,
      fullTeamSeconds: 0,
      exposedSeconds: 0,
    });
    const complete = summarizeTeamReplays([a, b, c]).get("a")!.partners;
    expect(complete.find((p) => p.id === "b")!.games[0]).toMatchObject({ fullTeamSeconds: 91, exposedSeconds: 0 });
    expect(complete.find((p) => p.id === "b")!.games[0]).toMatchObject({ partnerTouches: 1, coveredPartnerTouches: 0 });
    const defense = summarizeTeamReplays([a, b, c])
      .get("c")!
      .partners.find((p) => p.id === "b")!.games[0];
    expect(defense).toMatchObject({ partnerTouches: 1, coveredPartnerTouches: 1 });
    expect(complete.find((p) => p.id === "c")!.games[0]).toMatchObject({ coveredSeconds: 91, bothAheadSeconds: 0 });
  });

  it("requires motion evidence and distinct owners, and never bridges missing telemetry", () => {
    const a = track("a"),
      b = track("b"),
      opponent = track("c", 2, 0, 1);
    const unrelated = track("other");
    unrelated.shared = "b".repeat(64);
    const stalled = track("stalled");
    stalled.frames.forEach((f) => {
      f.ball = [0, 0];
    });
    b.frames = b.frames.filter((f) => f.at <= epoch + 20000 || f.at >= epoch + 30000);
    const partners = summarizeTeamReplays([a, b, opponent, unrelated, stalled]).get("a")!.partners;
    expect(partners.map((p) => p.id)).toEqual(["b"]);
    expect(partners[0].games[0]).toMatchObject({ seconds: 82, fullTeamSeconds: 82, exposedSeconds: 82 });
    expect(summarizeTeamReplays([a, b, { ...b, capture: "duplicate" }]).get("a")!.partners).toHaveLength(0);
  });

  it("recognizes legacy tracks only with a long matching moving-ball path", () => {
    const a = track("a"),
      b = track("b");
    a.shared = b.shared = null;
    expect(summarizeTeamReplays([a, b]).get("a")!.partners).toHaveLength(1);
    b.frames.forEach((f) => {
      f.ball = [-f.ball![0], f.ball![1]];
    });
    expect(summarizeTeamReplays([a, b]).get("a")!.partners).toHaveLength(0);
  });

  it("uses explicit series ordinals and leaves missing games and measurements missing", () => {
    const game3 = track("a");
    game3.series = "post";
    game3.ordinal = 3;
    const game1 = { ...track("a"), capture: "first", series: "post", ordinal: 1, frames: [] };
    const unrelated = { ...track("a"), capture: "unknown" };
    const review = summarizeTeamReplays([game3, game1, unrelated]).get("a")!;
    expect(review.series[0].games.map((g) => g.game)).toEqual([1, 3]);
    expect(review.series[0].games[0]).toMatchObject({ seconds: 0, kickoffs: 0, medianRecoverySeconds: null });
    expect(review.series[0].games[1]).toMatchObject({ seconds: 91, aheadSeconds: 91 });
  });
});
