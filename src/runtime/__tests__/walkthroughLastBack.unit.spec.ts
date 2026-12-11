import { reviewLastBack } from "../walkthroughRoleAnalysis";
import type { WalkthroughCoachFrame as Frame, WalkthroughCoachPoint as Point } from "../walkthroughCoaching";

const roster = [
  { id: "me", team: 0 as const, linked: true },
  { id: "mate", team: 0 as const, linked: false, tracked: true },
  { id: "opp", team: 1 as const, linked: false, tracked: true },
  { id: "opp2", team: 1 as const, linked: false, tracked: true },
];
const car = (id: string, x: number, y: number) => ({ id, p: [x, y, 18] as Point });
function play(action: "challenge" | "shadow") {
  return [0, 1000, 2000].map((t): Frame => ({
    t, ball: [500, t ? -2220 : -2000, 92],
    cars: [t ? action === "challenge" ? car("me", 1550, -2300) : car("me", -300, -4050) : car("me", -500, -3700),
      car("mate", -2400, -1700), car("opp", 500, t ? -2070 : -1790), car("opp2", 1800, 900)],
  }));
}

test("contrasts stepping out and staying goal-side with timed, grounded coaching examples", () => {
  const results = reviewLastBack(roster, [...play("challenge"), ...play("shadow").map(f => ({ ...f, t: f.t + 9000 }))],
    [], 2, 1000);
  expect(results).toHaveLength(1);
  expect(results[0]).toMatchObject({
    playerId: "me", observedSeconds: 4, opportunities: 2, challenge: 1, shadow: 1, unclear: 0,
    examples: [{ t: 0, decision: "challenge" }, { t: 9000, decision: "shadow" }],
  });
});

test("does not mistake missing players, cover, sparse tracking or kickoff for an exposed decision", () => {
  const raw = play("challenge");
  const check = (frames: Frame[], expected = 2) => reviewLastBack(roster, frames, [], expected, 1000)[0];
  expect(check(raw.map(f => ({ ...f, cars: f.cars.filter(c => c.id !== "mate") })))).toMatchObject({
    observedSeconds: 0, opportunities: 0,
  });
  expect(check(raw.map(f => ({ ...f, cars: [...f.cars.filter(c => c.id !== "mate"), car("mate", 100, -4100)] }))))
    .toMatchObject({ opportunities: 0 });
  expect(check(raw.map(f => ({ ...f, t: f.t * 2 })))).toMatchObject({ opportunities: 0 });
  expect(reviewLastBack(roster, raw, [{ t: 0, label: "Kickoff" }], 2, 1000)[0]).toMatchObject({ opportunities: 0 });
  expect(reviewLastBack(roster, raw, [], null, 1000)).toEqual([]);
});

test("mirrors both sides and does not assess players without a linked profile", () => {
  const invert = (p: Point): Point => [p[0], -p[1], p[2]];
  const reversed = roster.map(p => ({ ...p, team: (1 - p.team) as 0 | 1 }));
  const raw = play("shadow").map(f => ({ ...f, ball: invert(f.ball!),
    cars: f.cars.map(c => ({ ...c, p: invert(c.p) })) }));
  expect(reviewLastBack(reversed, raw, [], 2, 1000)).toMatchObject([{ playerId: "me", shadow: 1 }]);
  expect(reviewLastBack(reversed.map(p => ({ ...p, linked: false })), raw, [], 2, 1000)).toEqual([]);
});
