import { simulateBallFlight } from "../walkthroughBallFlight";
import type { WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player } from "../walkthroughCoaching";
import { checkForecasts } from "../walkthroughForecastCheck";
import { driver, estimatePosition } from "../walkthroughIntercept";
import type { LiveRead } from "../walkthroughPlayForecast";
import type { TouchReview } from "../walkthroughTouches";

const players: Player[] = [{ id: "a", linked: true, team: 0 }, { id: "b", linked: true, team: 1 }];
function game(): Frame[] {
  return [0, 250, 500, 750, 1000, 1250].map(t => ({
    ball: [(t - 250) * 0.4, 0, 93], ballVelocity: [400, 0, 0],
    cars: [{ id: "a", p: [0, -820 + t * 1.2, 17], v: [0, 1200, 0] },
      { id: "b", p: [2000, 2500, 17], v: [0, 0, 0] }], t,
  }));
}

function race(t = 250, who: "you" | "opponent" | "contested" = "you", playerId = "a"): LiveRead {
  return { moments: [{ action: "", forecast: { bounces: [], cue: "",
    meet: { p: [200, 0, 93], t: 350, who }, path: [{ p: [0, 0, 93], t: 0 }, { p: [400, 0, 93], t: 1000 }],
    source: "measured" }, t, title: "", watch: "", why: "" }], playerId };
}

describe("offline walkthrough forecast checks", () => {
  it("checks 3D distance at the observed time without fitting the prediction to that observation", () => {
    const frames: Frame[] = [
      { ball: [-125, 0, 795], cars: [], t: 0 },
      { ball: [0, 0, 800], ballVelocity: [1000, 0, 0], cars: [], t: 125 },
      { ball: [112, 0, 796], cars: [], t: 237 },
      { ball: simulateBallFlight([0, 0, 800], [1000, 0, 0], 259)!.path.at(-1)!.p, cars: [], t: 384 },
    ];
    const check = () => checkForecasts([], frames, [], null, 125, [], []);
    const { ball, motion } = check();
    expect(ball[0]).toMatchObject({ better: 1, exact: 0, horizonMs: 250, maxOffsetMs: 9, medianLeadMs: 259,
      medianM: 0, p90M: 0, samples: 1 });
    expect(ball[0].linearMedianM).toBeGreaterThan(0.2);
    expect(ball[1]).toMatchObject({ horizonMs: 500, maxOffsetMs: null, medianM: null, samples: 0 });
    expect(motion[0].samples).toBe(0);
    frames[3].ball![2]! += 100;
    expect(check().ball[0].medianM).toBe(1);
  });

  it("never fills in missing positions on a one-second track, and keeps losses to straight-line extrapolation", () => {
    const frames: Frame[] = [0, 1000, 2000].map(t => ({ ball: [t, 0, 93], cars: [], t }));
    const { ball } = checkForecasts([], frames, [], null, 1000, [], []);
    expect(ball.map(row => row.samples)).toEqual([0, 0, 1]);
    expect(ball[2]).toMatchObject({ better: 0, exact: 1, linearMedianM: 0, linearP90M: 0, medianLeadMs: 1000 });
    expect(ball[2].medianM).toBeGreaterThan(0);
  });

  it("stops at touches through the endpoint and discloses why comparisons could not be made", () => {
    const frames = game().slice(0, 4);
    delete frames[2].ballVelocity;
    const { ball } = checkForecasts(players, frames, [{ label: "Shot", t: 500 }], 1, 250, [], []);
    expect(ball[0]).toMatchObject({ excluded: { contact: 1, noPrediction: 1, unobserved: 1 }, samples: 0 });
    expect(ball[1]).toMatchObject({ excluded: { contact: 1 }, samples: 0 });
  });

  it("starts from measured post-touch velocity and rejects even a submillisecond later contact", () => {
    const frames = game().slice(0, 3);
    const tally = (t: number) => checkForecasts(players, frames, [{ label: "Touch", playerId: "a", t }],
      1, 250, [], []).ball[0];
    expect(tally(250).samples).toBe(1);
    expect(tally(250.4)).toMatchObject({ excluded: { contact: 1 }, samples: 0 });
    expect(tally(500.4).samples).toBe(1);
  });

  it("refuses to score through a reset, a recording gap, a substituted player or a missing coordinate", () => {
    const changes: ((frames: Frame[]) => void)[] = [
      frames => { frames[2].cut = true; }, frames => { frames.splice(2, 1); },
      frames => { frames[2].cars[1].id = "other"; }, frames => { frames[2].ball![2] = null; },
      frames => { frames[2].ball![0] = 2600; },
    ];
    for (const change of changes) {
      const frames = game();
      change(frames);
      const check = checkForecasts(players, frames, [{ label: "Touch", playerId: "a", t: 650 }], 1, 250, [], [race()]);
      expect(check.ball[2].samples).toBe(0);
      expect(check.contacts).toMatchObject({ excluded: { discontinuity: 1 }, samples: 0 });
    }
    const paused = checkForecasts(players, game(), [{ label: "Pause", t: 400 }], 1, 250, [], []);
    expect(paused.ball.every(row => row.samples === 0)).toBe(true);
    expect(paused.ball[0].excluded.discontinuity).toBeGreaterThan(0);
  });

  it("counts the first forecast per contact just once across linked perspectives and overlapping windows", () => {
    const hits = [{ label: "Touch", playerId: "a", t: 650 }, { label: "Shot", playerId: "a", t: 650 }];
    const ledger: TouchReview = { average: null, observed: 1, playerId: "a", scored: 0,
      touches: [{ detail: "", score: null, t: 650 }] };
    const predictions = [race(500, "opponent"), race(250, "opponent", "b"), race()];
    const check = () => checkForecasts(players, game(), hits, 1, 250, [ledger], predictions).contacts;
    expect(check()).toMatchObject({ correct: 1, excluded: { duplicate: 2 }, medianErrorMs: 50,
      medianLeadMs: 400, p90ErrorMs: 50, samples: 1 });
    predictions.reverse();
    expect(check().correct).toBe(1);
    const wrong = checkForecasts(players, game(), hits, 1, 250, [], [race(250, "opponent")]);
    expect(wrong.contacts).toMatchObject({ correct: 0, samples: 1 });
  });

  it("leaves unknown, ambiguous, approximate, contested and out-of-window encounters unscored", () => {
    const ledger: TouchReview = { average: null, observed: 1, playerId: "b", scored: 0,
      touches: [{ approximate: true, detail: "", score: null, t: 630 }] };
    const known = { label: "Touch", playerId: "a", t: 650 };
    const uncertain = checkForecasts(players, game(), [known], 1, 250, [ledger], [race(), race(250, "contested")]);
    expect(uncertain.contacts).toMatchObject({ excluded: { contested: 1, unlabeled: 1 }, medianErrorMs: null,
      samples: 0 });
    for (const events of [[], [{ ...known, t: 1500 }], [known, { ...known, playerId: "b" }],
      [known, { label: "BallHit", t: 400 }]]) {
      expect(checkForecasts(players, game(), events, 1, 250, [], [race()]).contacts.samples).toBe(0);
    }
  });

  it("distinguishes following the starting velocity from reaching the projected ground-ball corridor", () => {
    const frames = game().slice(0, 3);
    const check = () => checkForecasts(players, frames, [], 1, 250, [], []).motion[0];
    expect(check()).toMatchObject({ commits: { truePositive: 1 }, continued: 1, headingSamples: 1, medianM: 0 });
    frames[2].cars[0].p = [-300, -520, 17];
    expect(check()).toMatchObject({ commits: { falsePositive: 1 }, continued: 0, headingSamples: 1,
      medianM: 2.121, p90M: 4.243, samples: 2 });
  });

  it("compares decaying acceleration against constant speed on the same linked cars, including fallbacks", () => {
    const frames = game().slice(0, 3);
    frames[0].cars[0].v = [0, 900, 0];
    frames[0].cars[0].p = [0, -783, 17];
    frames[2].cars[0].p = [0, -185, 17];
    const d = driver(frames[1].cars[0], frames[0], 250)!;
    const estimate = estimatePosition(d, 250);
    expect(estimate.adjusted).toBe(true);
    expect(estimate.linear).toEqual([0, -220, 17]);
    expect(estimate.p[1]).toBeGreaterThan(-220);
    expect(estimate.p[1]).toBeLessThan(-182);
    const check = () => checkForecasts(players, frames, [], 1, 250, [], []).motion[0];
    expect(check()).toMatchObject({ adjustedSamples: 1, improved: 1, medianM: 0.175, p90M: 0.35, samples: 2 });
    expect(check().projectedMedianM).toBeLessThan(check().medianM!);
    expect(check().projectedP90M).toBeLessThan(check().p90M!);
    frames[2].cars[0].p = [0, -220, 17];
    expect(check()).toMatchObject({ adjustedSamples: 1, improved: 0, medianM: 0, samples: 2 });
    expect(check().projectedMedianM).toBeGreaterThan(0);
  });

  it("continues a measured turn across the angle wrap with decaying steering and bounded speed", () => {
    const frames = game(), prior = frames[0].cars[0], now = frames[1].cars[0];
    prior.p = [500, 0, 17];
    prior.v = [-1980, 200, 0];
    prior.facing = [-0.995, 0.1];
    now.p = [5, 0, 17];
    now.v = [-1980, -200, 0];
    now.facing = [-0.995, -0.1];
    const d = driver(now, frames[0], 250)!;
    const { p, adjusted, linear } = estimatePosition(d, 1000);
    expect(adjusted).toBe(true);
    expect(p[1]).toBeLessThan(linear[1]);
    expect(p[1]).toBeGreaterThan(-800);
    expect(Math.hypot(p[0] - 5, p[1])).toBeLessThanOrEqual(2300);
    expect(p[2]).toBe(17);
  });

  it("uses only the initial velocity during a gap, in the air, on a jump in speed, or without supporting data", () => {
    const changes: ((frames: Frame[]) => void)[] = [
      frames => { delete frames[0].cars[0].v; },
      frames => { delete frames[1].cars[0].v; },
      frames => { frames[0].cut = true; },
      frames => { frames[0].t = -300; },
      frames => { frames[1].cars[0].p[2] = 160; },
      frames => { frames[0].cars[0].v![2] = -500; },
      frames => { frames[0].cars[0].v![1] = 2300; },
      frames => { frames[0].cars[0].p[0] = 1000; },
    ];
    for (const change of changes) {
      const frames = game();
      frames[0].cars[0].v = [0, 900, 0];
      change(frames);
      const d = driver(frames[1].cars[0], frames[0], 250)!;
      const { adjusted, linear, p } = estimatePosition(d, 400);
      expect(adjusted).toBe(false);
      expect(p).toEqual(linear);
    }
  });
});
