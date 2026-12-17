import { ballMotion, collectCoach, type CoachMinute } from "../analyticsCoachIndex";
import { predictBallFlight } from "../walkthroughBallFlight";
import type { WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player,
  WalkthroughSuggestion as Note } from "../walkthroughCoaching";
import { coachDecisions } from "../walkthroughDecisionCoach";
import { arrival, drive, driver, onCourse } from "../walkthroughIntercept";
import type { LearnedGame } from "../walkthroughLearning";
import { livePlayReads } from "../walkthroughPlayForecast";
import { practiceRead } from "../walkthroughPracticeRead";
import { WalkthroughTimeline } from "../walkthroughTimeline";

const players: Player[] = ["driver", "partner", "challenger", "defender"].map((id, i) =>
  ({ id, linked: i === 0, team: i < 2 ? 0 : 1 }));
type Vec = [number, number, number];

function play(p: Vec = [0, -450, 17], v: Vec = [0, 700, 0], ball: Vec = [0, 0, 93], velocity: Vec = [0, 320, 0],
  boost = 55, mate: Vec = [-500, -3500, 17], opponent: Vec = [1000, 3450, 17]): Frame[] {
  return Array.from({ length: 5 }, (_, i) => {
    const s = i / 4 - 1, points: Vec[] = [p, mate, opponent, [-2600, 3490, 17]];
    return {
      ball: ball.map((x, axis) => x + velocity[axis] * s) as Vec,
      ballVelocity: velocity,
      cars: points.map((pt, k) => ({
        boost: k ? 45 : boost, facing: k < 2 ? [0, 1] : [0, -1],
        id: players[k].id, p: pt.map((x, axis) => x + (k ? 0 : v[axis] * s)) as Vec,
        v: k ? [0, 0, 0] : v,
      })),
      t: 1000 + s * 1000,
    };
  });
}
const read = (frames: Frame[], roster = players) => livePlayReads(roster, frames, [], 2, 250, [])[0].moments.at(-1)!;

describe("per-player, playhead coaching", () => {
  it("mirrors the first turn with the car's nose and saves boost for a controlled approach", () => {
    const frames = play(), car = frames[4].cars[0];
    const d = driver(car, frames[3], 1000)!;
    expect(drive(d, [1100, 800, 93], 800, true)?.firstInput).toMatch(/left/);
    expect(drive(d, [-1100, 800, 93], 800, true)?.firstInput).toMatch(/right/);
    expect(drive(d, [0, 1050, 93], 800, true)?.firstInput).toMatch(/Boost/);
    expect(drive(d, [0, 1050, 93], 800, true, 1100)?.firstInput).toBeUndefined();
    car.facing = [0, -1];
    car.v = [0, -700, 0];
    expect(drive(driver(car, frames[3], 1000)!, [1100, -1700, 93], 800, true)?.firstInput).toMatch(/right/);
    delete car.facing;
    expect(drive(driver(car, frames[3], 1000)!, [1100, -1700, 93], 800, true)?.firstInput).toBeUndefined();
  });

  it("offers an actual ball and car branch only after reaching the ball", () => {
    const frames = play();
    const row = read(frames), forecast = row.forecast!, branch = forecast.play!;
    expect(row.title).toMatch(/possession/i);
    expect(forecast.meet?.who).toBe("you");
    expect(branch.label).toMatch(/controlled/i);
    expect(branch.contactAt).toBeGreaterThan(forecast.meet!.t);
    expect(branch.car[0].p).toEqual(frames.at(-1)!.cars[0].p);
    expect(branch.car.at(-1)!.t).toBe(branch.contactAt);
    expect(branch.path.at(-1)!.t).toBeGreaterThan(branch.contactAt!);
    expect(branch.path.at(-1)!.p[1]).toBeGreaterThan(600);
    expect(JSON.stringify(row)).not.toMatch(/"driver"|"challenger"|"defender"|"partner"/);
  });

  it("keeps a later touch or goal out of both the read and simulated choice", () => {
    const frames = play(), earlier = read(frames);
    const last = structuredClone(frames[4]);
    last.t = 1250;
    last.ball = [-500, -500, 250];
    const future = [...frames, last];
    const result = livePlayReads(players, future, [{ label: "Orange goal", t: 1240 }], 2, 250, []);
    expect(result[0].moments.find(m => m.t === 1000)).toEqual(earlier);
    expect(result[0].moments.some(m => m.t === 1250)).toBe(false);
    const note: Note = { detail: "", kind: "decision", options: [], playerId: "driver", t: 1000, title: "" };
    coachDecisions(players, future, [], 2, 250, [note], [], result);
    expect(note.forecast).toEqual(earlier.forecast);
    expect(note.coach?.action).toEqual(earlier.action);
  });

  it("keeps pace on the inside when first to a ball going back toward our own end", () => {
    const frames = play([650, -120, 17], [-500, -840, 0], [-270, -760, 93],
      [-160, -520, 0], 20, [-400, 650, 17], [0, 1300, 17]);
    for (const f of frames) f.cars[0].facing = [-0.51, -0.86];
    const row = read(frames);
    expect(row.forecast?.meet?.who).toBe("you");
    expect(row.title).toMatch(/alongside/);
    expect(row.action).toContain("between");
    expect(row.forecast?.play?.contactAt).toBeUndefined();
  });

  it("paces a grounded catch when the fall is uncontested and abandons it for crossing traffic", () => {
    const frames = play([1000, 80, 17], [1556, -215, 0], [1512, -102, 1517],
      [1062, -279, -1391], 44, [350, 200, 17], [-550, 210, 17]);
    for (const f of frames) f.cars[0].facing = [0.99, -0.14];
    const row = read(frames);
    expect(row.title).toBe("Stay down for the catch");
    const path = row.forecast!.play!;
    expect(path.car.every(p => p.p[2] === 17)).toBe(true);
    expect(path.path.at(-1)!.t).toBe(path.car.at(-1)!.t);
    expect(path.contactAt).toBeUndefined();
    for (const f of frames) {
      f.cars[2].p = [2417, -1200 + (f.t - 1000), 17];
      f.cars[2].v = [0, 1000, 0];
    }
    expect(read(frames).title).not.toBe(row.title);
  });

  it("times a low jump off a bounce when there is a clear line into the other end", () => {
    const frames = play([3500, 1950, 17], [-1100, 1100, 0], [3100, 2450, 345],
      [-1400, 770, -420], 40, [550, 900, 17], [2400, 900, 17]);
    for (const f of frames) f.cars[0].facing = [-0.71, 0.71];
    const row = read(frames);
    expect(row.forecast?.meet?.who).toBe("you");
    expect(row.action).toMatch(/bounce.*Jump.*rises/);
  });

  it("plans the landing before a fast backboard rebound instead of assuming a stationary receiver", () => {
    const frames = play([-680, 3180, 140], [-540, 1920, -90], [-540, 3430, 650], [-340, 2100, 300],
      5, [0, 0, 17], [2600, 1100, 17]);
    const row = read(frames);
    expect(row.title).toBe("Land for the rebound");
    expect(row.action).toMatch(/turn across/);
    expect(row.why).toContain("19 m/s");
  });

  it("reads tilt from orientation and checks the landing surface instead of guessing from height", () => {
    const frames = play([300, -1400, 320], [600, 0, -520], [0, 0, 93], [0, 400, 0]);
    const car = frames[4].cars[0];
    car.q = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];
    const row = read(frames);
    expect(row.title).toBe("Set up the landing");
    expect(row.why).toContain("90°");
    expect(row.watch).toMatch(/powerslide/);
    car.q = [0, 0, 0, 1];
    expect(read(frames).title).not.toBe(row.title);
    delete car.q;
    expect(read(frames).title).not.toBe(row.title);
    car.q = [1, 0, 0, 0];
    frames.forEach(f => { f.cars[0].p[0] += 3220; });
    expect(read(frames).title).not.toBe(row.title);
  });

  it("never promises an immediate ground shot from an inverted car", () => {
    const frames = play();
    frames[4].cars[0].q = [1, 0, 0, 0];
    const row = read(frames);
    expect(row.title).toBe("Recover onto your wheels");
    expect(row.forecast?.meet?.who).not.toBe("you");
    expect(row.forecast?.play).toBeUndefined();
  });

  it("recognizes lift before the usual height cutoff without simulating a second launch", () => {
    const frames = play([0, -450, 17], [0, 700, 0], [0, 0, 500], [0, 260, 50]);
    const car = frames[4].cars[0];
    car.p[2] = 24;
    car.v = [0, 700, 304];
    const d = driver(car, frames[3], 1000)!;
    expect(drive(d, [0, -310, 72], 200, true)).toMatchObject({ mode: "aerial", launch: 0 });
    const row = read(frames);
    expect(row.title).toBe("Line up the takeoff");
    expect(row.forecast?.play?.launchAt).toBeUndefined();
    car.v[2] = 0;
    expect(read(frames).title).not.toBe(row.title);
  });

  it("chooses a timed aerial only when reachable and covered", () => {
    const air = (boost: number) => play([0, -1300, 17], [0, 1100, 0], [0, 0, 670], [0, 0, 200], boost);
    const row = read(air(55)), branch = row.forecast!.play!;
    expect(row.action).toMatch(/jump.*boost/i);
    expect(branch.launchAt).toBeLessThan(branch.contactAt!);
    expect(branch.car.at(-1)!.p[2]).toBeGreaterThan(400);
    expect(read(air(0)).action).not.toMatch(/jump|boost up/i);
    const noCover = air(55);
    noCover.forEach(f => { f.cars[1].p = [-2900, 1900, 17]; });
    expect(read(noCover).action).not.toMatch(/jump|boost up/i);
  });

  it("separates the shot without a touch from a simulated save", () => {
    const frames = play([0, -3700, 17], [0, 540, 0], [0, -1350, 93], [0, -1950, 0], 50, [-2100, 250, 17]);
    const row = read(frames), { goal, play: branch } = row.forecast!;
    expect(row.title).toMatch(/shot/i);
    expect(goal?.side).toBe(0);
    expect(branch?.contactAt).toBeLessThan(goal!.t);
    expect(branch?.goal).toBeUndefined();
    expect(branch!.path.at(-1)!.p[1]).toBeGreaterThan(-3000);
    for (const frame of frames) {
      for (const p of [frame.ball!, frame.ballVelocity!, ...frame.cars.flatMap(c => [c.p, c.v!, c.facing!])]) {
        p[0] *= -1;
        p[1] *= -1;
      }
    }
    const orange = read(frames, players.map(p => ({ ...p, team: p.team ? 0 : 1 })));
    expect(orange.forecast?.goal?.side).toBe(1);
    expect(orange.action).toBe(row.action);
  });

  it("finds a fast crossing between ordinary plot ticks", () => {
    const frame = play([0, 0, 17], [0, 2300, 0], [0, 620, 93], [0, -6000, 0]);
    const d = driver(frame[4].cars[0], frame[3], 1000)!;
    const hit = arrival(d, predictBallFlight(frame.slice(-2), [])!);
    expect(hit?.t).toBeGreaterThan(50);
    expect(hit?.t).toBeLessThan(100);
  });

  it("does not tell the player to dribble a fast ball already escaping to an opponent", () => {
    const frames = play([0, -250, 17], [0, 0, 0], [0, 0, 93], [0, 4000, 0], 70, undefined, [0, 3400, 17]);
    const row = read(frames.slice(-2));
    expect(row.forecast?.meet?.who).toBe("opponent");
    expect(row.title + row.action).not.toMatch(/possession|carry|ease off/i);
  });

  it("follows a fast lateral touch after landing, unless the second defender blocks the lane", () => {
    const frames = play([-900, -3600, 140], [820, 0, 60], [-500, -3500, 93], [2100, 0, 0],
      100, [-2000, -700, 17], [-1100, -3400, 70]).slice(-2);
    for (const f of frames) {
      delete f.ballVelocity;
      f.cars[0].facing = [0.5, 0.86];
      f.cars[2].v = [-630, -130, -130];
      delete f.cars[2].facing;
      f.cars[3].p = [-1050, 800, 17];
    }
    frames[0].ball = [-610, -3330, 275];
    frames[1].ballLeadIn = [{ ball: [-920, -3500, 93], t: 800 }];
    const touches = [{ average: null, observed: 1, playerId: "driver", scored: 0,
      touches: [{ detail: "", score: null, t: 800 }] }];
    const pick = () => livePlayReads(players, frames, [], 2, 250, touches)[0].moments[0];
    const row = pick();
    expect(row.title).toMatch(/Follow/);
    expect(row.action).toMatch(/Land.*wall.*upfield/);
    expect(row.why).toMatch(/moving away/);
    expect(row.forecast?.play?.car.at(-1)?.p[2]).toBe(17);
    expect(row.forecast?.play?.contactAt).toBeUndefined();
    for (const f of frames) f.cars[3].p = [1150, -3430, 17];
    expect(pick().approach).not.toBe("follow");
  });

  it("keeps a first player on the ball when the closest defender turns away in their half", () => {
    const frames = play([0, -2770, 17], [0, 420, 0], [0, -2550, 93], [0, 100, 0],
      45, [1700, -4020, 17], [0, -1600, 17]);
    for (const f of frames) {
      const challenger = f.cars[2];
      challenger.p[1] += (f.t - 1000) * 0.62;
      challenger.v = [0, 620, 0];
      challenger.facing = [0, 1];
    }
    const row = read(frames);
    expect(row.title).toContain("Carry");
    expect(row.why).toMatch(/turning away/);
    expect(row.action).not.toMatch(/goal line|back post|rotate/i);
    frames[4].cars[2].v = [0, -1200, 0];
    frames[4].cars[2].facing = [0, -1];
    expect(read(frames).title).not.toContain("Carry");
  });

  it("calls a close contest instead of assuming a free touch", () => {
    const row = read(play([0, -900, 17], [0, 1000, 0], undefined, undefined, 45, undefined, [0, 1100, 17]));
    expect(row.forecast?.meet?.who).toBe("contested");
    expect(row.forecast?.play?.contactAt).toBeUndefined();
    expect(row.action).toMatch(/goal side/);
  });

  it("does not count a teammate going for the ball as the spare defender", () => {
    const row = read(play([0, -2200, 17], [0, 900, 0], undefined, undefined, 44, [0, -200, 17]));
    expect(row.forecast?.meet?.who).toBe("teammate");
    expect(row.title).toContain("Cover");
    expect(row.action).toMatch(/Leave the first touch/);
  });

  it("abstains on missing cars, unsupported formats, cuts, and untracked or unauthorized players", () => {
    const frames = play();
    const rows = (p = players, size = 2) => livePlayReads(p, frames, [], size, 250, []);
    expect(rows(players, 3)).toEqual([]);
    expect(rows(players.map(p => ({ ...p, linked: false })))).toEqual([]);
    expect(rows(players.map(p => p.id === "partner" ? { ...p, tracked: false } : p))).toEqual([]);
    frames[3].cut = true;
    expect(rows()[0].moments.at(-1)!.t).toBe(500);
    frames.forEach(f => f.cars.pop());
    expect(rows()).toEqual([]);
  });

  it("uses position estimates on legacy frames and withholds them across a ledger touch", () => {
    const frames = play();
    frames.forEach(f => { delete f.ballVelocity; });
    expect(read(frames).forecast?.source).toBe("estimated");
    const touches = [{ average: null, observed: 1, playerId: "driver", scored: 0,
      touches: [{ detail: "", score: null, t: 960 }] }];
    const row = livePlayReads(players, frames, [], 2, 250, touches)[0].moments.at(-1)!;
    expect(row.forecast).toBeUndefined();
  });

  it("uses supported motion predictions to widen a possible challenge, never to assume a challenge disappeared", () => {
    const frames = play(), p = frames[4].cars[0];
    const prediction = { action: "turn", probability: 0.78, uncertainty: 150, x: 750, y: 250 };
    const target = { p: [750, 250, 93] as Vec, t: 1000 };
    expect(onCourse(driver(p, frames[0], 1000)!, target)).toBe(false);
    expect(onCourse(driver(p, frames[0], 1000, prediction)!, target)).toBe(true);
    expect(onCourse(driver(p, frames[0], 1000, { ...prediction, uncertainty: 1000 })!, target)).toBe(false);
    expect(onCourse(driver(p, frames[0], 1000, prediction)!, { p: [0, 250, 93], t: 1000 })).toBe(true);
  });
});

describe("learning from the recording and from prior games", () => {
  it("matches personal habits once per distinct earlier game with the same cover and role", () => {
    const state = Array(11).fill(0);
    const position = { role: "first" as const, scenario: "onBall" as const, state };
    const games: LearnedGame[] = Array.from({ length: 5 }, (_, i) => ({
      at: i * 350000, duration: 300000, samples: [{ observations: Array(6).fill({
        ...position, choice: "release", outcome: "negative", t: 15000,
      }), playerId: "member", tempo: null }], size: 2, source: "replay",
    }));
    expect(practiceRead(games, "member", 2)!(position)?.cue).toContain("lighter");
    expect(practiceRead(games, "member", 2)!({ ...position, role: "last" })).toBeUndefined();
    expect(practiceRead(games, "member", 3)).toBeUndefined();
    expect(practiceRead(games, "other", 2)).toBeUndefined();
    games[4].at = games[3].at;
    expect(practiceRead(games, "member", 2)).toBeUndefined();
  });

  it("retains measured ball physics internally without adding raw motion to the public frame payload", () => {
    const minutes = new Map<string, CoachMinute>();
    const record = { Arena: "Stadium_P", BallAngularVelocity: { X: 145, Y: 0, Z: -43 },
      BallLocation: { X: 0, Y: 700, Z: 93 }, BallVelocity: { X: 0, Y: 1200, Z: 0 },
      BlueCount: 1, Location: { X: 0, Y: 400, Z: 17 }, OrangeCount: 1, TeamNum: 0,
      kind: "replayPosition", utc: "2026-01-01T00:00:01.000Z" };
    collectCoach(minutes, { capture: "local", record, seq: 1 });
    const frame = Object.values([...minutes.values()][0].frames)[0];
    expect(frame.ballVelocity).toEqual([0, 1200, 0]);
    expect(frame.ballSpin).toEqual([1.45, 0, -0.43]);
    const slow = { BallAngularVelocity: { X: 0, Y: 3, Z: 0 } };
    expect(ballMotion(slow, true).ballSpin).toEqual([0, 0.03, 0]);
    expect(ballMotion(slow).ballSpin).toEqual([0, 3, 0]);
    expect(ballMotion({ BallAngularVelocity: { X: 600, Y: 600, Z: 0 } }, true).ballSpin).toBeUndefined();
    expect(ballMotion({ BallVelocity: { X: 0, Y: 12000, Z: 0 } }).ballVelocity).toBeUndefined();
    const timeline = new WalkthroughTimeline(4000, 1000, 1);
    timeline.personal(750, { ...frame, ball: [0, 400] }, "a", "Player", "one");
    timeline.personal(1000, frame, "a", "Player", "one");
    timeline.personal(1250, { ...frame, ballVelocity: [2000, 0, 0] }, "a", "Player", "one");
    timeline.context(1000, {
      ball: record.BallLocation, kind: "playerContext", opponents: [{ X: 0, Y: 3100, Z: 17 }],
      second: 1, self: record.Location, selfTeam: 0, teammates: [], utc: record.utc,
    }, "a", "Player", "one", new Map());
    let measured: Frame[] = [];
    const result = timeline.finish(false, undefined, frames => { measured = frames; });
    expect(measured[0].ballVelocity).toEqual(frame.ballVelocity);
    expect(measured[0].ballLeadIn).toEqual([{ ball: [0, 400, 93], t: 750 }]);
    expect(JSON.stringify(result.frames)).not.toMatch(/ballSpin|ballLeadIn|ballVelocity/);
  });
});
