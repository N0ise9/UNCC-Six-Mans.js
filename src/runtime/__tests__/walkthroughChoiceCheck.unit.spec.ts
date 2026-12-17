import { checkChoices } from "../walkthroughChoiceCheck";
import type { Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player } from "../walkthroughCoaching";
import type { Moment } from "../walkthroughPlayForecast";
import type { TouchReview } from "../walkthroughTouches";

const players: Player[] = ["selected-car", "other-car", "rival-one", "rival-two"]
  .map((id, i) => ({ id, linked: !i, team: i < 2 ? 0 : 1 }));
const id = players[0].id;
const point = (x: number, y: number, z = 17): Point => [x, y, z];
function scene(position = point(0, -1200)): Frame[] {
  return [0, 1000, 2000].map((t, i) => {
    const positions = [
      [point(0, -1400), point(0, -1200), position][i],
      point(0, 200), point(0, [2050, 1200, 1300][i]), point(2200, 3800),
    ];
    return { ball: point(0, 500, 93), cars: players.map((p, j) => ({ id: p.id, p: positions[j] })), t };
  });
}
function move(approach: Moment["approach"], t = 1000): Moment {
  return { action: "Move inside.", approach, t, title: "Positioning", watch: "", why: "The shot is open." };
}
function plan() {
  const m = move("cover");
  const path = [{ p: point(0, 500, 93), t: 0 }, { p: point(0, 650, 93), t: 1200 }];
  m.forecast = { bounces: [], cue: "", path, source: "estimated", play: {
    car: [{ p: point(0, -1200), t: 0 }, { p: point(0, -600), t: 1200 }], label: "Turn in", path,
  } };
  return m;
}
function touch(t: number, approximate?: true): TouchReview {
  return { average: null, observed: 1, playerId: id, scored: 0, touches: [{ approximate, detail: "", score: null, t }] };
}
function check(frames: Frame[], m = move("cover"), events: Event[] = [], touches: TouchReview[] = []) {
  return checkChoices(players, frames, events, 2, 1000, touches, [{ playerId: id, moments: [m] }]);
}

describe("movement after a walkthrough decision", () => {
  it("compares the simulated car at the recorded time and explains a defender's approach before the decision", () => {
    const result = check(scene(point(0, -900)), plan());
    expect(result.byApproach.cover).toEqual({ different: 0, near: 1, unclear: 0, windows: 1 });
    expect(result.route).toEqual({ medianErrorM: 2, samples: 1 });
    expect(result.examples[0]).toMatchObject({ approach: "cover", elapsedMs: 1000, role: "last", t: 1000 });
    expect(result.examples[0].context).toMatch(/opponent closed.*8\.5 m/);
    expect(result.examples[0].observed).toContain("14 m behind");
    expect(JSON.stringify(result)).not.toMatch(/selected-car|other-car|rival-one|rival-two/);
  });

  it("separates driving in from a ball approaching a stationary defender", () => {
    const challenge = check(scene(point(0, 300)));
    expect(challenge.different).toBe(1);
    const rolling = scene();
    rolling[2].ball = point(0, -1040, 93);
    expect(check(rolling).unclear).toBe(1);
    expect(check(rolling, move("strike")).near).toBe(0);
  });

  it("mirrors the goal side and recognizes width independently of inside cover", () => {
    const frames = scene(point(1200, -100));
    const opposite = players.map(p => ({ ...p, team: p.team ? 0 as const : 1 as const }));
    const expected = check(frames, move("wide"));
    expect(expected.near).toBe(1);
    for (const f of frames) for (const p of [f.ball!, ...f.cars.map(c => c.p)]) p[1] *= -1;
    const result = checkChoices(opposite, frames, [], 2, 1000, [], [{ playerId: id, moments: [move("wide")] }]);
    expect(result).toEqual(expected);
  });

  it("rejects coincidental width or central cover too far from a play", () => {
    const frames = scene(point(3280, -4280));
    frames[0].cars[0].p = point(2600, -3370);
    frames[1].cars[0].p = point(3000, -3500);
    const result = check(frames, move("wide"));
    expect(result.unclear).toBe(1);
    expect(result.examples[0].observed).toMatch(/32\.8 m.*50 m to 58 m/);
    frames[0].cars[0].p = point(0, -3370);
    frames[1].cars[0].p = point(0, -3500);
    frames[2].cars[0].p = point(0, -4280);
    expect(check(frames).unclear).toBe(1);
  });

  it("requires the car to hold or enter the lane and vetoes a large departure from a simulated route", () => {
    const parked = scene();
    parked[2].ball = point(1300, 500, 93);
    expect(check(parked, move("wide")).unclear).toBe(1);
    const opening = scene(point(2050, -1000));
    opening[1].cars[0].p = point(1000, -100);
    expect(check(opening, move("wide")).unclear).toBe(1);
    const offRoute = check(scene(point(0, -1650)), plan());
    expect(offRoute.route.medianErrorM).toBe(9.5);
    expect(offRoute.unclear).toBe(1);
    expect(check(scene(point(0, -1300)), plan()).near).toBe(1);
  });

  it("selects examples from every comparison class even when similar plays fill the first windows", () => {
    const frames: Frame[] = [], moments: Moment[] = [];
    function add(approach: Moment["approach"], end: Point, next?: Point) {
      const position = scene(end), offset = moments.length * 4000;
      if (next) position[2].ball = next;
      for (const f of position) frames.push({ ...f, t: f.t + offset });
      moments.push(move(approach, 1000 + offset));
    }
    add("cover", point(0, -900));
    add("wide", point(1200, -100));
    add("follow", point(950, -1100), point(1450, 500, 93));
    add("block", point(0, 300));
    add("strike", point(0, 300));
    add("carry", point(0, 300));
    add("cover", point(0, 300));
    add("cover", point(0, 200));
    add("follow", point(0, 200));
    add("wide", point(0, -1000));
    const result = checkChoices(players, frames, [], 2, 1000, [], [{ playerId: id, moments }]);
    expect(result).toMatchObject({ different: 2, near: 6, unclear: 2, windows: 10 });
    expect(result.examples.map(e => e.comparison)).toEqual(["near","near","different","different","unclear","unclear"]);
  });

  it("marks only measured direction on a follow and avoids guessing when the ball barely moves", () => {
    const frames = scene(point(950, -1100)), m = move("follow");
    expect(check(frames, m).unclear).toBe(1);
    frames[2].ball = point(1450, 500, 93);
    expect(check(frames, m).near).toBe(1);
    frames[2].cars[0].p = point(-850, -1200);
    expect(check(frames, m).different).toBe(1);
  });

  it("measures separation after a timed touch and withholds judgement on uncertain or very late touches", () => {
    const frames = scene(point(0, 350)), m = move("carry");
    expect(check(frames, m, [], [touch(1500)]).near).toBe(1);
    frames[1].cars[0].p = point(0, 350);
    frames[2].ball = point(0, 2500, 93);
    expect(check(frames, m, [], [touch(1500)]).different).toBe(1);
    expect(check(frames, m, [], [touch(1950)]).unclear).toBe(1);
    expect(check(frames, m, [], [touch(1500, true)]).unclear).toBe(1);
    expect(check(frames, move("block"), [], [touch(1500)]).examples[0].observed).toContain("0.5 s");
  });

  it("distinguishes height gain from a confirmed ball contact", () => {
    const frames = scene(point(0, -1150, 820));
    for (const frame of frames) frame.ball = point(0, 500, 1200);
    const example = check(frames, move("strike")).examples[0];
    expect(example.comparison).toBe("near");
    expect(example.observed).toContain("rose to 8.2 m");
    expect(example.observed).not.toMatch(/touch|shot|jump/);
  });

  it("never extends a simulated route past its last position or through an earlier hit", () => {
    const m = plan();
    expect(check(scene(), m, [], [touch(1440)]).route.samples).toBe(0);
    m.forecast!.play!.contactAt = 700;
    expect(check(scene(), m).route.samples).toBe(0);
    delete m.forecast!.play!.contactAt;
    m.forecast!.play!.car[1].t = 880;
    expect(check(scene(), m).route).toEqual({ medianErrorM: null, samples: 0 });
  });

  it("excludes restarts, unknown and opponent touches, tracking gaps and missing rosters", () => {
    for (const label of ["Blue goal", "Kickoff", "Pause", "Demolition", "Touch"])
      expect(check(scene(), plan(), [{ label, t: 1950 }]).windows).toBe(0);
    expect(check(scene(), plan(), [{ label: "Shot", playerId: players[2].id, t: 2000 }]).windows).toBe(0);
    expect(check(scene(), plan(), [{ label: "Shot", playerId: players[2].id, t: 2001 }]).windows).toBe(1);
    const frames = scene();
    frames[2].cut = true;
    expect(check(frames).windows).toBe(0);
    frames[2].cut = false;
    frames[2].cars.pop();
    expect(check(frames).windows).toBe(0);
    expect(check(scene().slice(0, 2)).windows).toBe(0);
  });

  it("counts distinct intervals per linked car, even when reads repeat", () => {
    const frames = Array.from({ length: 10 }, (_, k) => {
      const f = scene()[1];
      f.t = k * 250;
      f.cars[1].p = point(k * 50, 200);
      return f;
    });
    const read = { playerId: id, moments: frames.map(f => move("cover", f.t)) };
    const checked = (roster: Player[]) => checkChoices(roster, frames, [], 2, 250, [], [read, read]);
    expect(checked(players).windows).toBe(2);
    expect(checked(players.map(p => ({ ...p, linked: false }))).windows).toBe(0);
    expect(checked(players.map(p => p.id === id ? { ...p, tracked: false } : p)).windows).toBe(0);
  });
});
