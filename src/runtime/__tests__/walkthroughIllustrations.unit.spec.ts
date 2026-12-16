import type {
  Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player, WalkthroughSuggestion as Note,
} from "../walkthroughCoaching";
import { illustrateDecisions } from "../walkthroughIllustrations";
import { coachDecisions } from "../walkthroughDecisionCoach";
import { measuredPlay } from "../walkthroughMeasuredPlay";
import { explainRoles, reviewContext } from "../walkthroughRoles";

const players: Player[] = [
  { id: "me", team: 0, linked: true }, { id: "mate", team: 0, linked: false },
  { id: "near", team: 1, linked: false }, { id: "deep", team: 1, linked: false },
];
const t = 36000;
function carry(sampleMs = 1000): Frame[] {
  return Array.from({ length: 3000 / sampleMs + 1 }, (_, i) => {
    const seconds = (i * sampleMs - 1000) / 1000, y = -1000 + 500 * seconds;
    return {
      t: t + seconds * 1000, ball: [0, y, 93], cars: [
        { id: "me", p: [0, y - 140, 17], v: [0, 500, 0], facing: [0, 1], boost: 40 },
        { id: "mate", p: [-800, -3850, 17] },
        { id: "near", p: [1500 + seconds * 500, 600, 17] }, { id: "deep", p: [0, 3400, 17] },
      ],
    };
  });
}
function note(frames: Frame[], lineup = players, size = 2): Note {
  const i = frames.findIndex(f => f.t === t), frame = frames[i];
  const roster = new Map(lineup.map(p => [p.id, p])), side = lineup[0].team!;
  const context = reviewContext(frame, roster, "me", side, size);
  const scene = measuredPlay(frames, [], roster, size, frame.t - frames[i - 1].t).at(i, "me", side);
  const roleWorkup = explainRoles(frame, roster, "me", side, size, scene)!;
  const tip = context?.role && roleWorkup[context.role];
  return {
    context, decision: scene.adjustment ? "adapt" : undefined, detail: tip?.cue ?? "", kind: "decision",
    options: [], playerId: "me", roleWorkup, t, title: tip?.title ?? "",
  };
}
function illustrate(frames: Frame[], n = note(frames), events: Event[] = [], lineup = players, size = 2) {
  illustrateDecisions(lineup, frames, events, size, frames[1].t - frames[0].t, [n]);
  return n.options;
}

describe("one-second decision maps", () => {
  it("compares the illustrated gap with the actual one and keeps the plan independent of the result", () => {
    function review(release: boolean) {
      const frames = carry(250);
      if (release) for (const frame of frames) if (frame.t > t) frame.ball![1] += frame.t - t;
      const n = note(frames);
      illustrate(frames, n);
      coachDecisions(players, frames, [], 2, 250, [n]);
      return n;
    }
    const kept = review(false), released = review(true);
    expect(kept.coach?.observed).toContain("soft touch");
    expect(released.coach?.observed).toContain("harder touch");
    expect(kept.coach?.checkpoint).toContain("9.6 m");
    expect({ ...released.coach, observed: undefined }).toEqual({ ...kept.coach, observed: undefined });
    expect(kept.options).toEqual(released.options);
  });

  it.each([250, 1000])("illustrates a 0:36 carry in both touch weights at %i ms, retaining the decision", ms => {
    const frames = carry(ms), n = note(frames);
    const original = structuredClone(frames), advice = structuredClone(n.roleWorkup);
    const options = illustrate(frames, n);
    expect(n.roleWorkup).toEqual(advice);
    expect(n.title).toBe("Take the space with the ball");
    expect(frames).toEqual(original);
    expect(options.map(o => o.label)).toEqual(["Keep it close", "Play it ahead"]);
    for (const o of options) {
      expect(o).toMatchObject({ illustrated: true, contactAt: t });
      expect(o.path[0]).toEqual({ t, car: [0, -1140, 17], ball: [0, -1000, 93] });
      expect(o.path.length).toBeLessThanOrEqual(12);
      expect(o.path.at(-1)?.t).toBe(t + 1000);
      expect(o.path.every((p, i) => !i || p.t > o.path[i - 1].t)).toBe(true);
      expect(o.target?.p).toEqual(o.path.at(-1)?.ball);
      expect(o.outcome).toMatch(/could/);
      expect(o.path.every(p => p.car[1] < p.ball[1])).toBe(true);
    }
    expect(options[0].path.at(-1)!.ball[1]).toBe(-410);
    expect(options[1].path.at(-1)!.ball[1]).toBe(550);
    expect(illustrate(frames, n)).toHaveLength(2);
  });

  it("drives up to a moving ball and applies the impulse only on reaching it", () => {
    const frames = carry(250);
    for (const f of frames) f.cars[0].p[1] -= 90;
    const options = illustrate(frames);
    expect(options).toHaveLength(2);
    for (const { contactAt, path } of options) {
      expect(contactAt).toBeGreaterThan(t);
      const hit = path.find(p => p.t === contactAt)!;
      expect(hit.ball[1] - hit.car[1]).toBeLessThanOrEqual(156);
      for (const p of path.filter(p => p.t <= contactAt!)) {
        expect(p.ball[1]).toBe(Math.round(-1000 + (p.t - t) * 0.5));
      }
    }
    const noBoost = structuredClone(frames);
    noBoost.forEach(f => { f.cars[0].boost = 0; });
    const basic = illustrate(noBoost);
    expect(options[0]).toEqual(basic[0]);
    expect(options[1].contactAt!).toBeLessThan(basic[1].contactAt!);
  });

  it("distinguishes an open shot and gives the same view from orange's end", () => {
    const frames = carry();
    for (const f of frames) {
      f.ball![1] += 2700;
      f.cars[0].p[1] += 2700;
      f.cars[3].p[0] = -2300;
    }
    const shot = illustrate(frames)[0];
    expect(shot.label).toBe("Drive toward goal");
    const mirror = (p: Point): Point => [-p[0], -p[1], p[2]];
    for (const f of frames) {
      f.ball = mirror(f.ball!);
      for (const c of f.cars) c.p = mirror(c.p);
      f.cars[0].v = [0, -500, 0];
      f.cars[0].facing = [0, -1];
    }
    const flipped = players.map(p => ({ ...p, team: (1 - p.team!) as 0 | 1 }));
    const orange = illustrate(frames, note(frames, flipped), [], flipped)[0];
    expect(orange.label).toBe(shot.label);
    expect(orange.path.map(p => p.ball[1])).toEqual(shot.path.map(p => -p.ball[1]));
  });

  it("does not draw through a defender, and uses no later route or result as input", () => {
    const frames = carry();
    frames[1].cars[3].p = [0, 1050, 17];
    frames[0].cars[3].p = [0, 1050, 17];
    const options = illustrate(frames);
    expect(options.map(o => o.label)).toEqual(["Keep it close"]);
    frames[2].cars[0].p[0] = 1200;
    frames[2].cars[3].p[1] = -250;
    frames[2].ball![0] = -1500;
    expect(illustrate(frames, note(frames), [{ t: t + 1500, label: "Orange goal" }])).toEqual(options);
  });

  it("withholds the open-field illustration when a second opponent is closing", () => {
    const frames = carry();
    for (const f of frames) f.cars[3].p = [1200 - (f.t - t) * 0.7, f.ball![1], 17];
    const n = note(frames);
    expect(n.roleWorkup?.first?.title).toMatch(/gap closes/);
    expect(illustrate(frames, n)).toEqual([]);
  });

  it("omits the long release when the player's cover just moved up", () => {
    const frames = carry();
    for (const i of [2, 3, 4, 5]) {
      const prior = structuredClone(frames[0]);
      prior.t = t - 1000 * i;
      prior.ball![1] = -1000 - 500 * i;
      prior.cars[0].p[1] = prior.ball![1] - 140;
      frames.unshift(prior);
    }
    for (const f of frames) {
      f.cars[1].p = f.t < t ? [-800, f.ball![1] - 1000, 17] : [-1500, f.ball![1], 17];
    }
    const n = note(frames);
    expect(n.roleWorkup?.first?.advanced).toMatch(/cover returns/);
    expect(illustrate(frames, n).map(o => o.label)).toEqual(["Keep it close"]);
  });

  it.each(["cut", "gap", "future cut", "roster", "anonymous", "high", "wall", "turn", "pause", "goal", "execution"])(
    "omits unsupported %s previews", issue => {
      const frames = carry(), n = note(frames), events: Event[] = [], lineup = structuredClone(players);
      if (issue === "cut") frames[0].cut = true;
      if (issue === "gap") frames[0].t -= 1000;
      if (issue === "future cut") frames[2].cut = true;
      if (issue === "roster") frames[0].cars.pop();
      if (issue === "anonymous") lineup[0].linked = false;
      if (issue === "high") frames[1].ball![2] = 800;
      if (issue === "wall") frames.forEach(f => { f.cars[0].p[0] = f.ball![0] = 3980; });
      if (issue === "turn") frames[1].cars[0].facing = [0, -1];
      if (issue === "pause") events.push({ t: t - 500, label: "Pause" });
      if (issue === "goal") events.push({ t: t + 500, label: "Blue goal" });
      if (issue === "execution") n.kind = "execution";
      expect(illustrate(frames, n, events, lineup)).toEqual([]);
    });

  it("shows the last player's cover path without making up a touch", () => {
    const frames = carry();
    for (const [i, frame] of frames.entries()) {
      const y = -900 - i * 200;
      frame.ball = [0, y, 93];
      frame.cars[0] = { id: "me", p: [0, -3400 + 200 * i, 17], boost: 0, facing: [0, 1] };
      frame.cars[1].p = [2100, 1000, 17];
      frame.cars[2].p = [0, y + 300, 17];
    }
    const options = illustrate(frames);
    expect(options.map(o => o.label)).toEqual(["Contain the attacker"]);
    expect(options[0].contactAt).toBeUndefined();
    expect(options[0].path.every(p => p.car[1] < p.ball[1] - 500)).toBe(true);
    expect(options[0].target?.p).toEqual(options[0].path.at(-1)!.car);
    for (const f of frames) f.cars[1].p = [350, f.ball![1] - 100, 17];
    expect(illustrate(frames)[0].label).toBe("Keep cover");
  });

  it("models a teammate stepping up, withholding a recovery route that crosses their path", () => {
    const frames = carry();
    for (const [i, f] of frames.entries()) {
      f.ball = [0, 800, 93];
      f.cars[0] = { id: "me", p: [0, 200 - 200 * i, 17] };
      f.cars[1].p = [550, -1400 + 1150 * i, 17];
      f.cars[2].p = [840, 800, 17];
    }
    const n = note(frames);
    expect(n.decision).toBe("adapt");
    const [option] = illustrate(frames, n);
    expect(option.label).toBe("Give your teammate room");
    expect(option.contactAt).toBeUndefined();
    expect(option.path.at(-1)!.car[1]).toBeLessThan(-400);
    frames.forEach(f => { f.cars[1].p[0] = 180; });
    expect(illustrate(frames)).toEqual([]);
  });

  it("shows an outlet only with cover and a clear passing lane", () => {
    const lineup: Player[] = [...players,
      { id: "third", team: 0, linked: false }, { id: "thirdDefender", team: 1, linked: false }];
    const frames = carry();
    for (const f of frames) {
      const y = f.ball![1];
      f.cars[0] = { id: "me", p: [1000, y - 750, 17], facing: [0.6, 0.8], v: [360, 480, 0] };
      f.cars.push({ id: "third", p: [0, y - 230, 17] }, { id: "thirdDefender", p: [-2400, 3200, 17] });
    }
    const n = note(frames, lineup, 3);
    expect(n.roleWorkup?.support?.decision).toBe("outlet");
    const [option] = illustrate(frames, n, [], lineup, 3);
    expect(option.label).toBe("Offer a passing lane");
    expect(option.path.at(-1)!.car[0]).toBeGreaterThan(1250);
    expect(option.contactAt).toBeUndefined();
    frames[1].cars[2].v = [-1200, -1300, 0];
    expect(illustrate(frames, note(frames, lineup, 3), [], lineup, 3)).toEqual([]);
  });
});
