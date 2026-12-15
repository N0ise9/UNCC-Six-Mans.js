import type {
  WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player, WalkthroughCoachEvent as Event,
} from "../walkthroughCoaching";
import { learnMatch } from "../walkthroughLearningSamples";
import { WalkthroughTouches, type TouchReview } from "../walkthroughTouches";

const players: Player[] = [
  { id: "me", linked: true, team: 0 }, { id: "mate", linked: false, team: 0 },
  { id: "opp", linked: false, team: 1 }, { id: "other", linked: false, team: 1 },
];
const touching: TouchReview[] = [{
  playerId: "me", average: null, observed: 1, scored: 0,
  touches: [{ t: 36100, score: null, detail: "Contact" }],
}];
const decisions = (frames: Frame[], events: Event[] = [], hits: TouchReview[] = []) =>
  learnMatch(players, frames, events, 2, 1000, hits).flatMap(s => s.observations);
const linked = players.map(p => ({ ...p, linked: true }));
function replay(...hits: [id: string, t: number, nextTeam?: 0 | 1][]) {
  const ledger = new WalkthroughTouches();
  for (const [id, t, nextTeam] of hits) {
    const side = linked.find(p => p.id === id)!.team!;
    ledger.event(t, { kind: "replayCoach", seq: t, at: t, event: "touch", side, nextTeam }, id, id);
  }
  return ledger.finish(linked, [], true);
}
const withReplay = (frames: Frame[], reviews: TouchReview[]) =>
  learnMatch(linked, frames, [], 2, 1000, reviews).find(row => row.playerId === "me")?.observations[0];
const possession = (release = false) => [-350, 50, 600, 1110, 1630].map((y, i): Frame => ({
  t: 35000 + 1000 * i,
  ball: [0, release && i >= 2 ? y + 1150 : y, 93],
  cars: [
    { id: "me", p: [0, release && i >= 2 ? 0 : y - 150, 17] }, { id: "mate", p: [-700, -2950, 17] },
    { id: "opp", p: [2200, 3000, 17] }, { id: "other", p: [-1600, 3900, 17] },
  ],
}));
const defend = (close: boolean) => [-1100, -1500, -1920, -2450, -2900].map((y, i): Frame => ({
  t: 35000 + 1000 * i,
  ball: [0, close && i >= 3 ? (i - 3) * 1050 : y, 93],
  cars: [
    { id: "me", p: [0, close && i >= 2 ? -2460 : [-3500, -3250, -3250, -3550, -3850][i], 17] },
    { id: "mate", p: [2000, 900, 17] },
    { id: "opp", p: [0, y + 140, 17] }, { id: "other", p: [-1600, 3900, 17] },
  ],
}));
const offBall = (racing: boolean, push: boolean) => [250, 350, 600, 1100, 1750].map((y, i): Frame => ({
  t: 35000 + 1000 * i, ball: [0, y, 93],
  cars: [
    { id: "me", p: [0, i < 2 ? -1950 : push ? -900 : -2150, 17] },
    { id: "mate", p: [0, racing && i < 2 ? [-1300, -450][i] : y - 150, 17] },
    { id: "opp", p: [racing ? 750 : 2400, 400, 17] }, { id: "other", p: [-1600, 3900, 17] },
  ],
}));

describe("historical decisions on measured one-second tracks", () => {
  it("weighs anonymous opposing shots only if their whole observed interval follows the choice", () => {
    const read = (since: number, id = "opp") => learnMatch(players, possession(),
      [{ label: "Shot", playerId: id, since, t: since + 1000 }], 2, 1000, [])[0].observations[0];
    expect(read(37200).outcome).toBe("negative");
    expect(read(36800).outcome).toBe("positive");
    expect(read(37200, "untracked").outcome).toBe("positive");
  });
  it("keeps the match clock and separates an observed carry from a release with contact evidence", () => {
    const play = possession();
    const saved = JSON.stringify(play);
    expect(decisions(play)).toEqual([
      { t: 36000, role: "first", scenario: "onBall", choice: "keepClose", outcome: "positive" },
    ]);
    expect(JSON.stringify(play)).toBe(saved);
    expect(decisions(possession(true))).toEqual([]);
    expect(decisions(possession(true), [], touching)).toMatchObject([
      { t: 36000, scenario: "onBall", choice: "release", outcome: "neutral" },
    ]);
    const counter = (t: number): TouchReview[] => [{
      ...touching[0], touches: [{ ...touching[0].touches[0], t, approximate: true }],
    }];
    expect(decisions(possession(true), [], counter(36000))).toEqual([]);
    expect(decisions(possession(true), [], counter(37000))).toEqual([
      { t: 36000, role: "first", scenario: "onBall", choice: "release", outcome: "neutral" },
    ]);
  });

  it("uses an exact replay contact either side of the sampled decision, without dating counters or stale touches", () => {
    for (const t of [35750, 36000, 36300]) {
      expect(withReplay(possession(true), replay(["me", t]))).toEqual({
        t: 36000, role: "first", scenario: "onBall", choice: "release", outcome: "neutral", confirmed: true,
      });
      expect(withReplay(possession(), replay(["me", t]))).toMatchObject({ choice: "keepClose", confirmed: true });
    }
    for (const t of [35400, 36800, 38000]) {
      expect(withReplay(possession(true), replay(["me", t]))).toBeUndefined();
    }
    expect(withReplay(possession(true), replay(["mate", 36000]))).toBeUndefined();
    const counter = replay(["me", 35800]);
    counter[0].touches[0].approximate = true;
    expect(withReplay(possession(true), counter)).toBeUndefined();
    expect(withReplay(possession(), counter)?.confirmed).toBeUndefined();
  });

  it("learns a retained release between samples only when the next team has a bounded follow-up", () => {
    const play = possession(true);
    // The receiver can meet the pass between samples. Neither endpoint
    // alone shows sustained possession.
    play[1].cars[1].p = [-700, -1700, 17];
    play[2].cars[1].p = [-1050, 500, 17];
    play[3].cars[1].p = [-660, 1850, 17];
    play[4].cars[1].p = [300, 2240, 17];
    expect(withReplay(play, replay(["me", 35800, 0], ["mate", 38600]))).toEqual({
      t: 36000, role: "first", scenario: "onBall", choice: "release", outcome: "positive", confirmed: true,
    });
    for (const contacts of [
      replay(["me", 35800, 0]), replay(["me", 35800, 1]), replay(["me", 35800, 0], ["mate", 39750]),
      replay(["me", 35800, 0], ["mate", 36900]), replay(["me", 35800, 1], ["mate", 38600]),
    ]) {
      expect(withReplay(play, contacts)).toMatchObject({ choice: "release", outcome: "neutral" });
    }
    const counter = replay(["me", 35800, 0], ["mate", 38600]);
    counter[1].touches[0].approximate = true;
    expect(withReplay(play, counter)?.outcome).toBe("neutral");
  });

  it("requires territorial danger before counting an opponent follow-up against the team", () => {
    const danger = defend(false);
    danger[3].cars[2].p[0] = 1000;
    expect(decisions(danger)[0]).toMatchObject({ outcome: "neutral", scenario: "pressure" });
    const opposition = replay(["opp", 38900]);
    expect(withReplay(danger, opposition)).toEqual({
      t: 36000, scenario: "pressure", role: "last", choice: "hold", outcome: "negative", confirmed: true,
    });
    // Anonymous and conflicting contacts cannot corroborate a single sighting.
    expect(decisions(danger, [], opposition)[0].outcome).toBe("neutral");
    expect(withReplay(danger, replay(["opp", 38900], ["me", 38900]))?.outcome).toBe("neutral");
    const upfield = possession(true);
    upfield[4].cars[2].p = [100, 2780, 17];
    expect(withReplay(upfield, replay(["me", 36100, 1], ["opp", 38900]))?.outcome).toBe("neutral");
  });

  it("distinguishes an outcome confirmed by a later shot or goal from geometry alone", () => {
    const play = possession();
    expect(decisions(play)[0].confirmed).toBeUndefined();
    expect(decisions(play, [{ t: 36800, label: "Shot", playerId: "mate" }])[0].confirmed).toBeUndefined();
    expect(decisions(play, [{ t: 38100, label: "Shot", playerId: "mate" }])[0])
      .toMatchObject({ confirmed: true, outcome: "positive" });
    expect(decisions(play, [{ t: 38500, label: "Orange goal" }])[0])
      .toMatchObject({ confirmed: true, outcome: "negative" });
  });

  it("separates an already closing opponent from an opponent who starts moving after the decision", () => {
    const approaching = possession();
    approaching[0].cars[2].p = [2100, 50, 17];
    approaching[1].cars[2].p = [1200, 50, 17];
    approaching[2].cars[2].p = [1900, 1200, 17];
    expect(decisions(approaching)).toEqual([]);
    const late = possession();
    late[1].cars[2].p = [1200, 50, 17];
    late[0].cars[2].p = [1000, 50, 17];
    late[2].cars[2].p = [350, 500, 17];
    late[3].cars[2].p = [1250, 1600, 17];
    expect(decisions(late)[0]).toMatchObject({ t: 36000, scenario: "onBall", choice: "keepClose" });
  });

  it("uses a later shot or goal only to evaluate the result, never to define the decision", () => {
    const play = possession(true);
    const sameAction = { t: 36000, role: "first", scenario: "onBall", choice: "release", confirmed: true };
    const ownShot = { t: 37900, label: "Shot", playerId: "mate" };
    const theirShot = { t: 38100, label: "Shot", playerId: "opp" };
    expect(decisions(play, [ownShot], touching)).toEqual([{ ...sameAction, outcome: "positive" }]);
    expect(decisions(play, [theirShot], touching)).toEqual([{ ...sameAction, outcome: "negative" }]);
    expect(decisions(play, [ownShot, theirShot], touching)).toEqual([{ ...sameAction, outcome: "neutral" }]);
    expect(decisions(play, [{ ...ownShot, t: 36200 }], touching)[0].outcome).toBe("neutral");
    expect(decisions(play, [ownShot, { label: "Orange goal", t: 38500 }], touching))
      .toEqual([{ ...sameAction, outcome: "negative" }]);
    expect(decisions(play, [theirShot, { label: "Blue goal", t: 38500 }], touching))
      .toEqual([{ ...sameAction, outcome: "positive" }]);
    expect(decisions(play, [{ label: "Goal", t: 38500 }], touching)).toEqual([]);
    expect(decisions(play, [{ label: "Shot", t: 38500 }], touching)).toEqual([]);
  });

  it("measures a safe clearance or persisting danger after the response to pressure", () => {
    expect(decisions(defend(true))).toMatchObject([
      { role: "last", scenario: "pressure", choice: "closeDown", outcome: "positive" },
    ]);
    expect(decisions(defend(false))).toMatchObject([
      { role: "last", scenario: "pressure", choice: "hold", outcome: "negative" },
    ]);
    const mirrored = defend(true).map(f => ({
      ...f, ball: [0, -f.ball![1], 93] as Frame["ball"],
      cars: f.cars.map(c => ({ ...c, p: [c.p[0], -c.p[1], 17] as typeof c.p })),
    }));
    const orange = players.map(p => ({ ...p, team: (1 - p.team!) as 0 | 1 }));
    expect(learnMatch(orange, mirrored, [], 2, 1000, [])[0].observations).toEqual(decisions(defend(true)));
  });

  it("distinguishes a converging teammate from a teammate playing the ball with room", () => {
    for (const push of [true, false]) {
      for (const racing of [true, false]) {
        const [read] = decisions(offBall(racing, push));
        expect(read).toMatchObject({
          t: 36000, role: "last", scenario: racing ? "teammatePush" : "support", choice: push ? "push" : "cover",
        });
      }
    }
    const arriving = offBall(true, true);
    arriving[0].cars[1].p = [0, -450, 17];
    expect(decisions(arriving)).toEqual([]);
  });

  it("cannot learn from unknown or incomplete follow-through, unsupported formats or phase changes", () => {
    for (const size of [null, 0, 1, 3, 5]) expect(learnMatch(players, possession(), [], size, 1000, [])).toEqual([]);
    expect(learnMatch(players, possession(), [], 2, 2000, [])).toEqual([]);
    expect(learnMatch(players.map(p => ({ ...p, linked: false })), possession(), [], 2, 1000, [])).toEqual([]);
    const untracked = players.map(p => p.id === "opp" ? { ...p, tracked: false } : p);
    expect(learnMatch(untracked, possession(), [], 2, 1000, [])).toEqual([]);
    expect(decisions(possession().slice(0, 4))).toEqual([]);
    for (const label of ["Kickoff", "Pause", "Demolition", "Countdown"]) {
      expect(decisions(possession(), [{ label, t: 37500 }])).toEqual([]);
    }
    for (const issue of ["jump", "duplicate", "height", "missing", "cut", "gap"]) {
      const play = possession();
      if (issue === "jump") play[3].cars[2].p = [-3200, -2000, 17];
      if (issue === "duplicate") play[3].cars[2].id = "other";
      if (issue === "height") play[3].cars[2].p[2] = null;
      if (issue === "missing") play[3].cars.pop();
      if (issue === "cut") play[3].cut = true;
      if (issue === "gap") play.splice(3, 1);
      expect(decisions(play)).toEqual([]);
      expect(decisions(play, [{ label: "Blue goal", t: 38500 }])).toEqual([]);
    }
  });

  it("uses median measured speed and counts one long episode once, excluding resets and freezes", () => {
    const drive = Array.from({ length: 16 }, (_, i) => {
      const f = possession()[0];
      f.t = 1000 * i;
      f.ball![1] = -2800 + 390 * i;
      f.cars[0].p[1] = f.ball![1] - 150;
      return f;
    });
    const sample = learnMatch(players, drive, [], 2, 1000, []);
    expect(sample).toHaveLength(1);
    expect(sample[0].tempo).toBe(390);
    expect(sample[0].observations).toHaveLength(1);
    expect(learnMatch(players, drive.slice(0, 9), [], 2, 1000, [])[0].tempo).toBeNull();
    drive.forEach(f => { f.cars[0].v = [300, 400, 0]; });
    expect(learnMatch(players, drive, [], 2, 1000, [])[0].tempo).toBe(500);
    drive.forEach(f => { f.ball = [0, 0, 93]; });
    expect(learnMatch(players, drive, [{ label: "Kickoff", t: 0 }], 2, 1000, [])).toEqual([]);
  });

  it("supports denser duel tracks without using later role spans or counting an incomplete ending", () => {
    const drive = Array.from({ length: 15 }, (_, i): Frame => ({
      t: i * 250,
      ball: [0, -1000 + i * 170, 93],
      cars: [{ id: "me", p: [0, -1150 + i * 170, 17] }, { id: "opp", p: [2000, 2150, 17] }],
    }));
    expect(learnMatch(players, drive, [], 1, 250, [])[0].observations).toEqual([
      { t: 500, scenario: "onBall", role: "solo", choice: "keepClose", outcome: "positive" },
    ]);
    expect(learnMatch(players, drive.slice(0, -1), [], 1, 250, [])).toEqual([]);
  });
});
