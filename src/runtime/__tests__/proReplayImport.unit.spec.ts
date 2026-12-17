import { isTrainingRejection, prepareProReplay } from "../proReplayImport";

const digest = "a".repeat(64);
const guid = "6ABCDEF0-9ABC-1234-1111-222233334444";

function match() {
  const players = [{ id: "seat-blue", name: "private-1", team: 0 }, { id: "seat-orange", name: "private-2", team: 1 }];
  const frames = Array.from({ length: 65 }, (_, i) => {
    const x = Math.round(1000 * Math.sin(i / 2));
    return { t: 1000 * i, ball: [x, 500, 93], cars: [
      { id: players[0].id, p: [x, 300, 17] }, { id: players[1].id, p: [-x, 3500, 17] },
    ] };
  });
  return {
    arena: "Stadium_P", events: [{ label: "Touch", playerId: players[0].id, t: 1000 }],
    frames, matchId: guid, players, size: 1, startedAt: Date.UTC(2025, 0, 1), version: 1,
  };
}

describe("manual training preparation", () => {
  it("stores only pooled movement and anonymous decisions with reduced states", () => {
    const game = match();
    const row = prepareProReplay(game, digest);
    expect(row.motion.rows.length).toBeGreaterThan(0);
    expect(row.observations.length).toBeGreaterThan(0);
    expect(row.observations.every(o => o.state?.length === 11)).toBe(true);
    expect(row.observations.some(o => o.buildup?.length === 6)).toBe(true);
    expect(row).toMatchObject({ at: game.startedAt, duration: 64000, fileHash: digest, size: 1 });
    const saved = JSON.stringify(row);
    expect(saved).not.toMatch(/private|seat-|playerId|players|frames|cars|arena|matchId|Stadium/);
    expect(saved).not.toContain(guid);
  });

  it("identifies other recordings by the match ID and falls back to file identity", () => {
    const game = match(), other = "b".repeat(64);
    const alternate = { ...game, matchId: guid.replaceAll("-", "").toLowerCase() };
    expect(prepareProReplay(game, digest).gameKey).toBe(prepareProReplay(alternate, other).gameKey);
    const old = { ...game, matchId: null };
    const first = prepareProReplay(old, digest);
    expect(first.gameKey).not.toBe(prepareProReplay(old, other).gameKey);
    expect(first.gameKey).toBe(prepareProReplay({ ...old, matchId: "0".repeat(32) }, digest).gameKey);
    expect(() => prepareProReplay(game, "filename")).toThrow(/digest/);
  });

  it("allows for unknown local time zones and rejects invalid or future dates", () => {
    const old = { ...match(), startedAt: null, date: "2023-01-30 18-23-40" };
    const row = prepareProReplay(old, digest);
    expect(row.at + row.duration).toBe(Date.UTC(2023, 0, 31, 6, 23, 40));
    for (const date of ["", "2023-02-30 18-23-40", "2099-01-01 00-00-00"]) {
      expect(() => prepareProReplay({ ...old, date }, digest)).toThrow(/date/);
    }
    expect(() => prepareProReplay({ ...old, startedAt: Date.now() + 100000 }, digest)).toThrow(/date/);
  });

  it("uses both tracked sections of an unfinished match without assigning a goal from a gap", () => {
    const game = match();
    const frames = game.frames.filter(f => f.t <= 30000 || f.t >= 37000)
      .map(f => f.t === 37000 ? { ...f, cut: true } : f);
    const partial = { ...game, frames, partial: true };
    const withGap = prepareProReplay({ ...partial, events: [
      ...game.events, { label: "Blue goal", t: 30500 }, { label: "Orange goal", t: 64500 },
    ] }, digest);
    expect(withGap.duration).toBe(64500);
    expect(withGap.gameKey).toBe(prepareProReplay(game, "b".repeat(64)).gameKey);
    expect(withGap.observations).toEqual(prepareProReplay(partial, digest).observations);
    expect(withGap.observations.some(o => o.t <= 27000)).toBe(true);
    expect(withGap.observations.some(o => o.t > 37000)).toBe(true);
    expect(withGap.observations.every(o => o.t <= 27000 || o.t > 37000)).toBe(true);
    expect(withGap.observations.some(o => o.t > 15000 && o.t < 30000 && !o.followUp)).toBe(true);
    const tracked = prepareProReplay({ ...game, partial: true, events: [{ label: "Blue goal", t: 30500 }] }, digest);
    expect(tracked.observations.some(o => o.followUp?.kind === "goal")).toBe(true);
  });

  it("requires real movement and never uses a frozen or missing tail as a consequence", () => {
    const game = match();
    const frozen = (end: number) => game.frames.map((f, i) => i <= end ? f : { ...game.frames[end], t: f.t });
    const partial = { ...game, partial: true };
    expect(() => prepareProReplay({ ...partial, frames: frozen(29) }, digest)).toThrow(/continuous/);
    const cutoff = prepareProReplay({ ...partial, frames: game.frames.slice(0, 38) }, digest);
    expect(cutoff.observations.length).toBeGreaterThan(0);
    expect(cutoff.observations.every(o => o.t <= 34000 && (!o.followUp || o.t <= 22000))).toBe(true);
    for (const flag of [true, false]) {
      const row = prepareProReplay({ ...game, partial: flag, frames: frozen(37) }, digest);
      expect(row.observations).toEqual(cutoff.observations);
      expect(row.motion).toEqual(cutoff.motion);
    }
  });

  it("checks total motion coverage across usable runs and emits a stable rejection code", () => {
    const game = match();
    const frames = game.frames.filter(f => f.t <= 15000 || f.t >= 50000);
    const partial = { ...game, frames, partial: true };
    const both = game.frames.filter(f => f.t <= 15000 || f.t >= 49000);
    const row = prepareProReplay({ ...partial, frames: both }, digest);
    expect(row.duration).toBe(64000);
    let reason;
    try { prepareProReplay(partial, digest); } catch (error) { reason = error; }
    expect(isTrainingRejection(reason)).toBe(true);
    expect(reason).toMatchObject({ code: "continuity" });
    const isolated = game.frames.map((f, i) => ({ ...f, t: f.t + Math.floor(i / 2) * 2000 }));
    expect(() => prepareProReplay({ ...partial, frames: isolated }, digest)).toThrow(/continuous/);
  });

  it("rejects invalid rosters, nonstandard modes, interrupted tracks and unknown actors", () => {
    const game = match();
    for (const change of [
      { size: 2 }, { arena: "hoops" }, { version: 2 }, { partial: "yes" },
      { players: game.players.map(p => ({ ...p, id: "same" })) },
      { players: game.players.map(p => ({ ...p, team: 1 })) },
      { events: [{ t: 10000, label: "Shot", playerId: "unknown" }] },
      { frames: game.frames.map(f => ({ ...f, cut: true })) },
      { frames: game.frames.map(f => ({ ...f, t: 1 })) },
      { frames: game.frames.map(f => ({ ...f, ball: [NaN, 2, 3] })) },
      { frames: game.frames.map(f => ({ ...f, cars: [f.cars[0], f.cars[0]] })) },
      { frames: game.frames.slice(0, 30) },
    ]) expect(() => prepareProReplay({ ...game, ...change }, digest)).toThrow();
  });
});
