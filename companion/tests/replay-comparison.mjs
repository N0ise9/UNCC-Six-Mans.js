import assert from "node:assert/strict";
import test from "node:test";
import { compareReplay, controlObservations } from "../../scripts/compare-replay.mjs";

function fixture() {
  const players = [{ id: "b0", linked: true, team: 0 }, { id: "o0", linked: false, team: 1 }];
  const frames = Array.from({ length: 26 }, (_, i) => {
    const t = 125 * i, observedMs = t - (i % 2) * 15;
    return { t, observedMs, clock: 300 - Math.floor(t / 1000),
      ball: [0, 500 + observedMs * 0.5, 93], ballVelocity: [0, 500, 0], ballSpin: [-5.4, 0, 0],
      cars: [
        { id:"b0", p:[0, observedMs * 0.6, 17], facing:[0,1], v:[0,600,0], boost:55,
          q:[0,0,Math.SQRT1_2,Math.SQRT1_2], controls: { Steer: 128, Boosting: i >= 6 && i < 12 } },
        { id:"o0", p:[900,4100,17], v:[0,0,0], facing:[0,-1], boost:40 },
      ] };
  });
  return { players, frames, size: 1, sampleMs: 125, events: [] };
}

test("offline comparison uses the actual observation times and withholds later results from recommendations", () => {
  const data = fixture();
  const before = compareReplay(data);
  data.events.push({ t:2460, label:"Orange goal" });
  for (const f of data.frames.slice(20)) f.ball[0] += 500;
  const after = compareReplay(data);
  const earlier = row => row.t < 2460;
  assert.deepEqual(before.reads[0].moments.filter(earlier), after.reads[0].moments.filter(earlier));
  assert.equal(after.frames[1].t, 110);
  assert.equal(after.frames[19].orangeScore, 0);
  assert.equal(after.frames[20].orangeScore, 1);
  assert.equal(after.controls.changes.Boosting, 2);
  assert.equal(after.controls.intervalsChanged, 2);
  assert.ok(after.checks.spin[0].samples > 0);
  assert.ok(Array.isArray(after.mechanics.episodes));
});

test("recording gaps and missing control flags cannot invent a button press", () => {
  const { frames, players } = fixture();
  frames[6].cut = true;
  delete frames[11].cars[0].controls.Boosting;
  const flags = controlObservations(players, frames, [], 1, 125);
  assert.equal(flags.observed, 23);
  assert.equal(flags.changes.Boosting, 0);
});

test("ambiguous selection and out-of-order measurements are never silently corrected", () => {
  const data = fixture();
  data.players[1].linked = true;
  assert.throws(() => compareReplay(data), /uniquely match/);
  data.players[1].linked = false;
  data.frames[3].observedMs = data.frames[2].observedMs;
  assert.throws(() => compareReplay(data), /consecutive/);
});
