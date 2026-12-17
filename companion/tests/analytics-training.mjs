import assert from "node:assert/strict";
import test from "node:test";
import { decisionSummary } from "../cloudflare/public/companion-assets/analytics-training.mjs";

const row = (half, action, plays, matches, details = {}) => ({
  half, action, plays, matches, situation: "onBall", role: "first",
  positive: 0, negative: 0, followed: 0, later: 0, covered: 0, ...details,
});

test("decision shares use matching situations and roles, ordered by game date rather than import order", () => {
  const rows = [
    row(1, "keepClose", 6, 5, { positive: 4, negative: 1, covered: 5, followed: 3, later: 2 }),
    row(1, "release", 18, 8, { positive: 12 }),
    row(2, "keepClose", 9, 5, { positive: 2, negative: 3, covered: 6, followed: 4, later: 1 }),
    row(2, "release", 3, 2),
    row(2, "keepClose", 24, 12, { role: "last" }),
    row(2, "hold", 100, 10, { situation: "pressure" }),
  ];
  assert.deepEqual(decisionSummary(rows, "first", "onBall", "keepClose"), {
    total: 36, plays: 15, good: 6, bad: 4, covered: 11, followed: 7, later: 3, halves: [0.75, 0.25],
  });
  const all = decisionSummary(rows, "", "onBall", "keepClose");
  assert.equal(all.total, 60);
  assert.equal(all.plays, 39);
  assert.deepEqual(all.halves, [33/36, 6/24]);
  const other = decisionSummary(rows, "", "onBall", "release");
  assert.equal(other.plays + all.plays, all.total);
  assert.deepEqual(other.halves, [3/36, 18/24]);
});

test("trend checks reject small samples and repeated decisions from too few independent games", () => {
  const summarize = rows => decisionSummary(rows, "", "onBall", "release").halves;
  assert.deepEqual(summarize([]), [null, null]);
  assert.deepEqual(summarize([row(2, "release", 11, 9), row(1, "release", 120, 4)]), [null, null]);
  // The same games may appear under both choices. Distinct match counts
  // cannot be added across action rows to infer independent evidence.
  assert.deepEqual(summarize([
    row(2, "release", 12, 3), row(2, "keepClose", 8, 3), row(1, "release", 12, 5),
  ]), [null, 1]);
  assert.deepEqual(summarize([row(2, "keepClose", 12, 5), row(1, "release", 12, 5)]), [0, 1]);
});

test("missing follow-up evidence stays separate from neutral and unfavorable outcomes", () => {
  const rows = [
    row(1, "hold", 10, 5, { situation: "pressure", role: "solo", positive: 1, negative: 2 }),
    row(2, "hold", 15, 7, { situation: "pressure", role: "solo", followed: 2, later: 1 }),
  ];
  const sample = decisionSummary(rows, "solo", "pressure", "hold");
  assert.equal(sample.plays, 25);
  assert.equal(sample.plays - sample.good - sample.bad, 22);
  assert.equal(sample.followed, 2);
  assert.equal(sample.later / sample.followed, 0.5);
  assert.deepEqual(decisionSummary(rows, "solo", "support", "cover"), {
    total: 0, plays: 0, good: 0, bad: 0, covered: 0, followed: 0, later: 0, halves: [null, null],
  });
});
