import assert from "node:assert/strict";
import test from "node:test";
import { fitReplayMotion } from "../../scripts/practice-motion.mjs";

// 600–1250 UU/s, facing along travel with the ball ahead, nearby, no
// pressure, enough boost. This key is mirrored in practice/test_movement.py.
const code = 530 * 4;
const group = (n, x, y) => [n, n * x, n * y, n * (x * x + y * y)];

test("pool future turns and test the same damped one-second correction as the live car", () => {
  const train = { [code]: group(400, 2, 2), [code + 2]: group(400, 2, 6) };
  const check = { [code]: group(400, 2, 4) };
  const { values, metrics } = fitReplayMotion(train, check);
  assert.deepEqual(values, { 530: [50, 100] });
  assert.equal(metrics.velocityRmse, 224);
  assert.equal(metrics.rmse, 112);
  assert.equal(metrics.validatedContexts, 1);
  // Another successful holdout never changes the correction itself.
  assert.deepEqual(fitReplayMotion(train, { [code + 1]: group(500, 4, 8) }).values, values);
});

test("unseen, sparse and invalid contexts abstain", () => {
  const training = { [code]: group(1000, 3, 4) };
  const held = { [code]: group(400, 3, 4) };
  for (const [train, check] of [
    [training, {}],
    [{ [code]: group(768, 3, 4) }, held],
    [training, { [code]: group(384, 3, 4) }],
    [{ ...training, [code + 1]: [2000, 250, 0, 1] }, held],
    [{ [code]: [1000, 9000, 2000] }, held],
    [training, { [code + 4]: group(400, 3, 4) }],
    [{ 7680: training[code] }, { 7680: held[code] }],
  ]) {
    const { values, metrics } = fitReplayMotion(train, check);
    assert.deepEqual(values, {});
    assert.equal(metrics.passed, false);
    assert.equal(metrics.rmse, null);
  }
});

test("a failed mode blocks even a good context, and a good mode excludes failing contexts", () => {
  const train = { [code]: group(900, 2, 4), [code + 4]: group(900, 2, 4) };
  const check = { [code]: group(400, 2, 4), [code + 4]: group(400, -2, -4) };
  const failed = fitReplayMotion(train, check);
  assert.equal(failed.metrics.passed, false);
  assert.deepEqual(failed.values, {});
  const mixed = fitReplayMotion(train, { ...check, [code]: group(2000, 2, 4) });
  assert.equal(mixed.metrics.passed, true);
  assert.equal(mixed.metrics.examples, 2400);
  assert.deepEqual(mixed.values, { 530: [50, 100] });
});

test("cap the vector norm and reject forecasts with excessive position error", () => {
  const train = { [code]: group(900, -12, 16) };
  const result = fitReplayMotion(train, { [code]: group(500, -12, 16) });
  assert.deepEqual(result.values, { 530: [-240, 320] });
  assert.equal(result.metrics.rmse, 600);
  assert.deepEqual(fitReplayMotion(train, { [code]: group(500, -24, 32) }).values, {});
});
