import assert from "node:assert/strict";
import test from "node:test";
import { emptyCorpus } from "../../scripts/practice-corpus.mjs";
import { fitReplayMotion, poolReplayMotion } from "../../scripts/practice-motion.mjs";
import { fitReplays } from "../../scripts/practice-replays.mjs";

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

test("pool only matching training observations and validate separately in the destination mode", () => {
  const corpus = emptyCorpus();
  corpus[1].train.motion[code] = group(100, 4, 0);
  corpus[2].train.motion[code + 2] = group(300, 0, 4);
  corpus[3].train.motion[code + 3] = group(400, 1, 1);
  corpus[3].train.motion[code + 4] = group(2000, -8, -8);
  corpus[1].check.motion[code] = group(400, 2, 4);
  corpus[2].check.motion[code] = group(384, 2, 4);
  corpus[3].check.motion[code] = group(5000, -2, -4);

  const key = "first/onBall/0/0/0/1/0/0";
  const evidence = { [key + "/keepClose"]: [30, 25, 25], [key + "/release"]: [30, 1, 1] };
  corpus[2].train.actions = corpus[2].check.actions = corpus[3].check.actions = evidence;
  const { models } = fitReplays({ scanned: 0, base: 0, skipped: 0, corpus });
  // The 800 pooled samples have mean (1, 2). The 3v3 holdout is never a training input.
  assert.deepEqual(models[1].motion, { 530: [25, 50] });
  assert.equal(models[1].metrics.forecast.training, 100);
  assert.equal(models[1].metrics.forecast.examples, 400);
  assert.equal(models[1].metrics.forecast.transferredContexts, 1);
  assert.deepEqual(models[2].motion, {});
  assert.equal(models[2].metrics.forecast.contexts, 0);
  assert.deepEqual(models[3].motion, {});
  assert.equal(models[3].metrics.forecast.transferredContexts, 0);
  assert.equal(models[3].metrics.forecast.examples, 5000);
  assert.equal(models[2].metrics.validated, 1);
  assert.deepEqual(models[3].tactics, {});
});

test("keep passing local estimates and replace rejected estimates only after target validation", () => {
  const local = { [code]: group(900, 2, 0), [code + 4]: group(900, -2, 0) };
  const donor = { [code]: group(2700, 6, 0), [code + 4]: group(2700, 6, 0) };
  const held = { [code]: group(400, 4, 0), [code + 4]: group(400, 4, 0) };
  const { values, metrics } = fitReplayMotion(local, held, poolReplayMotion([local, donor]));
  assert.deepEqual(values, { 530: [50, 0], 531: [100, 0] });
  assert.equal(metrics.examples, 800);
  assert.equal(metrics.contexts, 2);
  assert.equal(metrics.validatedContexts, 2);
  assert.equal(metrics.transferredContexts, 1);
  assert.equal(metrics.rmse, 127);
});

test("transfers still require sufficient pooled evidence and a passing mode-wide test", () => {
  const held = { [code]: group(400, 4, 0), [code + 4]: group(400, -4, 0) };
  const sparse = poolReplayMotion([{ [code]: group(768, 4, 0) }]);
  assert.equal(fitReplayMotion({}, held, sparse).metrics.examples, 0);
  const pooled = poolReplayMotion([{ [code]: group(900, 4, 0), [code + 4]: group(900, 4, 0) }]);
  const { metrics, values } = fitReplayMotion({}, held, pooled);
  assert.equal(metrics.examples, 800);
  assert.equal(metrics.passed, false);
  assert.equal(metrics.transferredContexts, 0);
  assert.deepEqual(values, {});
});
