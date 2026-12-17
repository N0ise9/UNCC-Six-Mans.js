// MotionSample v1 stores one-second displacement residuals in 50-unit steps.
// The low two code bits describe the move observed *after* the decision.
// Pool all four results so the live car never needs to know the future turn.
const unit = 50;
const perGame = 384;
const cap = 400;

function contexts(rows) {
  const groups = new Map();
  for (const [id, values] of Object.entries(rows)) {
    const code = Number(id);
    if (!Number.isInteger(code) || String(code) !== id || code < 0 || code >= 7680) continue;
    const key = code >> 2;
    const family = key >> 4;
    // RLBot has measured velocity and facing. Avoid training a correction
    // for a different representation that uses estimated speed or no yaw.
    if (!(family & 1) || (family >> 1) % 5 === 0) continue;
    const group = groups.get(key) ?? { n: 0, x: 0, y: 0, square: 0 };
    groups.set(key, group);
    if (!Array.isArray(values) || values.length !== 4 || !values.every(Number.isSafeInteger)) {
      group.invalid = true;
      continue;
    }
    const [n, x, y, square] = values;
    if (n < 1 || square < 0 || square > 10000 * n || x * x + y * y > n * square) {
      group.invalid = true;
      continue;
    }
    group.n += n;
    group.x += x;
    group.y += y;
    group.square += square;
  }
  for (const [key, group] of groups) if (group.invalid) groups.delete(key);
  return groups;
}

// Test the same damped correction the driver will actually apply. Blend
// halfway toward the mean observed displacement, with a hard limit.
function correction(row) {
  const scale = Math.min(unit / (2 * row.n), cap / Math.max(1, Math.hypot(row.x, row.y)));
  return [Math.trunc(scale * row.x) || 0, Math.trunc(scale * row.y) || 0];
}

const samples = (groups) => Array.from(groups.values()).reduce((n, g) => n + g.n, 0);
const better = (error, baseline, n) => error < 0.96 * baseline && Math.sqrt(error / n) + 25 < Math.sqrt(baseline / n);

// Call separately for each team size. Both inputs are sums over disjoint
// whole games, indexed by code, with values [count, x, y, squared error].
export function fitReplayMotion(train, check) {
  const training = contexts(train);
  const validation = contexts(check);
  const values = {};
  let examples = 0,
    tested = 0,
    error = 0,
    baseline = 0;
  for (const [key, row] of training) {
    const held = validation.get(key);
    // Even without game IDs, the per-match cap guarantees at least three
    // training games and two validation games in this exact situation.
    if (!held || row.n <= 2 * perGame || held.n <= perGame) continue;
    const [x, y] = correction(row);
    const base = unit ** 2 * held.square;
    // Sum ||residual - correction||^2 from the original moments.
    const loss = Math.max(0, base - 2 * unit * (x * held.x + y * held.y) + held.n * (x * x + y * y));
    examples += held.n;
    tested++;
    baseline += base;
    error += loss;
    if (better(loss, base, held.n) && loss <= held.n * 1100 ** 2) values[key] = [x, y];
  }
  // Include failed contexts in the mode-wide test.
  const passed = examples > 0 && better(error, baseline, examples);
  const metrics = {
    training: samples(training),
    validation: samples(validation),
    examples,
    contexts: tested,
    validatedContexts: passed ? Object.keys(values).length : 0,
    rmse: examples ? Math.round(Math.sqrt(error / examples)) : null,
    velocityRmse: examples ? Math.round(Math.sqrt(baseline / examples)) : null,
    passed,
  };
  return { values: passed ? values : {}, metrics };
}
