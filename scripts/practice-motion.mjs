// MotionSample v1 stores one-second displacement residuals in 50-unit steps.
// The low two code bits describe the move observed *after* the decision.
// Pool all four results so the live car never needs to know the future turn.
const unit = 50;
const perGame = 384;
const cap = 400;

function collect(groups, rows) {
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
}

// Sum the original moments, so an observation has the same weight in every
// mode. Pool exactly matching physical contexts, never held-out matches.
export function poolReplayMotion(tables) {
  const groups = new Map();
  for (const rows of tables) collect(groups, rows);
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

function evaluate(row, held, base) {
  const [x, y] = correction(row);
  // Sum ||residual - correction||^2 from the original moments.
  const loss = Math.max(0, base - 2 * unit * (x * held.x + y * held.y) + held.n * (x * x + y * y));
  return { delta: [x, y], loss, passed: better(loss, base, held.n) && loss <= held.n * 1100 ** 2 };
}

// Call separately for each team size. Only this mode's held-out games
// determine whether either its own or the shared correction is useful.
export function fitReplayMotion(train, check, pooled) {
  const training = poolReplayMotion([train]);
  const validation = poolReplayMotion([check]);
  const values = {};
  let examples = 0,
    tested = 0,
    transferred = 0,
    error = 0,
    baseline = 0;
  for (const [key, held] of validation) {
    // Even without game IDs, the per-match cap guarantees at least three
    // training games and two validation games in this exact situation.
    if (held.n <= perGame) continue;
    const local = training.get(key);
    const shared = pooled?.get(key);
    const base = unit ** 2 * held.square;
    let result = local?.n > 2 * perGame ? evaluate(local, held, base) : null;
    // A passing local forecast always wins. Only try a fallback if other
    // modes contribute evidence. Count the target examples just once.
    if (!result?.passed && shared?.n > Math.max(2 * perGame, local?.n ?? 0)) {
      const fallback = evaluate(shared, held, base);
      if (!result || fallback.passed) result = fallback;
      if (fallback.passed) transferred++;
    }
    if (!result) continue;
    examples += held.n;
    tested++;
    baseline += base;
    error += result.loss;
    if (result.passed) values[key] = result.delta;
  }
  // Include failed contexts in the mode-wide test.
  const passed = examples > 0 && better(error, baseline, examples);
  const metrics = {
    training: samples(training),
    validation: samples(validation),
    examples,
    contexts: tested,
    validatedContexts: passed ? Object.keys(values).length : 0,
    transferredContexts: passed ? transferred : 0,
    rmse: examples ? Math.round(Math.sqrt(error / examples)) : null,
    velocityRmse: examples ? Math.round(Math.sqrt(baseline / examples)) : null,
    passed,
  };
  return { values: passed ? values : {}, metrics };
}
