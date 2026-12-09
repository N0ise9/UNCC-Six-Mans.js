import assert from "node:assert/strict";
import test from "node:test";
import { formatDistance, formatDuration, formatSpeedKmh } from "../cloudflare/public/companion-assets/analytics-units.mjs";

test("field distances scale from centimeters, including both meter boundaries", () => {
  for (const [input, expected] of [
    [0, "0 m"], [0.25, "2.5 mm"], [1, "1 cm"], [85, "85 cm"], [100, "1 m"],
    [300, "3 m"], [-125, "-1.25 m"], [100000, "1,000 m"], [150000, "1.5 km"],
  ]) assert.equal(formatDistance(input), expected);
});

test("elapsed time scales from subsecond intervals through multi-day totals", () => {
  for (const [input, expected] of [
    [0, "0 seconds"], [0.125, "125 ms"], [1, "1 second"], [12.5, "12.5 seconds"],
    [60, "1 minute"], [90, "1.5 minutes"], [3600, "1 hour"], [86400, "24 hours"], [172800, "2 days"],
  ]) assert.equal(formatDuration(input), expected);
});

test("captured scalar speeds stay in km/h and missing measurements stay missing", () => {
  assert.equal(formatSpeedKmh(82.800041), "82.8 km/h");
  assert.equal(formatSpeedKmh(0), "0 km/h");
  for (const missing of [null, undefined, NaN, Infinity, ""]) {
    for (const format of [formatDuration, formatDistance, formatSpeedKmh]) assert.equal(format(missing), "—");
  }
  assert.equal(formatDuration(-1), "—");
  assert.equal(formatSpeedKmh(-1), "—");
});
