import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { promisify } from "node:util";

const browser = [
  process.env.CHROME_BIN,
  path.join(process.env.ProgramFiles || "", "Google/Chrome/Application/chrome.exe"),
  "/usr/bin/chromium",
  "/usr/bin/google-chrome",
].find(bin => bin && existsSync(bin));

// The dashboard only sees synthetic files and a mocked loopback API.
function fixture() {
  const totals = { games: 6, decisions: 100, goalsFor: 2, goalsAgainst: 4, touches: 8, shots: 2, saves: 0, ownGoalTouches: 0 };
  const match = {
    phase: "learning", active: true, stage: 7, generation: 500,
    play: { phase: "playing", generation: 321, controlMode: "learner", autonomous: false },
    freedom: { foundationGeneration: 253, updates: 247, totals, autonomous: { ready: true, updates: 200, totals } },
  };
  window.STUDY = {
    updated: new Date().toISOString(), live: [], models: [], replays: [],
    practice: {
      modes: [], library: 0, local: 0, training: null, matches: null, validated: null,
      watching: true, continuous: true, academy: { suite: { completed: [], lessons: [] } }, match,
    },
  };
  if (window.calls) return;
  window.endpoint = { port: 41111, token: "11111111-2222-4333-8444-555555555555" };
  window.calls = [];
  window.traces = { training: null, lan: null };
  window.fetch = async (url, options) => {
    const source = new URL(url).pathname.split("/").pop();
    window.calls.push({ url, options });
    if (window.offline) throw Error("Offline fixture");
    const sample = structuredClone(window.traces[source]);
    return { ok: true, json: async () => ({ sample }) };
  };
}

function sample(source, generation, age = 0) {
  const lan = source === "lan";
  return {
    version: 1, source, generation, driver: lan ? "assisted" : "autonomous", rival: lan ? "LAN" : "Nexto",
    side: 0, mode: 1, updated: Date.now() - age,
    frames: Array.from({ length: lan ? 6 : 60 }, (_, i) => ({
      tick: i * 3, clock: 290 - i / 5, score: [1, 2], inputs: Array(882).fill(i),
      h1: Array(96).fill(i - 30), h2: Array(96).fill(80 - i),
      action: [.8, -.2, 0, 0, 0, 0, i % 2, 0], policy: [.7, -.1, 0, 0, 0, .1, .7, .3],
      value: -.3, reward: lan ? null : .02, ball: [1200, 20 * i, 100, 0, 100, 0],
      cars: [[0, 1000, -2400 + 40 * i, 1, 1.5, 0], [1, 1500, 3000, 17, -1.5, 0]],
      path: [[1200, 20 * i + 20, 100]], read: [42, 1200, 1.1, 1.4, 0, 0, 0],
    })),
  };
}

async function verify(trace) {
  const $ = id => document.getElementById(id);
  const visible = id => $(id)?.getClientRects().length > 0;
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const check = (ok, reason) => { if (!ok) throw Error(reason); };
  async function until(ready, reason) {
    for (let i = 0; i < 100 && !ready(); i++) await wait(50);
    check(ready(), reason + " / " + $("brainStatus").textContent);
  }
  const generation = n => visible("brainGeneration") && $("brainGeneration").textContent.includes(String(n));
  const status = text => $("brainStatus").textContent.includes(text);
  const layout = () => check(document.documentElement.scrollWidth <= innerWidth + 1, "Overflow at " + innerWidth);
  try {
    await wait(1300);
    check(visible("brainView") && !visible("brainPanel") && !window.calls.length, "Polled outside Brain");
    $("brainView").click();
    await until(() => window.calls.length && status("Waiting for training"), "Waiting state");
    check(!visible("matchPanel") && visible("brainPanel") && !visible("academy"), "Mixed tabs");
    window.traces.training = trace("training", 499);
    await until(() => generation(499) && visible("brainField") && visible("brainLayer1") &&
      status("Following training"), "Missing training trace");
    check(visible("brainRewardBox") && $("brainDriver").textContent.includes("Autonomous") &&
      $("brainAxes").textContent.includes("+0.800") && $("brainReward").textContent.includes("+0.02"),
      "Wrong simulation reward or controls");
    layout();
    $("brainPause").click();
    const scrub = $("brainScrub");
    const seek = value => {
      scrub.value = value;
      scrub.dispatchEvent(new Event("input", { bubbles: true }));
    };
    check(!scrub.disabled && Number(scrub.max) > 0, "Scrubber disabled");
    seek(scrub.min);
    await wait(100);
    const canvas = $("brainLayer1"), box = canvas.getBoundingClientRect();
    canvas.dispatchEvent(new PointerEvent("pointermove", { clientX: box.left + 3, clientY: box.top + 3 }));
    check($("brainInspect").textContent.includes("-0.30"), "Wrong first hidden unit");
    canvas.click();
    canvas.dispatchEvent(new PointerEvent("pointerleave"));
    check($("brainInspect").textContent.includes("Pinned"), "Neuron selection lost");
    $("brainNext").click();
    check(scrub.value === "1" && $("brainInspect").textContent.includes("-0.29"),
      "Step lost the inspected unit");
    $("brainPrev").click();
    check(scrub.value === "0" && $("brainInspect").textContent.includes("-0.30"), "Failed to step back");
    canvas.dispatchEvent(new PointerEvent("pointermove", { clientX: box.left+3, clientY: box.top+3 }));
    canvas.click();
    const inputs = $("brainInputs").getBoundingClientRect();
    $("brainInputs").dispatchEvent(new PointerEvent("pointermove", { clientX: inputs.left+1, clientY: inputs.top+1 }));
    check($("brainInspect").textContent.includes("Car X"), "Missing input group label");
    const image = id => $(id).toDataURL();
    const field = image("brainField"), layer = image("brainLayer1");
    seek(scrub.max);
    await until(() => field !== image("brainField") && layer !== image("brainLayer1"), "Scrub left stale canvases");
    window.traces.training = trace("training", 500);
    await wait(1500);
    check(generation(499) && scrub.value === scrub.max && status("Paused"), "Paused trace replaced by refresh");
    $("brainPause").click();
    await until(() => generation(500), "Failed to resume training feed");
    $("brainLan").click();
    await until(() => status("Waiting for LAN"), "Training trace carried over to LAN");
    window.traces.lan = trace("lan", 321, 600000);
    await until(() => status("Last sample"), "Stale LAN feed looked live");
    window.traces.lan = trace("lan", 321);
    await until(() => generation(321) && status("Live LAN") &&
      $("brainDriver").textContent.includes("Assisted"), "Missing LAN driver");
    check(!visible("brainRewardBox") && scrub.value === scrub.max, "LAN showed a reward or old frame");
    layout();
    window.offline = true;
    await until(() => status("Feed offline") && generation(321), "Lost last known LAN trace");
    window.offline = false;
    $("autoRefresh").click();
    check(!$("autoRefresh").checked, "Failed to disable automatic refresh");
    $("brainTraining").click();
    await until(() => generation(500), "Failed to return to training");
    const stopped = window.calls.length;
    await wait(2300);
    check(window.calls.length === stopped, "Kept polling after opting out of refresh");
    window.traces.training = trace("training", 501);
    $("refresh").click();
    await until(() => generation(501), "Manual refresh did not read the feed");
    const manual = window.calls.length;
    $("autoRefresh").click();
    await until(() => window.calls.length > manual, "No requests after re-enabling refresh");
    $("matchView").click();
    await wait(200);
    const count = window.calls.length;
    await wait(2200);
    check(!visible("brainPanel") && visible("matchPanel") && window.calls.length === count, "Hidden feed kept polling");
    for (const { url, options } of window.calls) {
      check(["training", "lan"].some(name => url === "http://127.0.0.1:41111/brain/" + name) &&
        options.method === "POST" && options.headers["X-Norm-Token"] === window.endpoint.token &&
        !options.body && options.credentials === "omit" && options.redirect === "error", "Unexpected dashboard command");
    }
    document.body.dataset.result = "pass";
  } catch (error) {
    document.body.dataset.result = error.message;
  }
  if (parent !== window) parent.postMessage(document.body.dataset.result, "*");
}

test("Brain follows sampled training and LAN decisions and lets a viewer inspect a paused frame", {
  skip: browser ? false : "Set CHROME_BIN to Chromium or Chrome",
}, async t => {
  const dir = await mkdtemp(path.join(tmpdir(), "norm-study-brain-"));
  t.after(() => rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 250 }));
  const source = await readFile(new URL("../../scripts/study-report.html", import.meta.url), "utf8");
  await writeFile(path.join(dir, "Study.html"), source.replace("</body>", () =>
    "<script>(" + verify + ")(" + sample + ")</script></body>"));
  await writeFile(path.join(dir, "Mobile.html"),
    "<body><script>onmessage=e=>document.body.dataset.result=e.data</script>" +
    '<iframe src="Study.html#practice" width="360" height="800"></iframe></body>');
  await writeFile(path.join(dir, "study-data.js"), "(" + fixture + ")();");
  await writeFile(path.join(dir, "practice-data.js"),
    "window.PRACTICE = {practice: window.STUDY.practice, updated: new Date().toISOString()};");
  await writeFile(path.join(dir, "training-controls.js"), "window.NORM_TRAINING=window.endpoint;");
  for (const page of ["Study.html", "Mobile.html"]) {
    const { stdout } = await promisify(execFile)(browser, [
      "--headless", "--disable-gpu", "--disable-extensions", "--disable-background-networking", "--no-first-run",
      "--hide-scrollbars", "--user-data-dir=" + path.join(dir, "profile"), "--window-size=1240,900",
      "--virtual-time-budget=40000", "--dump-dom", pathToFileURL(path.join(dir, page)).href + "#practice",
    ], { windowsHide: true, timeout: 30000, maxBuffer: 2 << 20 });
    assert.equal(stdout.match(/<body[^>]*data-result="([^"]*)"/)?.[1], "pass", page);
  }
});
