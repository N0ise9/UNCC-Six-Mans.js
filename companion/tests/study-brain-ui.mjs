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
  window.endpointReads = 0;
  window.calls = [];
  window.traces = { training: null, lan: null };
  window.fetch = async (url, options) => {
    if (new URL(url).pathname === "/resources") return { ok:true, json:async () => ({ sampledAt:Date.now() }) };
    const source = new URL(url).pathname.split("/").pop();
    window.calls.push({ url, options, endpoint: window.endpoint });
    if (window.offline) throw Error("Offline fixture");
    const sample = structuredClone(window.traces[source]);
    if (source === "lan" && window.streamStart) {
      // The publisher advances independently of the browser polling rate.
      const tick = Math.floor((Date.now() - window.streamStart) * 15 / 1000);
      sample.updated = window.streamStart + Math.floor(tick * 1000 / 15);
      sample.frames.forEach((frame, i) => {
        frame.tick = tick + i;
        frame.read[0] = (tick + i) % 100;
      });
    }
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
  // Rotate the physical scene by half a turn for Orange. In a team-relative
  // view the same car noses, ball and projected endpoint must occupy the
  // same pixels on both sides. Both teams attack right, with left at the top.
  function pitchTrace(source, gen, side) {
    const data = trace(source, gen), d = side ? -1 : 1;
    data.side = side;
    for (const { cars } of data.frames) {
      cars[0][0] = side;
      cars[1][0] = 1 - side;
    }
    Object.assign(data.frames.at(source === "training" ? 0 : -1), {
      cars: [[side, d * 1000, -d * 2000, 17, side * Math.PI, 0],
        [1 - side, -d * 1000, d * 2000, 17, d * Math.PI / 2, 0]],
      ball: [d * 2000, d * 1000, 100, -d * 2000, d * 1000, 0],
      path: Array.from({ length: 10 }, (_, i) => [d * (1600 - 400 * i), d * (1200 + 200 * i), 100]),
    });
    return data;
  }
  function checkPitch(team) {
    const ctx = $("brainField").getContext("2d");
    const pixel = (x, y) => ctx.getImageData(x, y, 1, 1).data;
    const mint = ([r, g, b]) => r < 160 && g > 190 && b > 145;
    const orange = ([r, g, b]) => r > 200 && g > 120 && b < 160;
    const blue = ([r, g, b]) => r < 160 && g > 160 && b > 230;
    const [own,rival] = team === "Blue" ? [blue,orange] : [orange,blue];
    const white = ([r, g, b]) => Math.min(r, g, b) > 210;
    check(own(pixel(13, 407)) && rival(pixel(1067, 407)), team + " should defend its own color on the left");
    check($("brainRival").textContent.includes(team + " attacks →") &&
      $("brainTeam").className === (team === "Blue" ? "blue" : "amber"), team + " legend disagreed with field");
    check(mint(pixel(354, 314)), team + " car should be above midfield");
    check(mint(pixel(354, 298)) && !mint(pixel(354, 330)), team + " nose should point up");
    check(rival(pixel(742, 500)) && !rival(pixel(710, 500)), team + " rival should point right");
    check(white(pixel(633, 221)), team + " ball should be in the upper right");
    check(white(pixel(829, 593)), team + " forecast should end in the lower right");
  }
  try {
    await wait(1300);
    check(visible("brainView") && !visible("brainPanel") && !window.calls.length, "Polled outside Brain");
    $("brainView").click();
    await until(() => window.calls.length && status("Waiting for training"), "Waiting state");
    check(!visible("matchPanel") && visible("brainPanel") && !visible("academy"), "Mixed tabs");
    window.traces.training = pitchTrace("training", 499, 0);
    const initial = window.traces.training;
    Object.assign(initial, { leagueUpdate: 499, precision: true, contactCredit: true });
    initial.frames[0].read[0] = 0;
    initial.frames[0].action[6] = 1;
    initial.frames[0].boost = { mid: 1, burn: false, pickup: 0, end: 0 };
    initial.frames[1].read[0] = 0;
    initial.frames[1].action[6] = 0;
    initial.frames[1].boost = { mid: 1, burn: true, pickup: 12, end: 11.2 };
    initial.frames[1].credits = [.0205, ...Array(25).fill(0), -.0005];
    initial.frames[2].read[0] = .3;
    initial.frames[2].boost = { mid: 0, burn: true, pickup: 0, end: 0 };
    initial.frames[2].credits = [.021, ...Array(24).fill(0), -.001];
    await until(() => generation(499) && visible("brainField") && visible("brainLayer1") &&
      status("Following league training"), "Missing training trace");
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
    checkPitch("Blue");
    const boost = text => $("brainBoost").textContent.includes(text);
    check($("brainButtons").textContent.includes("Boost inputOn") && boost("No boost used") &&
      boost("Empty tank"), "An empty request appeared to spend boost");
    seek(1);
    check($("brainButtons").textContent.includes("Boost inputOff") && boost("Button on at midpoint") &&
      boost("Boost used") && boost("Picked up 12%") && boost("Tank 0% → 11.2%") &&
      $("brainRewardNote").textContent.includes("Wasted boost"), "Missing midpoint boost or pickup");
    layout();
    seek(2);
    check(boost("Button off at midpoint") && boost("Boost used") && $("brainFuel").textContent === "0.3%" &&
      $("brainRewardNote").textContent.includes("Idle in net"), "Lost latched boost or legacy reward");
    seek(0);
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
    check(boost("Input only") && boost("unavailable for this clip"), "Legacy clip claimed to measure boost");
    // At 2x this clip lasts six seconds. The feed can publish multiple
    // updates while the viewer is still watching the first one.
    window.traces.training = trace("training", 501);
    await wait(1250);
    check(generation(500) && Number(scrub.value) > 5, "A training poll restarted the current clip");
    window.traces.training = trace("training", 502);
    await wait(1200);
    check(generation(500) && Number(scrub.value) > 20, "Newer trace interrupted playback");
    $("brainPause").click();
    const held = scrub.value;
    await wait(1150);
    check(generation(500) && scrub.value === held, "Queued training replaced paused playback");
    $("brainPause").click();
    await until(() => generation(500) && scrub.value === scrub.max, "Last training frame was skipped");
    await until(() => generation(502), "Did not start the newest queued training after the final frame");
    check(Number(scrub.value) <= 1, "Next training did not begin at its start");
    $("brainLan").click();
    await until(() => status("Waiting for LAN"), "Training trace carried over to LAN");
    window.traces.lan = trace("lan", 321, 600000);
    await until(() => status("Last sample"), "Stale LAN feed looked live");
    window.traces.lan = pitchTrace("lan", 321, 1);
    await until(() => generation(321) && status("Live LAN") &&
      $("brainDriver").textContent.includes("Assisted"), "Missing LAN driver");
    check(!visible("brainRewardBox") && scrub.value === scrub.max, "LAN showed a reward or old frame");
    check(boost("LAN reports button presses only") && !boost("Boost used"), "LAN invented a measured burn");
    checkPitch("Orange");
    layout();
    // Count distinct decisions that actually make it to the viewer.
    const frames = new Set(), fuel = $("brainFuel"), loads = window.endpointReads;
    const observer = new MutationObserver(() => frames.add(fuel.textContent));
    observer.observe(fuel, { childList: true });
    window.streamStart = Date.now();
    await wait(1190); // From tick zero through tick 17, before tick 18 at 1200 ms.
    observer.disconnect();
    check(frames.size >= 16 && frames.size <= 18, "Displayed " + frames.size + " of 18 LAN decisions");
    check(/\d+\s*ms ago/.test($("brainAge").textContent), "Missing millisecond sample age");
    check(window.endpointReads === loads, "Repeatedly reloaded the token during live LAN playback");
    window.offline = true;
    await until(() => status("Feed offline") && generation(321), "Lost last known LAN trace");
    window.endpoint = { port: 41112, token: "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee" };
    window.offline = false;
    await until(() => status("Live LAN"), "Failed to reconnect to a restarted watcher");
    check(window.endpointReads > loads, "Reused an expired dashboard token");
    $("autoRefresh").click();
    check(!$("autoRefresh").checked, "Failed to disable automatic refresh");
    $("brainTraining").click();
    await until(() => generation(502), "Failed to return to training");
    const stopped = window.calls.length;
    await wait(2300);
    check(window.calls.length === stopped, "Kept polling after opting out of refresh");
    window.traces.training = trace("training", 503);
    $("refresh").click();
    await wait(200);
    check(generation(502), "Manual refresh interrupted a training clip");
    await until(() => generation(503), "Manual refresh did not read the feed");
    const manual = window.calls.length;
    $("autoRefresh").click();
    await until(() => window.calls.length > manual, "No requests after re-enabling refresh");
    $("matchView").click();
    await wait(200);
    const count = window.calls.length;
    await wait(2200);
    check(!visible("brainPanel") && visible("matchPanel") && window.calls.length === count, "Hidden feed kept polling");
    for (const { url, options, endpoint } of window.calls) {
      check(["training", "lan"].some(name => url === "http://127.0.0.1:" + endpoint.port + "/brain/" + name) &&
        options.method === "POST" && options.headers["X-Norm-Token"] === endpoint.token &&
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
  await writeFile(path.join(dir, "training-controls.js"), "window.endpointReads++;window.NORM_TRAINING=window.endpoint;");
  for (const page of ["Study.html", "Mobile.html"]) {
    const { stdout } = await promisify(execFile)(browser, [
      "--headless", "--disable-gpu", "--disable-extensions", "--disable-background-networking", "--no-first-run",
      "--hide-scrollbars", "--user-data-dir=" + path.join(dir, "profile"), "--window-size=1240,900",
      "--virtual-time-budget=40000", "--dump-dom", pathToFileURL(path.join(dir, page)).href + "#practice",
    ], { windowsHide: true, timeout: 30000, maxBuffer: 2 << 20 });
    assert.equal(stdout.match(/<body[^>]*data-result="([^"]*)"/)?.[1], "pass", page);
  }
});
