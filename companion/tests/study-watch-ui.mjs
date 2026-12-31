import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { promisify } from "node:util";
import { watchSkills } from "../../scripts/practice-summary.mjs";

const browser = [
  process.env.CHROME_BIN,
  path.join(process.env.ProgramFiles || "", "Google/Chrome/Application/chrome.exe"),
  "/usr/bin/chromium",
  "/usr/bin/google-chrome",
].find((bin) => bin && existsSync(bin));

// Install the fake controller before the report can issue even a status
// request. Only fixture files are accessible in this temporary study folder.
function fixture() {
  window.STUDY = { updated: new Date().toISOString(), enabled: true, live: [], replays: [], models: [] };
  if (window.calls) return;
  window.calls = [];
  window.session = { state: "idle", message: "Choose a drill." };
  window.endpoint = { port: 41111, token: "11111111-2222-4333-8444-555555555555" };
  window.fetch = async (url, options) => {
    const route = new URL(url).pathname;
    window.calls.push({ url, options, route, endpoint: window.endpoint });
    const [, , action, count, skill] = route.split("/");
    const size = Number(count);
    if (action === "preview") {
      if (skill === "joint_pass" && size === 2) return { ok: false, json: () => ({ state: "error", message: "Missing model." }) };
      if (window.hold) await new Promise((resolve) => (window.finish = resolve));
      const duration = skill === "joint_pass" ? 8 : size === 1 ? 0.2 : 4;
      const times = skill === "joint_pass" ? Array.from({ length: 481 }, (_, i) => i / 60) : [0, duration / 2, duration];
      const frames = times.map((t) => {
        const i = 2 * t / duration;
        return {
          t,
          ball: { p: [0, -1000 + i * 1000, 100 + i * 200] },
          cars: Array.from({ length: size * 2 }, (_, slot) => ({
            p: [slot * 100, -1500 + i * 500, 25],
            v: [0, 1000, 0], r: [0, Math.PI / 2, 0], boost: 60 - i * 10, touched: i === 1,
          })),
        };
      });
      const inputs = [{ t: 0 }, { t: duration / 2, jump: true, steer: -1, boost: true }];
      const attempt = { skill, size, generation: 57, preview: size === 3, success: size === 3, level: .54, duration, frames, inputs };
      return { ok: true, json: () => ({ attempt }) };
    }
    if (action === "game") window.session = {
      skill, size, state: "starting", message: "Opening the exhibition.",
    };
    if (action === "stop") window.session = { state: "stopped", message: "Playback stopped." };
    return { ok: true, json: () => window.session };
  };
}

async function verify(skills) {
  const $ = (id) => document.getElementById(id);
  const check = (ok, reason) => { if (!ok) throw Error(reason); };
  const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const until = async (condition, reason) => {
    for (let i = 0; i < 100 && !condition(); i++) await pause(50);
    check(condition(), reason);
  };
  const search = (value) => {
    $("watchSearch").value = value;
    $("watchSearch").dispatchEvent(new Event("input"));
  };
  const mode = (size) => $("watchModes").children[size - 1];
  const requests = (piece) => window.calls.filter((c) => c.route.includes(piece));
  const start = $("watchStart"), stop = $("watchStop"), preview = $("watchPreview"), player = $("watchPlayer");
  const layout = () => check(document.documentElement.scrollWidth <= innerWidth + 1, "Overflow at " + innerWidth);
  const scrub = (t) => {
    $("watchSeek").value = t;
    $("watchSeek").dispatchEvent(new Event("input"));
  };
  try {
    check(!$("report").hidden, "Report unavailable " + $("notice").textContent);
    if (location.hash !== "#watch") {
      check(!window.calls.length, "Contacts the controller outside Watch Norm");
      document.querySelector('a[href="#watch"]').click();
    }
    await until(() => !start.disabled, "No starting status " + $("watchGameStatus").textContent);
    check($("overview").hidden && $("studyNav").hidden && !$("watch").hidden, "Wrong tab");
    check(document.querySelector('.tabs a[aria-current="page"]').hash === "#watch", "Inactive tab");
    check(window.calls.every((c) => c.route === "/watch/status"), "Opening the report changed the game");
    const keys = [...$("watchOptions").querySelectorAll("input")].map((item) => item.value);
    check(keys.length === 83 && keys.sort().join() === skills.sort().join(), "Missing or unsupported drill");
    layout();
    $("watchCategory").value = "Freestyle";
    $("watchCategory").dispatchEvent(new Event("change"));
    check($("watchCount").textContent === "11 of 83", "Category mismatch");
    search("speed flip");
    check(start.disabled && preview.disabled, "Empty search still runs a drill");
    $("watchCategory").value = "";
    search("speed flip");
    check($("watchHeading").textContent === "Speed flips", "Incorrect drill selected");
    mode(1).click();
    search("coordinated");
    check(mode(1).disabled && mode(2).getAttribute("aria-pressed") === "true", "Solo pass permitted");
    preview.click();
    await until(() => $("watchPreviewStatus").textContent === "Missing model.", "Preview error lost");
    check(player.hidden && requests("/watch/preview/2/joint_pass").length === 1, "Wrong pass request");
    mode(3).click();
    preview.click();
    await until(() => !player.hidden, "Extended passing drill unavailable");
    scrub(8);
    check($("watchClock").textContent === "8.00 / 8.00 s" && $("watchOutcome").textContent === "Pass received" &&
      $("watchBoost").textContent === "40%", "Post-reception playback lost the final frame or mislabeled the outcome");
    layout();
    search("flip-reset");
    mode(3).click();
    window.endpoint = { port: 41112, token: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb" };
    start.click(); start.click();
    await until(() => !stop.hidden, "No stop button");
    check(requests("/game/3/flip_reset").length === 1 && start.disabled, "Concurrent starts");
    window.session = { ...window.session, state: "playing", message: "Playing drill.", generation: 9, attempts: 2 };
    await until(() => $("watchGameTitle").textContent.includes("Gen 9"), "No active status polling");
    preview.scrollIntoView({ block: "nearest" });
    preview.click(); preview.click();
    await until(() => !player.hidden, "No playable preview " + $("watchPreviewStatus").textContent);
    check(requests("/preview/3/flip_reset").length === 1, "Wrong drill or concurrent previews");
    check($("watchModel").textContent.includes("Gen 57 · Candidate"), "Wrong preview generation");
    check($("watchModel").textContent.includes("Difficulty 54"), "Missing attempt difficulty");
    check($("watchMates").textContent.includes("2 teammates"), "Wrong roles");
    check($("watchField").getBoundingClientRect().top >= 0 && $("watchTimeline").getBoundingClientRect().bottom <= innerHeight + 1,
      "Clip started outside viewport");
    scrub(2);
    check($("watchPlay").textContent === "Play" && $("watchBoost").textContent === "50%", "Did not pause on seek");
    check($("watchVelocity").textContent === "36 km/h" && $("watchBallZ").textContent === "3 m", "Wrong telemetry units");
    check($("watchInputs").textContent === "Steer left · Jump · Boost", "Controller timeline out of sync");
    const context = $("watchField").getContext("2d");
    const ball = (x, y) => context.getImageData(x, y, 1, 1).data[0] === 255;
    check(ball(600, 430) && ball(600, 1070), "Incorrect ball projections");
    scrub(4);
    check($("watchOutcome").textContent === "Drill passed" && ball(700, 430), "Wrong result or direction");
    check($("watchPlay").textContent === "Replay", "Missing replay");
    $("watchPlay").click();
    check($("watchSeek").value === "0" && $("watchPlay").textContent === "Pause", "Did not replay");
    check($("watchInputs").textContent === "No input", "Previous controls leaked into restart");
    $("watchPlay").click();
    $("refresh").click();
    await until(() => !$("refresh").disabled, "Refresh failed");
    check(!player.hidden && $("watchHeading").textContent === "Flip resets", "Refresh cleared preview");
    layout();
    window.hold = true;
    preview.click();
    await until(() => window.finish, "No second attempt");
    mode(1).click();
    window.finish();
    await until(() => !preview.disabled, "Stale preview locked player");
    check(player.hidden && !stop.hidden, "Old preview or missing session after mode change");
    window.hold = false;
    preview.click();
    await until(() => !player.hidden, "Short preview unavailable");
    check($("watchSpeed").value === ".25" && $("watchLoop").checked && $("watchMates").hidden, "Short 1v1 playback");
    check($("watchModel").textContent.includes("Approved") && $("watchOutcome").textContent === "Drill missed",
      "Failed attempt misreported");
    stop.click();
    await until(() => stop.hidden, "Stop not confirmed");
    check(requests("/stop").length === 1 && !start.disabled, "Stop affected another session");
    window.session = { state: "blocked", message: "Leave your LAN game first." };
    await until(() => $("watchGameStatus").textContent === window.session.message, "Blocked reason missing");
    document.querySelector('a[href="#overview"]').click();
    await until(() => $("watch").hidden, "Did not leave watcher");
    const total = window.calls.length;
    await pause(3000);
    check(window.calls.length === total && $("watchPlay").textContent !== "Pause", "Background polling or playback");
    for (const { options, url, endpoint } of window.calls) {
      check(url.startsWith("http://127.0.0.1:" + endpoint.port + "/watch/") && options.method === "POST" &&
        options.headers["X-Norm-Token"] === endpoint.token && options.credentials === "omit" &&
        options.redirect === "error" && options.referrerPolicy === "no-referrer" && !options.body, "Unsafe request");
    }
    document.body.dataset.result = "pass";
  } catch (error) {
    document.body.dataset.result = error.message;
  }
  if (window.parent !== window) window.parent.postMessage(document.body.dataset.result, "*");
}

test("Watch Norm keeps drill selection, playback and local exhibitions separate", {
  skip: browser ? false : "Set CHROME_BIN to Chromium or Chrome",
}, async (t) => {
  const dir = await mkdtemp(path.join(tmpdir(), "norm-study-watch-"));
  t.after(() => rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 250 }));
  const source = await readFile(new URL("../../scripts/study-report.html", import.meta.url), "utf8");
  await writeFile(path.join(dir, "Study.html"), source.replace("</body>", () =>
    "<script>(" + verify + ")(" + JSON.stringify(watchSkills) + ")</script></body>"));
  await writeFile(path.join(dir, "Mobile.html"),
    "<body><script>onmessage=e=>document.body.dataset.result=e.data</script>" +
    '<iframe src="Study.html#watch" width="360" height="800"></iframe></body>');
  await writeFile(path.join(dir, "study-data.js"), "(" + fixture + ")();");
  // The shared header polls the PC independently of the Watch controller.
  await writeFile(path.join(dir, "training-controls.js"),
    "window.NORM_TRAINING=document.currentScript.src.includes('?resources=')?null:window.endpoint;");
  for (const page of ["Study.html", "Mobile.html"]) {
    const { stdout } = await promisify(execFile)(browser, [
      "--headless", "--disable-gpu", "--disable-extensions", "--disable-background-networking", "--no-first-run",
      "--hide-scrollbars", "--user-data-dir=" + path.join(dir, "profile"), "--window-size=1240,900",
      "--virtual-time-budget=30000", "--dump-dom", pathToFileURL(path.join(dir, page)).href,
    ], { windowsHide: true, timeout: 30000, maxBuffer: 2 << 20 });
    assert.equal(stdout.match(/<body[^>]*data-result="([^"]*)"/)?.[1], "pass", page);
  }
});
