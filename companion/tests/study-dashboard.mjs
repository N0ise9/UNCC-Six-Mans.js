import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { promisify } from "node:util";
import { modelReport } from "../../scripts/study-watch.mjs";

const browser = [
  process.env.CHROME_BIN,
  path.join(process.env.ProgramFiles || "", "Google/Chrome/Application/chrome.exe"),
  "/usr/bin/chromium",
  "/usr/bin/google-chrome",
].find((bin) => bin && existsSync(bin));
const { fitStudy } = createRequire(import.meta.url)("../../src/runtime/walkthroughStudy.ts");

// One recurring 2v2 direction with matching held-out movement and no
// observations for tactical choices. The other modes have no examples.
const games = Array.from({ length: 12 }, (_, i) => ({
  at: i * 360000,
  end: i * 360000 + 300000,
  size: 2,
  motion: { version: 1, size: 2, rows: [[2, 24, 0, 240, 2400]] },
  observations: [],
}));

// The file is actually reloaded by the dashboard. Vary each response within
// one document so a full page navigation cannot accidentally pass this test.
function fixture(before, after) {
  const revision = (window.fixtureRevision = (window.fixtureRevision || 0) + 1);
  const at = Date.UTC(2026, 0, 1);
  window.STUDY = window.badFixture
    ? {}
    : {
        since: new Date(at).toISOString(),
        updated: new Date(at + revision * 30000).toISOString(),
        enabled: true,
        models: revision < 5 ? before : after,
        practice: {
          library: 225000, local: 12, watching: true, updated: new Date(at).toISOString(),
          modes: [1, 2, 3].map(size => ({
            size, trained: 60000, held: 15004, decisions: 1800000, movements: 19670000, followups: 1100000,
            compared: 90, validated: 60, forecast: {
              contexts: 120, validatedContexts: 80, rmse: 749, velocityRmse: 824, examples: 2700000,
            }, actions: { control: 13, strike: 9, support: 4, cover: 2, challenge: 6, shadow: 7 },
          })),
          training: { updates: 32000, comparisons: 41, adjustments: revision, projected: 277, drills: 1300 },
          matches: null, validated: { updates: 32000, drills: 1300 },
          evaluation: { accepted: true, before: {drills:128, scored:10, conceded:14, with_touch:97},
            after: {drills:128, scored:15, conceded:6, with_touch:96} },
        },
        live: [{ source: "history", size: 2, start: new Date(at).toISOString() }],
        replays: Array.from({ length: 12 + revision }, (_, i) => ({
          size: i === 0 ? 3 : 2,
          at: at + i * 400000,
          frames: 1600,
          study: { frames: 6000 },
          tactics: [{ role: "first", scenario: "onBall", choice: "keepClose", outcome: "positive", t: 1000 }],
        })),
      };
}

// Executed by Chrome next to the real dashboard script. A virtual clock
// exercises the real timer interval without a wall-clock wait in CI.
async function verify() {
  const byId = (id) => document.getElementById(id);
  const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  function check(ok, reason) {
    if (!ok) throw new Error(reason);
  }
  async function until(predicate, reason) {
    for (let i = 0; i < 100 && !predicate(); i++) await pause(50);
    check(predicate(), reason);
  }
  function change(id, value) {
    byId(id).value = value;
    byId(id).dispatchEvent(new Event("change"));
  }
  function layout() {
    check(document.documentElement.scrollWidth <= innerWidth + 1, "Overflow at " + innerWidth);
  }
  function preserved() {
    check(document.querySelector('#modes button[value="2"][aria-pressed="true"]'), "Lost selected mode");
    check(byId("situation").value === "onBall" && byId("source").value === "history", "Lost selected filters");
    check(!byId("replayPage").querySelector("button").disabled, "Returned to the first replay page");
  }
  const count = () => Number(document.querySelector("#totals dd")?.textContent);
  const auto = byId("autoRefresh");
  const visible = (id) => byId(id).getClientRects().length > 0;
  const scores = () => ["motionScores", "tacticScores"].every((id) => byId(id).querySelector(".meter"));
  try {
    if (location.hash === "#readiness") {
      check(innerWidth === 360, "Incorrect mobile viewport");
      check(auto.checked, "The auto-refresh preference was lost after reopening the file");
      check(visible("readiness") && scores(), "A direct readiness link did not render scores");
      byId("motionScores-0").open = true;
      layout();
      document.querySelector('a[href="#practice"]').click();
      await until(() => visible("practice") && !visible("studyNav"), "No mobile AI training view");
      byId("aiActions-2").open = true;
      layout();
      auto.click();
      document.querySelector('a[href="#overview"]').click();
      await until(() => visible("overview"), "No return to overview");
      layout();
    } else {
      check(!auto.checked && count() === 13, "The study should open with auto-refresh off");
      await pause(30500);
      check(window.fixtureRevision === 1, "Loaded data before auto-refresh was enabled");
      document.querySelector('#modes button[value="2"]').click();
      change("situation", "onBall");
      change("source", "history");
      byId("replayPage").querySelector("button:last-child").click();
      preserved();
      layout();
      auto.click();
      await pause(29900);
      check(window.fixtureRevision === 1, "Auto-refresh fired before 30 seconds");
      await until(() => count() === 13 && window.fixtureRevision === 2, "No update after 30 seconds");
      preserved();
      auto.click();
      await pause(30500);
      check(window.fixtureRevision === 2, "Auto-refresh did not stop");

      window.badFixture = true;
      byId("refresh").click();
      await until(() => visible("notice") && window.fixtureRevision === 3, "No refresh failure notice");
      check(count() === 13, "Invalid data replaced the last usable study");
      window.badFixture = false;
      byId("refresh").click();
      await until(() => count() === 15 && !visible("notice"), "Manual refresh did not recover");
      preserved();

      document.querySelector('a[href="#readiness"]').click();
      await until(() => visible("readiness") && !visible("overview") && scores(), "Readiness page not shown");
      check(!byId("motionScores").querySelector(".s4"), "Insufficient movement data displayed as ready");
      check(byId("motionScores").querySelectorAll(".meter").length === 4, "Lost 2v2 filter on readiness page");
      check(!byId("tacticScores").querySelector(".s4"), "Tactics cannot pass without observations");
      byId("motionScores-2").querySelector("summary").click();
      layout();
      auto.click();
      await pause(30500);
      check(window.fixtureRevision === 5 && visible("readiness") && scores(), "Refresh lost the readiness page");
      check(byId("motionScores-2").open, "Refresh collapsed the movement explanation");
      check(
        byId("motionScores-2").querySelector(".s4")?.textContent.includes("100%"),
        "Validated movement did not update"
      );
      check(!byId("tacticScores").querySelector(".s4"), "Movement progress inflated tactic scores");
      document.querySelector('a[href="#practice"]').click();
      await until(() => visible("practice") && !visible("readiness"), "No AI training view");
      check(byId("aiEvidence").childElementCount === 3, "Missing practice modes");
      check(byId("aiTest").textContent.includes("New version accepted"), "Missing simulation test");
      document.querySelector('#aiModes button[value="2"]').click();
      byId("aiActions-2").open = true;
      await pause(30500);
      check(byId("aiEvidence").childElementCount === 1 && byId("aiActions-2").open, "AI refresh lost the filter");
      check(byId("aiUse").querySelector("dd.mint").textContent === "6", "AI comparisons did not update");
      layout();
    }
    document.body.dataset.result = "pass";
  } catch (error) {
    document.body.dataset.result = error.message;
  }
  if (window.parent !== window) window.parent.postMessage(document.body.dataset.result, "*");
}

test(
  "the local study refreshes in place every 30 seconds and keeps the selected view and filters",
  { skip: browser ? false : "Set CHROME_BIN to Chromium or Chrome" },
  async (t) => {
    const dir = await mkdtemp(path.join(tmpdir(), "norm-study-browser-"));
    t.after(() => rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 250 }));
    const page = path.join(dir, "Study.html");
    const mobile = path.join(dir, "Mobile.html");
    const source = await readFile(new URL("../../scripts/study-report.html", import.meta.url), "utf8");
    await writeFile(
      page,
      source.replace("</body>", () => "<script>(" + verify + ")()</script></body>")
    );
    // Desktop Chrome imposes a minimum outer width. Use a child viewport
    // so the mobile layout is tested at precisely 360 CSS pixels.
    await writeFile(
      mobile,
      "<body><script>onmessage=e=>document.body.dataset.result=e.data</script>" +
        '<iframe src="Study.html#readiness" width="360" height="800"></iframe></body>'
    );
    const snapshots = [games.slice(0, 2), games].map((history) => modelReport(history, fitStudy));
    await writeFile(path.join(dir, "study-data.js"), "(" + fixture + ")(..." + JSON.stringify(snapshots) + ");");
    for (const width of [1440, 360]) {
      const { stdout } = await promisify(execFile)(
        browser,
        [
          "--headless",
          "--disable-gpu",
          "--disable-extensions",
          "--disable-background-networking",
          "--no-first-run",
          "--hide-scrollbars",
          "--user-data-dir=" + path.join(dir, "profile"),
          "--window-size=" + width + ",800",
          "--virtual-time-budget=185000",
          "--dump-dom",
          pathToFileURL(width === 360 ? mobile : page).href,
        ],
        { windowsHide: true, timeout: 45000, maxBuffer: 2 << 20 }
      );
      assert.equal(stdout.match(/<body[^>]*data-result="([^"]*)"/)?.[1], "pass", "Study width " + width);
    }
  }
);
