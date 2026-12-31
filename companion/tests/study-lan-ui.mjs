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
].find((bin) => bin && existsSync(bin));

// Intercept every request before the file report loads, including direct links.
function fixture() {
  window.STUDY = { updated: new Date().toISOString(), enabled: true, replays: [], models: [], live: [] };
  if (window.calls) return;
  window.calls = [];
  window.hostInfo = {
    blue: "norm", orange: "norm", host: true, active: null,
    bots: [
      { id: "b-1111111111111111", name: "Nexto", sizes: [1, 2, 3] },
      { id: "b-2222222222222222", name: "Solo <b>only</b>", sizes: [1] },
    ],
    generations: [
      { generation: 144725, sizes: [3], sources: ["Approved 3v3"] },
      { generation: 230225, sizes: [1, 2, 3], sources: ["Recent", "Candidate"] },
    ],
  };
  window.endpoint = { port: 41111, token: "11111111-2222-4333-8444-555555555555" };
  window.fetch = async (url, options) => {
    const route = new URL(url).pathname;
    window.calls.push({ url, options, route, endpoint: window.endpoint });
    if (route === "/resources") return { ok: true, json: () => ({}) };
    if (window.offline) throw Error();
    if (window.failure) return { ok: false, json: () => ({ error: "Generation unavailable." }) };
    if (route.startsWith("/lan/save/")) {
      const [, , , blue, orange] = route.split("/");
      Object.assign(window.hostInfo, { blue, orange });
    }
    return { ok: true, json: () => structuredClone(window.hostInfo) };
  };
}

async function verify() {
  const $ = (id) => document.getElementById(id);
  const check = (ok, why) => { if (!ok) throw Error(why); };
  const until = async (ready) => {
    for (let i = 0; i < 100 && !ready(); i++) await new Promise((resolve) => setTimeout(resolve, 50));
    check(ready(), "Timeout " + $("lanMessage").textContent);
  };
  const choose = (id, value) => {
    $(id).value = value;
    $(id).dispatchEvent(new Event("change"));
  };
  const layout = () => check(document.documentElement.scrollWidth <= innerWidth + 1, "Overflow at " + innerWidth);
  // The shared header can poll hardware independently of the LAN tab.
  const lineupRequests = () => window.calls.filter((c) => c.route !== "/resources");
  const saves = () => window.calls.filter((c) => c.route.startsWith("/lan/save/")).map((c) => c.route);
  const save = $("lanSave"), scan = $("lanScan"), blue = $("lanBlueModel"), orange = $("lanOrangeModel");
  const refresh = async () => {
    scan.click();
    await until(() => !scan.disabled);
  };
  try {
    if (location.hash !== "#lan") {
      check(!lineupRequests().length, "Scanned outside LAN teams");
      document.querySelector('a[href="#lan"]').click();
    }
    await until(() => !$("lan").hidden && !blue.disabled);
    check($("studyNav").hidden && $("overview").hidden && $("practice").hidden && $("watch").hidden &&
      document.querySelector('.tabs a[aria-current="page"]').hash === "#lan", "Wrong tab");
    check(lineupRequests().length === 1 && lineupRequests()[0].route === "/lan/list", "Wrong initial request");
    check(blue.value === "norm" && orange.value === "norm" && blue.options[0].text === "Latest generation" &&
      blue.options[1].value === "norm-230225" && save.disabled, "Wrong default or generation order");
    check($("lanActive").hidden && !$("lanNexto").hidden && $("lanHost").textContent.includes("running"), "Wrong host state");
    layout();
    $("lanNexto").click();
    check(orange.parentElement.hidden && !blue.parentElement.hidden && !save.disabled, "Wrong Nexto preset");
    choose("lanBlueModel", "norm-144725");
    $("lanSwap").click();
    check(blue.parentElement.hidden && orange.value === "norm-144725", "Swap lost pinned generation");
    choose("lanBlueBot", "b-2222222222222222");
    check(save.disabled && $("lanMessage").textContent.includes("no match size"), "Incompatible modes accepted");
    check(!$("lan").querySelector("option b") && $("lanBlueBot").selectedOptions[0].text.includes("<b>"), "Bot name injected HTML");
    choose("lanBlueBot", "norm");
    check(blue.value === "norm", "Returning to Norm did not select latest");
    choose("lanBlueModel", "norm-230225");
    window.hostInfo.active = { size: 3, blue: "Neural Norm", orange: "Nexto" };
    await refresh();
    check(blue.value === "norm-230225" && orange.value === "norm-144725" && !save.disabled, "Refresh cleared draft");
    check(!$("lanActive").hidden && $("lanActive").textContent.includes("Nexto") &&
      $("lanActive").textContent.includes("3v3") && !saves().length, "Current match or preset changed on edit");
    window.failure = true;
    save.click();
    await until(() => !save.disabled);
    check($("lanMessage").textContent.includes("Generation unavailable") && orange.value === "norm-144725", "Lost failed draft");
    window.failure = false;
    window.endpoint = { port: 41112, token: "aaaaaaaa-2222-4333-8444-555555555555" };
    save.click();
    save.click();
    await until(() => !scan.disabled);
    check(saves().length === 2 && saves()[1] === "/lan/save/norm-230225/norm-144725" && save.disabled, "Wrong match or double save");
    $("lanNexto").click();
    save.click();
    await until(() => !scan.disabled);
    check(saves()[2] === "/lan/save/norm/b-1111111111111111" && save.disabled, "Wrong Nexto save");
    window.hostInfo.bots = [];
    window.hostInfo.host = false;
    window.hostInfo.active = null;
    window.hostInfo.warning = "Nexto unavailable";
    await refresh();
    check($("lanNexto").hidden && $("lanActive").hidden && save.disabled && $("lanMessage").textContent.includes("unavailable") &&
      $("lanNotice").textContent === "Nexto unavailable" && $("lanHost").textContent.includes("offline"), "Silently replaced missing bot");
    $("lanReset").click();
    check(!save.disabled && orange.value === "norm" && !orange.parentElement.hidden, "Reset failed");
    save.click();
    await until(() => !scan.disabled);
    check(saves().length === 4 && saves()[3] === "/lan/save/norm/norm", "Wrong automatic reset");
    layout();
    window.offline = true;
    await refresh();
    check(save.disabled && blue.disabled && $("lanMessage").textContent.includes("Start Norm Practice"), "Allowed stale controls");
    for (const { url, options, endpoint, route } of window.calls) {
      check((route === "/resources" || route.startsWith("/lan/")) &&
        url === "http://127.0.0.1:" + endpoint.port + route && options.method === "POST" &&
        options.headers["X-Norm-Token"] === endpoint.token && !options.body && options.credentials === "omit" &&
        options.redirect === "error" && options.referrerPolicy === "no-referrer", "Unsafe request");
    }
    document.body.dataset.result = "pass";
  } catch (error) {
    document.body.dataset.result = error.message;
  }
  if (window.parent !== window) window.parent.postMessage(document.body.dataset.result, "*");
}

test("LAN teams edits, validates, and explicitly saves a future spectator lineup", {
  skip: browser ? false : "Set CHROME_BIN to Chromium or Chrome",
}, async (t) => {
  const dir = await mkdtemp(path.join(tmpdir(), "norm-study-lan-"));
  t.after(() => rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 250 }));
  const source = await readFile(new URL("../../scripts/study-report.html", import.meta.url), "utf8");
  await writeFile(path.join(dir, "Study.html"), source.replace("</body>", () => "<script>(" + verify + ")()</script></body>"));
  await writeFile(path.join(dir, "Mobile.html"),
    "<body><script>onmessage=e=>document.body.dataset.result=e.data</script>" +
    '<iframe src="Study.html#lan" width="360" height="800"></iframe></body>');
  await writeFile(path.join(dir, "study-data.js"), "(" + fixture + ")();");
  await writeFile(path.join(dir, "training-controls.js"), "window.NORM_TRAINING=window.endpoint;");
  for (const page of ["Study.html", "Mobile.html"]) {
    const { stdout } = await promisify(execFile)(browser, [
      "--headless", "--disable-gpu", "--disable-extensions", "--disable-background-networking", "--no-first-run",
      "--hide-scrollbars", "--user-data-dir=" + path.join(dir, "profile"), "--window-size=1240,900",
      "--virtual-time-budget=30000", "--dump-dom", pathToFileURL(path.join(dir, page)).href,
    ], { windowsHide: true, timeout: 30000, maxBuffer: 2 << 20 });
    assert.equal(stdout.match(/<body[^>]*data-result="([^"]*)"/)?.[1], "pass", page);
  }
});
