import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { once } from "node:events";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { rankLineups } from "../cloudflare/public/companion-assets/analytics-lineups.mjs";

const browser = [process.env.CHROME_BIN,
  path.join(process.env.ProgramFiles || "", "Google/Chrome/Application/chrome.exe"),
  "/usr/bin/chromium", "/usr/bin/google-chrome"].find(bin => bin && existsSync(bin));
const root = new URL("../cloudflare/public/",import.meta.url);
function windowStats(games,goals,assists,saves) {
  return { totals:{games,finished:games,goals,assists,saves,shots:goals*2},
    reported:{goals:games,assists:games,saves:games,shots:games}, shooting:{goals,shots:goals*2,games} };
}
const players = ["Finisher","Passer","Keeper","Flex","Rookie"].map((name,i) => ({
  id: String(i+1), name, recent:[], months:[], windows:{
    all:windowStats(i===4 ? 1 : 7,[21,3,2,8,1][i],[3,19,5,8,1][i],[2,5,25,9,0][i]),
    month:windowStats([13,1,1,0,0][i], [9,3,1,0,0][i], [6,0,2,0,0][i], [11,2,1,0,0][i]),
    week:windowStats(0,0,0,0) }
}));
const snapshot = { version:1,guild:{id:"guild",name:"Fixture server"},playerCount:players.length,
  generatedAt:"2026-12-08T12:00:00Z",players };

// This script runs inside the real dashboard at both viewport widths.
async function check(expectedTeams) {
  const byId = id => document.getElementById(id);
  const verify = (condition,msg) => { if (!condition) throw Error(msg); };
  try {
    if (byId("dashboard").hidden) await new Promise(resolve => {
      const observer = new MutationObserver(() => { if (!byId("dashboard").hidden) { observer.disconnect(); resolve(); } });
      observer.observe(byId("dashboard"),{attributes:true,attributeFilter:["hidden"]});
    });
    document.querySelector('[data-view="teams"]').click();
    const size = byId("team-size"), list = byId("best-list");
    const change = (el,val) => { el.value = val; el.dispatchEvent(new Event("change",{bubbles:true})); };
    function checkRoles() {
      for (const side of ["best","worst"]) {
        const cards = byId(side + "-list").children, teams = expectedTeams[size.value][side];
        verify(cards.length === teams.length,"matching lineup count for " + side);
        for (let i = 0; i < teams.length; i++) {
          const team = teams[i], card = cards[i];
          const entries = card.querySelectorAll(".team-roles > span");
          verify(card.querySelector("h3").textContent === team.names.join(" + "),"lineup heading order");
          verify(entries.length === team.names.length,"one role entry per teammate for " + size.value + "v" + size.value);
          team.names.forEach((name,index) => {
            const roles = team.roles.filter(role => role.playerId === team.ids[index]).map(role => role.label);
            verify(entries[index].querySelector("strong")?.textContent === name,"role entries follow lineup order");
            verify(entries[index].textContent === name + " · " + (roles.join(" + ") || "Team depth"),"assigned roles for " + name);
          });
        }
      }
    }
    verify(size.value === "3" && list.children.length === 2,"default 3v3 results");
    checkRoles();
    verify(/4 of 5 players eligible/.test(byId("team-coverage").textContent),"sample coverage");
    verify(!byId("worst-teams").hidden && document.querySelectorAll(".team-reason").length >= 4,"explained low and high fits");
    verify(/Smallest player sample 7 games/.test(list.textContent),"per-player sample size");
    verify(byId("player").closest("label").hidden,"irrelevant filters hidden");
    change(size,"4");
    checkRoles();
    verify(list.children.length === 1 && byId("worst-teams").hidden,"single unique team");
    change(size,"2");
    checkRoles();
    verify(list.children.length === 3 && byId("worst-list").children.length === 3,"six doubles combinations");
    document.querySelector(".team-pool summary").click();
    verify(document.querySelectorAll("#pool-choices input:checked").length === 4,"default all eligible");
    verify(document.querySelector('#pool-choices input[value="5"]').disabled,"short samples excluded");
    byId("pool-none").click();
    verify(!byId("team-missing").hidden && !byId("pool-all").disabled,"empty pool feedback");
    for (const id of [1,2]) document.querySelector('#pool-choices input[value="'+id+'"]').click();
    verify(list.children.length === 1 && /Finisher \+ Passer/.test(list.textContent),"custom pool");
    const search = byId("pool-search");
    search.value = "Keeper"; search.dispatchEvent(new Event("input"));
    verify(document.querySelectorAll("#pool-choices label:not([hidden])").length === 1,"roster search");
    change(byId("period"),"week");
    verify(/0 eligible players/.test(byId("team-missing-detail").textContent),"period with no data");
    change(byId("period"),"all");
    byId("pool-all").click();
    change(size,"3"); change(byId("period"),"month");
    verify(!byId("team-missing").hidden && /Include players with 1–2 games/.test(byId("team-missing-detail").textContent),"provisional discovery");
    byId("team-provisional").click();
    verify(!byId("team-results").hidden && byId("worst-teams").hidden && list.children.length === 1,"provisional lineup");
    verify(/2 provisional players/.test(list.textContent) && /1 game/.test(list.textContent),"provisional coverage");
    byId("team-provisional").click();
    verify(!byId("team-missing").hidden,"opt out of limited data");
    change(byId("period"),"all");
    verify(!byId("team-results").hidden && document.documentElement.scrollWidth <= innerWidth,"layout overflow");
    document.querySelector('[data-view="overview"]').click();
    verify(!byId("player").closest("label").hidden,"individual filters restored");
    parent.postMessage("pass " + innerWidth,location.origin);
  } catch (e) { parent.postMessage("fail " + e.message,location.origin); }
}
test("team combinations through the dashboard on desktop and mobile", {skip:browser ? false : "Set CHROME_BIN to Chromium or Chrome"}, async t => {
  const server = createServer(async (req,res) => {
    const url = new URL(req.url,"http://localhost");
    if (url.pathname === "/") {
      res.setHeader("Content-Type","text/html");
      return res.end('<body><script>onmessage=e=>{if(e.origin===location.origin)document.body.append(e.data+";")}</script>' +
        [1100,360].map(w=>'<iframe style="width:'+w+'px;height:800px;border:0" src="/analytics"></iframe>').join(""));
    }
    if (url.pathname === "/v2/analytics/data") {
      res.setHeader("Content-Type","application/json");
      return res.end(JSON.stringify({ snapshot,viewer:"1" }));
    }
    if (url.pathname === "/check.mjs") {
      res.setHeader("Content-Type","text/javascript");
      const teams = Object.fromEntries([2,3,4].map(size => [size,rankLineups(players,"all",size)]));
      return res.end("(" + check.toString() + ")(" + JSON.stringify(teams) + ")");
    }
    if (url.pathname === "/analytics") {
      res.setHeader("Content-Type","text/html");
      const html = await readFile(new URL("analytics.html",root),"utf8");
      return res.end(html.replace("</body>",'<script type="module" src="/check.mjs"></script></body>'));
    }
    if (!/^\/companion-assets\/[\w.-]+$/.test(url.pathname)) { res.writeHead(404); return res.end(); }
    const mime = { ".mjs":"text/javascript",".js":"text/javascript",".css":"text/css",".woff2":"font/woff2",".webp":"image/webp",".png":"image/png" };
    res.setHeader("Content-Type",mime[path.extname(url.pathname)] || "application/octet-stream");
    try { res.end(await readFile(new URL("." + url.pathname,root))); } catch { res.writeHead(404); res.end(); }
  });
  server.listen(0,"127.0.0.1");
  await once(server,"listening");
  t.after(() => new Promise(resolve => server.close(resolve)));
  const profile = await mkdtemp(path.join(tmpdir(),"norm-team-browser-"));
  t.after(() => rm(profile,{recursive:true,force:true,maxRetries:5,retryDelay:250}));
  const { stdout } = await promisify(execFile)(browser,["--headless","--disable-gpu","--no-sandbox","--disable-extensions",
    "--disable-background-networking","--no-first-run","--hide-scrollbars","--user-data-dir=" + profile,
    "--virtual-time-budget=7000","--dump-dom","http://127.0.0.1:" + server.address().port],
    {windowsHide:true,timeout:45000,maxBuffer:2<<20});
  assert.doesNotMatch(stdout,/fail [^;<]+;/);
  for (const width of [1100,360]) assert.ok(stdout.includes("pass " + width + ";"),stdout);
});
