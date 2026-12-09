// Loopback fixture for PrivateSync.Tests.ps1. Exercise the actual relay with a disposable SQLite database.
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createRelay } from "../relay/server.mjs";

const directory = process.argv[2];
const server = createRelay({ filename: ":memory:", adminKey: process.env.NORM_SYNC_FIXTURE_KEY });
const [handleRequest] = server.listeners("request");
server.removeListener("request", handleRequest);
let analyticsRequests = 0;
let dailyUploadAttempts = 0, dailyResetTime = 0;
const pendingSummaries = new Set();
const pendingScoreboards = new Set();
server.on("request", (req, res) => {
  const mode = readFileSync(join(directory, "mode"), "utf8");
  if (req.url === "/v2/device/profile" && req.headers.authorization === "Bearer " + "k".repeat(43)) {
    if (req.method !== "GET") return res.writeHead(405).end();
    return res.writeHead(200, {"Content-Type":"application/json"}).end(JSON.stringify({
      playerId:"Steam|76561198012345678|0", discordId:"123456789012345678",
      discordUsername:"test_account", platformUsername:"Sam\nple 🎮"
    }));
  }
  if (req.url === "/v2/analytics/open" && req.headers.authorization === "Bearer " + "k".repeat(43)) {
    if (req.method !== "POST") return res.writeHead(405).end();
    const target = analyticsRequests++ ? "https://unrelated.invalid" : "http://127.0.0.1:" + server.address().port;
    return res.writeHead(200, {"Content-Type":"application/json"}).end(JSON.stringify({url:target + "/analytics#" + "t".repeat(43)}));
  }
  if (req.url.startsWith("/v2/verify/")) {
    let body = "";
    req.on("data", chunk => { body += chunk; });
    req.on("end", () => {
      const {handoff, acceptSelfReported} = JSON.parse(body);
      if (req.method !== "POST" || req.headers.authorization || !acceptSelfReported ||
          body !== JSON.stringify({handoff, acceptSelfReported:true})) {
        res.writeHead(400).end();
        return;
      }
      const preview = req.url === "/v2/verify/preview";
      const player = {playerId:"Steam|76561198012345678|0"};
      const epic = "Epic|00112233445566778899aabbccddeeff|0";
      switch (handoff) {
        case "g".repeat(43): player.playerId = "Steam|76561198012345678|1"; break;
        case "x".repeat(43): if (!preview) player.playerId = epic; break;
        case "s".repeat(43): player.source = "self-reported"; break; // wrong platform
        case "u".repeat(43): player.source = "unknown"; break;
        case "c".repeat(43): player.playerId = epic; player.source = "self-reported"; break;
        case "d".repeat(43):
          player.playerId = epic;
          if (!preview) player.source = "self-reported";
          break;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify(preview ? player : {token:"k".repeat(43), protocol:2, ...player}));
    });
    return;
  }
  if (mode.startsWith("backlog") && req.method === "PUT" &&
      ["/v2/batches/", "/v2/replay-batches/", "/v3/replay-batches/", "/v4/replay-batches/", "/v5/replay-batches/",
        "/v9/context-batches/", "/v10/context-batches/","/v11/context-batches/"].some(prefix => req.url.startsWith(prefix))) {
    req.resume();
    if (Date.now() < dailyResetTime) appendFileSync(join(directory, "early-quota-put"), req.url + "\n");
    if (mode === "backlog-daily" && ++dailyUploadAttempts === 2) {
      const delay = 6;
      dailyResetTime = Date.now() + delay * 1000;
      return res.writeHead(429, {"Content-Type":"application/json", "Retry-After":String(delay)})
        .end(JSON.stringify({error:"daily_upload_limit"}));
    }
    const summary = req.url.startsWith("/v3/"), mechanics = req.url.startsWith("/v4/"), boosts = req.url.startsWith("/v5/");
    if (req.url.startsWith("/v11/") && mode === "backlog-legacy-walkthrough") {
      appendFileSync(join(directory,"deferred-walkthrough"),req.url+"\n");
      return res.writeHead(404).end();
    }
    if (req.url.startsWith("/v10/")) {
      if (mode === "backlog-positions-only") {
        appendFileSync(join(directory,"deferred-scoreboard-context"),req.url+"\n");
        return res.writeHead(404).end();
      }
      pendingScoreboards.add(req.url.split("/").at(-1));
    }
    if (mode === "backlog-old-relay" && (summary || mechanics || boosts)) {
      appendFileSync(join(directory, summary ? "deferred-summary" : mechanics ? "deferred-mechanics" : "deferred-pads"), req.url + "\n");
      return res.writeHead(404).end();
    }
    if (summary || mechanics || boosts) pendingSummaries.add(req.url.split("/").at(-1));
    appendFileSync(join(directory, "backlog-puts"), req.url + "\n");
    return res.writeHead(202, {"Content-Type":"application/json"}).end('{"status":"pending"}');
  }
  if (mode.startsWith("backlog") && req.url === "/v2/receipts") {
    let body = "";
    req.on("data", chunk => { body += chunk; });
    req.on("end", () => {
      const { ids } = JSON.parse(body);
      const committed = ids.filter(id => mode === "backlog-drain" || mode === "backlog-legacy-walkthrough" ||
        mode === "backlog-old-context-host" && !pendingScoreboards.has(id) ||
        mode === "backlog-old-host" && !pendingSummaries.has(id));
      res.writeHead(200, {"Content-Type":"application/json"}).end(JSON.stringify({
        pending: ids.filter(id => !committed.includes(id)), committed, rejected: []
      }));
    });
    return;
  }
  if (req.url.startsWith("/v2/batches/")) appendFileSync(join(directory, "puts"), req.url + "\n");
  if (req.url === "/redirect-target") {
    writeFileSync(join(directory, "redirect-followed"), "");
    res.writeHead(403).end();
  } else if (mode === "redirect" && req.url === "/v1/pair") {
    res.writeHead(307, { Location: "/redirect-target" }).end();
  } else if ((mode === "offline" || mode === "busy") && req.url.startsWith("/v2/batches/")) {
    writeFileSync(join(directory, "retry-attempted"), "");
    if (mode === "busy") res.writeHead(429, {"Retry-After":"4"}).end();
    else res.writeHead(503).end();
  } else if (mode === "badreceipt" && req.url === "/v2/receipts") {
    writeFileSync(join(directory, "bad-receipt-seen"), "");
    res.writeHead(200, { "Content-Type": "application/json" }).end('{"committed":["unknown"]}');
  } else if (mode === "legacy" && req.url.startsWith("/v2/batches/")) {
    res.writeHead(401).end();
  } else {
    handleRequest(req, res);
  }
});
server.listen(0, "127.0.0.1", () => console.log(server.address().port));
process.stdin.resume();
process.stdin.on("end", () => { server.closeAllConnections(); server.close(); });
