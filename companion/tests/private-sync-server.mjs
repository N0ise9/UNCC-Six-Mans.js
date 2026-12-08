// Loopback fixture for PrivateSync.Tests.ps1. Exercise the actual relay with a disposable SQLite database.
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createRelay } from "../relay/server.mjs";

const directory = process.argv[2];
const server = createRelay({ filename: ":memory:", adminKey: process.env.NORM_SYNC_FIXTURE_KEY });
const [handleRequest] = server.listeners("request");
server.removeListener("request", handleRequest);
server.on("request", (req, res) => {
  const mode = readFileSync(join(directory, "mode"), "utf8");
  if (req.url.startsWith("/v2/batches/")) appendFileSync(join(directory, "puts"), req.url + "\n");
  if (req.url === "/redirect-target") {
    writeFileSync(join(directory, "redirect-followed"), "");
    res.writeHead(403).end();
  } else if (mode === "redirect" && req.url === "/v1/pair") {
    res.writeHead(307, { Location: "/redirect-target" }).end();
  } else if ((mode === "offline" || mode === "busy") && req.url.startsWith("/v2/batches/")) {
    writeFileSync(join(directory, "retry-attempted"), "");
    res.writeHead(mode === "busy" ? 429 : 503).end();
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
