import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import fs from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { parseWatchRoute } from "./study-drills.mjs";

const practice = fileURLToPath(new URL("../practice/", import.meta.url));
const python = path.join(practice, ".local", "test311", "Scripts", "python.exe");
const launchTraining = () => promisify(execFile)(python, ["-u", "start.py", "--training-only"],
  { cwd: practice, windowsHide: true, timeout: 30000 });

function mark(file) {
  if (!fs.existsSync(file)) fs.writeFileSync(file, "true", { flag: "wx", mode: 0o600 });
}

export function trainingCommands(folder, status, launch = launchTraining) {
  const pause = path.join(folder, "training.paused");
  return async action => {
    const ai = status();
    if (action === "stop") {
      fs.mkdirSync(folder, { recursive: true });
      mark(pause);
      mark(path.join(folder, "replays.stop"));
      return ai.watching ? "stopping" : "stopped";
    }
    if (action !== "start" || ai.stopping || (ai.watching && !ai.continuous))
      throw Error("Training is busy.");
    if (!ai.continuous) await launch();
    if (!status().continuous) throw Error("Trainer did not start.");
    fs.rmSync(pause, { force: true });
    return "running";
  };
}

// The local file dashboard gets a new capability each time the watcher
// starts. Only fixed actions and known drill/size pairs are accepted.
export async function listenForTraining(command, watch = null) {
  const token = randomUUID();
  let port, busy = false;
  const server = createServer({ requestTimeout: 5000, headersTimeout: 5000 }, async (req, res) => {
    const end = code => res.writeHead(code).end();
    res.setHeader("Cache-Control", "no-store");
    const drill = watch && parseWatchRoute(req.url);
    if (req.headers.host !== "127.0.0.1:" + port || req.headers.origin !== "null" ||
        (!drill && !["/start", "/stop"].includes(req.url)) || req.headers["transfer-encoding"] ||
        Number(req.headers["content-length"] ?? 0) !== 0) return end(403);
    res.setHeader("Access-Control-Allow-Origin", "null");
    if (req.method === "OPTIONS") {
      if (req.headers["access-control-request-method"] !== "POST" ||
          req.headers["access-control-request-headers"]?.toLowerCase() !== "x-norm-token") return end(403);
      res.setHeader("Access-Control-Allow-Headers", "X-Norm-Token");
      res.setHeader("Access-Control-Allow-Methods", "POST");
      res.setHeader("Access-Control-Allow-Private-Network", "true");
      return end(204);
    }
    if (req.method !== "POST" || req.headers["x-norm-token"] !== token) return end(403);
    if (!drill && busy) return end(409);
    if (!drill) busy = true;
    try {
      const result = drill ? await watch(drill) : { state: await command(req.url.slice(1)) };
      res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify(result));
    } catch {
      end(503);
    } finally {
      if (!drill) busy = false;
    }
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  port = server.address().port;
  return { config: { port, token }, close() { watch?.close?.(); server.close(); server.closeAllConnections(); } };
}
