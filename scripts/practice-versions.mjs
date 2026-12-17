import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const parts = ["driver", "mechanics", "tactics", "replays", "reporting"];
const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");
const digest = (value) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value) ? value : null;
const short = (value) => value?.slice(0, 8) ?? null;
const build = (hashes) => parts.every((part) => hashes?.[part])
  ? short(sha(parts.map((part) => part + ":" + hashes[part]).join("\n"))) : null;

export function runtimeReceipt(data) {
  if (!Number.isSafeInteger(data.pid) || data.pid <= 0 || !Number.isSafeInteger(data.started) ||
      data.started <= 0 || data.started > Date.now() + 1000) return null;
  return {
    pid: data.pid,
    started: new Date(data.started).toISOString(),
    hashes: Object.fromEntries(parts.map((part) => [part, digest(data.components?.[part])])),
    replays: digest(data.replays),
  };
}

// Use the same file order and raw bytes as runtime_version.py. Only the
// driver can report what it actually imported. Disk is the next spawn.
export function builds(root = fileURLToPath(new URL("../practice/", import.meta.url))) {
  const cache = new Map();
  function read(name) {
    const file = path.join(root, name);
    const stat = fs.lstatSync(file);
    if (!stat.isFile() || stat.size > 2_000_000 || !stat.size) throw Error("Unavailable source");
    const stamp = [stat.ino, stat.ctimeMs, stat.mtimeMs, stat.size].join("/");
    if (cache.get(name)?.stamp !== stamp) {
      const bytes = fs.readFileSync(file);
      const value = name === "components.json" ? JSON.parse(bytes.toString("utf8")) : sha(bytes);
      cache.set(name, { stamp, value });
    }
    return cache.get(name).value;
  }

  function component(part) {
    try {
      const names = read("components.json")[part];
      if (!Array.isArray(names) || !names.length) return null;
      return sha(names.map((name) => {
        if (typeof name !== "string" || !/^[a-z_]+\.py$/.test(name)) throw Error("Invalid component");
        return name + ":" + read(name);
      }).join("\n"));
    } catch {
      return null;
    }
  }

  // The simulation revision changes even for timing-only promotions.
  function simulation(model) {
    return model?.revision ? short(sha([model.revision, model.metrics.drills, model.metrics.updates].join("/"))) : null;
  }

  return (runtime, driver, accepted, replay) => {
    const active = !!(runtime || driver);
    const hashes = Object.fromEntries(parts.map((part) => [part, component(part)]));
    const components = parts.map((key) => {
      const actual = runtime?.hashes[key], next = hashes[key];
      const status = !active ? "offline" : !actual || !next ? "unknown" : actual === next ? "current" : "spawn";
      return { key, live: short(actual), ready: short(next), status };
    });
    return {
      active, started: runtime?.started ?? null, legacy: active && !runtime,
      live: build(runtime?.hashes), ready: build(hashes), components,
      simulation: { live: simulation(driver), ready: simulation(accepted) },
      replays: { live: short(runtime?.replays), ready: short(replay) },
    };
  };
}
