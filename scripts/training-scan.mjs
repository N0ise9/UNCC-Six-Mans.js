import fs from "node:fs";
import { createHash } from "node:crypto";
import path from "node:path";
import { attributes } from "./training-import.mjs";

const identity = file => process.platform === "win32" ? file.toLowerCase() : file;
const auditMs = 6 * 60 * 60 * 1000;
const child = e => e.isDirectory() || /\.zip$/i.test(e.name);

// The roster-recovery decoder changes which replays qualify, without
// changing what the server already acknowledged for these Windows imports.
export const priorWindowsVersion = "5a5faf4405fdf21639f377868af009697719b9288c3d0483c745aa748364deb6";

// Before scan receipts the key covered the whole worker. Only this exact
// combination of compiled analysis and Windows reader is compatible with
// the prior release. All other builds use their own distinct key.
export function checkpointVersion(reader, model) {
  if (!reader || !model) throw new Error("Missing training version.");
  const current = createHash("sha256").update(JSON.stringify([reader, model])).digest("hex");
  return current === "6bdce9fc76596b785154c29d5c255fa14b856fa453250a7bb375c7752953a0f2"
    ? priorWindowsVersion
    : current;
}

function labels(directory) {
  return ["metadata.json", "metadata.jsonl"].map(name => {
    const info = fs.lstatSync(path.join(directory, name), { bigint: true, throwIfNoEntry: false });
    return info ? attributes(info) : "";
  }).join("/");
}

// A folder receipt covers direct loose files only. Subdirectories have
// independent timestamps and ZIPs can be replaced in place, so always visit
// both. Only an unchanged leaf with neither can skip listing entirely.
export function trainingScan(cache, root, { previous, settling, visited, dirty, listings = new Map() }, now = Date.now()) {
  const folders = new Map(), archives = new Map();
  return {
    cache,
    folder(directory, info) {
      const id = identity(directory);
      if (visited.has(id)) return { leaf: true };
      visited.add(id);
      const meta = labels(directory);
      const receipt = cache.receipt(directory, ["folder", root, attributes(info), meta]);
      const prior = cache.completed(receipt);
      // Writing into an existing file needn't change its parent timestamp.
      // Watch for those edits and occasionally verify loose files even on
      // drives where watching isn't supported or events were missed offline.
      if (prior && now >= prior.checked && now - prior.checked < auditMs &&
          !dirty.has(id) && !dirty.has("*")) return prior;
      if (prior) cache.invalidate(receipt);
      listings.delete(directory);
      folders.set(directory, { receipt, meta, ready: false });
    },
    children(directory) {
      // A mixed directory may have thousands of loose files and just one
      // subfolder. Keep only the child folders and ZIP names in memory.
      if (!listings.has(directory))
        listings.set(directory, fs.readdirSync(directory, { withFileTypes: true }).filter(child));
      return listings.get(directory);
    },
    listed(directory, entries) {
      const state = folders.get(directory);
      state.leaf = !entries.some(child);
      if (!state.leaf) listings.set(directory, entries.filter(child));
      state.ready = true;
    },
    eligible(file, info, source) {
      const id = identity(file);
      if (visited.has(id)) return false;
      visited.add(id);
      const archive = /\.zip$/i.test(file);
      const folder = folders.get(path.dirname(file));
      const key = [attributes(info), source, archive ? "" : folder.meta].join("/");
      let receipt;
      if (archive) {
        receipt = cache.receipt(file, ["archive", key]);
        if (cache.completed(receipt)) return false;
      } else if (source !== "auto" || folder.meta === "/") {
        // Also recognizes pre-upgrade checkpoints and avoids making all
        // unchanged siblings settle again when one new loose file arrives.
        if (cache.lookup(cache.entry(file, info, source)) !== undefined) return false;
      }
      // Wait for two observations even if a file retained an old timestamp
      // while being copied. Remember only work that still needs settling.
      const prior = previous.get(id);
      if (prior?.key !== key || prior.retryAt > now) {
        settling.set(id, prior?.key === key ? prior : { key });
        if (!archive) folder.ready = false;
        return false;
      }
      if (archive) archives.set(file, receipt);
      return true;
    },
    defer(file) {
      const id = identity(file);
      const prior = previous.get(id);
      // A failed archive read might have taken minutes already. Back off
      // just that input, while letting a changed file settle immediately.
      if (prior) settling.set(id, { key: prior.key, retryAt: Date.now() + 300_000 });
      archives.delete(file);
      const folder = folders.get(path.dirname(file));
      if (folder && !/\.zip$/i.test(file)) folder.ready = false;
    },
    finishArchive(file) {
      const receipt = archives.get(file);
      if (receipt) cache.complete(receipt, false);
      archives.delete(file);
    },
    finish() {
      // Called only after all writes have been acknowledged. Errors or a
      // stopped worker leave the per-member checkpoint available for resume.
      for (const { ready, leaf, receipt } of folders.values()) if (ready) cache.complete(receipt, leaf);
    },
  };
}

// Windows supports a single native subtree watch without opening every
// replay. Watch notifications only invalidate receipts. Discovery still
// enforces the configured root and rejects links and junctions.
export function watchTrainingFolder(root, invalidate) {
  if (process.platform !== "win32") return;
  try {
    const watcher = fs.watch(root, { recursive: true, persistent: false }, (_, name) => {
      if (!name) return invalidate("*");
      invalidate(identity(path.dirname(path.join(root, name))));
    });
    watcher.on("error", () => {
      invalidate("*");
      watcher.close();
    });
    return watcher;
  } catch {
    // The periodic integrity check still runs without a change feed.
  }
}
