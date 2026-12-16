import { createHash } from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildTrainingReader } from "./build-replay-reader.mjs";
import { importProReplays as importTraining } from "./training-import.mjs";

const project = fileURLToPath(new URL("../", import.meta.url));
const usage = [
  "npm run training:preview -- [folder, .zip or .replay file ...] [--source auto|pro|ssl|elite] [--limit N]",
  "Preview only. No database or checkpoint access. Only the running bot imports from Replay Training.",
  "Auto uses matching metadata.json or metadata.jsonl entries. Missing or conflicting labels become elite.",
  "With no path the preview checks Replay Training in this checkout. ZIP files stay compressed on disk.",
].join("\n");

function loadRuntime() {
  const require = createRequire(import.meta.url);
  require("tsx/cjs");
  return require("../src/runtime/prepareTrainingReplay.ts");
}

function parseArgs(args) {
  const roots = [];
  const opts = { roots, source: "auto", limit: Infinity };
  let positional = false;
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (!positional && arg === "--") positional = true;
    else if (!positional && arg === "--dry-run") opts.dry = true;
    else if (!positional && arg === "--rescan") opts.rescan = true;
    else if (!positional && arg === "--retry-skipped") opts.retry = true;
    else if (!positional && (arg === "--help" || arg === "-h")) return { help: true };
    else if (!positional && arg === "--limit") {
      const count = args[++i];
      if (!/^[1-9]\d*$/.test(count) || !Number.isSafeInteger(Number(count))) return;
      opts.limit = Number(count);
    } else if (!positional && arg === "--source") {
      opts.source = args[++i];
      if (!["auto", "pro", "ssl", "elite"].includes(opts.source)) return;
    } else if (!arg.trim() || (!positional && arg.startsWith("-"))) return;
    else roots.push(arg);
  }
  if (!roots.length) roots.push(path.join(project, "Replay Training"));
  return opts;
}

function readerRevision(reader) {
  const digest = file => createHash("sha256").update(fs.readFileSync(file)).digest("hex");
  return digest(reader) + digest(path.join(project, "src/runtime/prepareTrainingReplay.ts"));
}

export async function importProReplays(args, {
  build = buildTrainingReader, load = loadRuntime, log = console.info, version = readerRevision,
  checkpoint = path.join(project, "data", "training-import.sqlite"), ...tools
} = {}) {
  const opts = parseArgs(args);
  if (!opts || opts.help) { log(usage); return opts ? 0 : 1; }
  const { roots, ...settings } = opts;
  // The standalone command can only preview. Writes require the host's
  // injected, settings-gated storage adapter.
  if (load === loadRuntime) settings.dry = true;
  const code = await importTraining(roots, { ...tools, ...settings, build: () => build(project), load, checkpoint, version, log });
  if (code === 1) log("Check your replay folder and local setup. See --help for preview options.");
  return code;
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  try {
    process.exitCode = await importProReplays(process.argv.slice(2));
  } catch {
    console.error("Training import could not finish. Check your inputs and bot configuration before retrying.");
    process.exitCode = 1;
  }
}
