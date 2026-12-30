import fs from "node:fs";
import { createHash } from "node:crypto";
import path from "node:path";
import { execFile, execFileSync } from "node:child_process";

// Keep the study controls responsive while the separate decoder works.
export function readReview(exe, args, input, timeout = 90000) {
  return new Promise((resolve, reject) => {
    const child = execFile(exe, args, {
      windowsHide: true, timeout, maxBuffer: 64 * 1024 ** 2,
    }, (err, stdout) => {
      if (err) return reject(err);
      try { resolve(JSON.parse(stdout)); } catch (error) { reject(error); }
    });
    child.stdin.on("error", reject);
    child.stdin.end(input);
  });
}

function compileReader(project, training, example) {
  const root = path.join(project, "companion", "replay-reader");
  const stream = example === "library" || example === "league_replay";
  const target = path.join(project, "release", stream ? "neural-reader" : training ? "pro-reader" : "replay-reader");
  const windows = !training || process.platform === "win32";
  const triple = "x86_64-pc-windows-msvc";
  const privateRoot = windows && process.env.LOCALAPPDATA && path.join(process.env.LOCALAPPDATA, "NormBuildTools", "replay");
  const bundled = privateRoot && path.join(privateRoot, "cargo", "bin", "cargo.exe");
  const usePrivate = !process.env.CARGO && bundled && fs.existsSync(bundled);
  const cargo = process.env.CARGO || (usePrivate ? bundled : windows ? "cargo.exe" : "cargo");
  const env = { ...process.env, CARGO_TARGET_DIR: target };
  // The local throughput-oriented reader builds independently of shipping
  // executables, the rotating sampler and the import receipt fingerprint.
  if (stream) Object.assign(env, { CARGO_PROFILE_RELEASE_OPT_LEVEL: "3", CARGO_BUILD_JOBS: "3" });
  if (usePrivate) {
    env.CARGO_HOME = path.join(privateRoot, "cargo");
    env.RUSTUP_HOME = path.join(privateRoot, "rustup");
    env.PATH = path.dirname(cargo) + path.delimiter + process.env.PATH;
  }
  const options = { cwd: root, env, windowsHide: true };
  const args = ["build", "--locked", "--release"];
  if (windows) args.push("--target", triple);
  if (training) args.push("--features", "pro-training");
  if (example) args.push("--example", example);
  execFileSync(cargo, args, { ...options, stdio: training ? "pipe" : "inherit" });
  const exe = windows ? path.join(target, triple, "release", "norm-replay-reader.exe")
    : path.join(target, "release", "norm-replay-reader");
  return { exe, root, cargo, options };
}

// Keep the diagnostic example separate from the production decoder and
// training checkpoint fingerprint. Never run the replay-supplied content.
export function buildReviewReader(project) {
  const { exe } = compileReader(project, true, "review");
  return path.join(path.dirname(exe), "examples", "review" + path.extname(exe));
}

export function buildLibraryReader(project) {
  const { exe } = compileReader(project, true, "library");
  return path.join(path.dirname(exe), "examples", "library" + path.extname(exe));
}

export function buildLeagueReader(project) {
  const { exe } = compileReader(project, true, "league_replay");
  return path.join(path.dirname(exe), "examples", "league_replay" + path.extname(exe));
}

// The local importer and Windows bot use the same worker and decoder.
// Keep their build artifacts separate from the signed Companion.
export async function buildTrainingWorker(project) {
  const { build } = await import("esbuild");
  const nodeVersion = fs.readFileSync(path.join(project, ".node-version"), "utf8").trim();
  const options = {
    absWorkingDir: project,
    bundle: true,
    format: "cjs",
    platform: "node",
    target: "node" + nodeVersion,
    legalComments: "inline",
    write: false,
  };
  // Fingerprint the compiled parser and learning dependencies separately
  // from the inbox scheduler. Unrelated bundling and scheduling changes
  // must not force a new decode of an entire high-level replay library.
  const analysis = await build({
    ...options,
    stdin: {
      contents: 'export { importProReplays } from "./scripts/training-import.mjs";' +
        'export { isTrainingRejection, prepareProReplay } from "./src/runtime/prepareTrainingReplay.ts";',
      resolveDir: project,
    },
  });
  const model = createHash("sha256").update(analysis.outputFiles[0].contents).digest("hex");
  const bundle = await build({
    ...options,
    define: { NORM_TRAINING_MODEL: JSON.stringify(model) },
    entryPoints: ["scripts/training-worker.mjs"],
  });
  return bundle.outputFiles[0].text;
}

export function buildTrainingReader(project, licenseOutput) {
  const build = compileReader(project, true);
  if (licenseOutput) fs.writeFileSync(licenseOutput, readerNotices(build));
  return build.exe;
}

export function buildReplayReader(project, scratch) {
  const build = compileReader(project, false);
  const licenses = path.join(scratch, "ReplayLicenses.txt");
  fs.writeFileSync(licenses, readerNotices(build));
  return { exe: build.exe, licenses };
}

function readerNotices({ root, cargo, options }) {
  const metadata = JSON.parse(execFileSync(cargo, ["metadata", "--locked", "--format-version", "1"], { ...options, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 }));
  const notices = [];
  for (const pkg of metadata.packages.filter(pkg => pkg.source)) {
    const dir = path.dirname(pkg.manifest_path);
    let files = fs.readdirSync(dir, { withFileTypes: true }).filter(f => f.isFile() &&
      /^(?:licen[cs]e|copying|notice|unlicense)(?:$|[.-])/i.test(f.name)).map(f => path.join(dir, f.name)).sort();
    if (!files.length) {
      const vendor = pkg.name === "ts-rs-macros" ? "ts-rs" : pkg.name;
      files = [path.join(root, "licenses", vendor + ".txt")];
    }
    notices.push(pkg.name + " " + pkg.version + " (" + pkg.license + ")\n" +
      files.map(file => fs.readFileSync(file, "utf8").trim()).join("\n\n"));
  }
  return notices.join("\n\n") + "\n";
}
