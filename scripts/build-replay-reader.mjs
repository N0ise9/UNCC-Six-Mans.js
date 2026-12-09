import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";

// Build the local decoder from its locked dependency graph. It is embedded into the
// signed companion so players only need the ordinary Windows download.
export function buildReplayReader(project, scratch) {
  const root = path.join(project, "companion", "replay-reader");
  const target = path.join(project, "release", "replay-reader");
  const privateRoot = path.join(process.env.LOCALAPPDATA, "NormBuildTools", "replay");
  const bundled = path.join(privateRoot, "cargo", "bin", "cargo.exe");
  const usePrivate = !process.env.CARGO && fs.existsSync(bundled);
  const cargo = process.env.CARGO || (usePrivate ? bundled : "cargo.exe");
  const env = { ...process.env, CARGO_TARGET_DIR: target };
  if (usePrivate) {
    env.CARGO_HOME = path.join(privateRoot, "cargo");
    env.RUSTUP_HOME = path.join(privateRoot, "rustup");
    env.PATH = path.dirname(cargo) + path.delimiter + process.env.PATH;
  }
  const options = { cwd: root, env, windowsHide: true };
  execFileSync(cargo, ["build", "--locked", "--release", "--target", "x86_64-pc-windows-msvc"], { ...options, stdio: "inherit" });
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
  const licenses = path.join(scratch, "ReplayLicenses.txt");
  fs.writeFileSync(licenses, notices.join("\n\n") + "\n");
  return { exe: path.join(target, "x86_64-pc-windows-msvc", "release", "norm-replay-reader.exe"), licenses };
}
