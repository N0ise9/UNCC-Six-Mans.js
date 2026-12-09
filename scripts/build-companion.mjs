import { spawnSync } from "node:child_process";
import { generateKeyPairSync } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { exeName, loadReleaseSigner, manifestName, modulus, publicKeyName, signRelease } from "./companion-update-release.mjs";
import { writeAtomic } from "./private-files.mjs";
import { buildReplayReader } from "./build-replay-reader.mjs";

const project = fileURLToPath(new URL("../", import.meta.url));
const productName = "Norm Companion App";
const output = path.join(project, "release", "companion");
const testsOnly = process.argv.length === 3 && process.argv[2] === "--test";
function relayOrigin(state) {
  const value = process.env.NORM_COMPANION_RELAY_ORIGIN ?? state.origin;
  if (!value) return "";
  const url = new URL(value);
  if (url.protocol !== "https:" || url.origin !== value || !/^[a-z0-9.-]+$/.test(url.hostname)) {
    throw new Error("NORM_COMPANION_RELAY_ORIGIN must be a canonical HTTPS origin.");
  }
  return url.origin;
}
if (process.argv.length !== 2 && !testsOnly) throw new Error("Usage: node scripts/build-companion.mjs [--test]");
if (process.platform !== "win32") throw new Error(`Build and test ${productName} on Windows with .NET Framework 4.8.`);
const compiler = ["Framework64", "Framework"].map((directory) =>
  path.join(process.env.SystemRoot, "Microsoft.NET", directory, "v4.0.30319", "csc.exe")
).find((file) => fs.existsSync(file));
if (!compiler) throw new Error("The .NET Framework C# compiler was not found.");

function run(executable, args) {
  const result = spawnSync(executable, args, { cwd: project, stdio: "inherit", windowsHide: true });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${path.basename(executable)} exited with code ${result.status}.`);
}

const source = path.join(project, "companion");
const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "norm-companion-build-"));
try {
  const install = path.join(project, "data/rocket-stats/cloudflare/installation.json");
  const state = !testsOnly && fs.existsSync(install) ? JSON.parse(fs.readFileSync(install, "utf8")) : {};
  const signer = testsOnly ? generateKeyPairSync("rsa", { modulusLength: 3072 }) : loadReleaseSigner(project, state);
  const publicKey = signer.publicModulus ?? modulus(signer.privateKey);
  const previous = path.join(output, manifestName);
  const previousBuild = !testsOnly && fs.existsSync(previous) ? JSON.parse(fs.readFileSync(previous, "utf8")).build : 0;
  const build = Math.max(Date.now(), (state.updateBuild || 0) + 1, previousBuild + 1);
  if (!Number.isSafeInteger(build)) throw new Error("Invalid previous companion build number.");
  const version = fs.readFileSync(path.join(source, "VERSION"), "utf8").trim();
  if (!/^\d+\.\d+\.\d+$/.test(version) || version.split(".").some(part => Number(part) > 65534)) {
    throw new Error("The companion version must contain three valid Windows version numbers.");
  }
  const metadata = path.join(scratch, "Version.cs");
  fs.writeFileSync(metadata, `using System.Reflection;
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]
[assembly: AssemblyTitle("${productName}")]
[assembly: AssemblyProduct("${productName}")]
[assembly: AssemblyVersion("${version}.0")]
[assembly: AssemblyFileVersion("${version}.0")]
[assembly: AssemblyInformationalVersion("${version}+${build}")]
[assembly: AssemblyMetadata("NormRelayOrigin", "${relayOrigin(state)}")]
[assembly: AssemblyMetadata("NormUpdateBuild", "${build}")]
[assembly: AssemblyMetadata("NormUpdateKey", "${publicKey}")]
`);
  const exe = path.join(scratch, testsOnly ? "TrayUiTests.exe" : exeName);
  const reader = buildReplayReader(project, scratch);
  const files = fs.readdirSync(source).filter((name) => name.endsWith(".cs")).sort().map((name) => path.join(source, name));
  if (testsOnly) {
    for (const name of fs.readdirSync(path.join(source, "tests")).filter((name) => name.endsWith(".cs")).sort()) {
      files.push(path.join(source, "tests", name));
    }
  }
  run(compiler, [
    "/nologo", "/langversion:5", "/codepage:65001", "/warnaserror+", "/optimize+", "/platform:anycpu",
    testsOnly ? "/target:exe" : "/target:winexe",
    testsOnly ? "/main:NormCompanion.TrayUiTests" : "/main:NormCompanion.Program",
    "/reference:System.Windows.Forms.dll,System.Drawing.dll,System.Web.Extensions.dll,System.Net.Http.dll,System.Security.dll",
    `/win32icon:${path.join(project, "media", "norm_icon.ico")}`,
    `/resource:${reader.exe},NormCompanion.ReplayReader.exe`,
    `/resource:${reader.licenses},NormCompanion.ReplayLicenses.txt`,
    `/resource:${path.join(project, "media", "norm_still_128.png")},NormCompanion.Mascot.png`,
    `/resource:${path.join(source, "arena.jpg")},NormCompanion.Arena.jpg`, `/out:${exe}`, metadata, ...files,
  ]);
  if (testsOnly) {
    run(exe, []);
    for (const name of fs.readdirSync(path.join(source, "tests")).filter((name) => name.endsWith(".Tests.ps1")).sort()) {
      run("powershell.exe", ["-NoProfile", "-NonInteractive", "-File", path.join(source, "tests", name)]);
    }
    run(process.execPath, [path.join(source, "tests", "update-process.mjs")]);
  } else {
    const bytes = fs.readFileSync(exe);
    const manifest = signRelease(bytes, build, signer.privateKey);
    fs.mkdirSync(output, { recursive: true });
    writeAtomic(path.join(output, exeName), bytes, 0o644);
    writeAtomic(path.join(output, publicKeyName), publicKey + "\n", 0o644);
    writeAtomic(previous, JSON.stringify(manifest, null, 2) + "\n", 0o644);
    fs.rmSync(path.join(output, "NormCompanion.exe"), { force: true });
    console.info(`Built and signed release/companion/${exeName} (build ${build}).`);
  }
} finally {
  fs.rmSync(scratch, { recursive: true, force: true });
}
