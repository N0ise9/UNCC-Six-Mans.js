import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const project = fileURLToPath(new URL("../", import.meta.url));
const productName = "Norm Companion App";
const fileName = productName + ".exe";
const testsOnly = process.argv.length === 3 && process.argv[2] === "--test";
function relayOrigin() {
  let value = process.env.NORM_COMPANION_RELAY_ORIGIN;
  if (value === undefined) {
    const install = path.join(project, "data", "rocket-stats", "cloudflare", "installation.json");
    if (fs.existsSync(install)) value = JSON.parse(fs.readFileSync(install, "utf8")).origin;
  }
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
  const version = JSON.parse(fs.readFileSync(path.join(project, "package.json"), "utf8")).version;
  const numericVersion = /^\d+\.\d+\.\d+/.exec(version)?.[0];
  if (!numericVersion) throw new Error("The project version could not be used for Windows version metadata.");
  const metadata = path.join(scratch, "Version.cs");
  fs.writeFileSync(metadata, `using System.Reflection;
[assembly: AssemblyTitle("${productName}")]
[assembly: AssemblyProduct("${productName}")]
[assembly: AssemblyVersion("${numericVersion}.0")]
[assembly: AssemblyFileVersion("${numericVersion}.0")]
[assembly: AssemblyMetadata("NormRelayOrigin", "${relayOrigin()}")]
`);
  const exe = path.join(scratch, testsOnly ? "TrayUiTests.exe" : fileName);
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
    `/resource:${path.join(project, "media", "norm_still_128.png")},NormCompanion.Mascot.png`,
    `/resource:${path.join(source, "arena.jpg")},NormCompanion.Arena.jpg`, `/out:${exe}`, metadata, ...files,
  ]);
  if (testsOnly) {
    run(exe, []);
    for (const name of fs.readdirSync(path.join(source, "tests")).filter((name) => name.endsWith(".Tests.ps1")).sort()) {
      run("powershell.exe", ["-NoProfile", "-NonInteractive", "-File", path.join(source, "tests", name)]);
    }
  } else {
    const output = path.join(project, "release", "companion");
    fs.mkdirSync(output, { recursive: true });
    fs.copyFileSync(exe, path.join(output, fileName));
    fs.rmSync(path.join(output, "NormCompanion.exe"), { force: true });
    console.info(`Built release/companion/${fileName}.`);
  }
} finally {
  fs.rmSync(scratch, { recursive: true, force: true });
}
