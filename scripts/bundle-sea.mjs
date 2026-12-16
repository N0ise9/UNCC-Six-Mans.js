import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import zlib from "node:zlib";
import { build } from "esbuild";
import { buildTrainingReader, buildTrainingWorker } from "./build-replay-reader.mjs";
import { rootDirectory, seaDirectory } from "./norm-release-paths.mjs";

const releaseNodeVersion = fs.readFileSync(path.join(rootDirectory, ".node-version"), "utf8").trim();
if (process.versions.node !== releaseNodeVersion) {
  throw new Error("Use Node " + releaseNodeVersion + " to build the Norm executable.");
}
const seaAssetsDirectory = path.resolve(seaDirectory, "assets");
const prismaStudioAssetDirectory = path.resolve(seaAssetsDirectory, "prisma-studio");
const runtimeFileAssetDirectory = path.resolve(seaAssetsDirectory, "runtime-files");
const bundledScriptPath = path.resolve(seaDirectory, "norm.bundle.cjs");
const seaConfigPath = path.resolve(seaDirectory, "sea-config.json");
const seaBlobPath = path.resolve(seaDirectory, "norm.blob");

fs.mkdirSync(seaDirectory, { recursive: true });
fs.rmSync(seaAssetsDirectory, { force: true, recursive: true });
stageRuntimeFiles();
stagePrismaStudioAssets();
await stageTrainingAssets();

await build({
  absWorkingDir: rootDirectory,
  banner: {
    js: 'const { createRequire } = require("node:module"); require = createRequire(__filename);',
  },
  bundle: true,
  entryPoints: [path.resolve(rootDirectory, "src", "index.ts")],
  format: "cjs",
  legalComments: "none",
  outfile: bundledScriptPath,
  platform: "node",
  target: "node" + releaseNodeVersion,
});

fs.writeFileSync(
  seaConfigPath,
  JSON.stringify(
    {
      assets: buildSeaAssetMap(seaAssetsDirectory),
      disableExperimentalSEAWarning: true,
      main: bundledScriptPath,
      output: seaBlobPath,
      useCodeCache: false,
    },
    null,
    2
  ) + "\n",
  "utf8"
);

console.info(`SEA bundle created at ${bundledScriptPath}.`);
console.info(`SEA config written to ${seaConfigPath}.`);

const seaBuildResult = spawnSync(process.execPath, ["--experimental-sea-config", seaConfigPath], {
  cwd: rootDirectory,
  stdio: "inherit",
});

if (seaBuildResult.status !== 0) {
  throw new Error(`Node SEA blob generation failed with exit code ${seaBuildResult.status ?? "unknown"}.`);
}

console.info(`SEA blob created at ${seaBlobPath}.`);

async function stageTrainingAssets() {
  const directory = path.join(seaAssetsDirectory, "training");
  fs.mkdirSync(directory, { recursive: true });
  const licenses = path.join(directory, "licenses.txt");
  const reader = buildTrainingReader(rootDirectory, licenses);
  fs.copyFileSync(reader, path.join(directory, "reader.exe"));
  fs.writeFileSync(path.join(directory, "worker.cjs"), await buildTrainingWorker(rootDirectory));

  // Resolve pend from yauzl so a nested dependency uses the same notice
  // and version as the code bundled into the worker.
  let parent = rootDirectory;
  for (const name of ["yauzl", "pend"]) {
    const dir = resolveInstalledPackagePath(name, parent);
    if (!dir) throw new Error(`Missing training dependency ${name}.`);
    const manifest = JSON.parse(fs.readFileSync(path.join(dir, "package.json"), "utf8"));
    const text = fs.readFileSync(path.join(dir, "LICENSE"), "utf8");
    fs.appendFileSync(licenses, `\n${name} ${manifest.version} (${manifest.license})\n${text}\n`);
    parent = dir;
  }
}

function stageRuntimeFiles() {
  fs.mkdirSync(runtimeFileAssetDirectory, { recursive: true });

  for (const fileName of [".env.sample", "README.md"]) {
    fs.copyFileSync(path.join(rootDirectory, fileName), path.join(runtimeFileAssetDirectory, fileName));
  }
}

function stagePrismaStudioAssets() {
  const stagedNodeRuntimePath = path.resolve(prismaStudioAssetDirectory, "node.exe.gz");
  const stagedToolsRoot = path.resolve(prismaStudioAssetDirectory, "tools");
  const stagedPackagedConfigPath = path.resolve(stagedToolsRoot, "prisma.studio.config.js");
  const stagedNodeModulesRoot = path.resolve(stagedToolsRoot, "node_modules");
  const stagedWorkspaceRoot = path.resolve(prismaStudioAssetDirectory, "workspace");
  const stagedSchemaDirectory = path.resolve(stagedWorkspaceRoot, "prisma");

  fs.mkdirSync(stagedNodeModulesRoot, { recursive: true });
  fs.mkdirSync(stagedSchemaDirectory, { recursive: true });
  fs.writeFileSync(stagedNodeRuntimePath, zlib.gzipSync(fs.readFileSync(process.execPath)));

  const copiedPackages = new Set();
  copyInstalledPackageTree("prisma", stagedNodeModulesRoot, copiedPackages);

  fs.writeFileSync(
    stagedPackagedConfigPath,
    [
      'const { defineConfig } = require("prisma/config");',
      "",
      "module.exports = defineConfig({",
      "  datasource: {",
      '    url: process.env.DATABASE_URL ?? "",',
      "  },",
      '  schema: "../workspace/prisma/schema.prisma",',
      "});",
      "",
    ].join("\n"),
    "utf8"
  );

  const schemaSourcePath = path.resolve(rootDirectory, "prisma", "schema.prisma");
  if (fs.existsSync(schemaSourcePath)) {
    fs.copyFileSync(schemaSourcePath, path.resolve(stagedSchemaDirectory, "schema.prisma"));
  }
}

function copyInstalledPackageTree(packageName, targetNodeModulesRoot, copiedPackages, sourcePathOverride) {
  const sourcePath = sourcePathOverride ?? resolveInstalledPackagePath(packageName);
  if (!sourcePath) {
    throw new Error(`Unable to locate installed package "${packageName}" for Prisma Studio packaging.`);
  }
  if (copiedPackages.has(sourcePath)) {
    return;
  }

  // Preserve npm's nested versions so each Studio dependency resolves the package it was installed with.
  const installedPath = path.relative(path.resolve(rootDirectory, "node_modules"), sourcePath);
  const targetPath = path.resolve(targetNodeModulesRoot, installedPath);
  fs.mkdirSync(path.dirname(targetPath), { recursive: true });
  fs.cpSync(sourcePath, targetPath, { recursive: true });
  copiedPackages.add(sourcePath);

  const manifestPath = path.resolve(sourcePath, "package.json");
  if (!fs.existsSync(manifestPath)) {
    return;
  }

  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  const dependencyNames = [
    ...Object.keys(manifest.dependencies ?? {}),
    ...Object.keys(manifest.optionalDependencies ?? {}),
  ];

  for (const dependencyName of dependencyNames) {
    const dependencySourcePath = resolveInstalledPackagePath(dependencyName, sourcePath);
    if (!dependencySourcePath) {
      continue;
    }

    copyInstalledPackageTree(dependencyName, targetNodeModulesRoot, copiedPackages, dependencySourcePath);
  }
}

function resolveInstalledPackagePath(packageName, startDirectory = rootDirectory) {
  const packageSegments = packageName.split("/");
  let currentDirectory = startDirectory;

  while (true) {
    const candidatePath = path.resolve(currentDirectory, "node_modules", ...packageSegments);
    if (fs.existsSync(candidatePath)) {
      return candidatePath;
    }

    if (path.resolve(currentDirectory) === path.resolve(rootDirectory)) {
      break;
    }

    const nextDirectory = path.dirname(currentDirectory);
    if (nextDirectory === currentDirectory) {
      break;
    }

    currentDirectory = nextDirectory;
  }

  const rootCandidatePath = path.resolve(rootDirectory, "node_modules", ...packageSegments);
  if (fs.existsSync(rootCandidatePath)) {
    return rootCandidatePath;
  }

  return null;
}

function buildSeaAssetMap(directory) {
  const assets = {};

  for (const filePath of walkFiles(directory)) {
    const relativePath = path.relative(directory, filePath).split(path.sep).join("/");
    assets[relativePath] = filePath;
  }

  return assets;
}

function walkFiles(directory) {
  const files = [];

  for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
    const entryPath = path.resolve(directory, entry.name);

    if (entry.isDirectory()) {
      files.push(...walkFiles(entryPath));
      continue;
    }

    if (entry.isFile()) {
      files.push(entryPath);
    }
  }

  return files;
}
