import { randomUUID } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { getAsset, getAssetKeys } from "node:sea";
import { parse } from "dotenv";
import { isPackagedRuntime, resolveRuntimeRoot } from "./runtimePaths";

const RUNTIME_FILE_ASSET_PREFIX = "runtime-files/";
const README_FILENAME = "README.md";
const SAMPLE_ENV_FILENAME = ".env.sample";
const RUNTIME_ENV_FILENAME = ".env";

type PackagedRuntimeSupportOptions = {
  assetKeys?: () => string[];
  assetReader?: (key: string) => ArrayBuffer;
  packaged?: boolean;
  runtimeRoot?: string;
};

type CreatedRuntimeFile = {
  path: string;
  reason: "missing";
};

export type PackagedRuntimeSupportResult = {
  createdFiles: CreatedRuntimeFile[];
  runtimeRoot: string;
};

export function ensurePackagedRuntimeSupportFiles(
  options: PackagedRuntimeSupportOptions = {}
): PackagedRuntimeSupportResult {
  const packaged = isPackagedRuntime({ packaged: options.packaged });
  const runtimeRoot = options.runtimeRoot ?? resolveRuntimeRoot({ packaged });

  if (!packaged) {
    return {
      createdFiles: [],
      runtimeRoot,
    };
  }

  fs.mkdirSync(runtimeRoot, { recursive: true });

  const createdFiles: CreatedRuntimeFile[] = [];
  const assetKeys = new Set((options.assetKeys ?? getAssetKeys)());
  const readAsset = options.assetReader ?? getAsset;

  const sampleEnvContent = extractEmbeddedTextAsset(
    assetKeys,
    readAsset,
    `${RUNTIME_FILE_ASSET_PREFIX}${SAMPLE_ENV_FILENAME}`
  );
  const readmeContent = extractEmbeddedTextAsset(
    assetKeys,
    readAsset,
    `${RUNTIME_FILE_ASSET_PREFIX}${README_FILENAME}`
  );

  const samplePath = path.resolve(runtimeRoot, SAMPLE_ENV_FILENAME);
  if (sampleEnvContent !== null && !maybeWriteFile(samplePath, sampleEnvContent, createdFiles)) {
    try {
      addMissingSampleFields(samplePath, sampleEnvContent);
    } catch (error) {
      const reason = (error as NodeJS.ErrnoException).code ?? "file error";
      console.warn(`[PackagedRuntime] Could not refresh ${SAMPLE_ENV_FILENAME} (${reason}).`);
    }
  }
  maybeWriteFile(path.resolve(runtimeRoot, README_FILENAME), readmeContent, createdFiles);
  maybeWriteFile(path.resolve(runtimeRoot, RUNTIME_ENV_FILENAME), sampleEnvContent, createdFiles);

  return {
    createdFiles,
    runtimeRoot,
  };
}

function extractEmbeddedTextAsset(
  assetKeys: ReadonlySet<string>,
  readAsset: (key: string) => ArrayBuffer,
  assetKey: string
): string | null {
  if (!assetKeys.has(assetKey)) {
    return null;
  }

  return Buffer.from(readAsset(assetKey)).toString("utf8");
}

function maybeWriteFile(filePath: string, content: string | null, createdFiles: CreatedRuntimeFile[]): boolean {
  if (content === null || fs.existsSync(filePath)) {
    return false;
  }

  try {
    fs.writeFileSync(filePath, content, { flag: "wx" });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "EEXIST") return false;
    throw error;
  }
  createdFiles.push({
    path: filePath,
    reason: "missing",
  });
  return true;
}

function addMissingSampleFields(filePath: string, template: string): void {
  const existing = fs.readFileSync(filePath, "utf8");
  const present = new Set(Object.keys(parse(existing)).map((key) => key.toLowerCase()));
  const newline = existing.match(/\r?\n/)?.[0] ?? template.match(/\r?\n/)?.[0] ?? "\n";
  const additions: string[] = [];
  let comments: string[] = [];
  for (const line of template.split(/\r?\n/)) {
    if (line.trimStart().startsWith("#")) {
      comments.push(line);
      continue;
    }
    const [key] = Object.keys(parse(line));
    if (key && !present.has(key.toLowerCase())) {
      additions.push([...comments, line].join(newline));
      present.add(key.toLowerCase());
    }
    comments = [];
  }
  if (!additions.length) return;

  const separator = existing.endsWith("\n") ? newline : newline + newline;
  const updated = existing ? existing + separator + additions.join(newline + newline) + newline : template;
  const temporaryPath = `${filePath}.${randomUUID()}.tmp`;
  try {
    fs.writeFileSync(temporaryPath, updated, { flag: "wx", mode: fs.statSync(filePath).mode });
    fs.renameSync(temporaryPath, filePath);
  } finally {
    fs.rmSync(temporaryPath, { force: true });
  }
}
