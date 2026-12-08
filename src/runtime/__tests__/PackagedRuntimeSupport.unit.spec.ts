import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { parse } from "dotenv";
import { ensurePackagedRuntimeSupportFiles } from "../PackagedRuntimeSupport";

function toArrayBuffer(content: string): ArrayBuffer {
  const buffer = Buffer.from(content, "utf8");
  return buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
}

function launchPackagedRuntime(runtimeRoot: string, template: string) {
  const assets = new Map([
    ["runtime-files/.env.sample", template],
    ["runtime-files/README.md", "# Norm\n"],
  ]);
  return ensurePackagedRuntimeSupportFiles({
    assetKeys: () => Array.from(assets.keys()),
    assetReader: (key) => {
      const asset = assets.get(key);
      if (asset === undefined) throw new Error(`Unexpected asset key: ${key}`);
      return toArrayBuffer(asset);
    },
    packaged: true,
    runtimeRoot,
  });
}

describe("PackagedRuntimeSupport", () => {
  let tempDirectory: string;

  beforeEach(() => {
    tempDirectory = fs.mkdtempSync(path.resolve(os.tmpdir(), "norm-packaged-runtime-"));
  });

  afterEach(() => {
    fs.rmSync(tempDirectory, { force: true, recursive: true });
  });

  it("does nothing outside packaged mode", () => {
    const result = ensurePackagedRuntimeSupportFiles({
      packaged: false,
      runtimeRoot: tempDirectory,
    });

    expect(result.createdFiles).toEqual([]);
    expect(fs.readdirSync(tempDirectory)).toEqual([]);
  });

  it("creates missing packaged companion files on first run", () => {
    const template = fs.readFileSync(path.resolve(__dirname, "../../../.env.sample"), "utf8");
    const result = launchPackagedRuntime(tempDirectory, template);

    expect(result.createdFiles.map((file) => path.basename(file.path)).sort()).toEqual([
      ".env",
      ".env.sample",
      "README.md",
    ]);
    for (const file of [".env", ".env.sample"]) {
      const contents = fs.readFileSync(path.resolve(tempDirectory, file), "utf8");
      expect(contents).toBe(template);
      expect(parse(contents)).toMatchObject({
        NORM_STATS_DATABASE_URL: "",
        NORM_RELAY_URL: "",
        NORM_RELAY_KEY: "",
        NORM_COMPANION_DOWNLOAD_URL: "",
      });
    }
    expect(fs.readFileSync(path.resolve(tempDirectory, "README.md"), "utf8")).toBe("# Norm\n");
    expect(fs.existsSync(path.resolve(tempDirectory, "Norm.cmd"))).toBe(false);
  });

  it("adds only missing sample settings on upgrade and leaves the host environment intact", () => {
    const template = [
      "token=",
      "ENVIRONMENT=dev",
      "conversation_budget_usd=50",
      "NORM_RELAY_URL=",
      "NORM_RELAY_KEY=",
      "# Set the public download page for the companion.",
      "# Players can use the setup section on that page.",
      'NORM_COMPANION_DOWNLOAD_URL="https://example.test/companion#setup"',
      "",
    ].join("\n");
    const envPath = path.resolve(tempDirectory, ".env");
    const samplePath = path.resolve(tempDirectory, ".env.sample");
    const readmePath = path.resolve(tempDirectory, "README.md");
    const oldEnv = "# Operator notes\r\nexport token = 'test-only'\r\nNORM_RELAY_KEY=test-host-key\r\nCUSTOM_FLAG=yes";
    const oldSample = [
      "# Local template",
      "export token = 'example'",
      "conversation_budget_usd=",
      "# NORM_RELAY_URL=old-example",
    ].join("\r\n");
    fs.writeFileSync(envPath, oldEnv);
    fs.writeFileSync(samplePath, oldSample);
    fs.writeFileSync(readmePath, "custom readme\n");

    launchPackagedRuntime(tempDirectory, template);

    const env = fs.readFileSync(envPath, "utf8");
    const sample = fs.readFileSync(samplePath, "utf8");
    expect(env).toBe(oldEnv);
    expect(sample.startsWith(oldSample)).toBe(true);
    expect(sample).not.toMatch(/(?<!\r)\n/);
    expect(sample).toContain([
      "# Set the public download page for the companion.",
      "# Players can use the setup section on that page.",
      'NORM_COMPANION_DOWNLOAD_URL="https://example.test/companion#setup"',
    ].join("\r\n"));
    expect(parse(sample)).toEqual({
      token: "example",
      ENVIRONMENT: "dev",
      conversation_budget_usd: "",
      NORM_RELAY_URL: "",
      NORM_RELAY_KEY: "",
      NORM_COMPANION_DOWNLOAD_URL: "https://example.test/companion#setup",
    });
    expect(sample).not.toContain("test-host-key");
    expect(fs.readFileSync(readmePath, "utf8")).toBe("custom readme\n");

    const previousTime = new Date("2024-01-01T00:00:00Z");
    for (const file of [envPath, samplePath]) fs.utimesSync(file, previousTime, previousTime);
    launchPackagedRuntime(tempDirectory, template);
    expect(fs.readFileSync(envPath, "utf8")).toBe(env);
    expect(fs.readFileSync(samplePath, "utf8")).toBe(sample);
    for (const file of [envPath, samplePath]) expect(fs.statSync(file).mtimeMs).toBe(previousTime.getTime());
  });

  it("creates a missing host environment from the embedded release template even when a local sample exists", () => {
    const template = "token=\nNORM_RELAY_KEY=\n";
    fs.writeFileSync(path.resolve(tempDirectory, ".env.sample"), "token=local-example\nEXAMPLE_ONLY=yes\n");

    launchPackagedRuntime(tempDirectory, template);

    expect(fs.readFileSync(path.resolve(tempDirectory, ".env"), "utf8")).toBe(template);
  });
});
