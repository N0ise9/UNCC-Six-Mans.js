import { ChildProcess, spawn } from "node:child_process";
import { once } from "node:events";
import fs from "node:fs";
import net from "node:net";
import { ensurePrismaStudioAssetsExtracted } from "./PrismaStudioAssets";
import { playerStatsStudioConnection } from "./playerStatsStudioUrl";
import { digitalOceanGuildDatabase } from "./playerStatsDatabase";
import {
  getPrismaStudioCliPath,
  getPrismaStudioConfigPath,
  getPrismaStudioNodePath,
  getPrismaStudioWorkspaceRoot,
  isPackagedRuntime,
} from "./runtimePaths";
import { GuildInstanceConfig } from "./types";

type ManagedStudioProcess = {
  child: ChildProcess;
  exited: boolean;
  target: string;
  databaseUrl: string;
  caFile?: string;
  port: number;
};

type StudioProcessOutput = {
  stderr: string;
  stdout: string;
};

type PrismaStudioManagerOptions = {
  browserOpener?: (url: string) => Promise<void>;
  ensurePackagedAssets?: () => Promise<void> | void;
  isPortAvailable?: (port: number) => Promise<boolean>;
  isPortOpen?: (port: number) => Promise<boolean>;
  packaged?: boolean;
  portCandidates?: number[];
  readyPollMs?: number;
  readyTimeoutMs?: number;
  spawnProcess?: typeof spawn;
};

const DEFAULT_PORT_CANDIDATES = Array.from({ length: 10 }, (_, index) => 5555 + index);
// A stale stats browser tab must never reconnect to a writable guild Studio on the same origin.
const PLAYER_STATS_PORT_CANDIDATES = Array.from({ length: 10 }, (_, index) => 5565 + index);
const PLAYER_STATS_TARGET = "player-stats";
const LOCALHOST = "127.0.0.1";

export class PrismaStudioManager {
  private readonly browserOpener: (url: string) => Promise<void>;
  private readonly ensurePackagedAssets: () => Promise<void> | void;
  private readonly isPortAvailableFn: (port: number) => Promise<boolean>;
  private readonly isPortOpenFn: (port: number) => Promise<boolean>;
  private readonly portCandidates: number[];
  private readonly readyPollMs: number;
  private readonly readyTimeoutMs: number;
  private readonly spawnProcess: typeof spawn;
  private activeProcess: ManagedStudioProcess | null = null;
  private transition: Promise<void> = Promise.resolve();
  private disposed = false;
  private readonly processOutput = new WeakMap<ChildProcess, StudioProcessOutput>();

  constructor(private readonly options: PrismaStudioManagerOptions = {}) {
    this.browserOpener = options.browserOpener ?? openDefaultBrowser;
    this.ensurePackagedAssets =
      options.ensurePackagedAssets ??
      (() => {
        ensurePrismaStudioAssetsExtracted();
      });
    this.isPortAvailableFn = options.isPortAvailable ?? isPortAvailable;
    this.isPortOpenFn = options.isPortOpen ?? isPortOpen;
    this.portCandidates = options.portCandidates ?? DEFAULT_PORT_CANDIDATES;
    this.readyPollMs = options.readyPollMs ?? 250;
    this.readyTimeoutMs = options.readyTimeoutMs ?? 15_000;
    this.spawnProcess = options.spawnProcess ?? spawn;
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    await this.serialize(() => this.stopActiveProcess());
  }

  async launchForGuild(config: GuildInstanceConfig): Promise<void> {
    const hosted = digitalOceanGuildDatabase(config.databaseUrl);
    if (hosted?.tls) {
      hosted.url.searchParams.set("sslmode", "verify-full");
      await this.launch(`guild:${config.guildId}`, hosted.url.href, hosted.tls.caFile);
    } else {
      await this.launch(`guild:${config.guildId}`, config.databaseUrl);
    }
  }

  async launchForPlayerStats(): Promise<void> {
    const { url, caFile } = playerStatsStudioConnection(process.env.NORM_STATS_DATABASE_URL);
    await this.launch(PLAYER_STATS_TARGET, url, caFile);
  }

  private serialize(action: () => Promise<void>): Promise<void> {
    const result = this.transition.then(action);
    // A failed launch must not block the next command or shutdown.
    this.transition = result.catch(() => undefined);
    return result;
  }

  private async launch(target: string, databaseUrl: string, caFile?: string): Promise<void> {
    if (this.disposed) throw new Error("Prisma Studio is shutting down.");
    await this.serialize(() => this.openTarget(target, databaseUrl, caFile));
  }

  private async openTarget(target: string, databaseUrl: string, caFile?: string): Promise<void> {
    const isPlayerStats = target === PLAYER_STATS_TARGET;
    const path = isPlayerStats ? "/#schema=norm_stats&table=members" : "";
    if (
      this.activeProcess &&
      !this.activeProcess.exited &&
      this.activeProcess.target === target &&
      this.activeProcess.databaseUrl === databaseUrl &&
      this.activeProcess.caFile === caFile &&
      (await this.isPortOpenFn(this.activeProcess.port))
    ) {
      await this.browserOpener(getStudioUrl(this.activeProcess.port) + path);
      return;
    }

    await this.stopActiveProcess();

    const packaged = isPackagedRuntime({ packaged: this.options.packaged });
    if (packaged) {
      await this.ensurePackagedAssets();
    }

    const port = await this.resolvePort(isPlayerStats ? PLAYER_STATS_PORT_CANDIDATES : this.portCandidates);
    const child = this.spawnStudio(databaseUrl, port, packaged, caFile);
    const managed: ManagedStudioProcess = {
      caFile,
      child,
      databaseUrl,
      exited: false,
      port,
      target,
    };

    child.once("exit", () => {
      managed.exited = true;
      if (this.activeProcess?.child === child) {
        this.activeProcess = null;
      }
    });

    this.activeProcess = managed;
    try {
      await this.waitForStudioReady(port, child);
      await this.browserOpener(getStudioUrl(port) + path);
    } catch (error) {
      await this.stopActiveProcess();
      throw error;
    }
  }

  private async resolvePort(candidates: number[]): Promise<number> {
    for (const port of candidates) {
      if (await this.isPortAvailableFn(port)) {
        return port;
      }
    }

    throw new Error("No localhost port is available for Prisma Studio.");
  }

  private spawnStudio(databaseUrl: string, port: number, packaged: boolean, caFile?: string): ChildProcess {
    const nodePath = getPrismaStudioNodePath({ packaged });
    const cliPath = getPrismaStudioCliPath({ packaged });
    const workspaceRoot = getPrismaStudioWorkspaceRoot({ packaged });
    const configPath = getPrismaStudioConfigPath({ packaged });

    ensureFileExists(nodePath, "Prisma Studio node runtime");
    ensureFileExists(cliPath, "Prisma Studio CLI");
    ensureFileExists(configPath, "Prisma Studio config");
    if (!fs.existsSync(workspaceRoot)) {
      throw new Error(`Prisma Studio workspace was not found at ${workspaceRoot}.`);
    }

    const child = this.spawnProcess(
      nodePath,
      [cliPath, "studio", "--port", String(port), "--browser", "none", "--config", configPath],
      {
        cwd: workspaceRoot,
        env: {
          ...process.env,
          BROWSER: "none",
          DATABASE_URL: databaseUrl,
          ...(caFile ? { NODE_EXTRA_CA_CERTS: caFile, NODE_TLS_REJECT_UNAUTHORIZED: "1" } : {}),
        },
        stdio: ["ignore", "pipe", "pipe"],
        windowsHide: false,
      }
    );

    this.captureProcessOutput(child);
    child.on("error", (error) => {
      console.error("[PrismaStudioManager] Prisma Studio process failed:", error);
    });

    return child;
  }

  private async stopActiveProcess(): Promise<void> {
    const current = this.activeProcess;
    this.activeProcess = null;

    if (!current || current.exited) {
      return;
    }

    await new Promise<void>((resolve) => {
      current.child.once("exit", () => resolve());
      current.child.kill();
      setTimeout(() => {
        if (!current.exited) {
          current.child.kill("SIGKILL");
        }
        resolve();
      }, 2_000).unref();
    });
  }

  private async waitForStudioReady(port: number, child: ChildProcess): Promise<void> {
    const startedAt = Date.now();

    while (Date.now() - startedAt <= this.readyTimeoutMs) {
      if (child.exitCode !== null) {
        const output = this.getProcessOutput(child);
        const details = formatStudioFailureDetails(output);
        const suffix = details ? ` Details: ${details}` : "";
        throw new Error(`Prisma Studio exited before it became ready (exit code ${child.exitCode}).${suffix}`);
      }

      if (await this.isPortOpenFn(port)) {
        return;
      }

      await delay(this.readyPollMs);
    }

    throw new Error("Prisma Studio did not become ready before the timeout elapsed.");
  }

  private captureProcessOutput(child: ChildProcess): void {
    const output: StudioProcessOutput = {
      stderr: "",
      stdout: "",
    };

    child.stdout?.setEncoding("utf8");
    child.stdout?.on("data", (chunk: string | Buffer) => {
      output.stdout = appendProcessOutput(output.stdout, chunk.toString());
    });

    child.stderr?.setEncoding("utf8");
    child.stderr?.on("data", (chunk: string | Buffer) => {
      output.stderr = appendProcessOutput(output.stderr, chunk.toString());
    });

    this.processOutput.set(child, output);
  }

  private getProcessOutput(child: ChildProcess): StudioProcessOutput | null {
    return this.processOutput.get(child) ?? null;
  }
}

function ensureFileExists(filePath: string, label: string): void {
  if (!fs.existsSync(filePath)) {
    throw new Error(`${label} was not found at ${filePath}.`);
  }
}

async function isPortAvailable(port: number): Promise<boolean> {
  return await new Promise<boolean>((resolve) => {
    const server = net.createServer();

    server.once("error", () => {
      resolve(false);
    });

    server.listen(port, LOCALHOST, () => {
      server.close(() => resolve(true));
    });
  });
}

async function isPortOpen(port: number): Promise<boolean> {
  return await new Promise<boolean>((resolve) => {
    const socket = net.createConnection({ host: LOCALHOST, port });

    socket.once("connect", () => {
      socket.destroy();
      resolve(true);
    });

    socket.once("error", () => {
      socket.destroy();
      resolve(false);
    });
  });
}

function delay(milliseconds: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, milliseconds);
  });
}

function appendProcessOutput(current: string, nextChunk: string): string {
  const combined = `${current}${nextChunk}`;
  return combined.length > 4_000 ? combined.slice(-4_000) : combined;
}

function formatStudioFailureDetails(output: StudioProcessOutput | null): string {
  const combined = [output?.stderr, output?.stdout]
    .filter((value): value is string => Boolean(value && value.trim().length > 0))
    .join("\n")
    .trim();

  if (!combined) {
    return "";
  }

  return combined.replace(/\bpostgres(?:ql)?:\/\/[^\s"'<>]+/gi, "[database URL]").replace(/\s+/g, " ").trim();
}

function getStudioUrl(port: number): string {
  return `http://${LOCALHOST}:${port}`;
}

async function openDefaultBrowser(url: string): Promise<void> {
  let command: string;
  let args: string[];

  switch (process.platform) {
    case "win32":
      command = "rundll32.exe";
      args = ["url.dll,FileProtocolHandler", url];
      break;
    case "darwin":
      command = "open";
      args = [url];
      break;
    default:
      command = "xdg-open";
      args = [url];
      break;
  }

  const child = spawn(command, args, {
    detached: true,
    stdio: "ignore",
    windowsHide: true,
  });

  await once(child, "spawn");
  child.unref();
}
