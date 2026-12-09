import childProcess, { ChildProcess, SpawnOptions } from "node:child_process";
import { EventEmitter } from "node:events";
import { PrismaStudioManager } from "../PrismaStudioManager";
import { GuildInstanceConfig } from "../types";

function createConfig(guildId: string): GuildInstanceConfig {
  return {
    chatChannelId: `${guildId}-chat`,
    createdAt: "2026-01-01T00:00:00.000Z",
    databaseUrl: `postgresql://localhost/${guildId}`,
    enabledMatchSizes: [2, 3],
    enabled: true,
    guildId,
    leaderboardChannelId: `${guildId}-leaderboard`,
    queueChannelId: `${guildId}-queue`,
    updatedAt: "2026-01-01T00:00:00.000Z",
  };
}

function createChildProcess(): ChildProcess {
  const child = new EventEmitter() as ChildProcess;
  const mutableChild = child as ChildProcess & { exitCode: number | null };
  const stdout = new EventEmitter() as NonNullable<ChildProcess["stdout"]>;
  const stderr = new EventEmitter() as NonNullable<ChildProcess["stderr"]>;
  mutableChild.exitCode = null;
  stdout.setEncoding = jest.fn() as typeof stdout.setEncoding;
  stderr.setEncoding = jest.fn() as typeof stderr.setEncoding;
  child.stdout = stdout;
  child.stderr = stderr;
  child.kill = jest.fn(() => {
    mutableChild.exitCode = 0;
    queueMicrotask(() => {
      child.emit("exit", 0);
    });
    return true;
  }) as ChildProcess["kill"];
  return child;
}

describe("PrismaStudioManager", () => {
  it("serializes concurrent switches and reuses only the matching database and browser location", async () => {
    const previous = process.env.NORM_STATS_DATABASE_URL;
    const statsUrl = "postgresql://viewer:fixture@localhost:55432/NormPlayerStats";
    process.env.NORM_STATS_DATABASE_URL = statsUrl;
    const browserOpener = jest.fn(async (_url: string) => undefined);
    const spawnProcess = jest.fn((_command: string, _args: string[], _options: SpawnOptions) => createChildProcess());
    const manager = new PrismaStudioManager({
      browserOpener,
      isPortAvailable: async () => true,
      isPortOpen: async () => true,
      spawnProcess: spawnProcess as unknown as typeof childProcess.spawn,
    });
    try {
      const guild = createConfig("guild-1");
      await Promise.all([
        manager.launchForGuild(guild),
        manager.launchForPlayerStats(),
        manager.launchForPlayerStats(),
        manager.launchForGuild(guild),
      ]);
      expect(spawnProcess).toHaveBeenCalledTimes(3);
      const launchUrls = spawnProcess.mock.calls.map(([, , options]) => options.env?.DATABASE_URL);
      expect(launchUrls).toEqual([guild.databaseUrl, statsUrl + "?default_transaction_read_only=on", guild.databaseUrl]);
      expect(spawnProcess.mock.calls[1][1].join(" ")).not.toContain("fixture");
      expect(browserOpener.mock.calls.map(([url]) => url)).toEqual([
        "http://127.0.0.1:5555",
        "http://127.0.0.1:5565/#schema=norm_stats&table=members",
        "http://127.0.0.1:5565/#schema=norm_stats&table=members",
        "http://127.0.0.1:5555",
      ]);
      for (const { value } of spawnProcess.mock.results.slice(0, 2)) expect(value.kill).toHaveBeenCalledTimes(1);
    } finally {
      if (previous === undefined) delete process.env.NORM_STATS_DATABASE_URL;
      else process.env.NORM_STATS_DATABASE_URL = previous;
      await manager.dispose();
    }
  });

  it("passes the full stats URL to the OS browser handler as one argument", async () => {
    const previous = process.env.NORM_STATS_DATABASE_URL;
    process.env.NORM_STATS_DATABASE_URL = "postgresql://localhost/NormPlayerStats";
    const browser = createChildProcess();
    browser.unref = jest.fn();
    const open = jest.spyOn(childProcess, "spawn").mockImplementation((() => {
      queueMicrotask(() => browser.emit("spawn"));
      return browser;
    }) as typeof childProcess.spawn);
    const manager = new PrismaStudioManager({
      isPortAvailable: async () => true,
      isPortOpen: async () => true,
      spawnProcess: jest.fn(() => createChildProcess()) as unknown as typeof childProcess.spawn,
    });
    try {
      await manager.launchForPlayerStats();
      const [command, args] = open.mock.calls[0];
      const url = "http://127.0.0.1:5565/#schema=norm_stats&table=members";
      if (process.platform === "win32") {
        expect(command).toEqual("rundll32.exe");
        expect(args).toEqual(["url.dll,FileProtocolHandler", url]);
      } else {
        expect(args).toEqual([url]);
      }
    } finally {
      open.mockRestore();
      if (previous === undefined) delete process.env.NORM_STATS_DATABASE_URL;
      else process.env.NORM_STATS_DATABASE_URL = previous;
      await manager.dispose();
    }
  });

  it("reuses the managed Prisma Studio process for repeated commands in the same guild", async () => {
    const browserOpener = jest.fn(async () => undefined);
    const spawnProcess = jest.fn(() => createChildProcess());
    const isPortOpen = jest
      .fn<Promise<boolean>, [number]>()
      .mockResolvedValueOnce(false)
      .mockResolvedValueOnce(true)
      .mockResolvedValueOnce(true);

    const manager = new PrismaStudioManager({
      browserOpener,
      isPortAvailable: async () => true,
      isPortOpen,
      portCandidates: [5555],
      readyPollMs: 0,
      readyTimeoutMs: 100,
      spawnProcess: spawnProcess as unknown as typeof import("node:child_process").spawn,
    });

    try {
      await manager.launchForGuild(createConfig("guild-1"));
      await manager.launchForGuild(createConfig("guild-1"));

      expect(spawnProcess).toHaveBeenCalledTimes(1);
      expect(browserOpener).toHaveBeenCalledTimes(2);
    } finally {
      await manager.dispose();
    }
  });

  it("replaces the managed Prisma Studio process when a different guild requests it", async () => {
    const browserOpener = jest.fn(async () => undefined);
    const firstChild = createChildProcess();
    const secondChild = createChildProcess();
    const spawnProcess = jest.fn().mockReturnValueOnce(firstChild).mockReturnValueOnce(secondChild);
    const isPortOpen = jest
      .fn<Promise<boolean>, [number]>()
      .mockResolvedValueOnce(false)
      .mockResolvedValueOnce(true)
      .mockResolvedValueOnce(false)
      .mockResolvedValueOnce(true);

    const manager = new PrismaStudioManager({
      browserOpener,
      isPortAvailable: async () => true,
      isPortOpen,
      portCandidates: [5555],
      readyPollMs: 0,
      readyTimeoutMs: 100,
      spawnProcess: spawnProcess as unknown as typeof import("node:child_process").spawn,
    });

    try {
      await manager.launchForGuild(createConfig("guild-1"));
      await manager.launchForGuild(createConfig("guild-2"));

      expect(firstChild.kill).toHaveBeenCalledTimes(1);
      expect(spawnProcess).toHaveBeenCalledTimes(2);
      expect(browserOpener).toHaveBeenCalledTimes(2);
    } finally {
      await manager.dispose();
    }
  });

  it("includes captured stderr when Prisma Studio exits before becoming ready", async () => {
    const child = createChildProcess();
    const spawnProcess = jest.fn(() => {
      queueMicrotask(() => {
        child.stderr?.emit("data", "postgresql://user:fixture-secret@localhost/example Cannot find module 'pathe'");
        (child as ChildProcess & { exitCode: number | null }).exitCode = 1;
        child.emit("exit", 1);
      });
      return child;
    });

    const manager = new PrismaStudioManager({
      isPortAvailable: async () => true,
      isPortOpen: async () => false,
      portCandidates: [5555],
      readyPollMs: 0,
      readyTimeoutMs: 100,
      spawnProcess: spawnProcess as unknown as typeof import("node:child_process").spawn,
    });

    const launch = manager.launchForGuild(createConfig("guild-1"));
    await expect(launch).rejects.toThrow("Cannot find module 'pathe'");
    await expect(launch).rejects.not.toThrow("fixture-secret");
  });
});
