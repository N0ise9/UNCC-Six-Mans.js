import fs from "fs";
import { execFileSync } from "child_process";
import os from "os";
import path from "path";
import { GuildConfigStore } from "../GuildConfigStore";

describe("GuildConfigStore", () => {
  const originalKey = process.env["CONFIG_ENCRYPTION_KEY"];

  beforeEach(() => {
    process.env["CONFIG_ENCRYPTION_KEY"] = "unit-test-config-key";
  });

  afterEach(() => {
    if (originalKey === undefined) {
      delete process.env["CONFIG_ENCRYPTION_KEY"];
    } else {
      process.env["CONFIG_ENCRYPTION_KEY"] = originalKey;
    }
  });

  function createStore(): { filePath: string; store: GuildConfigStore } {
    const filePath = path.join(os.tmpdir(), `guild-config-${Date.now()}-${Math.random()}.json`);
    return {
      filePath,
      store: new GuildConfigStore(filePath),
    };
  }

  function cleanup(filePath: string): void {
    fs.rmSync(filePath + ".match-messages.json", { force: true });
    if (fs.existsSync(filePath)) {
      fs.unlinkSync(filePath);
    }
  }

  it("keeps match message bindings scoped to the guild and database through restart and replacement", () => {
    const { filePath, store } = createStore();
    const config = { guildId:"guild", databaseUrl:"postgres://one", leaderboardChannelId:"board", queueChannelId:"queue" };
    try {
      store.setGuildConfig(config);
      store.setGuildConfig({ ...config, guildId:"other" });
      const originalBytes = fs.readFileSync(filePath, "utf8");
      // A separate recovery process binds the original message while the old host still has its primary snapshot.
      execFileSync(process.execPath, ["--require", "tsx/cjs", "-e", [
        'const { GuildConfigStore } = require("./src/runtime/GuildConfigStore.ts");',
        'new GuildConfigStore(process.argv[1]).updateMatchMessage("guild", "match-a", "old");',
      ].join("\n"), filePath], { env: { ...process.env, CONFIG_ENCRYPTION_KEY: "unit-test-config-key" } });
      expect(fs.readFileSync(filePath, "utf8")).toBe(originalBytes);
      expect(fs.readFileSync(filePath + ".match-messages.json", "utf8")).not.toContain(config.databaseUrl);
      const legacyFile = JSON.parse(originalBytes);
      legacyFile.guilds[0].queueMessageId = "new-queue-message";
      fs.writeFileSync(filePath, JSON.stringify(legacyFile));
      const reloaded = new GuildConfigStore(filePath);
      expect(reloaded.getGuildConfig("guild")).toMatchObject({ matchMessageIds: { "match-a": "old" }, queueMessageId: "new-queue-message" });
      reloaded.updateMatchMessage("guild","match-b","second");
      reloaded.updateMatchMessage("guild","match-a","new");
      store.updateMatchMessage("guild","match-a","old",true);
      expect(store.setGuildConfig(config).matchMessageIds).toEqual({ "match-a":"new", "match-b":"second" });
      expect(store.getGuildConfig("other")?.matchMessageIds).toBeUndefined();
      expect(() => store.updateMatchMessage("guild","match-b","new")).toThrow(/another match/);
      expect(store.updateMatchMessage("guild","match-a","new",true).matchMessageIds).toEqual({ "match-b":"second" });
      expect(store.setGuildConfig({ ...config, databaseUrl:"postgres://two" }).matchMessageIds).toBeUndefined();
      expect(store.setGuildConfig(config).matchMessageIds).toBeUndefined();
      store.updateMatchMessage("guild", "match-c", "third");
      expect(store.setGuildConfig({ ...config, queueChannelId: "other-channel" }).matchMessageIds).toBeUndefined();
      expect(() => store.updateMatchMessage("guild", "match-c", "old-channel", false, config)).toThrow(/queue channel changed/);
      expect(store.setGuildConfig(config).matchMessageIds).toBeUndefined();
    } finally { cleanup(filePath); }
  });

  it("keeps cumulative usage by conversation across guilds, active ID changes, and reloads", () => {
    const { filePath, store } = createStore();
    const secondStore = new GuildConfigStore(filePath);
    const sharedConfig = {
      databaseUrl: "postgres://example",
      leaderboardChannelId: "leaderboard",
      openAiConversationId: "conv_shared",
      queueChannelId: "queue",
    };

    try {
      store.setGuildConfig({ ...sharedConfig, guildId: "guild-1" });
      secondStore.setGuildConfig({ ...sharedConfig, guildId: "guild-2" });
      expect(JSON.parse(fs.readFileSync(filePath, "utf8"))).not.toHaveProperty("conversationUsage");
      expect(store.getConversationUsage("conv_shared")).toEqual({ tokens: 0, costMicros: 0 });
      expect(store.addConversationUsage("conv_shared", { tokens: 10, costMicros: 25 })).toEqual({
        tokens: 10, costMicros: 25,
      });
      secondStore.addConversationUsage("conv_shared", { tokens: 20, costMicros: 5, unpriced: true });
      store.updateGuildRuntimeFields("guild-1", { openAiConversationId: "conv_other" });
      store.addConversationUsage("conv_other", { tokens: 1, costMicros: 2 });
      store.disableGuild("guild-2");
      store.setGuildConfig({ ...sharedConfig, guildId: "guild-1" });

      const reloaded = new GuildConfigStore(filePath);
      expect(reloaded.addConversationUsage("conv_shared", { tokens: 3, costMicros: 4 })).toEqual({
        tokens: 33, costMicros: 34, unpriced: true,
      });
      expect(secondStore.getConversationUsage("conv_shared")).toEqual({ tokens: 33, costMicros: 34, unpriced: true });
      expect(reloaded.getConversationUsage("conv_other")).toEqual({ tokens: 1, costMicros: 2 });
      expect(reloaded.getGuildConfig("guild-1")?.openAiConversationId).toBe("conv_shared");
    } finally {
      cleanup(filePath);
    }
  });

  it("replaces only the expected active conversation and returns the latest guild selection", () => {
    const { filePath, store } = createStore();
    try {
      store.setGuildConfig({
        databaseUrl: "postgres://example",
        guildId: "guild",
        leaderboardChannelId: "leaderboard",
        queueChannelId: "queue",
      });
      expect(store.replaceConversationIfCurrent("guild", undefined, "conv_first").openAiConversationId)
        .toBe("conv_first");
      store.addConversationUsage("conv_first", { tokens: 3, costMicros: 8 });
      const otherStore = new GuildConfigStore(filePath);
      const chosen = otherStore.updateGuildRuntimeFields("guild", { openAiConversationId: "conv_admin" });
      const before = fs.readFileSync(filePath, "utf8");
      expect(store.replaceConversationIfCurrent("guild", "conv_first", "conv_stale")).toEqual(chosen);
      expect(fs.readFileSync(filePath, "utf8")).toBe(before);

      expect(store.replaceConversationIfCurrent("guild", "conv_admin", "conv_next").openAiConversationId)
        .toBe("conv_next");
      expect(otherStore.getGuildConfig("guild")?.openAiConversationId).toBe("conv_next");
      expect(store.getConversationUsage("conv_first")).toEqual({ tokens: 3, costMicros: 8 });
      expect(store.getConversationUsage("conv_next")).toEqual({ tokens: 0, costMicros: 0 });
      expect(() => store.replaceConversationIfCurrent("missing", undefined, "conv_unused")).toThrow(/No stored guild/);
    } finally {
      cleanup(filePath);
    }
  });

  it("rejects invalid counters, unsafe totals, and damaged usage records without rewriting them", () => {
    const { filePath, store } = createStore();
    try {
      store.addConversationUsage("conv", { tokens: Number.MAX_SAFE_INTEGER, costMicros: 1 });
      const before = fs.readFileSync(filePath, "utf8");
      for (const delta of [
        { tokens: -1, costMicros: 0 },
        { tokens: 0.5, costMicros: 0 },
        { tokens: 0, costMicros: Infinity },
        { tokens: 1, costMicros: 0 },
      ]) {
        expect(() => store.addConversationUsage("conv", delta)).toThrow(/Invalid conversation usage/);
      }
      expect(() => store.addConversationUsage(" ", { tokens: 2, costMicros: 0 })).toThrow(/Invalid conversation ID/);
      expect(fs.readFileSync(filePath, "utf8")).toBe(before);

      const damaged = JSON.parse(before);
      damaged.conversationUsage.conv.costMicros = "unknown";
      fs.writeFileSync(filePath, JSON.stringify(damaged));
      expect(() => store.addConversationUsage("conv", { tokens: 0, costMicros: 1 })).toThrow(/Invalid conversation usage/);
      expect(JSON.parse(fs.readFileSync(filePath, "utf8"))).toEqual(damaged);
    } finally {
      cleanup(filePath);
    }
  });

  it("keeps the previous config intact if replacing it on disk fails", () => {
    const { filePath, store } = createStore();
    try {
      store.addConversationUsage("conv", { tokens: 1, costMicros: 2 });
      const before = fs.readFileSync(filePath, "utf8");
      const rename = jest.spyOn(fs, "renameSync").mockImplementationOnce(() => { throw new Error("write failed"); });
      let tempPath: fs.PathLike;
      try {
        expect(() => store.addConversationUsage("conv", { tokens: 3, costMicros: 4 })).toThrow("write failed");
        tempPath = rename.mock.calls[0][0];
      } finally {
        rename.mockRestore();
      }
      expect(fs.existsSync(tempPath)).toBe(false);
      expect(fs.readFileSync(filePath, "utf8")).toBe(before);
      expect(store.addConversationUsage("conv", { tokens: 3, costMicros: 4 })).toEqual({ tokens: 4, costMicros: 6 });
    } finally {
      cleanup(filePath);
    }
  });

  it("stores encrypted database urls while returning decrypted guild config values", () => {
    const { filePath, store } = createStore();

    try {
      store.setGuildConfig({
        chatChannelId: "chat-1",
        databaseUrl: "postgres://user:pass@localhost:5432/guild_one",
        guildId: "guild-1",
        leaderboardChannelId: "leaderboard-1",
        queueChannelId: "queue-1",
      });

      const raw = fs.readFileSync(filePath, "utf8");
      const config = store.getGuildConfig("guild-1");

      expect(raw).not.toContain("postgres://user:pass@localhost:5432/guild_one");
      expect(config).not.toBeNull();
      expect(config?.chatChannelId).toBe("chat-1");
      expect(config?.databaseUrl).toBe("postgres://user:pass@localhost:5432/guild_one");
      expect(config?.enabledMatchSizes).toEqual([2, 3]);
      expect(config?.enableRolePing).toBe(false);
      expect(config?.rocketLeagueStats).toBe(false);
      expect(config?.queueChannelId).toBe("queue-1");
      expect(config?.enabled).toBe(true);
    } finally {
      cleanup(filePath);
    }
  });

  it("stores and reads guild configs without a chat channel", () => {
    const { filePath, store } = createStore();

    try {
      store.setGuildConfig({
        databaseUrl: "postgres://user:pass@localhost:5432/guild_one",
        guildId: "guild-1",
        leaderboardChannelId: "leaderboard-1",
        queueChannelId: "queue-1",
      });

      const config = store.getGuildConfig("guild-1");

      expect(config).not.toBeNull();
      expect(config?.chatChannelId).toBeUndefined();
      expect(config?.databaseUrl).toBe("postgres://user:pass@localhost:5432/guild_one");
      expect(config?.enabledMatchSizes).toEqual([2, 3]);
      expect(config?.queueChannelId).toBe("queue-1");
      expect(config?.enabled).toBe(true);
    } finally {
      cleanup(filePath);
    }
  });

  it("stores and reads custom enabled match tiers", () => {
    const { filePath, store } = createStore();

    try {
      store.setGuildConfig({
        databaseUrl: "postgres://user:pass@localhost:5432/guild_one",
        enabledMatchSizes: [1, 4, 8, 12],
        guildId: "guild-1",
        leaderboardChannelId: "leaderboard-1",
        queueChannelId: "queue-1",
      });

      const config = store.getGuildConfig("guild-1");

      expect(config).not.toBeNull();
      expect(config?.enabledMatchSizes).toEqual([1, 4, 8, 12]);
    } finally {
      cleanup(filePath);
    }
  });

  it("defaults legacy configs to disabled role pings and persists the default", () => {
    const { filePath, store } = createStore();

    try {
      store.setGuildConfig({
        databaseUrl: "postgres://guild-one",
        guildId: "guild-1",
        leaderboardChannelId: "leaderboard-1",
        queueChannelId: "queue-1",
      });
      const rawConfig = JSON.parse(fs.readFileSync(filePath, "utf8"));
      delete rawConfig.guilds[0].enableRolePing;
      fs.writeFileSync(filePath, JSON.stringify(rawConfig), "utf8");

      expect(store.getGuildConfig("guild-1")?.enableRolePing).toBe(false);
      expect(JSON.parse(fs.readFileSync(filePath, "utf8")).guilds[0].enableRolePing).toBe(false);
    } finally {
      cleanup(filePath);
    }
  });

  it("preserves role ping settings and cooldown across updates, reloads, and disabling the guild", () => {
    const { filePath, store } = createStore();
    const input = {
      databaseUrl: "postgres://guild-one",
      guildId: "guild-1",
      leaderboardChannelId: "leaderboard-1",
      queueChannelId: "queue-1",
    };
    const lastRolePingAt = "2026-11-13T10:00:00.000Z";

    try {
      store.setGuildConfig({ ...input, enableRolePing: true });
      store.updateGuildRuntimeFields("guild-1", { lastRolePingAt });
      store.updateGuildRuntimeFields("guild-1", { queueMessageId: "queue-message-1" });
      store.setGuildConfig(input);
      store.disableGuild("guild-1");

      const reloadedStore = new GuildConfigStore(filePath);
      expect(reloadedStore.getGuildConfig("guild-1")).toEqual(
        expect.objectContaining({ enableRolePing: true, enabled: false, lastRolePingAt })
      );
      expect(reloadedStore.setGuildConfig({ ...input, enableRolePing: false })).toEqual(
        expect.objectContaining({ enableRolePing: false, enabled: true, lastRolePingAt })
      );
      expect(reloadedStore.setGuildConfig({ ...input, enableRolePing: true })).toEqual(
        expect.objectContaining({ enableRolePing: true, lastRolePingAt })
      );
      expect(reloadedStore.updateGuildRuntimeFields("guild-1", { lastRolePingAt: null }).lastRolePingAt)
        .toBeUndefined();
    } finally {
      cleanup(filePath);
    }
  });

  it("removes retired fields from existing configs while preserving current settings and encrypted credentials", () => {
    const { filePath, store } = createStore();

    try {
      store.setGuildConfig({
        apiStatusChannelId: "status-1",
        chatChannelId: "chat-1",
        databaseUrl: "postgres://guild-one",
        enabledMatchSizes: [1, 4],
        guildId: "guild-1",
        leaderboardChannelId: "leaderboard-1",
        openAiConversationId: "conversation-1",
        queueChannelId: "queue-1",
      });
      const currentConfig = store.updateGuildRuntimeFields("guild-1", {
        leaderboardMessageIds: ["leaderboard-message-1"],
        queueMessageId: "queue-message-1",
      });
      store.addConversationUsage("conversation-1", { tokens: 5, costMicros: 10 });
      const currentFile = JSON.parse(fs.readFileSync(filePath, "utf8"));
      const legacyFile = JSON.parse(JSON.stringify(currentFile)) as {
        guilds: Array<Record<string, unknown>>;
      };
      legacyFile.guilds[0]!["retiredFeatureEnabled"] = true;
      fs.writeFileSync(filePath, JSON.stringify(legacyFile), "utf8");

      expect(store.getGuildConfig("guild-1")).toEqual(currentConfig);
      expect(JSON.parse(fs.readFileSync(filePath, "utf8"))).toEqual(currentFile);
    } finally {
      cleanup(filePath);
    }
  });

  it("updates runtime fields and preserves guild isolation across multiple configs", () => {
    const { filePath, store } = createStore();

    try {
      store.setGuildConfig({
        chatChannelId: "chat-1",
        databaseUrl: "postgres://guild-one",
        guildId: "guild-1",
        leaderboardChannelId: "leaderboard-1",
        queueChannelId: "queue-1",
      });
      store.setGuildConfig({
        chatChannelId: "chat-2",
        databaseUrl: "postgres://guild-two",
        guildId: "guild-2",
        leaderboardChannelId: "leaderboard-2",
        queueChannelId: "queue-2",
      });

      store.updateGuildRuntimeFields("guild-1", {
        leaderboardMessageIds: ["leaderboard-message-1", "leaderboard-message-2"],
        openAiConversationId: "conv-1",
        queueMessageId: "queue-message-1",
      });
      store.disableGuild("guild-2");

      const first = store.getGuildConfig("guild-1");
      const second = store.getGuildConfig("guild-2");

      expect(first?.leaderboardMessageIds).toEqual(["leaderboard-message-1", "leaderboard-message-2"]);
      expect(first?.openAiConversationId).toBe("conv-1");
      expect(first?.queueMessageId).toBe("queue-message-1");
      expect(first?.databaseUrl).toBe("postgres://guild-one");
      expect(second?.databaseUrl).toBe("postgres://guild-two");
      expect(second?.enabled).toBe(false);
    } finally {
      cleanup(filePath);
    }
  });

  it("treats omitted runtime fields as unchanged and null as cleared", () => {
    const { filePath, store } = createStore();

    try {
      store.setGuildConfig({
        chatChannelId: "chat-1",
        databaseUrl: "postgres://guild-one",
        guildId: "guild-1",
        leaderboardChannelId: "leaderboard-1",
        openAiConversationId: "seed-conversation",
        queueChannelId: "queue-1",
      });

      store.updateGuildRuntimeFields("guild-1", {
        leaderboardMessageIds: ["leaderboard-message-1"],
        queueMessageId: "queue-message-1",
      });
      store.updateGuildRuntimeFields("guild-1", {
        leaderboardMessageIds: null,
        openAiConversationId: null,
      });

      const config = store.getGuildConfig("guild-1");

      expect(config?.leaderboardMessageIds).toBeUndefined();
      expect(config?.openAiConversationId).toBeUndefined();
      expect(config?.queueMessageId).toBe("queue-message-1");
    } finally {
      cleanup(filePath);
    }
  });

  it("returns a per-guild read error instead of crashing startup when a config cannot be decrypted", () => {
    const { filePath, store } = createStore();

    try {
      store.setGuildConfig({
        chatChannelId: "chat-1",
        databaseUrl: "postgres://guild-one",
        guildId: "guild-1",
        leaderboardChannelId: "leaderboard-1",
        queueChannelId: "queue-1",
      });

      process.env["CONFIG_ENCRYPTION_KEY"] = "different-unit-test-key";

      const configResult = store.getGuildConfigResult("guild-1");
      const allResults = store.getGuildConfigResults();

      expect(configResult).not.toBeNull();
      expect(configResult?.config).toBeNull();
      expect(configResult?.error).toBeInstanceOf(Error);
      expect(allResults).toHaveLength(1);
      expect(allResults[0]?.guildId).toBe("guild-1");
      expect(allResults[0]?.config).toBeNull();
      expect(allResults[0]?.error).toBeInstanceOf(Error);
    } finally {
      cleanup(filePath);
    }
  });

  it("reads legacy guild configs without chatChannelId and rewrites away old voiceChannelId", () => {
    const { filePath, store } = createStore();

    try {
      store.setGuildConfig({
        chatChannelId: "chat-1",
        databaseUrl: "postgres://guild-one",
        guildId: "guild-1",
        leaderboardChannelId: "leaderboard-1",
        queueChannelId: "queue-1",
      });

      const rawConfig = JSON.parse(fs.readFileSync(filePath, "utf8")) as {
        guilds: Array<Record<string, unknown>>;
      };
      delete rawConfig.guilds[0]?.["chatChannelId"];
      rawConfig.guilds[0]!["voiceChannelId"] = "voice-legacy";
      fs.writeFileSync(filePath, JSON.stringify(rawConfig, null, 2), "utf8");

      const config = store.getGuildConfig("guild-1");
      const raw = fs.readFileSync(filePath, "utf8");

      expect(config?.databaseUrl).toBe("postgres://guild-one");
      expect(config?.chatChannelId).toBeUndefined();
      expect(config?.enabledMatchSizes).toEqual([2, 3]);
      expect(raw).not.toContain("voiceChannelId");
      expect(raw).toContain('"queueChannelId": "queue-1"');
    } finally {
      cleanup(filePath);
    }
  });
});
