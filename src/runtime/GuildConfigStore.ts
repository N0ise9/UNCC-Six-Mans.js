import crypto from "crypto";
import fs from "fs";
import { getEnvVariable } from "../utils";
import { DEFAULT_ENABLED_MATCH_SIZES, normalizeEnabledMatchSizes } from "./sixMansRules";
import { EncryptedValue, GuildConfigUpsertInput, GuildInstanceConfig, GuildInstanceStoredConfig } from "./types";
import { getGuildConfigPath } from "./runtimePaths";

interface GuildConfigFile {
  conversationUsage?: Record<string, ConversationUsage>;
  guilds: GuildInstanceStoredConfig[];
  version: 1;
}

interface MatchMessageFile {
  guilds: Record<string, { messages: Record<string, string>; scope: string }>;
  version: 1;
}

export interface ConversationUsage {
  costMicros: number;
  tokens: number;
  unpriced?: true;
}

export interface GuildConfigReadResult {
  enabled: boolean;
  error?: Error;
  guildId: string;
  config: GuildInstanceConfig | null;
}

type GuildRuntimeFieldUpdates = {
  lastRolePingAt?: string | null;
  leaderboardMessageIds?: string[] | null;
  openAiConversationId?: string | null;
  queueMessageId?: string | null;
};

export class GuildConfigStore {
  private readonly filePath: string;
  private readonly matchMessagePath: string;

  constructor(filePath?: string) {
    this.filePath = filePath ?? getGuildConfigPath();
    this.matchMessagePath = this.filePath + ".match-messages.json";
  }

  getConfigPath(): string {
    return this.filePath;
  }

  getConversationUsage(conversationId: string): ConversationUsage {
    validateConversationId(conversationId);
    return readConversationUsage(this.readFile(), conversationId);
  }

  addConversationUsage(conversationId: string, delta: ConversationUsage): ConversationUsage {
    validateConversationId(conversationId);
    validateConversationUsage(delta);
    const file = this.readFile();
    const current = readConversationUsage(file, conversationId);
    const total: ConversationUsage = {
      costMicros: current.costMicros + delta.costMicros,
      tokens: current.tokens + delta.tokens,
    };
    if (current.unpriced || delta.unpriced) total.unpriced = true;
    validateConversationUsage(total);

    file.conversationUsage = { ...file.conversationUsage, [conversationId]: total };
    this.writeFile(file);
    return total;
  }

  replaceConversationIfCurrent(guildId: string, expectedId: string | undefined, newId: string): GuildInstanceConfig {
    validateConversationId(newId);
    const file = this.readFile();
    const guild = file.guilds.find((entry) => entry.guildId === guildId);
    if (!guild) throw new Error(`No stored guild config for ${guildId}.`);

    const config = this.decryptGuildConfig(guild);
    if (guild.openAiConversationId !== expectedId || guild.openAiConversationId === newId) return config;

    guild.openAiConversationId = newId;
    guild.updatedAt = new Date().toISOString();
    this.writeFile(file);
    return { ...config, openAiConversationId: newId, updatedAt: guild.updatedAt };
  }

  getGuildConfig(guildId: string): GuildInstanceConfig | null {
    const file = this.readFile();
    const guild = file.guilds.find((entry) => entry.guildId === guildId);
    return guild ? this.decryptGuildConfig(guild) : null;
  }

  isConversationUsedByAnotherGuild(guildId: string, conversationId: string): boolean {
    return this.readFile().guilds.some(
      (guild) => guild.guildId !== guildId && guild.openAiConversationId === conversationId
    );
  }

  getGuildConfigResult(guildId: string): GuildConfigReadResult | null {
    const file = this.readFile();
    const guild = file.guilds.find((entry) => entry.guildId === guildId);
    if (!guild) {
      return null;
    }

    return this.decryptGuildConfigResult(guild);
  }

  getGuildConfigs(): GuildInstanceConfig[] {
    return this.readFile().guilds.map((entry) => this.decryptGuildConfig(entry));
  }

  getGuildConfigResults(): GuildConfigReadResult[] {
    return this.readFile().guilds.map((entry) => this.decryptGuildConfigResult(entry));
  }

  disableGuild(guildId: string): GuildInstanceConfig | null {
    const file = this.readFile();
    const index = file.guilds.findIndex((entry) => entry.guildId === guildId);
    if (index < 0) return null;

    const updated: GuildInstanceStoredConfig = {
      ...file.guilds[index],
      enabled: false,
      enabledMatchSizes: normalizeEnabledMatchSizes(file.guilds[index]?.enabledMatchSizes),
      rocketLeagueStats: false,
      updatedAt: new Date().toISOString(),
    };
    file.guilds[index] = updated;
    this.writeFile(file);
    return this.decryptGuildConfig(updated);
  }

  setGuildConfig(input: GuildConfigUpsertInput): GuildInstanceConfig {
    const file = this.readFile();
    const now = new Date().toISOString();
    const index = file.guilds.findIndex((entry) => entry.guildId === input.guildId);
    const previous = index >= 0 ? file.guilds[index] : null;

    const updated: GuildInstanceStoredConfig = {
      apiStatusChannelId: input.apiStatusChannelId,
      chatChannelId: input.chatChannelId,
      createdAt: previous?.createdAt ?? now,
      databaseUrl: this.encryptValue(input.databaseUrl),
      enableRolePing: input.enableRolePing ?? previous?.enableRolePing ?? false,
      enabled: true,
      enabledMatchSizes: normalizeEnabledMatchSizes(input.enabledMatchSizes ?? previous?.enabledMatchSizes),
      guildId: input.guildId,
      lastRolePingAt: previous?.lastRolePingAt,
      leaderboardChannelId: input.leaderboardChannelId,
      leaderboardMessageIds: previous?.leaderboardMessageIds,
      openAiConversationId: input.openAiConversationId ?? previous?.openAiConversationId,
      queueChannelId: input.queueChannelId,
      queueMessageId: previous?.queueMessageId,
      rocketLeagueStats: input.rocketLeagueStats ?? previous?.rocketLeagueStats ?? false,
      updatedAt: now,
    };

    if (index >= 0) {
      file.guilds[index] = updated;
    } else {
      file.guilds.push(updated);
    }

    this.writeFile(file);
    return this.decryptGuildConfig(updated, true);
  }

  updateGuildRuntimeFields(guildId: string, fields: GuildRuntimeFieldUpdates): GuildInstanceConfig {
    const file = this.readFile();
    const index = file.guilds.findIndex((entry) => entry.guildId === guildId);
    if (index < 0) {
      throw new Error(`No stored guild config for ${guildId}.`);
    }

    const existing = file.guilds[index];

    const updated: GuildInstanceStoredConfig = {
      ...existing,
      lastRolePingAt: this.resolveOptionalStringField(fields.lastRolePingAt, existing.lastRolePingAt),
      leaderboardMessageIds: this.resolveOptionalArrayField(
        fields.leaderboardMessageIds,
        existing.leaderboardMessageIds
      ),
      openAiConversationId: this.resolveOptionalStringField(fields.openAiConversationId, existing.openAiConversationId),
      queueMessageId: this.resolveOptionalStringField(fields.queueMessageId, existing.queueMessageId),
      updatedAt: new Date().toISOString(),
    };

    file.guilds[index] = updated;
    this.writeFile(file);
    return this.decryptGuildConfig(updated);
  }

  updateMatchMessage(
    guildId: string, matchId: string, messageId: string, close = false,
    expected?: Pick<GuildInstanceConfig, "databaseUrl" | "queueChannelId">
  ): GuildInstanceConfig {
    // A recovery tool may run beside an older Norm. Only read its primary config; writes belong in the sidecar.
    const file = this.readFile(false);
    const guild = file.guilds.find((entry) => entry.guildId === guildId);
    if (!guild) throw new Error(`No stored guild config for ${guildId}.`);
    const databaseUrl = this.decryptValue(guild.databaseUrl);
    if (expected && (databaseUrl !== expected.databaseUrl || guild.queueChannelId !== expected.queueChannelId))
      throw new Error("The guild database or queue channel changed before the match message could be saved.");
    const stored = this.readMatchMessages();
    const scope = this.matchMessageScope(guild, databaseUrl);
    const current = stored.guilds[guildId];
    const bindings = { ...(current?.scope === scope ? current.messages : undefined) };
    if (close) {
      if (bindings[matchId] !== messageId) return { ...guild, databaseUrl, matchMessageIds: bindings };
      delete bindings[matchId];
    } else {
      if (Object.entries(bindings).some(([id, message]) => message === messageId && id !== matchId))
        throw new Error("This message already belongs to another match.");
      bindings[matchId] = messageId;
    }
    if (Object.keys(bindings).length) stored.guilds[guildId] = { messages: bindings, scope };
    else delete stored.guilds[guildId];
    this.writeFile(stored, this.matchMessagePath);
    return { ...guild, databaseUrl, matchMessageIds: bindings };
  }

  private decryptGuildConfig(config: GuildInstanceStoredConfig, pruneStale = false): GuildInstanceConfig {
    const databaseUrl = this.decryptValue(config.databaseUrl);
    const stored = this.readMatchMessages();
    const binding = stored.guilds[config.guildId];
    if (binding && binding.scope === this.matchMessageScope(config, databaseUrl))
      return { ...config, databaseUrl, matchMessageIds: binding.messages };
    if (binding && pruneStale) {
      delete stored.guilds[config.guildId];
      this.writeFile(stored, this.matchMessagePath);
    }
    return { ...config, databaseUrl };
  }

  private matchMessageScope(config: GuildInstanceStoredConfig, databaseUrl: string): string {
    // The scope survives credentials being re-encrypted with a new IV without putting the URL in this file.
    return crypto.createHmac("sha256", this.getEncryptionKey())
      .update(JSON.stringify([config.guildId, config.queueChannelId, databaseUrl])).digest("hex");
  }

  private readMatchMessages(): MatchMessageFile {
    if (!fs.existsSync(this.matchMessagePath)) return { guilds: {}, version: 1 };
    const file = JSON.parse(fs.readFileSync(this.matchMessagePath, "utf8")) as MatchMessageFile;
    if (file?.version !== 1 || !file.guilds || typeof file.guilds !== "object" || Array.isArray(file.guilds) ||
      !Object.values(file.guilds).every(entry => entry && typeof entry.scope === "string" && entry.messages &&
        typeof entry.messages === "object" && !Array.isArray(entry.messages) &&
        Object.values(entry.messages).every(id => typeof id === "string")))
      throw new Error("Invalid match-message binding file.");
    return file;
  }

  private decryptGuildConfigResult(config: GuildInstanceStoredConfig): GuildConfigReadResult {
    try {
      return {
        config: this.decryptGuildConfig(config),
        enabled: config.enabled,
        guildId: config.guildId,
      };
    } catch (error) {
      return {
        config: null,
        enabled: config.enabled,
        error: toError(error),
        guildId: config.guildId,
      };
    }
  }

  private resolveOptionalArrayField(
    nextValue: string[] | null | undefined,
    currentValue: string[] | undefined
  ): string[] | undefined {
    if (nextValue === undefined) {
      return currentValue;
    }

    return nextValue === null ? undefined : nextValue;
  }

  private resolveOptionalStringField(
    nextValue: string | null | undefined,
    currentValue: string | undefined
  ): string | undefined {
    if (nextValue === undefined) {
      return currentValue;
    }

    return nextValue === null ? undefined : nextValue;
  }

  private decryptValue(value: EncryptedValue): string {
    const decipher = crypto.createDecipheriv("aes-256-gcm", this.getEncryptionKey(), Buffer.from(value.iv, "base64"));
    decipher.setAuthTag(Buffer.from(value.authTag, "base64"));
    const plaintext = Buffer.concat([decipher.update(Buffer.from(value.ciphertext, "base64")), decipher.final()]);
    return plaintext.toString("utf8");
  }

  private encryptValue(plaintext: string): EncryptedValue {
    const iv = crypto.randomBytes(12);
    const cipher = crypto.createCipheriv("aes-256-gcm", this.getEncryptionKey(), iv);
    const ciphertext = Buffer.concat([cipher.update(plaintext, "utf8"), cipher.final()]);
    const authTag = cipher.getAuthTag();

    return {
      authTag: authTag.toString("base64"),
      ciphertext: ciphertext.toString("base64"),
      iv: iv.toString("base64"),
    };
  }

  private getEncryptionKey(): Buffer {
    const keyMaterial = getEnvVariable("CONFIG_ENCRYPTION_KEY");
    return crypto.createHash("sha256").update(keyMaterial).digest();
  }

  private readFile(saveUpgrades = true): GuildConfigFile {
    if (!fs.existsSync(this.filePath)) {
      return {
        guilds: [],
        version: 1,
      };
    }

    const content = fs.readFileSync(this.filePath, { encoding: "utf8" }).trim();
    if (!content) {
      return {
        guilds: [],
        version: 1,
      };
    }

    const parsed = JSON.parse(content) as Partial<GuildConfigFile>;
    const guilds = (parsed.guilds ?? []).map((entry) => normalizeLegacyGuildEntry(entry));
    const normalizedFile: GuildConfigFile = {
      conversationUsage: parsed.conversationUsage,
      guilds,
      version: 1,
    };

    if (saveUpgrades && hasLegacyGuildConfigEntries(parsed.guilds ?? [])) {
      this.writeFile(normalizedFile);
    }

    return normalizedFile;
  }

  private writeFile(file: GuildConfigFile | MatchMessageFile, destination = this.filePath): void {
    const temporaryPath = `${destination}.${crypto.randomUUID()}.tmp`;
    const descriptor = fs.openSync(temporaryPath, "wx", 0o600);
    try {
      try {
        fs.writeFileSync(descriptor, JSON.stringify(file, null, 2) + "\n", { encoding: "utf8", flush: true });
      } finally {
        fs.closeSync(descriptor);
      }
      fs.renameSync(temporaryPath, destination);
    } catch (error) {
      fs.rmSync(temporaryPath, { force: true });
      throw error;
    }
  }
}

function validateConversationId(id: string): void {
  if (typeof id !== "string" || !id || id !== id.trim()) throw new Error("Invalid conversation ID.");
}

function validateConversationUsage(usage: ConversationUsage): void {
  if (
    !usage ||
    !Number.isSafeInteger(usage.tokens) ||
    usage.tokens < 0 ||
    !Number.isSafeInteger(usage.costMicros) ||
    usage.costMicros < 0 ||
    (usage.unpriced !== undefined && usage.unpriced !== true)
  ) {
    throw new Error("Invalid conversation usage counters or pricing marker.");
  }
}

function readConversationUsage(file: GuildConfigFile, id: string): ConversationUsage {
  const records = file.conversationUsage;
  if (records !== undefined && (!records || typeof records !== "object" || Array.isArray(records))) {
    throw new Error("Invalid stored conversation usage map.");
  }
  if (!records || !Object.hasOwn(records, id)) return { costMicros: 0, tokens: 0 };
  const usage = records[id];
  validateConversationUsage(usage);
  return usage;
}

export function maskSecret(value: string): string {
  if (value.length <= 8) return "********";
  return `${value.slice(0, 4)}***${value.slice(-4)}`;
}

function toError(error: unknown): Error {
  if (error instanceof Error) {
    return error;
  }

  return new Error(typeof error === "string" ? error : "Unknown guild config error");
}

function hasLegacyGuildConfigEntries(entries: GuildInstanceStoredConfig[]): boolean {
  return entries.some((entry) => {
    const normalized = normalizeLegacyGuildEntry(entry);
    return (
      Object.keys(entry).some((key) => !Object.prototype.hasOwnProperty.call(normalized, key)) ||
      entry.enabledMatchSizes === undefined ||
      entry.enableRolePing === undefined
    );
  });
}

function normalizeLegacyGuildEntry(entry: GuildInstanceStoredConfig): GuildInstanceStoredConfig {
  // Keep only current fields so retired settings do not survive config upgrades.
  return {
    apiStatusChannelId: entry.apiStatusChannelId,
    chatChannelId: entry.chatChannelId,
    createdAt: entry.createdAt,
    databaseUrl: entry.databaseUrl,
    enableRolePing: entry.enableRolePing === true,
    enabled: entry.enabled,
    enabledMatchSizes: normalizeEnabledMatchSizes(entry.enabledMatchSizes ?? [...DEFAULT_ENABLED_MATCH_SIZES]),
    guildId: entry.guildId,
    lastRolePingAt: entry.lastRolePingAt,
    leaderboardChannelId: entry.leaderboardChannelId,
    leaderboardMessageIds: entry.leaderboardMessageIds,
    openAiConversationId: entry.openAiConversationId,
    queueChannelId: entry.queueChannelId,
    queueMessageId: entry.queueMessageId,
    rocketLeagueStats: entry.rocketLeagueStats === true,
    updatedAt: entry.updatedAt,
  };
}
