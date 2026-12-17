import { randomUUID } from "node:crypto";
import { promisify } from "node:util";
import { gzip } from "node:zlib";
import { escapeMarkdown } from "discord.js";
import { Pool, PoolClient } from "pg";
import {
  normalizeEpicPlayerId, object, parseTrainingRequest, playerId, snowflake, uuid, validEntry,
} from "../services/companionProtocol";
import { trainingPatterns } from "./proReplayLibrary";
import { validCompanionSettings } from "../services/companionSettings";
import type { GuildConfigStore } from "./GuildConfigStore";
import { isDatabaseDisconnect, nextDatabaseRetry } from "./databaseReconnect";
import { PlayerStatsDatabase, playerStatsDatabase } from "./playerStatsDatabase";
import { scoreboardCtes } from "./rocketScoreboards";
import { readRocketPlaystyle } from "./rocketPlaystyle";
import { readSeriesGameplay } from "./analyticsSeriesGameplay";
import { analyticsPages, buildRocketAnalytics } from "./rocketAnalytics";
import { indexAnalyticsPage } from "./analyticsTelemetry";
import {
  buildWalkthroughPage, buildWalkthroughMatch, indexWalkthroughHistory, readCoachingMatch, type CoachingSelection,
} from "./walkthrough";
import { logTimestamp } from "./logTime";
import { closeReviewSeries, tagReviewGame } from "./rocketSeriesReviews";
import { steamIdFromPlayerId } from "./steamPersona";
import { inspectTelemetryBatch } from "./telemetryBatch";
import { inspectPlayerContext, storePlayerContext } from "./playerContext";
import { TrainingInbox } from "./TrainingInbox";
import {
  closeGameplay,
  inspectSeriesBatch,
  openGameplay,
  publishGameplayScopes,
  storeSeriesBatch,
} from "./seriesGameplay";

type ConfigReader = Pick<GuildConfigStore, "getGuildConfigResult">;
const gzipWalkthrough = promisify(gzip);
interface Settings {
  database?: string;
  origin?: string;
  key?: string;
}
interface SyncImport {
  guildId: string;
  discordId: string;
  discordUsername: string | null;
  steamAccount?: string;
  compressedBytes?: number;
}
function logName(value: string | null | undefined): string | undefined {
  return value?.replace(/[\p{Cc}\p{Zl}\p{Zp}]+/gu, " ").trim() || undefined;
}
function steamAccountLabel(playerId: unknown, steamName: string | null, markdown = false): string | undefined {
  const id = steamIdFromPlayerId(playerId);
  if (!id) return undefined;
  const name = logName(steamName);
  return name ? `${markdown ? escapeMarkdown(name) : name} (${id})` : id;
}
export class VerificationError extends Error {}
const providerAccount = (value: unknown): value is string =>
  typeof value === "string" && /^(?:Steam\|\d{17}|Epic\|[a-f0-9]{32})\|0$/.test(value);

function profileName(value: string | null | undefined, maxLength: number): string | null {
  if (!value?.trim() || [...value].length > maxLength || /[\p{Cc}\p{Zl}\p{Zp}]/u.test(value)) return null;
  return value;
}

class RelayError extends Error {
  constructor(readonly status: number) {
    super("Private stats relay is unavailable.");
  }
}

function relayOrigin(value?: string): string | undefined {
  if (!value) return;
  try {
    const url = new URL(value);
    const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
    if (
      (url.protocol === "https:" || (loopback && url.protocol === "http:")) &&
      !url.username &&
      !url.password &&
      url.href === url.origin + "/"
    )
      return url.origin;
  } catch {
    /* Invalid configuration disables sync. */
  }
}

export class RocketStats {
  private readonly pool?: Pool;
  private readonly origin?: string;
  private readonly key?: string;
  private timer?: NodeJS.Timeout;
  private running?: Promise<void>;
  private nextWarning = 0;
  private syncDatabaseRetryMs = 0;
  private indexDatabaseRetryMs = 0;
  private stopped = false;
  private legacyUntil = 0;
  private draining = false;
  private indexTimer?: NodeJS.Timeout;
  private indexing?: Promise<void>;
  private readonly learningQueue: string[] = [];
  private nextLearningScan = 0;
  private nextLearningBatch = 0;
  private nextAnalyticsWarning = 0;
  private walkthroughActiveUntil = 0;
  private nextSeriesPublish = 0;
  private readonly pendingSeriesOpens = new Map<
    string,
    {
      at: Date;
      guild: string;
      match: string;
      post: string;
      teams: [string[], string[]];
    }
  >();
  private readonly pendingSeriesCloses = new Map<
    string,
    {
      guild: string;
      post: string;
      match: string;
      at: Date | null;
    }
  >();
  private readonly confirmedMatches = new Set<string>();

  constructor(
    private readonly configs: ConfigReader,
    settings: Settings = {
      database: process.env.NORM_STATS_DATABASE_URL,
      key: process.env.NORM_RELAY_KEY,
      origin: process.env.NORM_RELAY_URL,
    },
    private readonly guildName?: (guildId: string) => string | undefined
  ) {
    this.origin = relayOrigin(settings.origin);
    this.key = settings.key;
    if (!this.origin || !this.key || this.key.length < 32 || !settings.database) return;
    let database: PlayerStatsDatabase;
    try {
      database = playerStatsDatabase(settings.database);
    } catch (error) {
      console.warn(error instanceof Error ? error.message : "Invalid Rocket League stats database configuration.");
      return;
    }
    this.pool = new Pool({
      connectionString: database.url.href,
      ...(database.tls ? { ssl: { ca: database.tls.ca, rejectUnauthorized: true } } : {}),
      connectionTimeoutMillis: 4000,
      keepAlive: true,
      max: 4,
      statement_timeout: 12000,
    });
    this.pool.on("error", () => this.warn());
  }

  get configured(): boolean {
    return !!this.pool;
  }

  createTrainingInbox(enabled: () => boolean): TrainingInbox {
    return new TrainingInbox(enabled, () => (this.stopped ? undefined : this.pool));
  }

  private warn(): void {
    if (Date.now() < this.nextWarning) return;
    this.nextWarning = Date.now() + 300000;
    console.warn("Rocket League private sync is unavailable. Check the telemetry database and relay configuration.");
  }

  private enabled(guild: string): boolean {
    const result = this.configs.getGuildConfigResult(guild);
    if (result?.error) throw new Error("Guild settings unavailable.");
    return result?.config?.enabled === true && result.config.rocketLeagueStats === true;
  }

  private async transaction<T>(fn: (client: PoolClient) => Promise<T>): Promise<T> {
    if (!this.pool) throw new Error("Private stats are unavailable.");
    const client = await this.pool.connect();
    let discard: Error | undefined;
    try {
      await client.query("BEGIN");
      const value = await fn(client);
      await client.query("COMMIT");
      return value;
    } catch (error) {
      if (isDatabaseDisconnect(error)) {
        discard = new Error("Database connection interrupted.");
      } else {
        try {
          await client.query("ROLLBACK");
        } catch {
          discard = new Error("Database rollback could not be confirmed.");
        }
      }
      // Preserve the original failure. An ambiguous COMMIT must never be blindly retried.
      throw error;
    } finally {
      client.release(discard);
    }
  }

  private async relay(path: string, body: unknown, version = 1): Promise<Record<string, unknown>> {
    const response = await fetch(this.origin + "/v" + version + "/admin/" + path, {
      body: JSON.stringify(body),
      headers: {
        Authorization: "Bearer " + this.key,
        "Content-Type": "application/json",
        "User-Agent": "NormDiscordBot",
      },
      method: "POST",
      redirect: "error",
      signal: AbortSignal.timeout(version === 2 ? 30000 : 8000),
    });
    if (!response.ok || !response.body) {
      await response.body?.cancel();
      throw new RelayError(response.status);
    }
    // A compromised or misconfigured public endpoint must not exhaust the bot process.
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let size = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > (version === 2 ? 3 : 1) * 1024 * 1024) {
        await reader.cancel();
        throw new Error("Private relay response is too large.");
      }
      chunks.push(value);
    }
    const data: unknown = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    if (!object(data)) throw new Error("Unexpected private relay response.");
    return data;
  }

  async authorize(guild: string, user: string, player: string, username?: string): Promise<void> {
    if (!snowflake(guild) || !snowflake(user) || !playerId(player) || !this.enabled(guild) || !this.pool) {
      throw new Error("A verified platform ID and enabled private stats are required.");
    }
    await this.guildTransaction(guild, (client) =>
      this.bindMember(client, guild, user, player, randomUUID(), username)
    );
  }

  async missingDiscordUsernameIds(afterId = "", limit = 50): Promise<string[]> {
    if (!this.pool || !Number.isSafeInteger(limit) || limit < 1) return [];
    const { rows } = await this.pool.query<{ discord_id: string }>(
      `SELECT DISTINCT discord_id FROM norm_stats.members
       WHERE link IS NOT NULL AND discord_username IS NULL AND discord_id > $1 ORDER BY discord_id LIMIT $2`,
      [afterId, Math.min(limit, 100)]
    );
    return rows.map((row) => row.discord_id);
  }

  async updateDiscordUsername(user: string, username: string, onlyMissing = false): Promise<void> {
    const name = profileName(username, 32);
    if (!this.pool || !snowflake(user) || !name) return;
    await this.pool.query(
      `UPDATE norm_stats.members SET discord_username=$2
       WHERE discord_id=$1 AND link IS NOT NULL AND discord_username IS DISTINCT FROM $2
       AND (NOT $3::boolean OR discord_username IS NULL)`,
      [user, name, onlyMissing]
    );
  }

  async steamPlayerIds(afterId = "", limit = 50): Promise<string[]> {
    if (!this.pool || !Number.isSafeInteger(limit) || limit < 1) return [];
    const { rows } = await this.pool.query<{ player_id: string }>(
      `SELECT DISTINCT player_id FROM norm_stats.members
       WHERE link IS NOT NULL AND NOT self_reported AND player_id ~ '^Steam[|][0-9]{17}[|]0$' AND player_id > $1
       ORDER BY player_id LIMIT $2`,
      [afterId, Math.min(limit, 100)]
    );
    return rows.map((row) => row.player_id);
  }

  async updateSteamName(player: string, username: string): Promise<void> {
    const name = profileName(username, 128);
    if (!this.pool || !/^Steam\|\d{17}\|0$/.test(player) || !name) return;
    await this.pool.query(
      `UPDATE norm_stats.members SET steam_name=$2
       WHERE player_id=$1 AND link IS NOT NULL AND NOT self_reported AND steam_name IS DISTINCT FROM $2`,
      [player, name]
    );
  }

  private guildTransaction<T>(guild: string, run: (client: PoolClient) => Promise<T>): Promise<T> {
    return this.transaction(async (client) => {
      // Also serialize ownership changes when the requested account has no membership row yet.
      await client.query("SELECT pg_advisory_xact_lock(hashtextextended($1,0))", [guild]);
      return run(client);
    });
  }

  private async bindMember(
    db: PoolClient,
    guild: string,
    user: string,
    player: string,
    link: string,
    username?: string,
    selfReported = false
  ) {
    if (!this.enabled(guild)) throw new VerificationError("Private Rocket League stats are disabled.");
    const epic = normalizeEpicPlayerId(player);
    if (epic) {
      // Historic manual links can use different capitalization. Their device and relay retain the original spelling.
      const existing = await db.query<{ discord_id: string; player_id: string }>(
        "SELECT discord_id,player_id FROM norm_stats.members WHERE guild_id=$1 AND lower(player_id)=lower($2)",
        [guild, epic]
      );
      if (existing.rows.some((row) => row.discord_id !== user)) {
        throw new VerificationError("This game account is already linked in this server. Ask a Bot Admin for help.");
      }
      player = existing.rows[0]?.player_id ?? player;
    }
    const result = await db.query<{ link: string; player_id: string }>(
      `
      INSERT INTO norm_stats.members AS m(id, guild_id, discord_id, player_id, link, self_reported, discord_username)
      VALUES($1,$2,$3,$4,$5,$6,$7) ON CONFLICT(guild_id, discord_id) DO UPDATE SET
        discord_username=coalesce(EXCLUDED.discord_username,m.discord_username),
        link=coalesce(m.link, EXCLUDED.link), self_reported=m.self_reported AND EXCLUDED.self_reported
      WHERE m.player_id=EXCLUDED.player_id RETURNING link, player_id`,
      [randomUUID(), guild, user, player, link, selfReported, profileName(username, 32)]
    );
    if (!result.rowCount) {
      throw new VerificationError("A different account is already linked. Ask a Bot Admin for help.");
    }
    return result.rows[0];
  }

  async claimEpicAccount(guild: string, user: string, input: string, username?: string) {
    if (!snowflake(guild) || !snowflake(user) || !this.pool || !this.enabled(guild)) {
      throw new VerificationError("Private Rocket League stats are disabled.");
    }
    const player = normalizeEpicPlayerId(input);
    if (!player) throw new VerificationError("Enter the 32-character Epic Account ID from your Epic account settings.");
    return this.guildTransaction(guild, async (client) => {
      const member = await this.bindMember(client, guild, user, player, randomUUID(), username, true);
      if (member.player_id === player) {
        try {
          const result = await this.relay("epic-link", { guild, link: member.link, playerId: player, user }, 2);
          return { player, url: this.validateLink(result.url, "/verify/epic-companion") } as const;
        } catch (error) {
          if (!(error instanceof RelayError) || ![404, 405].includes(error.status)) throw error;
        }
      }
      const code = await this.pairingCode(guild, user, member.link, member.player_id);
      return { code, player: member.player_id } as const;
    });
  }

  private validateLink(value: unknown, path: string): string {
    const prefix = this.origin + path + "#";
    if (
      typeof value !== "string" ||
      !value.startsWith(prefix) ||
      !/^[A-Za-z0-9_-]{43}$/.test(value.slice(prefix.length))
    ) {
      throw new Error("Invalid private verification link.");
    }
    return value;
  }

  async startVerification(guild: string, user: string) {
    if (!snowflake(guild) || !snowflake(user) || !this.enabled(guild) || !this.pool) {
      throw new VerificationError("Private Rocket League stats are disabled.");
    }
    return this.guildTransaction(guild, async (client) => {
      if (!this.enabled(guild)) throw new VerificationError("Private Rocket League stats are disabled.");
      const result = await this.relay("verify", { guild, user }, 2);
      const { id, expires } = result;
      const now = Math.floor(Date.now() / 1000);
      if (
        !uuid(id) ||
        typeof expires !== "number" ||
        !Number.isSafeInteger(expires) ||
        expires <= now ||
        expires > now + 1200
      ) {
        throw new Error("Invalid verification response.");
      }
      const url = this.validateLink(result.url, "/verify/" + id);
      const finishUrl = this.validateLink(result.finishUrl, "/verify/finish");
      await client.query("DELETE FROM norm_stats.verifications WHERE expires_at <= now()");
      await client.query(
        `
        INSERT INTO norm_stats.verifications(guild_id,discord_id,request_id,expires_at)
        VALUES($1,$2,$3,least(to_timestamp($4),now()+interval '15 minutes'))
        ON CONFLICT(guild_id,discord_id) DO UPDATE SET request_id=excluded.request_id,expires_at=excluded.expires_at`,
        [guild, user, id, expires]
      );
      return { finishUrl, id, url };
    });
  }

  async finishVerification(guild: string, user: string, id: string, username?: string) {
    if (!uuid(id) || !this.pool || !this.enabled(guild)) {
      throw new VerificationError("Private Rocket League stats are disabled or the request has expired.");
    }
    return this.guildTransaction(guild, async (client) => {
      const pending = await client.query(
        `
        SELECT 1 FROM norm_stats.verifications WHERE guild_id=$1 AND discord_id=$2
        AND request_id=$3 AND expires_at>now() FOR UPDATE`,
        [guild, user, id]
      );
      if (!pending.rowCount) throw new VerificationError("This request has expired. Start again with /rl verify.");
      const proof = await this.relay("verify/status", { guild, id, user }, 2);
      if (proof.status === "pending") return { status: "pending" } as const;
      if (proof.status !== "verified" || !providerAccount(proof.playerId)) throw new Error("Invalid identity proof.");
      const verified = proof.playerId;
      // The provider status becomes verified only after the same browser explicitly approves this
      // Discord/game account pair with the second, independently delivered Discord link.
      if (!this.enabled(guild)) throw new VerificationError("Private Rocket League stats are disabled.");
      let link: string;
      try {
        link = (await this.bindMember(client, guild, user, verified, id, username)).link;
      } catch (error) {
        if (object(error) && error.code === "23505") {
          throw new VerificationError("This game account is already linked in this server. Ask a Bot Admin for help.");
        }
        throw error;
      }
      const result = await this.relay("verify/confirm", { guild, id, link, playerId: verified, user }, 2);
      const url = this.validateLink(result.url, "/verify/companion");
      return { player: verified, status: "confirmed", url } as const;
    });
  }

  async recordSeriesRoster(guild: string, post: string, teams: [string[], string[]], openedAt: Date, match: string) {
    if (!this.pool || !this.enabled(guild)) return;
    const key = guild + ":" + match;
    this.confirmedMatches.add(key);
    if (!this.pendingSeriesOpens.has(key))
      this.pendingSeriesOpens.set(key, { at: openedAt, guild, match, post, teams });
    await this.flushSeriesOpen(key);
    this.wake();
  }

  private async flushSeriesOpen(key: string) {
    const pending = this.pendingSeriesOpens.get(key);
    if (!pending) return;
    const { at, guild, match, post, teams } = pending;
    if (this.enabled(guild))
      await this.guildTransaction(guild, (client) => openGameplay(client, guild, post, match, teams, at));
    if (pending === this.pendingSeriesOpens.get(key)) this.pendingSeriesOpens.delete(key);
    this.nextSeriesPublish = 0;
  }

  async closeSeriesRoster(guild: string, post: string, match: string, at: Date | null = new Date()) {
    if (!this.pool) return;
    const key = guild + ":" + match;
    this.confirmedMatches.delete(key);
    if (!this.pendingSeriesCloses.has(key)) this.pendingSeriesCloses.set(key, { at, guild, match, post });
    await this.flushSeriesClose(key);
    this.wake();
  }

  private async flushSeriesClose(key: string) {
    const pending = this.pendingSeriesCloses.get(key);
    if (!pending) return;
    await this.flushSeriesOpen(key);
    await this.guildTransaction(pending.guild, async (client) => {
      await closeReviewSeries(client, pending.guild, pending.post);
      await closeGameplay(client, pending.guild, pending.match, pending.at);
    });
    if (pending === this.pendingSeriesCloses.get(key)) this.pendingSeriesCloses.delete(key);
    this.nextSeriesPublish = 0;
  }

  async linkSeriesGame(guild: string, user: string, game: number, recording: string | null, post: string | null) {
    if (!this.pool || !this.enabled(guild))
      throw new VerificationError("Rocket League stats are disabled for this server.");
    return tagReviewGame(this.pool, guild, user, game, recording, post);
  }

  async pair(guild: string, user: string, username?: string): Promise<string> {
    if (!this.enabled(guild) || !this.pool) throw new Error("Private stats are disabled.");
    // Serializes one-time code issuance against unlink/disable on the same member.
    return this.transaction(async (client) => {
      const { rows } = await client.query(
        "SELECT link, player_id FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2 FOR UPDATE",
        [guild, user]
      );
      if (!rows[0]?.link) throw new Error("Ask a Bot Admin to verify your Rocket League account.");
      const name = profileName(username, 32);
      if (name) {
        await client.query(
          `UPDATE norm_stats.members SET discord_username=$3
           WHERE guild_id=$1 AND discord_id=$2 AND discord_username IS DISTINCT FROM $3`,
          [guild, user, name]
        );
      }
      return this.pairingCode(guild, user, rows[0].link, rows[0].player_id);
    });
  }

  private async pairingCode(guild: string, user: string, link: string, player: string) {
    const data = await this.relay("enroll", { guild, link, playerId: player, user });
    if (typeof data.code !== "string" || !/^[A-Za-z0-9_-]{43}$/.test(data.code)) throw new Error("Invalid code.");
    return this.origin + " " + data.code;
  }

  private async retire(guild: string, user?: string): Promise<void> {
    if (!this.pool) throw new Error("Private stats are unavailable.");
    await this.guildTransaction(guild, async (client) => {
      await client.query(
        `
        WITH retired AS (DELETE FROM norm_stats.verifications WHERE guild_id=$1
          AND ($2::text IS NULL OR discord_id=$2) RETURNING request_id)
        INSERT INTO norm_stats.revocations SELECT request_id FROM retired ON CONFLICT DO NOTHING`,
        [guild, user ?? null]
      );
      const members = await client.query(
        "SELECT id, link FROM norm_stats.members WHERE guild_id=$1 AND ($2::text IS NULL OR discord_id=$2) FOR UPDATE",
        [guild, user ?? null]
      );
      const links = members.rows.map((r) => r.link).filter(Boolean);
      await client.query("INSERT INTO norm_stats.revocations SELECT unnest($1::uuid[]) ON CONFLICT DO NOTHING", [
        links,
      ]);
      const ids = members.rows.map((r) => r.id);
      // Retiring one identity immediately closes its full-roster grants; the individual data cascades at unlink.
      await client.query(
        `UPDATE norm_stats.gameplay_series SET closed_at=greatest(opened_at,now()),published_at=NULL
        WHERE guild_id=$1 AND closed_at IS NULL AND ($2::text IS NULL OR $2=ANY(expected))`,
        [guild, user ?? null]
      );
      if (user) {
        await client.query(
          `UPDATE norm_stats.gameplay_series SET expected=array_replace(expected,$2,NULL)
          WHERE guild_id=$1 AND $2=ANY(expected)`,
          [guild, user]
        );
        await client.query("DELETE FROM norm_stats.members WHERE id=ANY($1::uuid[])", [ids]);
      } else await client.query("UPDATE norm_stats.members SET link=NULL WHERE id=ANY($1::uuid[])", [ids]);
      await client.query(
        `INSERT INTO norm_stats.analytics_invalidations AS old(guild_id,revision,close_sessions) VALUES($1,$2,$3)
         ON CONFLICT(guild_id) DO UPDATE SET revision=excluded.revision,
           close_sessions=old.close_sessions OR excluded.close_sessions`,
        [guild, randomUUID(), !user]
      );
    });
    this.wake();
  }

  unlink(guild: string, user: string): Promise<void> {
    return this.retire(guild, user);
  }
  disableGuild(guild: string): Promise<void> {
    return this.retire(guild);
  }

  async playstyle(guild: string, user: string) {
    if (!this.enabled(guild) || !this.pool) throw new Error("Rocket League stats are disabled.");
    return readRocketPlaystyle(this.pool, guild, user);
  }

  async coaching(guild: string, user: string, selection: CoachingSelection) {
    if (!this.enabled(guild) || !this.pool) throw new Error("Rocket League stats are disabled.");
    const summary = await this.transaction(async (client) => {
      await client.query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY");
      return readCoachingMatch(client, guild, user, selection);
    });
    if (!this.enabled(guild)) throw new Error("Rocket League stats are disabled.");
    return summary;
  }

  async recentSeries(guild: string, members: readonly string[], post?: string) {
    if (!this.enabled(guild) || !this.pool) throw new Error("Rocket League stats are disabled.");
    return this.transaction(async (client) => {
      await client.query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY");
      const [series] = await readSeriesGameplay(client, guild, new Date().toISOString(), { members, post });
      if (!series) return null;
      const team = (slot: number) => (slot < series.teamSize ? "blue" : "orange");
      return {
        closedAt: series.closed,
        games: series.games.map((game, index) => ({
          finishObserved: game.complete,
          liveFeed: game.live,
          observedScore: game.scores,
          players: game.players,
          recordedGame: index + 1,
          savedReplay: game.replay,
          startedAt: game.started,
          teamStats: game.teams,
        })),
        openedAt: series.opened,
        playersPerTeam: series.teamSize,
        recordedGames: series.recordedGameCount,
        roster: series.roster.map((p) => ({
          member: `<@${p.id}>`,
          slot: p.slot,
          team: team(p.slot),
          username: p.username,
        })),
        seriesPostId: series.id,
      };
    });
  }

  async openAnalytics(guild: string, user: string): Promise<string> {
    if (!snowflake(guild) || !snowflake(user) || !this.enabled(guild) || !this.pool)
      throw new VerificationError("Rocket League analytics are disabled for this server.");
    let result;
    try {
      result = await this.relay("analytics/open", { guild, user }, 2);
    } catch (error) {
      if (error instanceof RelayError && error.status === 404)
        throw new VerificationError("The configured relay does not have the analytics website installed.");
      throw error;
    }
    const prefix = this.origin + "/analytics#";
    if (
      typeof result.url !== "string" ||
      !result.url.startsWith(prefix) ||
      !/^[A-Za-z0-9_-]{43}$/.test(result.url.slice(prefix.length))
    ) {
      throw new Error("Invalid analytics link");
    }
    this.wake();
    return result.url;
  }

  private async invalidateAnalytics(): Promise<void> {
    if (!this.pool) return;
    const { rows } = await this.pool.query(
      "SELECT guild_id,revision,close_sessions FROM norm_stats.analytics_invalidations LIMIT 32"
    );
    for (const row of rows) {
      try {
        await this.relay("analytics/clear", { dataOnly: !row.close_sessions, guild: row.guild_id }, 2);
      } catch (error) {
        if (!(error instanceof RelayError && error.status === 404)) throw error;
      }
      await this.pool.query("DELETE FROM norm_stats.analytics_invalidations WHERE guild_id=$1 AND revision=$2", [
        row.guild_id,
        row.revision,
      ]);
    }
  }

  private async answerAnalytics(job: unknown) {
    if (!this.pool || !object(job) || !snowflake(job.guild) || !uuid(job.request)) return;
    const { guild, request } = job;
    let pages: ReturnType<typeof analyticsPages> = [];
    try {
      if (this.enabled(guild)) {
        const snapshot = await buildRocketAnalytics(this.pool, guild, this.guildName?.(guild));
        pages = analyticsPages(snapshot);
      }
    } catch {
      this.warnAnalytics();
    }
    if (!pages.length || pages.length > 128 || !this.enabled(guild)) {
      await this.relay("analytics/result", { guild, request, snapshot: null }, 2);
      return;
    }
    for (const [part, snapshot] of pages.entries()) {
      const receipt = await this.relay("analytics/result", { guild, part, parts: pages.length, request, snapshot }, 2);
      if (receipt.accepted === false) break;
    }
  }

  private warnAnalytics() {
    if (Date.now() < this.nextAnalyticsWarning) return;
    this.nextAnalyticsWarning = Date.now() + 300000;
    console.warn("Rocket League analytics could not refresh. Check the analytics migration and relay connection.");
  }

  private async answerWalkthrough(job: unknown) {
    if (!this.pool || !object(job) || !snowflake(job.guild) || !uuid(job.request) || typeof job.item !== "string") {
      return;
    }
    const { guild, request, item } = job;
    const result = (values: Record<string, unknown>) =>
      this.relay("walkthrough/result", { guild, request, ...values }, 2);
    let packed: Buffer;
    try {
      if (!this.enabled(guild)) {
        await result({ status: "missing" });
        return;
      }
      const training = parseTrainingRequest(item);
      const report = training ? await trainingPatterns(this.pool, training.size, training.source, training.sample)
        : item.startsWith("catalog/") ? await buildWalkthroughPage(this.pool, guild, item.slice(8) || null)
          : await buildWalkthroughMatch(this.pool, guild, item.slice(5));
      if (!report || !this.enabled(guild)) {
        await result({ status: "missing" });
        return;
      }
      packed = await gzipWalkthrough(JSON.stringify(report));
    } catch {
      this.warnAnalytics();
      await result({ status: "failed" });
      return;
    }
    const partBytes = 384 * 1024;
    const parts = Math.ceil(packed.length / partBytes);
    if (parts > 48) {
      await result({ status: "failed" });
      return;
    }
    for (let part = 0; part < parts; part++) {
      const data = packed.subarray(part * partBytes, (part + 1) * partBytes).toString("base64");
      if (!(await result({ data, part, parts })).accepted) break;
    }
  }

  async stats(guild: string, user: string, playerLabel?: string): Promise<string> {
    if (!this.enabled(guild) || !this.pool) throw new Error("Private stats are disabled.");
    const result = await this.pool.query(
      `
      WITH members AS (SELECT id,player_id,steam_name FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2),
      ${scoreboardCtes("now()")}
      SELECT count(*) AS captures, count(*) FILTER (WHERE finished) AS finished,
        count(*) FILTER (WHERE source='replay') AS replay_games,
        sum(goals) AS goals,sum(shots) AS shots,sum(assists) AS assists,sum(saves) AS saves,
        sum(score) AS score,sum(touches) AS touches,sum(demos) AS demos,
        (SELECT player_id FROM members) AS player_id,(SELECT steam_name FROM members) AS steam_name
      FROM game_scores WHERE sample_at <= now()`,
      [guild, user]
    );
    const r = result.rows[0];
    const steamAccount = steamAccountLabel(r.player_id, r.steam_name, true);
    const steamLine = steamAccount ? ["Steam: " + steamAccount] : [];
    if (!Number(r.captures)) {
      const message = `No Rocket League stats have synced for ${playerLabel ?? "you"} in this server yet.`;
      return [message, ...steamLine].join("\n");
    }
    return [
      playerLabel ? `Recorded Rocket League stats for ${playerLabel}` : "Your recorded Rocket League stats",
      ...steamLine,
      r.captures + " recordings · " + r.finished + " with a recorded finish",
      (r.goals ?? "unreported") +
        " goals · " +
        (r.shots ?? "unreported") +
        " shots · " +
        (r.assists ?? "unreported") +
        " assists · " +
        (r.saves ?? "unreported") +
        " saves",
      [
        r.score != null && r.score + " score points",
        r.touches != null && r.touches + " touches",
        r.demos != null && r.demos + " demos",
      ]
        .filter(Boolean)
        .join(" · "),
      Number(r.replay_games) && `Saved replays supplied the scoreboard for ${r.replay_games} of these games.`,
    ]
      .filter(Boolean)
      .join("\n");
  }

  // Each batch is acknowledged only after committing. The primary key makes replay safe after interruption.
  async syncOnce(): Promise<number> {
    if (!this.pool) return 0;
    const grants = await this.pool.query(`
      SELECT guild_id FROM norm_stats.members WHERE link IS NOT NULL
      UNION SELECT guild_id FROM norm_stats.verifications WHERE expires_at>now()`);
    for (const { guild_id } of grants.rows) if (!this.enabled(guild_id)) await this.disableGuild(guild_id);
    const retired = await this.pool.query("SELECT link FROM norm_stats.revocations LIMIT 64");
    for (const { link } of retired.rows) {
      await this.relay("revoke", { link });
      await this.pool.query("DELETE FROM norm_stats.revocations WHERE link=$1", [link]);
    }
    const imports: SyncImport[] = [];
    try {
      // If a manual report succeeded during a stats-DB outage, commit its original timestamp before draining data.
      for (const key of this.pendingSeriesCloses.keys()) await this.flushSeriesClose(key);
      for (const key of this.pendingSeriesOpens.keys()) await this.flushSeriesOpen(key);
      if (Date.now() >= this.nextSeriesPublish) {
        this.nextSeriesPublish = Date.now() + 30_000;
        await publishGameplayScopes(
          this.pool,
          (guild, match) => {
            const key = guild + ":" + match;
            if (this.pendingSeriesCloses.has(key)) return undefined;
            const result = this.configs.getGuildConfigResult(guild);
            if (result?.error) throw new Error("Guild settings unavailable.");
            if (
              !result?.config?.enabled ||
              !result.config.rocketLeagueStats ||
              !result.config.matchMessageIds?.[match]
            ) {
              this.confirmedMatches.delete(key);
              return false;
            }
            return this.confirmedMatches.has(key) ? true : undefined;
          },
          (scope) => this.relay("series/scope", scope, 2)
        ).catch(() => this.warn());
      }
      await this.invalidateAnalytics().catch(() => this.warnAnalytics());
      return await this.pullTelemetry(imports);
    } finally {
      // An acknowledgement or a later batch can fail after earlier transactions have committed.
      this.logSync(imports);
    }
  }

  private async publishDeviceProfiles(requests: unknown): Promise<void> {
    if (!this.pool || !Array.isArray(requests) || !requests.length || requests.length > 16 || !requests.every(uuid))
      return;
    const { rows } = await this.pool.query<{
      link: string;
      guild: string;
      user: string;
      playerId: string;
      discordUsername: string | null;
      platformUsername: string | null;
    }>(
      `SELECT link,guild_id AS guild,discord_id AS "user",player_id AS "playerId",
       discord_username AS "discordUsername",
       CASE WHEN NOT self_reported AND player_id LIKE 'Steam|%' THEN steam_name END AS "platformUsername"
       FROM norm_stats.members WHERE link=ANY($1::uuid[])`,
      [requests]
    );
    const profiles = rows
      .filter((row) => this.enabled(row.guild))
      .map((row) => ({
        ...row,
        discordUsername: profileName(row.discordUsername, 32),
        platformUsername: profileName(row.platformUsername, 128),
      }));
    if (profiles.length) await this.relay("device/profiles", { profiles }, 2);
  }

  private async importCompanionVersions(reports: unknown): Promise<void> {
    if (
      !this.pool ||
      !Array.isArray(reports) ||
      !reports.length ||
      reports.length > 64 ||
      !reports.every(
        (row) =>
          object(row) &&
          uuid(row.link) &&
          snowflake(row.guild) &&
          typeof row.version === "string" &&
          /^(?:0|[1-9]\d{0,4})(?:\.(?:0|[1-9]\d{0,4})){2}$/.test(row.version) &&
          typeof row.at === "number" &&
          Number.isSafeInteger(row.at) &&
          row.at > 0 &&
          row.at <= Date.now() + 300_000
      )
    )
      return;
    const versions = reports.filter((row) => this.enabled(row.guild));
    if (versions.length) {
      await this.pool.query(
        `UPDATE norm_stats.members m SET companion_version=r.version,
          companion_version_reported_at=to_timestamp(r.at/1000.0)
        FROM jsonb_to_recordset($1::jsonb) AS r(link uuid,guild text,version text,at bigint)
        WHERE m.link=r.link AND m.guild_id=r.guild AND
          (m.companion_version_reported_at IS NULL OR m.companion_version_reported_at<=to_timestamp(r.at/1000.0))`,
        [JSON.stringify(versions)]
      );
    }
    await this.relay("device/versions/ack", { versions: reports }, 2);
  }

  private async importCompanionSettings(reports: unknown): Promise<void> {
    if (
      !this.pool ||
      !Array.isArray(reports) ||
      !reports.length ||
      reports.length > 32 ||
      !reports.every(
        (row) =>
          object(row) &&
          uuid(row.link) &&
          snowflake(row.guild) &&
          validCompanionSettings(row.settings) &&
          typeof row.launch === "number" &&
          Number.isSafeInteger(row.launch) &&
          row.launch > 0 &&
          typeof row.at === "number" &&
          Number.isSafeInteger(row.at) &&
          row.at > 0 &&
          row.launch <= row.at + 300_000 &&
          row.at <= Date.now() + 300_000
      )
    )
      return;
    const snapshots = reports.filter((row) => this.enabled(row.guild));
    if (snapshots.length) {
      await this.pool.query(
        `UPDATE norm_stats.members m SET companion_settings=r.settings,
          companion_settings_reported_at=to_timestamp(r.at/1000.0),
          companion_settings_launch_at=to_timestamp(r.launch/1000.0)
        FROM jsonb_to_recordset($1::jsonb) AS r(link uuid,guild text,settings jsonb,launch bigint,at bigint)
        WHERE m.link=r.link AND m.guild_id=r.guild AND
          (m.companion_settings_launch_at IS NULL OR m.companion_settings_launch_at<to_timestamp(r.launch/1000.0))`,
        [JSON.stringify(snapshots)]
      );
    }
    await this.relay(
      "device/settings/ack",
      { snapshots: reports.map(({ link, guild, launch, at }) => ({ at, guild, launch, link })) },
      2
    );
  }

  private async pullTelemetry(imports: SyncImport[]): Promise<number> {
    this.draining = false;
    if (Date.now() < this.legacyUntil) return this.pullLegacy(imports);
    let page;
    try {
      page = await this.relay(
        "pull",
        {
          analytics: true,
          anonymousSeries: true,
          companionSettings: true,
          companionVersions: true,
          deviceProfiles: true,
          playerContext: true,
          replayBoost: true,
          replayCoaching: true,
          replayContextScoreboards: true,
          replayMechanics: true,
          replayPositions: true,
          replaySummaries: true,
          seriesGameplay: true,
          walkthrough: true,
          walkthroughPlayers: true,
        },
        2
      );
    } catch (error) {
      if (!(error instanceof RelayError) || ![401, 404, 405].includes(error.status)) throw error;
      // A running v1 Docker relay may be upgraded independently of the bot.
      const count = await this.pullLegacy(imports);
      this.legacyUntil = Date.now() + 600000;
      return count;
    }
    if (!Array.isArray(page.items) || page.items.length > 8) throw new Error("Invalid batch page.");
    const receipts = [];
    for (const item of page.items) {
      if (!object(item) || !uuid(item.id) || !uuid(item.link)) throw new Error("Invalid batch identifier.");
      const format = item.format;
      const status =
        format === 7 || format === 8 || format === 9 || format === 10 || format === 11
          ? await this.importGameplayBatch(item.link, item.id, item.body, imports, format)
          : await this.importBatch(item.link, item.id, item.body, imports);
      if (status !== "pending") receipts.push({ id: item.id, link: item.link, status });
    }
    if (receipts.length) await this.relay("ack", { items: receipts }, 2);
    this.draining = page.more === true && receipts.length > 0;
    const legacy = page.legacy === true ? await this.pullLegacy(imports) : 0;
    if (page.analytics) await this.answerAnalytics(page.analytics).catch(() => this.warnAnalytics());
    if (page.walkthrough) await this.answerWalkthrough(page.walkthrough).catch(() => this.warnAnalytics());
    if (page.analytics || page.walkthrough) this.walkthroughActiveUntil = Date.now() + 120_000;
    if (page.profileRequests) await this.publishDeviceProfiles(page.profileRequests).catch(() => this.warn());
    if (page.companionVersions) await this.importCompanionVersions(page.companionVersions).catch(() => this.warn());
    if (page.companionSettings) await this.importCompanionSettings(page.companionSettings).catch(() => this.warn());
    return receipts.length + legacy;
  }

  private async pairedWalkthroughPlayers(guild: string, candidates: string[]) {
    const links = [...new Set(candidates)];
    const paired: { link: string; since: number }[] = [];
    for (let offset = 0; offset < links.length; offset += 128) {
      const page = links.slice(offset, offset + 128);
      const result = await this.relay("device/paired", { guild, links: page }, 2);
      if (!Array.isArray(result.paired) || result.paired.length > page.length) {
        throw new Error("Invalid pairing response.");
      }
      for (const entry of result.paired) {
        if (
          !object(entry) ||
          !uuid(entry.link) ||
          !page.includes(entry.link) ||
          typeof entry.since !== "number" ||
          !Number.isSafeInteger(entry.since) ||
          entry.since <= 0
        ) {
          throw new Error("Invalid paired player.");
        }
        paired.push({ link: entry.link, since: entry.since });
      }
    }
    return paired;
  }

  private async importGameplayBatch(
    link: string,
    id: string,
    encoded: unknown,
    imports: SyncImport[],
    format: 7 | 8 | 9 | 10 | 11
  ): Promise<"rejected" | "committed" | "pending"> {
    let batch;
    try {
      batch =
        format === 7 || format === 8
          ? await inspectSeriesBatch(encoded, format)
          : await inspectPlayerContext(encoded, format);
    } catch {
      return "rejected";
    }
    const result = await this.transaction(async (client) => {
      const { rows } = await client.query(
        "SELECT id,guild_id,discord_id,discord_username FROM norm_stats.members WHERE link=$1 FOR SHARE",
        [link]
      );
      if (!rows.length || !this.enabled(rows[0].guild_id)) return "rejected" as const;
      const member = rows[0];
      const count =
        "rows" in batch
          ? await storePlayerContext(client, member.id, id, batch, (links) =>
              this.pairedWalkthroughPlayers(member.guild_id, links)
            )
          : await storeSeriesBatch(client, member.guild_id, member.id, id, batch, (match) =>
              this.confirmedMatches.has(member.guild_id + ":" + match)
            );
      if (count === null) return "pending" as const;
      if (count < 0) return "rejected" as const;
      if (!count) return "committed" as const;
      return {
        compressedBytes: batch.compressedBytes,
        discordId: member.discord_id,
        discordUsername: member.discord_username,
        guildId: member.guild_id,
      };
    });
    if (typeof result === "string") return result;
    imports.push(result);
    return "committed";
  }

  private async importBatch(
    link: string,
    id: string,
    encoded: unknown,
    imports: SyncImport[] = []
  ): Promise<"committed" | "rejected"> {
    let batch;
    try {
      batch = await inspectTelemetryBatch(encoded);
    } catch {
      return "rejected";
    }
    const result = await this.transaction(async (client) => {
      const { rows } = await client.query(
        `SELECT id,guild_id,discord_id,discord_username,player_id,steam_name
         FROM norm_stats.members WHERE link=$1 FOR SHARE`,
        [link]
      );
      if (!rows.length || !this.enabled(rows[0].guild_id)) return "rejected";
      const owner = rows[0].id;
      const inserted = await client.query(
        `
        INSERT INTO norm_stats.telemetry_batches(member_id,id,gzip,source_hash,record_count,replay_only)
        VALUES ($1,$2,$3,$4,$5,$6)
        ON CONFLICT DO NOTHING`,
        [owner, id, batch.archive, batch.hash, batch.count, batch.captures.length === 0]
      );
      if (!inserted.rowCount) {
        const same = await client.query(
          "SELECT 1 FROM norm_stats.telemetry_batches WHERE member_id=$1 AND id=$2 AND source_hash=$3",
          [owner, id, batch.hash]
        );
        return same.rowCount ? "committed" : "rejected";
      }
      // One upsert per capture, even for 36,000 frames. Capture parts may arrive in any order.
      await client.query(
        `
        INSERT INTO norm_stats.capture_summaries AS old(member_id,capture,game_key,seq,sample_at,scoreboard,
          finished,finished_at)
        SELECT $1,capture,game_key,seq,sample_at,scoreboard,finished,finished_at FROM jsonb_to_recordset($2::jsonb)
        AS v(capture uuid,game_key uuid,seq integer,sample_at timestamptz,scoreboard jsonb,finished boolean,
          finished_at timestamptz)
        ON CONFLICT(member_id,capture) DO UPDATE SET
          game_key=coalesce(old.game_key,excluded.game_key), finished=old.finished OR excluded.finished,
          finished_at=least(old.finished_at,excluded.finished_at),
          sample_at=CASE WHEN excluded.seq>old.seq THEN excluded.sample_at ELSE old.sample_at END,
          scoreboard=CASE WHEN excluded.seq>old.seq THEN excluded.scoreboard ELSE old.scoreboard END,
          seq=greatest(old.seq,excluded.seq)`,
        [owner, JSON.stringify(batch.captures)]
      );
      if (batch.replays.length) {
        await client.query(
          `
          INSERT INTO norm_stats.replay_summaries AS old(member_id,capture,game_key,started_at,scoreboard,context)
          SELECT $1,capture,game_key,started_at,scoreboard,context FROM jsonb_to_recordset($2::jsonb)
          AS v(capture uuid,game_key uuid,started_at timestamptz,scoreboard jsonb,context jsonb)
          ON CONFLICT(member_id,capture) DO UPDATE SET
            game_key=coalesce(old.game_key,excluded.game_key),
            scoreboard=old.scoreboard || excluded.scoreboard,
            context=CASE WHEN excluded.context ? 'mechanics' THEN
              jsonb_set(old.context || excluded.context,'{mechanics}',
                coalesce(old.context->'mechanics','{}'::jsonb) || (excluded.context->'mechanics'))
              ELSE old.context || excluded.context END`,
          [owner, JSON.stringify(batch.replays)]
        );
      }
      return {
        compressedBytes: batch.compressedBytes,
        discordId: rows[0].discord_id,
        discordUsername: rows[0].discord_username,
        guildId: rows[0].guild_id,
        steamAccount: steamAccountLabel(rows[0].player_id, rows[0].steam_name),
      };
    });
    if (typeof result === "string") return result;
    imports.push(result);
    return "committed";
  }

  private async pullLegacy(imports: SyncImport[]): Promise<number> {
    const { items } = await this.relay("pull", {});
    if (!Array.isArray(items) || items.length > 200) throw new Error("Invalid relay batch.");
    if (!items.length) return 0;
    const { ids, inserted } = await this.transaction(async (client) => {
      const processed: number[] = [];
      const inserted: SyncImport[] = [];
      const enabled = new Map<string, boolean>();
      for (const item of items) {
        if (!object(item) || typeof item.id !== "number" || !Number.isSafeInteger(item.id) || item.id <= 0) {
          throw new Error("Invalid relay record identifier.");
        }
        processed.push(item.id);
        if (!uuid(item.link) || !validEntry(item)) continue;
        const { rows } = await client.query(
          `SELECT id,guild_id,discord_id,discord_username,player_id,steam_name
           FROM norm_stats.members WHERE link=$1 FOR SHARE`,
          [item.link]
        );
        if (!rows.length) continue;
        const guild = String(rows[0].guild_id);
        if (!enabled.has(guild)) enabled.set(guild, this.enabled(guild));
        if (enabled.get(guild)) {
          const result = await client.query(
            "INSERT INTO norm_stats.records(member_id,capture,seq,payload) VALUES($1,$2,$3,$4) ON CONFLICT DO NOTHING",
            [rows[0].id, item.capture, item.seq, item.record]
          );
          if (result.rowCount) {
            inserted.push({
              discordId: rows[0].discord_id,
              discordUsername: rows[0].discord_username,
              guildId: guild,
              steamAccount: steamAccountLabel(rows[0].player_id, rows[0].steam_name),
            });
          }
        }
      }
      return { ids: processed, inserted };
    });
    imports.push(...inserted);
    await this.relay("ack", { ids });
    if (ids.length === 200) this.draining = true;
    return ids.length;
  }

  private logSync(imports: SyncImport[]): void {
    if (!imports.length) return;
    type Totals = {
      batches: number;
      compressedBytes: number;
      username: string | null;
      steamAccount?: string;
    };
    const guilds = new Map<string, Map<string, Totals>>();
    for (const item of imports) {
      const players = guilds.get(item.guildId) ?? new Map<string, Totals>();
      guilds.set(item.guildId, players);
      const totals = players.get(item.discordId) ?? { batches: 0, compressedBytes: 0, username: null };
      totals.username = item.discordUsername ?? totals.username;
      totals.steamAccount = item.steamAccount ?? totals.steamAccount;
      if (item.compressedBytes !== undefined) {
        totals.batches++;
        totals.compressedBytes += item.compressedBytes;
      }
      players.set(item.discordId, totals);
    }
    const timestamp = logTimestamp();
    for (const [guildId, players] of guilds) {
      const name = logName(this.guildName?.(guildId)) || "Unknown server";
      const lines = [`${name} (${guildId}) (${timestamp}) | Data Sync |`];
      for (const [discordId, { batches, compressedBytes, username, steamAccount }] of players) {
        const user = logName(username);
        const fields = [user ? `${user} (${discordId})` : discordId];
        if (batches) {
          const unit = batches === 1 ? "batch" : "batches";
          fields.push(`${batches} ${unit} (${compressedBytes} compressed bytes)`);
        }
        if (steamAccount) fields.push(`Steam: ${steamAccount}`);
        lines.push(fields.join(" | "));
      }
      console.info(lines.join("\n"));
    }
  }

  private wake(): void {
    if (!this.timer || this.stopped || this.running) return;
    clearTimeout(this.timer);
    this.schedule(0);
  }

  private schedule(delay: number): void {
    this.timer = setTimeout(() => {
      let next = 60000;
      this.running = this.syncOnce()
        .then(() => {
          this.syncDatabaseRetryMs = 0;
          if (this.draining) next = 250;
          else if (Date.now() < this.walkthroughActiveUntil) next = 5000;
        })
        .catch((error) => {
          this.warn();
          this.syncDatabaseRetryMs = isDatabaseDisconnect(error) ? nextDatabaseRetry(this.syncDatabaseRetryMs) : 0;
          next = this.syncDatabaseRetryMs || 60000;
        })
        .finally(() => {
          this.running = undefined;
          if (!this.stopped) this.schedule(next);
        });
    }, delay).unref();
  }

  start(): void {
    if (this.configured && !this.stopped && !this.timer) this.schedule(0);
    if (this.pool && !this.stopped && !this.indexTimer) this.scheduleIndex(0);
  }
  private async learnHistory() {
    if (!this.pool || this.stopped) return false;
    if (!this.learningQueue.length && Date.now() >= this.nextLearningScan) {
      this.nextLearningScan = Date.now() + 60000;
      const { rows } = await this.pool.query<{ guild_id: string }>(
        "SELECT DISTINCT guild_id FROM norm_stats.members WHERE link IS NOT NULL"
      );
      for (const row of rows) if (snowflake(row.guild_id)) this.learningQueue.push(row.guild_id);
    }
    const guild = this.learningQueue.shift();
    if (guild && this.enabled(guild) && (await indexWalkthroughHistory(this.pool, guild))) {
      this.learningQueue.push(guild);
    }
    return this.learningQueue.length > 0;
  }
  private scheduleIndex(delay: number) {
    this.indexTimer = setTimeout(() => {
      let next = 60000;
      this.indexing = indexAnalyticsPage(this.pool!)
        .then(async (more) => {
          this.indexDatabaseRetryMs = 0;
          // Give historical analysis a turn even during a sustained upload
          // backlog, while reserving most of the indexer for incoming data.
          if (more) next = 250;
          if (!more || Date.now() >= this.nextLearningBatch) {
            this.nextLearningBatch = Date.now() + 5000;
            if ((await this.learnHistory()) && !more) next = 500;
          }
        })
        .catch((error) => {
          this.warnAnalytics();
          this.indexDatabaseRetryMs = isDatabaseDisconnect(error) ? nextDatabaseRetry(this.indexDatabaseRetryMs) : 0;
          next = this.indexDatabaseRetryMs || 60000;
        })
        .finally(() => {
          if (!this.stopped) this.scheduleIndex(next);
        });
    }, delay).unref();
  }
  async dispose(): Promise<void> {
    this.stopped = true;
    clearTimeout(this.timer);
    clearTimeout(this.indexTimer);
    await Promise.all([this.running, this.indexing]);
    await this.pool?.end();
  }
}
