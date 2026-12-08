import { randomBytes } from "crypto";
import { Message, PermissionFlagsBits } from "discord.js";
import { DiscordWorkScheduler } from "./DiscordWorkScheduler";
import { describeOperationalError, isUnknownDiscordMessage } from "./OperationalErrorReporter";
import { GuildConfigStore } from "./GuildConfigStore";
import { resolveSixMansRole } from "./SixMansRole";
import { GuildContext, GuildInstanceConfig } from "./types";

const ROLE_PING_COOLDOWN_MS = 15 * 60 * 1000;

export class QueueRolePing {
  private readonly pendingGuilds = new Set<string>();

  constructor(
    private readonly configStore: GuildConfigStore,
    private readonly scheduler: DiscordWorkScheduler
  ) {}

  // Only call after committing a successful join to a previously empty queue.
  notify(context: GuildContext, joiningUserId: string): void {
    if (!context.config.enableRolePing || this.pendingGuilds.has(context.guildId)) return;

    this.pendingGuilds.add(context.guildId);
    void this.publish(context, joiningUserId)
      .catch((error) => {
        console.warn(`[${context.guildId}] Could not send the 6 Mans queue ping:`, describeOperationalError(error));
      })
      .finally(() => this.pendingGuilds.delete(context.guildId));
  }

  private currentConfig(context: GuildContext): GuildInstanceConfig | null {
    const config = this.configStore.getGuildConfig(context.guildId);
    return config?.enabled && config.enableRolePing && config.queueChannelId === context.channels.queueChannel.id
      ? config
      : null;
  }

  private isCoolingDown(config: GuildInstanceConfig): boolean {
    if (!config.lastRolePingAt) return false;
    const lastPingAt = Date.parse(config.lastRolePingAt);
    return Number.isFinite(lastPingAt) && Date.now() - lastPingAt < ROLE_PING_COOLDOWN_MS;
  }

  private recordPingTime(context: GuildContext): string {
    const lastRolePingAt = new Date(Date.now()).toISOString();
    this.configStore.updateGuildRuntimeFields(context.guildId, { lastRolePingAt });
    context.config.lastRolePingAt = lastRolePingAt;
    return lastRolePingAt;
  }

  private async publish(context: GuildContext, joiningUserId: string): Promise<void> {
    const config = this.currentConfig(context);
    if (!config || this.isCoolingDown(config)) return;

    const channel = context.channels.queueChannel;
    const role = await this.scheduler.enqueue(async () => {
      if (!this.currentConfig(context)) return undefined;
      return await resolveSixMansRole(channel.guild);
    }, {
      label: "queue-role-ping-role",
      priority: "normal",
      rateLimitKey: `guild:${context.guildId}:roles`,
    });
    if (!role) return;

    if (!role.mentionable) {
      const botMember = await this.scheduler.enqueue(async () => await channel.guild.members.fetchMe(), {
        label: "queue-role-ping-permissions",
        priority: "normal",
        rateLimitKey: `guild:${context.guildId}:members`,
      });
      if (!botMember || !channel.permissionsFor(botMember)?.has(PermissionFlagsBits.MentionEveryone)) {
        throw new Error("Make the \"6 Mans\" role mentionable or allow the bot to mention roles in the queue channel.");
      }
    }

    // Keep one nonce across scheduler and Discord REST retries if a send response is lost.
    const nonce = randomBytes(12).toString("hex");
    let reservation: string | undefined;
    const ping = await this.scheduler.enqueue(async () => {
      let latestConfig = this.currentConfig(context);
      if (!latestConfig || (latestConfig.lastRolePingAt !== reservation && this.isCoolingDown(latestConfig))) return;
      if (!(await context.repositories.queue.isPlayerInQueue(joiningUserId))) return;

      // Setup can change while the database read is in flight. Check again immediately before sending.
      latestConfig = this.currentConfig(context);
      if (!latestConfig || (latestConfig.lastRolePingAt !== reservation && this.isCoolingDown(latestConfig))) return;

      // Reserve durably before Discord receives the request, including retries and ambiguous send failures.
      reservation = this.recordPingTime(context);
      return await channel.send({
        allowedMentions: { parse: [], roles: [role.id], users: [] },
        content: `<@&${role.id}> Someone joined the queue!`,
        enforceNonce: true,
        nonce,
      });
    }, {
      label: "queue-role-ping-send",
      priority: "normal",
      rateLimitKey: `channel:${channel.id}:send`,
    });

    if (ping) {
      this.deletePing(context.guildId, ping);
      // Start the full cooldown at completion even if Discord held the request for rate limiting.
      this.recordPingTime(context);
    }
  }

  private deletePing(guildId: string, message: Message): void {
    void this.scheduler.enqueue(async () => {
      try {
        await message.delete();
      } catch (error) {
        if (isUnknownDiscordMessage(error)) return;
        throw error;
      }
    }, {
      label: "queue-role-ping-delete",
      priority: "low",
      rateLimitKey: `message:${message.id}:delete`,
    }).catch((error) => console.warn(`[${guildId}] Could not delete the 6 Mans queue ping:`,
      describeOperationalError(error)));
  }
}
