import { ChatInputCommandInteraction, Guild, PermissionFlagsBits, Role } from "discord.js";
import AsyncMutex from "../utils/AsyncMutex";
import { createScheduledCommandResponder } from "./createScheduledCommandResponder";
import { DiscordWorkScheduler } from "./DiscordWorkScheduler";
import { GuildConfigStore } from "./GuildConfigStore";
import { describeOperationalError } from "./OperationalErrorReporter";

export const SIX_MANS_ROLE_NAME = "6 Mans";

const DISABLED_MESSAGE =
  "6 Mans role notifications are disabled in this server. " +
  "A Bot Admin can enable them with /setup set enable_role_ping:true.";
const memberLocks = new Map<string, { mutex: AsyncMutex; users: number }>();

class RoleSetupError extends Error {}

export async function resolveSixMansRole(guild: Guild): Promise<Role> {
  const roles = await guild.roles.fetch();
  const matches = roles.filter((role) => role.name === SIX_MANS_ROLE_NAME);
  if (matches.size === 0) {
    throw new RoleSetupError("A server admin needs to create a role named exactly \"6 Mans\" first.");
  }
  if (matches.size > 1) {
    throw new RoleSetupError(
      "There is more than one role named \"6 Mans\". " +
      "A server admin needs to give that exact name to only one role."
    );
  }
  return matches.first()!;
}

function rolePingsEnabled(configStore: GuildConfigStore, guildId: string): boolean {
  const result = configStore.getGuildConfigResult(guildId);
  if (result?.error) {
    throw new RoleSetupError("I couldn't read this server's settings. Ask a Bot Admin to check the bot configuration.");
  }
  return result?.config?.enabled === true && result.config.enableRolePing === true;
}

/** The caller must first defer the interaction with MessageFlags.Ephemeral. */
export async function handleSixMansRoleCommand(
  interaction: ChatInputCommandInteraction,
  scheduler: DiscordWorkScheduler,
  configStore: GuildConfigStore
): Promise<void> {
  const responder = createScheduledCommandResponder(interaction, scheduler, "6mans");
  const guild = interaction.guild;
  if (!guild || !interaction.guildId) {
    await responder.edit("This command only works inside a server.");
    return;
  }

  const lockKey = `${guild.id}:${interaction.user.id}`;
  const lock = memberLocks.get(lockKey) ?? { mutex: new AsyncMutex(), users: 0 };
  memberLocks.set(lockKey, lock);
  lock.users += 1;
  const release = await lock.mutex.acquire();
  const scheduleOptions = { priority: "normal" as const, rateLimitKey: `guild:${guild.id}:roles` };

  try {
    if (!rolePingsEnabled(configStore, guild.id)) {
      await responder.edit(DISABLED_MESSAGE);
      return;
    }

    const botMember = await scheduler.enqueue(() => guild.members.fetchMe({ force: true }), {
      ...scheduleOptions,
      label: "6mans-fetch-bot-member",
    });
    if (!botMember?.permissions.has(PermissionFlagsBits.ManageRoles)) {
      throw new RoleSetupError(
        "I need Manage Roles permission, and my highest role must be above \"6 Mans\" in the server role list."
      );
    }

    const role = await scheduler.enqueue(() => resolveSixMansRole(guild), {
      ...scheduleOptions,
      label: "6mans-fetch-role",
    });
    if (!role || role.managed || !role.editable) {
      throw new RoleSetupError(
        "I cannot assign the \"6 Mans\" role. A server admin needs to use a regular role " +
        "and place my highest role above it in the server role list."
      );
    }

    const member = await scheduler.enqueue(() => guild.members.fetch({ force: true, user: interaction.user.id }), {
      ...scheduleOptions,
      label: "6mans-fetch-member",
    });
    if (!member) {
      throw new RoleSetupError("I couldn't find your server membership. Please try again.");
    }

    const remove = member.roles.cache.has(role.id);
    const changed = await scheduler.enqueue(async () => {
      // Setup may have disabled notifications while Discord work was waiting.
      if (!rolePingsEnabled(configStore, guild.id)) return false;
      if (remove) {
        await member.roles.remove(role.id, "Member opted out of 6 Mans queue notifications");
      } else {
        await member.roles.add(role.id, "Member opted in to 6 Mans queue notifications");
      }
      return true;
    }, {
      ...scheduleOptions,
      label: "6mans-toggle-role",
    });

    await responder.edit(changed
      ? remove
        ? "You no longer have the \"6 Mans\" role and will no longer be pinged when someone joins an empty queue."
        : "You now have the \"6 Mans\" role and will be pinged when someone joins an empty queue, " +
          "at most once every 15 minutes."
      : DISABLED_MESSAGE);
  } catch (error) {
    if (!(error instanceof RoleSetupError)) {
      console.warn(`[${guild.id}] Could not update the 6 Mans notification role:`, describeOperationalError(error));
    }
    await responder.edit(error instanceof RoleSetupError
      ? error.message
      : "I could not update your \"6 Mans\" role. Please try again, " +
        "or ask a Bot Admin to check my Manage Roles permission and role position.");
  } finally {
    release();
    lock.users -= 1;
    if (lock.users === 0) memberLocks.delete(lockKey);
  }
}
