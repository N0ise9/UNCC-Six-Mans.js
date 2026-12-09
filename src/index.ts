import { Client } from "discord.js";
import OpenAI from "openai";
import { registerGuildSlashCommands } from "./controllers/CommandRegistry";
import { ApiStatusRuntime } from "./runtime/ApiStatusRuntime";
import { startConsoleFileLogger } from "./runtime/ConsoleFileLogger";
import { DiscordWorkScheduler } from "./runtime/DiscordWorkScheduler";
import { GuildConfigStore } from "./runtime/GuildConfigStore";
import {
  describeButtonInteractionAction,
  GuildRuntimeManager,
  logInteractionAudit,
} from "./runtime/GuildRuntimeManager";
import { ensurePackagedRuntimeSupportFiles } from "./runtime/PackagedRuntimeSupport";
import { OperationalErrorReporter } from "./runtime/OperationalErrorReporter";
import { startGeneratedMediaPruner } from "./runtime/generatedMediaRetention";
import { ensurePrismaStudioAssetsExtracted } from "./runtime/PrismaStudioAssets";
import { pauseForPackagedFailure } from "./runtime/packagedFailurePause";
import { loadRuntimeEnv } from "./runtime/runtimePaths";
import { runClientReadyStartup } from "./runtime/runClientReadyStartup";
import { getEnvVariable } from "./utils";

const packagedRuntimeSupport = ensurePackagedRuntimeSupportFiles();
loadRuntimeEnv();
const consoleFileLogger = startConsoleFileLogger();

const scheduler = new DiscordWorkScheduler(2, 75);
const discordErrors = new OperationalErrorReporter();
const apiStatusRuntime = new ApiStatusRuntime(scheduler);
const configStore = new GuildConfigStore();
let generatedMediaPruner: NodeJS.Timeout | null = null;
let normClient: Client | null = null;
let runtimeManager: GuildRuntimeManager | null = null;
let shutdownInFlight: Promise<void> | null = null;

async function runSafely(label: string, handler: () => Promise<void>): Promise<void> {
  try {
    await handler();
    discordErrors.recovered(label);
  } catch (error) {
    discordErrors.failure(label, label, error);
  }
}

async function shutdown(code: number, reason: string, error?: unknown): Promise<void> {
  if (shutdownInFlight) {
    await shutdownInFlight;
    return;
  }

  shutdownInFlight = (async () => {
    if (error !== undefined) {
      console.error(`[Shutdown] ${reason}:`, error);
    } else {
      console.info(`[Shutdown] ${reason}.`);
    }

    if (generatedMediaPruner) {
      clearInterval(generatedMediaPruner);
      generatedMediaPruner = null;
    }

    try {
      await runtimeManager?.dispose();
    } catch (disposeError) {
      console.error("[Shutdown] Failed to dispose guild runtime manager:", disposeError);
    }

    try {
      await apiStatusRuntime.dispose();
    } catch (disposeError) {
      console.error("[Shutdown] Failed to dispose API status runtime:", disposeError);
    }

    try {
      await normClient?.destroy();
    } catch (destroyError) {
      console.error("[Shutdown] Failed to destroy Discord client:", destroyError);
    }

    discordErrors.clearAll();
    try {
      await consoleFileLogger.dispose();
    } catch {
      // Keep shutdown best-effort even if the live log stream is already gone.
    }

    await pauseForPackagedFailure({ code });
    process.exit(code);
  })();

  await shutdownInFlight;
}

async function maybeRunCliMode(args: string[]): Promise<boolean> {
  if (!args.includes("--extract-internal-assets")) {
    return false;
  }

  const extractedRoot = ensurePrismaStudioAssetsExtracted();
  console.info(`Extracted internal Prisma Studio assets to ${extractedRoot}.`);
  return true;
}

function registerProcessLifecycleHandlers(): void {
  process.on("SIGINT", async () => {
    await shutdown(0, "Received SIGINT");
  });

  process.on("SIGTERM", async () => {
    await shutdown(0, "Received SIGTERM");
  });

  process.on("uncaughtException", (error) => {
    void shutdown(1, "Uncaught exception", error);
  });

  process.on("unhandledRejection", (reason) => {
    void shutdown(1, "Unhandled promise rejection", reason);
  });
}

function registerDiscordHandlers(client: Client, discordToken: string): void {
  client.on("clientReady", async (readyClient) => {
    await runSafely("clientReady", async () => {
      runtimeManager?.startRocketStatsSync();
      await runClientReadyStartup({
        configStore,
        discordToken,
        readyClient,
        runtimeManager,
      });
    });
  });

  client.on("userUpdate", (before, user) => {
    if (before.username !== user.username) void runtimeManager?.refreshRocketStatsUsername(user.id, user.username);
  });

  client.on("interactionCreate", async (interaction) => {
    if (!interaction.inCachedGuild()) return;
    const action = interaction.isCommand()
      ? `/${interaction.commandName}`
      : interaction.isMessageComponent()
        ? interaction.customId
        : `interaction ${interaction.type}`;
    await runSafely(`[Discord guild ${interaction.guildId}] ${action}`, async () => {
      if (interaction.isButton()) {
        if (!runtimeManager) {
          logInteractionAudit({
            action: describeButtonInteractionAction(interaction.customId),
            guildId: interaction.guildId,
            guildName: interaction.guild.name,
            reason: "guild runtime manager is not ready",
            status: "ignored",
            username: interaction.user.username,
          });
          return;
        }

        if (interaction.customId.startsWith("rl-verify:")) {
          await runtimeManager.handleVerificationButton(interaction);
          return;
        }
        await interaction.deferUpdate();
        const context = await runtimeManager.ensureContext(interaction.guildId);
        if (!context) {
          logInteractionAudit({
            action: describeButtonInteractionAction(interaction.customId),
            guildId: interaction.guildId,
            guildName: interaction.guild.name,
            reason: "guild runtime is unavailable or not configured",
            status: "ignored",
            username: interaction.user.username,
          });
          return;
        }
        await runtimeManager.handleButtonInteraction(context, interaction);
        return;
      }

      if (!runtimeManager) {
        return;
      }

      if (interaction.isStringSelectMenu()) {
        await interaction.deferUpdate();
        const context = await runtimeManager.ensureContext(interaction.guildId);
        if (!context) return;
        await runtimeManager.handleSelectMenuInteraction(context, interaction);
        return;
      }

      if (interaction.isChatInputCommand()) {
        await runtimeManager.handleSlashCommand(interaction);
      }
    });
  });

  client.on("error", (error) => {
    discordErrors.failure("client", "Discord client", error);
  });
  client.on("shardError", (error, shardId) => {
    discordErrors.failure(`shard:${shardId}`, `Discord gateway shard ${shardId}`, error);
  });
  client.on("shardDisconnect", (event, shardId) => {
    if (!shutdownInFlight) {
      discordErrors.failure(`shard:${shardId}`, `Discord gateway shard ${shardId}`, {
        code: event.code,
        message: event.reason || "Gateway disconnected",
      });
    }
  });
  client.on("shardResume", (shardId) => discordErrors.recovered(`shard:${shardId}`));
  client.on("shardReady", (shardId) => discordErrors.recovered(`shard:${shardId}`));

  client.on("guildCreate", async (guild) => {
    await runSafely(`[Discord guild ${guild.id}] register commands`, async () => {
      if (!client.user) {
        return;
      }

      await registerGuildSlashCommands(client.user.id, discordToken, guild.id);
      console.info(`[SlashCommands] Registered commands for newly joined guild ${guild.name} (${guild.id}).`);
    });
  });
}

async function startBot(): Promise<void> {
  if (packagedRuntimeSupport.createdFiles.length > 0) {
    const createdNames = packagedRuntimeSupport.createdFiles.map((file) => `"${file.path}"`).join(", ");
    console.info(`[PackagedRuntime] Created missing companion files: ${createdNames}.`);
  }

  const discordToken = getEnvVariable("token");
  const openai = new OpenAI({ apiKey: getEnvVariable("openai") });

  normClient = new Client({
    intents: ["Guilds"],
  });
  runtimeManager = new GuildRuntimeManager(normClient, openai, configStore, scheduler, apiStatusRuntime);
  generatedMediaPruner = startGeneratedMediaPruner();

  registerProcessLifecycleHandlers();
  registerDiscordHandlers(normClient, discordToken);

  await normClient.login(discordToken).catch((error) => {
    return shutdown(1, "Discord login failed", error);
  });
}

async function main(): Promise<void> {
  if (await maybeRunCliMode(process.argv.slice(2))) {
    return;
  }

  await startBot();
}

void main().catch((error) => {
  void (async () => {
    console.error("NormJS failed to start:", error);
    try {
      await consoleFileLogger.dispose();
    } catch {
      // Startup failure should still terminate even if the live log stream cannot close cleanly.
    }
    await pauseForPackagedFailure({ code: 1 });
    process.exit(1);
  })();
});
