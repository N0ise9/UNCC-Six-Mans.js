import {
  ChannelType,
  REST,
  RESTPostAPIApplicationCommandsJSONBody,
  Routes,
  SlashCommandBuilder,
  SlashCommandStringOption,
  SlashCommandSubcommandBuilder,
} from "discord.js";

function studioPassword(option: SlashCommandStringOption): SlashCommandStringOption {
  return option.setName("password").setDescription("Host-side Prisma Studio password").setRequired(true);
}

function addMatchTierOptions(subcommand: SlashCommandSubcommandBuilder): SlashCommandSubcommandBuilder {
  let builder = subcommand;
  for (let matchSize = 1; matchSize <= 12; matchSize += 1) {
    builder = builder.addBooleanOption((option) =>
      option
        .setName(`enable_${matchSize}v${matchSize}`)
        .setDescription(`Enable ${matchSize}v${matchSize} matches for this guild`)
        .setRequired(false)
    );
  }

  return builder;
}

function buildSlashCommands(): Array<RESTPostAPIApplicationCommandsJSONBody> {
  const kickCommand = new SlashCommandBuilder()
    .setName("kick")
    .setDescription("Removes a player from the queue.")
    .addUserOption((option) =>
      option.setName("player").setDescription("The player you want to remove.").setRequired(true)
    )
    .toJSON();

  const clearCommand = new SlashCommandBuilder().setName("clear").setDescription("Clears the queue.").toJSON();

  const recoverMatch = new SlashCommandBuilder()
    .setName("recover-match")
    .setDescription("Bot Admin: restore the reporting buttons for an active Six Mans match.")
    .addStringOption(option => option.setName("match_id").setDescription("Active match ID, e.g. ABC-123")
      .setRequired(true).setMaxLength(7))
    .toJSON();

  const sixMansCommand = new SlashCommandBuilder()
    .setName("6mans")
    .setDescription("Toggle the 6 Mans role to receive queue notifications.")
    .setDefaultMemberPermissions(null)
    .toJSON();

  const prismaCommand = new SlashCommandBuilder()
    .setName("prisma")
    .setDescription("Launch Prisma Studio for this guild's database on the host machine.")
    .addStringOption(studioPassword)
    .toJSON();

  const norm = new SlashCommandBuilder()
    .setName("norm")
    .setDescription("Ask Norm a question and get a reply in this channel.")
    .addStringOption((opt) => opt.setName("prompt").setDescription("What do you want to say?").setRequired(true))
    .addAttachmentOption((opt) => opt.setName("file1").setDescription("Optional image or file 1"))
    .addAttachmentOption((opt) => opt.setName("file2").setDescription("Optional image or file 2"))
    .addAttachmentOption((opt) => opt.setName("file3").setDescription("Optional image or file 3"))
    .toJSON();

  const rocketLeague = new SlashCommandBuilder()
    .setName("rl")
    .setDescription("Link Norm Companion App and share your Rocket League stats.")
    .addSubcommand((sub) =>
      sub
        .setName("verify")
        .setDescription("Link your game account and open Norm Companion App.")
        .addStringOption((option) =>
          option
            .setName("epic_id")
            .setDescription("Leave empty for Steam sign-in. For Epic Games, enter your 32-character Epic Account ID.")
            .setMaxLength(64)
            .setRequired(false)
        )
    )
    .addSubcommand((sub) =>
      sub
        .setName("authorize")
        .setDescription("Bot Admin: bind a verified player's game identity.")
        .addUserOption((opt) =>
          opt.setName("member").setDescription("The member whose game account you verified").setRequired(true)
        )
        .addStringOption((opt) =>
          opt
            .setName("player_id")
            .setDescription("Verified Stats API PrimaryId, including platform and split-screen index")
            .setMaxLength(256)
            .setRequired(true)
        )
    )
    .addSubcommand((sub) => sub.setName("pair").setDescription("Get a private pairing code for Norm Companion App."))
    .addSubcommand((sub) => sub.setName("analytics")
      .setDescription("Explore this server's player trends, comparisons and practice insights."))
    .addSubcommand((sub) => sub.setName("seriesgame")
      .setDescription("Link a replay from an older Norm series. New series are recognized automatically.")
      .addIntegerOption(opt => opt.setName("game").setDescription("Game number in this best of five")
        .setMinValue(1).setMaxValue(5).setRequired(true))
      .addStringOption(opt => opt.setName("recording")
        .setDescription("Your replay ID. Leave blank to list eligible recordings.").setMaxLength(36))
      .addStringOption(opt => opt.setName("series")
        .setDescription("Discord match post ID. Defaults to your most recent eligible older series.").setMaxLength(20)))
    .addSubcommand((sub) => sub.setName("unlink").setDescription("Disconnect Norm Companion App from this server."))
    .addSubcommand((sub) =>
      sub
        .setName("inspect")
        .setDescription("Bot Admin: inspect the shared NormPlayerStats database on the bot host.")
        .addStringOption(studioPassword)
    )
    .addSubcommand((sub) =>
      sub
        .setName("revoke")
        .setDescription("Bot Admin: revoke a member's Rocket League stats access.")
        .addUserOption((opt) => opt.setName("member").setDescription("Member to revoke").setRequired(true))
    )
    .addSubcommand((sub) =>
      sub
        .setName("stats")
        .setDescription("Post a server member's synced Rocket League totals in this channel.")
        .addUserOption((opt) =>
          opt.setName("player").setDescription("Player to look up (defaults to you)").setRequired(false)
        )
    )
    .toJSON();

  const setup = new SlashCommandBuilder()
    .setName("setup")
    .setDescription("Configure this guild for the single-instance bot runtime.")
    // Discord permissions apply to the whole command; each subcommand is authorized at runtime.
    .setDefaultMemberPermissions(null)
    .addSubcommand((subcommand) => {
      return subcommand.setName("show").setDescription("Show the current guild configuration.");
    })
    .addSubcommand((subcommand) => {
      return subcommand.setName("disable").setDescription("Disable this guild configuration.");
    })
    .addSubcommand((subcommand) => {
      return addMatchTierOptions(
        subcommand
          .setName("set")
          .setDescription("Create or update the guild configuration.")
          .addChannelOption((option) =>
            option
              .setName("queue_channel")
              .setDescription("Queue channel")
              .addChannelTypes(ChannelType.GuildText)
              .setRequired(false)
          )
          .addChannelOption((option) =>
            option
              .setName("leaderboard_channel")
              .setDescription("Leaderboard channel")
              .addChannelTypes(ChannelType.GuildText)
              .setRequired(false)
          )
          .addChannelOption((option) =>
            option
              .setName("chat_channel")
              .setDescription("Chat channel where /norm may be used")
              .addChannelTypes(ChannelType.GuildText)
              .setRequired(false)
          )
          .addStringOption((option) =>
            option.setName("database_url").setDescription("Per-guild database URL").setRequired(false)
          )
          .addChannelOption((option) =>
            option
              .setName("api_status_channel")
              .setDescription("Optional API status channel")
              .addChannelTypes(ChannelType.GuildText)
              .setRequired(false)
          )
          .addStringOption((option) =>
            option
              .setName("conversation_id")
              .setDescription("Optional existing OpenAI conversation ID to reuse")
              .setRequired(false)
          )
          .addBooleanOption((option) =>
            option.setName("rocket_league_stats").setDescription("Enable synced Rocket League stats for this server")
          )
          .addBooleanOption((option) =>
            option
              .setName("enable_role_ping")
              .setDescription("Enable the 6 Mans role command and queue pings (Bot Admin only)")
              .setRequired(false)
          )
      );
    })
    .toJSON();

  const commands: Array<RESTPostAPIApplicationCommandsJSONBody> = [
    setup,
    kickCommand,
    clearCommand,
    recoverMatch,
    sixMansCommand,
    prismaCommand,
    norm,
    rocketLeague,
  ];
  return commands;
}

async function pruneGlobalSlashCommands(rest: REST, clientId: string): Promise<void> {
  await rest.put(Routes.applicationCommands(clientId), {
    body: [],
  });
}

export async function registerGuildSlashCommands(clientId: string, token: string, guildId: string): Promise<void> {
  const rest = new REST({ version: "10" }).setToken(token);
  const commands = buildSlashCommands();
  await rest.put(Routes.applicationGuildCommands(clientId, guildId), {
    body: commands,
  });
}

export async function registerAllSlashCommands(clientId: string, token: string, guildIds: string[] = []) {
  const rest = new REST({ version: "10" }).setToken(token);
  const commands = buildSlashCommands();

  const uniqueGuildIds = [...new Set(guildIds)];
  await pruneGlobalSlashCommands(rest, clientId);

  for (const guildId of uniqueGuildIds) {
    await rest.put(Routes.applicationGuildCommands(clientId, guildId), {
      body: commands,
    });
  }

  const commandNames = commands.map((command) => command.name).join(", ");
  console.info(`[SlashCommands] Registered guild commands: ${commandNames}`);

  if (uniqueGuildIds.length > 0) {
    const guildWord = uniqueGuildIds.length === 1 ? "guild" : "guilds";
    console.info(`[SlashCommands] Registered guild commands for ${uniqueGuildIds.length} ${guildWord}.`);
  }
}
