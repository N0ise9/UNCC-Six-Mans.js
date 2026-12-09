import { ApplicationCommandOptionType, REST, Routes } from "discord.js";
import { registerAllSlashCommands, registerGuildSlashCommands } from "../CommandRegistry";

describe("registerAllSlashCommands", () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it("clears global commands and registers the slash commands per guild", async () => {
    const put = jest
      .spyOn(REST.prototype, "put")
      .mockResolvedValue(undefined as never);

    await registerAllSlashCommands("client-1", "token-1", ["guild-a", "guild-b", "guild-a"]);

    expect(put).toHaveBeenNthCalledWith(
      1,
      Routes.applicationCommands("client-1"),
      expect.objectContaining({
        body: [],
      })
    );
    expect(put).toHaveBeenNthCalledWith(
      2,
      Routes.applicationGuildCommands("client-1", "guild-a"),
      expect.objectContaining({
        body: expect.arrayContaining([
          expect.objectContaining({ name: "setup" }),
          expect.objectContaining({ name: "prisma" }),
        ]),
      })
    );
    expect(put).toHaveBeenNthCalledWith(
      3,
      Routes.applicationGuildCommands("client-1", "guild-b"),
      expect.objectContaining({
        body: expect.arrayContaining([expect.objectContaining({ name: "prisma" })]),
      })
    );
    expect(put).toHaveBeenCalledTimes(3);
  });

  it("registers commands for a newly joined guild", async () => {
    const put = jest.spyOn(REST.prototype, "put").mockResolvedValue(undefined as never);

    await registerGuildSlashCommands("client-1", "token-1", "guild-c");

    expect(put).toHaveBeenCalledWith(
      Routes.applicationGuildCommands("client-1", "guild-c"),
      expect.objectContaining({
        body: expect.arrayContaining([
          expect.objectContaining({ name: "setup" }),
          expect.objectContaining({ name: "prisma" }),
        ]),
      })
    );
    expect(put).toHaveBeenCalledTimes(1);
  });

  it("registers the complete supported command set", async () => {
    const put = jest.spyOn(REST.prototype, "put").mockResolvedValue(undefined as never);

    await registerGuildSlashCommands("client-1", "token-1", "guild-c");

    const [, payload] = put.mock.calls[0] ?? [];
    const commands = (payload as { body: Array<{ name: string }> }).body;

    expect(commands.map((command) => command.name)).toEqual(["setup", "kick", "clear", "recover-match", "6mans", "prisma", "norm", "rl"]);
  });

  it.each(["startup", "guild join"])("clears the default /setup permission restriction on %s", async (registration) => {
    const put = jest.spyOn(REST.prototype, "put").mockResolvedValue(undefined as never);

    if (registration === "startup") {
      await registerAllSlashCommands("client-1", "token-1", ["guild-c"]);
    } else {
      await registerGuildSlashCommands("client-1", "token-1", "guild-c");
    }

    const [, payload] = put.mock.calls.find(
      ([route]) => route === Routes.applicationGuildCommands("client-1", "guild-c")
    ) ?? [];
    const commands = (payload as { body: Array<Record<string, unknown>> }).body;

    expect(commands.find((command) => command.name === "setup")).toEqual(
      expect.objectContaining({ default_member_permissions: null })
    );
  });

  it("registers /norm with file attachment options", async () => {
    const put = jest.spyOn(REST.prototype, "put").mockResolvedValue(undefined as never);

    await registerGuildSlashCommands("client-1", "token-1", "guild-c");

    const [, payload] = put.mock.calls[0] ?? [];
    const commands = ((payload as { body?: Array<Record<string, unknown>> }).body ?? []) as Array<Record<string, unknown>>;
    const norm = commands.find((command) => command.name === "norm");
    const options = (norm?.options as Array<Record<string, unknown>> | undefined) ?? [];

    expect(options.map((option) => option.name)).toEqual(["prompt", "file1", "file2", "file3"]);
  });

  it("makes /6mans available without a member permission restriction", async () => {
    const put = jest.spyOn(REST.prototype, "put").mockResolvedValue(undefined as never);

    await registerGuildSlashCommands("client-1", "token-1", "guild-c");

    const [, payload] = put.mock.calls[0] ?? [];
    const commands = (payload as { body: Array<Record<string, unknown>> }).body;
    expect(commands.find((command) => command.name === "6mans")).toEqual(
      expect.objectContaining({ default_member_permissions: null, options: [] })
    );
  });

  it("registers the player, verification and admin inspection options on /rl", async () => {
    const put = jest.spyOn(REST.prototype, "put").mockResolvedValue(undefined as never);
    await registerGuildSlashCommands("client-1", "token-1", "guild-c");
    const [, payload] = put.mock.calls[0];
    const { body } = payload as {
      body: Array<{ name: string; options: Array<{ description: string; name: string; options: unknown[] }> }>
    };
    const commands = body.find(command => command.name === "rl")?.options;
    const stats = commands?.find(sub => sub.name === "stats");
    expect(stats?.description).toMatch(/public|channel/i);
    expect(stats?.options).toContainEqual(expect.objectContaining({
      name: "player", required: false, type: ApplicationCommandOptionType.User
    }));
    const verify = commands?.find(sub => sub.name === "verify");
    expect(verify?.options).toContainEqual(expect.objectContaining({
      name: "epic_id", required: false, type: ApplicationCommandOptionType.String
    }));
    const inspect = commands?.find(sub => sub.name === "inspect");
    expect(inspect?.options).toEqual([
      expect.objectContaining({ name: "password", required: true, type: ApplicationCommandOptionType.String }),
    ]);
  });

  it("registers the guild configuration and all match tier options on /setup set", async () => {
    const put = jest.spyOn(REST.prototype, "put").mockResolvedValue(undefined as never);

    await registerGuildSlashCommands("client-1", "token-1", "guild-c");

    const [, payload] = put.mock.calls[0] ?? [];
    const commands = ((payload as { body?: Array<Record<string, unknown>> }).body ?? []) as Array<Record<string, unknown>>;
    const setup = commands.find((command) => command.name === "setup");
    const setSubcommand = (setup?.options as Array<Record<string, unknown>> | undefined)?.find(
      (option) => option.name === "set"
    );
    const setOptions = (setSubcommand?.options as Array<Record<string, unknown>> | undefined) ?? [];

    expect(setOptions.map((option) => option.name)).toEqual([
      "queue_channel",
      "leaderboard_channel",
      "chat_channel",
      "database_url",
      "api_status_channel",
      "conversation_id",
      "rocket_league_stats",
      "enable_role_ping",
      ...Array.from({ length: 12 }, (_, index) => `enable_${index + 1}v${index + 1}`),
    ]);
    expect(setOptions.find((option) => option.name === "enable_role_ping")).toEqual(
      expect.objectContaining({ required: false, type: ApplicationCommandOptionType.Boolean })
    );
  });
});
