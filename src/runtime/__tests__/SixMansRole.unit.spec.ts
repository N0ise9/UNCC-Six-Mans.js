import { ChatInputCommandInteraction, Collection, Guild, PermissionFlagsBits } from "discord.js";
import { DiscordWorkScheduler } from "../DiscordWorkScheduler";
import { GuildConfigStore } from "../GuildConfigStore";
import { handleSixMansRoleCommand, resolveSixMansRole } from "../SixMansRole";

function createHarness(options: { assigned?: boolean; enabled?: boolean; enableRolePing?: boolean } = {}) {
  const role = { editable: true, id: "role-6mans", managed: false, name: "6 Mans" };
  const roleCache = new Collection<string, typeof role>(options.assigned ? [[role.id, role]] : []);
  const roles = {
    add: jest.fn(async () => { roleCache.set(role.id, role); }),
    cache: roleCache,
    remove: jest.fn(async () => { roleCache.delete(role.id); }),
  };
  const member = { roles };
  const botMember = { permissions: { has: jest.fn(() => true) } };
  const guild = {
    id: "guild-1",
    members: {
      fetch: jest.fn(async () => member),
      fetchMe: jest.fn(async () => botMember),
    },
    roles: { fetch: jest.fn(async () => new Collection([[role.id, role]])) },
  };
  const config = { enabled: options.enabled ?? true, enableRolePing: options.enableRolePing ?? true };
  const configStore = {
    getGuildConfigResult: jest.fn(() => ({ config })),
  } as unknown as GuildConfigStore;
  const scheduler = new DiscordWorkScheduler(1, 0);
  const createInteraction = (id = "interaction-1") => ({
    editReply: jest.fn(async () => undefined),
    guild,
    guildId: guild.id,
    id,
    user: { id: "member-1" },
  } as unknown as ChatInputCommandInteraction);
  const interaction = createInteraction();

  return { botMember, config, configStore, createInteraction, guild, interaction, member, role, scheduler };
}

describe("6 Mans role commands", () => {
  it("lets an ordinary member opt in with a private deferred confirmation", async () => {
    const { botMember, configStore, guild, interaction, member, role, scheduler } = createHarness();
    const schedule = jest.spyOn(scheduler, "enqueue");

    await handleSixMansRoleCommand(interaction, scheduler, configStore);

    expect(botMember.permissions.has).toHaveBeenCalledWith(PermissionFlagsBits.ManageRoles);
    expect(guild.members.fetch).toHaveBeenCalledWith({ user: "member-1", force: true });
    expect(member.roles.add).toHaveBeenCalledWith(role.id, expect.any(String));
    expect(member.roles.remove).not.toHaveBeenCalled();
    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining('You now have the "6 Mans" role'));
    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("empty queue"));
    expect(schedule.mock.calls.every(([, options]) => options?.rateLimitKey)).toBe(true);
  });

  it("removes the role on a second invocation", async () => {
    const { configStore, interaction, member, role, scheduler } = createHarness({ assigned: true });

    await handleSixMansRoleCommand(interaction, scheduler, configStore);

    expect(member.roles.remove).toHaveBeenCalledWith(role.id, expect.any(String));
    expect(member.roles.add).not.toHaveBeenCalled();
    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("will no longer be pinged"));
  });

  it("serializes concurrent invocations for the same member and reads membership again", async () => {
    const { configStore, createInteraction, guild, interaction, member, scheduler } = createHarness();
    const second = createInteraction("interaction-2");

    await Promise.all([
      handleSixMansRoleCommand(interaction, scheduler, configStore),
      handleSixMansRoleCommand(second, scheduler, configStore),
    ]);

    expect(guild.members.fetch).toHaveBeenCalledTimes(2);
    expect(member.roles.add).toHaveBeenCalledTimes(1);
    expect(member.roles.remove).toHaveBeenCalledTimes(1);
    expect(member.roles.cache.size).toBe(0);
    expect(second.editReply).toHaveBeenCalledWith(expect.stringContaining("no longer have"));
  });

  it.each([
    { enabled: false, enableRolePing: true },
    { enabled: true, enableRolePing: false },
  ])("does not touch roles when the feature or guild is disabled: %j", async (options) => {
    const { configStore, guild, interaction, scheduler } = createHarness(options);

    await handleSixMansRoleCommand(interaction, scheduler, configStore);

    expect(guild.members.fetchMe).not.toHaveBeenCalled();
    expect(guild.roles.fetch).not.toHaveBeenCalled();
    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("disabled"));
  });

  it("treats legacy configuration without the setting as disabled", async () => {
    const { config, configStore, guild, interaction, scheduler } = createHarness();
    delete (config as { enableRolePing?: boolean }).enableRolePing;

    await handleSixMansRoleCommand(interaction, scheduler, configStore);

    expect(guild.members.fetchMe).not.toHaveBeenCalled();
    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("disabled"));
  });

  it("rechecks the setting before a queued role mutation", async () => {
    const { config, configStore, guild, interaction, member, scheduler } = createHarness();
    guild.members.fetch.mockImplementation(async () => {
      config.enableRolePing = false;
      return member;
    });

    await handleSixMansRoleCommand(interaction, scheduler, configStore);

    expect(member.roles.add).not.toHaveBeenCalled();
    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("disabled"));
  });

  it("explains how to create the exact role if it is missing", async () => {
    const { configStore, guild, interaction, member, scheduler } = createHarness();
    guild.roles.fetch.mockResolvedValue(new Collection());

    await handleSixMansRoleCommand(interaction, scheduler, configStore);

    expect(member.roles.add).not.toHaveBeenCalled();
    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining('create a role named exactly "6 Mans"'));
  });

  it("rejects ambiguous role names", async () => {
    const { guild, role } = createHarness();
    guild.roles.fetch.mockResolvedValue(new Collection([
      [role.id, role],
      ["second", { ...role, id: "second" }],
    ]));

    await expect(resolveSixMansRole(guild as unknown as Guild)).rejects.toThrow("more than one role");
  });

  it("matches the role name exactly", async () => {
    const { guild, role } = createHarness();
    role.name = "6 mans";

    await expect(resolveSixMansRole(guild as unknown as Guild)).rejects.toThrow('named exactly "6 Mans"');
  });

  it("requires the bot to have Manage Roles permission", async () => {
    const { botMember, configStore, interaction, member, scheduler } = createHarness();
    botMember.permissions.has.mockReturnValue(false);

    await handleSixMansRoleCommand(interaction, scheduler, configStore);

    expect(member.roles.add).not.toHaveBeenCalled();
    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("Manage Roles permission"));
  });

  it.each(["managed", "higher"])("rejects a %s role that the bot cannot assign", async (kind) => {
    const { configStore, interaction, member, role, scheduler } = createHarness();
    if (kind === "managed") role.managed = true;
    else role.editable = false;

    await handleSixMansRoleCommand(interaction, scheduler, configStore);

    expect(member.roles.add).not.toHaveBeenCalled();
    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("place my highest role above it"));
  });

  it("reports failed role updates without claiming success or exposing API errors", async () => {
    const { configStore, interaction, member, scheduler } = createHarness();
    const warn = jest.spyOn(console, "warn").mockImplementation(() => undefined);
    member.roles.add.mockRejectedValue(new Error("internal API diagnostics"));

    await handleSixMansRoleCommand(interaction, scheduler, configStore);

    expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("could not update"));
    expect(interaction.editReply).not.toHaveBeenCalledWith(expect.stringContaining("internal API diagnostics"));
    expect(warn).toHaveBeenCalled();
  });
});
