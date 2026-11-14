import { Collection, Guild, Message, PermissionFlagsBits, Role, TextChannel } from "discord.js";
import { DiscordWorkScheduler } from "../DiscordWorkScheduler";
import { GuildConfigStore } from "../GuildConfigStore";
import { QueueRolePing } from "../QueueRolePing";
import { GuildContext, GuildInstanceConfig } from "../types";
import { createGuildConfig } from "./guildRuntimeTestHarness";

function fixture(scheduler = new DiscordWorkScheduler(1, 0), guildId = "guild-1") {
  const config: GuildInstanceConfig = { ...createGuildConfig(guildId), enableRolePing: true };
  const role = { id: "six-mans-role", name: "6 Mans", mentionable: true } as Role;
  const roles = new Collection([[role.id, role]]);
  const guild = {
    id: guildId,
    roles: { fetch: jest.fn(async () => roles) },
    members: { fetchMe: jest.fn(async () => ({ id: "bot" })) },
  } as unknown as Guild;
  const ping = { id: `${guildId}-ping`, delete: jest.fn(async () => undefined) } as unknown as Message;
  const channel = {
    guild,
    id: config.queueChannelId,
    permissionsFor: jest.fn(() => ({ has: jest.fn(() => false) })),
    send: jest.fn(async () => ping),
  } as unknown as TextChannel;
  const isPlayerInQueue = jest.fn(async () => true);
  const store = {
    getGuildConfig: jest.fn(() => ({ ...config })),
    updateGuildRuntimeFields: jest.fn((_guildId: string, fields: Partial<GuildInstanceConfig>) => {
      Object.assign(config, fields);
      return { ...config };
    }),
  } as unknown as GuildConfigStore;
  const context = {
    config: { ...config },
    channels: { queueChannel: channel },
    guildId,
    repositories: { queue: { isPlayerInQueue } },
  } as unknown as GuildContext;
  const service = new QueueRolePing(store, scheduler);
  return { channel, config, context, guild, isPlayerInQueue, ping, role, roles, scheduler, service, store };
}

async function flushPromises(): Promise<void> {
  for (let index = 0; index < 30; index += 1) await Promise.resolve();
}

async function settle(scheduler: DiscordWorkScheduler): Promise<void> {
  await flushPromises();
  await scheduler.drain();
  await flushPromises();
  await scheduler.drain();
}

describe("QueueRolePing", () => {
  beforeEach(() => {
    jest.spyOn(console, "warn").mockImplementation(() => undefined);
  });

  afterEach(() => jest.restoreAllMocks());

  it("sends a standalone role-only mention and schedules low-priority cleanup", async () => {
    const { channel, context, ping, scheduler, service, store } = fixture();
    const enqueue = jest.spyOn(scheduler, "enqueue");

    expect(service.notify(context, "player-1")).toBeUndefined();
    await settle(scheduler);

    expect(channel.send).toHaveBeenCalledWith({
      allowedMentions: { parse: [], roles: ["six-mans-role"], users: [] },
      content: "<@&six-mans-role> Someone joined the queue!",
      enforceNonce: true,
      nonce: expect.stringMatching(/^[a-f0-9]{24}$/),
    });
    expect(store.updateGuildRuntimeFields).toHaveBeenCalledWith(context.guildId, {
      lastRolePingAt: expect.any(String),
    });
    expect((store.updateGuildRuntimeFields as jest.Mock).mock.invocationCallOrder[0]).toBeLessThan(
      (channel.send as jest.Mock).mock.invocationCallOrder[0]
    );
    expect(ping.delete).toHaveBeenCalledTimes(1);
    expect(enqueue).toHaveBeenCalledWith(expect.any(Function), expect.objectContaining({
      label: "queue-role-ping-delete",
      priority: "low",
      rateLimitKey: "message:guild-1-ping:delete",
    }));
  });

  it.each([false, undefined])("does no work when the setting is %s", async (enableRolePing) => {
    const { channel, context, scheduler, service, store } = fixture();
    context.config.enableRolePing = enableRolePing;

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(store.getGuildConfig).not.toHaveBeenCalled();
    expect(channel.send).not.toHaveBeenCalled();
  });

  it("deduplicates simultaneous joins and keeps the cooldown across new service instances", async () => {
    const { channel, context, scheduler, service, store } = fixture();
    let now = Date.now();
    jest.spyOn(Date, "now").mockImplementation(() => now);

    service.notify(context, "player-1");
    service.notify(context, "player-2");
    await settle(scheduler);
    expect(channel.send).toHaveBeenCalledTimes(1);

    const reloaded = new QueueRolePing(store, scheduler);
    now += 15 * 60 * 1000 - 1;
    reloaded.notify(context, "player-1");
    await settle(scheduler);
    expect(channel.send).toHaveBeenCalledTimes(1);

    now += 1;
    reloaded.notify(context, "player-2");
    await settle(scheduler);
    expect(channel.send).toHaveBeenCalledTimes(2);
  });

  it("keeps guild cooldowns independent", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    const first = fixture(scheduler, "guild-1");
    const second = fixture(scheduler, "guild-2");
    const store = {
      getGuildConfig: jest.fn((guildId: string) => guildId === "guild-1" ? first.config : second.config),
      updateGuildRuntimeFields: jest.fn((guildId: string, fields: Partial<GuildInstanceConfig>) => {
        const config = guildId === "guild-1" ? first.config : second.config;
        return Object.assign(config, fields);
      }),
    } as unknown as GuildConfigStore;
    const service = new QueueRolePing(store, scheduler);

    service.notify(first.context, "player-1");
    service.notify(second.context, "player-1");
    await settle(scheduler);

    expect(first.channel.send).toHaveBeenCalledTimes(1);
    expect(second.channel.send).toHaveBeenCalledTimes(1);
  });

  it.each(["disabled", "guild-disabled", "channel-changed"])("cancels a queued send when %s", async (change) => {
    const { channel, config, context, scheduler, service } = fixture();
    let release!: () => void;
    const blocker = scheduler.enqueue(async () => await new Promise<void>((resolve) => { release = resolve; }));

    service.notify(context, "player-1");
    if (change === "disabled") config.enableRolePing = false;
    if (change === "guild-disabled") config.enabled = false;
    if (change === "channel-changed") config.queueChannelId = "new-queue-channel";
    release();
    await blocker;
    await settle(scheduler);

    expect(channel.send).not.toHaveBeenCalled();
  });

  it("checks the setting again when the queue lookup completes", async () => {
    const { channel, config, context, isPlayerInQueue, scheduler, service } = fixture();
    isPlayerInQueue.mockImplementation(async () => {
      config.enableRolePing = false;
      return true;
    });

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(channel.send).not.toHaveBeenCalled();
  });

  it("skips a ping when the joining player has already left", async () => {
    const { channel, context, isPlayerInQueue, scheduler, service, store } = fixture();
    isPlayerInQueue.mockResolvedValue(false);

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(channel.send).not.toHaveBeenCalled();
    expect(store.updateGuildRuntimeFields).not.toHaveBeenCalled();
  });

  it("continues cleanup after the setting is disabled and does normal work first", async () => {
    const { channel, config, context, ping, scheduler, service } = fixture();
    const order: string[] = [];
    (channel.send as jest.Mock).mockImplementation(async () => {
      config.enableRolePing = false;
      void scheduler.enqueue(async () => { order.push("queue-update"); }, { priority: "normal" });
      return ping;
    });
    (ping.delete as jest.Mock).mockImplementation(async () => { order.push("delete"); });

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(order).toEqual(["queue-update", "delete"]);
  });

  it("retries deletion after a rate limit without blocking unrelated Discord work", async () => {
    const { context, ping, scheduler, service } = fixture();
    const order: string[] = [];
    let attempts = 0;
    (ping.delete as jest.Mock).mockImplementation(async () => {
      attempts += 1;
      if (attempts === 1) {
        void scheduler.enqueue(async () => { order.push("queue-update"); }, {
          priority: "normal", rateLimitKey: "message:queue:edit",
        });
        throw { retryAfter: 0.01 };
      }
      order.push("delete");
    });

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(ping.delete).toHaveBeenCalledTimes(2);
    expect(order).toEqual(["queue-update", "delete"]);
  });

  it("cancels a rate-limited send if the feature is disabled before its retry", async () => {
    const { channel, config, context, scheduler, service } = fixture();
    (channel.send as jest.Mock).mockImplementation(async () => {
      config.enableRolePing = false;
      throw { retryAfter: 0.001 };
    });

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(channel.send).toHaveBeenCalledTimes(1);
  });

  it("retries a rate-limited send without treating its own reservation as a second ping", async () => {
    const { channel, context, ping, scheduler, service } = fixture();
    (channel.send as jest.Mock).mockRejectedValueOnce({ retryAfter: 0.001 });

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(channel.send).toHaveBeenCalledTimes(2);
    expect(ping.delete).toHaveBeenCalledTimes(1);
    const attempts = (channel.send as jest.Mock).mock.calls;
    expect(attempts[0][0].nonce).toMatch(/^[a-f0-9]{24}$/);
    expect(attempts[1][0].nonce).toBe(attempts[0][0].nonce);
    expect(attempts.every(([payload]) => payload.enforceNonce === true)).toBe(true);
  });

  it("treats an already deleted message as successful cleanup", async () => {
    const { context, ping, scheduler, service } = fixture();
    (ping.delete as jest.Mock).mockRejectedValue({ code: 10008 });

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(console.warn).not.toHaveBeenCalled();
  });

  it("keeps the cooldown after an ambiguous send failure and logs without rejecting the join", async () => {
    const { channel, context, scheduler, service } = fixture();
    (channel.send as jest.Mock).mockRejectedValue(new Error("connection lost"));

    service.notify(context, "player-1");
    await settle(scheduler);
    service.notify(context, "player-1");
    await settle(scheduler);

    expect(channel.send).toHaveBeenCalledTimes(1);
    expect(console.warn).toHaveBeenCalledWith(expect.stringContaining("Could not send"), expect.any(Error));
  });

  it("does not send if saving the durable cooldown fails", async () => {
    const { channel, context, scheduler, service, store } = fixture();
    (store.updateGuildRuntimeFields as jest.Mock).mockImplementation(() => { throw new Error("write failed"); });

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(channel.send).not.toHaveBeenCalled();
    expect(console.warn).toHaveBeenCalled();
  });

  it("skips missing roles without consuming a cooldown", async () => {
    const { channel, context, roles, scheduler, service, store } = fixture();
    roles.clear();

    service.notify(context, "player-1");
    await settle(scheduler);

    expect(channel.send).not.toHaveBeenCalled();
    expect(store.updateGuildRuntimeFields).not.toHaveBeenCalled();
    expect(console.warn).toHaveBeenCalled();
  });

  it("requires mention permission when the role is not mentionable", async () => {
    const { channel, context, role, scheduler, service } = fixture();
    role.mentionable = false;

    service.notify(context, "player-1");
    await settle(scheduler);
    expect(channel.send).not.toHaveBeenCalled();

    const has = jest.fn((permission: bigint) => permission === PermissionFlagsBits.MentionEveryone);
    (channel.permissionsFor as jest.Mock).mockReturnValue({ has });
    service.notify(context, "player-1");
    await settle(scheduler);
    expect(channel.send).toHaveBeenCalledTimes(1);
  });
});
