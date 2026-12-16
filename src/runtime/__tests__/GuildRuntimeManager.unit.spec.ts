import { EventEmitter } from "node:events";
import {
  type ActionRowBuilder,
  type ButtonBuilder,
  ButtonStyle,
  ChannelType,
  Client,
  Collection,
  Message,
  MessageFlags,
  PermissionFlagsBits,
  PermissionsBitField,
  TextChannel,
} from "discord.js";
import { DateTime } from "luxon";
import OpenAI from "openai";
import * as EasterEggsController from "../../controllers/EasterEggs";
import MessageBuilder from "../../utils/MessageHelper/MessageBuilder";
import { GuildConfigReadResult, GuildConfigStore } from "../GuildConfigStore";
import { PrismaStudioAccessGate } from "../PrismaStudioAccessGate";
import { GuildRuntimeManager, logInteractionAudit } from "../GuildRuntimeManager";
import { DiscordWorkScheduler } from "../DiscordWorkScheduler";
import { PrismaStudioManager } from "../PrismaStudioManager";
import { ApiStatusRuntime } from "../ApiStatusRuntime";
import { RocketStats } from "../RocketStats";
import { TrainingInbox } from "../TrainingInbox";
import { GuildContext, GuildInstanceConfig } from "../types";
import { runClientReadyStartup } from "../runClientReadyStartup";

jest.mock("../TrainingInbox", () => ({ TrainingInbox: jest.fn() }));

function createConfig(guildId: string): GuildInstanceConfig {
  return {
    chatChannelId: `${guildId}-chat`,
    createdAt: "2026-01-01T00:00:00.000Z",
    databaseUrl: `postgres:///${guildId}`,
    enabledMatchSizes: [2, 3],
    enabled: true,
    guildId,
    leaderboardChannelId: `${guildId}-leaderboard`,
    queueChannelId: `${guildId}-queue`,
    updatedAt: "2026-01-01T00:00:00.000Z",
  };
}

function createContext(guildId: string): GuildContext {
  return {
    channels: {} as GuildContext["channels"],
    client: {} as Client,
    config: createConfig(guildId),
    configStore: {} as GuildConfigStore,
    guildId,
    guildName: `Guild ${guildId}`,
    leaderboardMessages: [],
    normProcessing: false,
    normQueue: [],
    openai: {} as OpenAI,
    prisma: {
      $disconnect: jest.fn(async () => undefined),
    } as unknown as GuildContext["prisma"],
    queueMessage: null,
    queueMutex: {} as GuildContext["queueMutex"],
    repositories: {} as GuildContext["repositories"],
    scheduler: new DiscordWorkScheduler(1, 0),
    surfaceRegistry: {} as GuildContext["surfaceRegistry"],
    voteState: {
      captainsRandomVotes: new Map(),
      captainDraftStepIndex: 0,
      selectedMatchSize: null,
      sizeVotes: new Map(),
    },
  };
}

function createConfigResult(guildId: string): GuildConfigReadResult {
  return {
    config: createConfig(guildId),
    enabled: true,
    guildId,
  };
}

function createTextChannel(id: string): TextChannel {
  return {
    guild: {
      name: "Guild guild-1",
    },
    id,
    type: ChannelType.GuildText,
  } as unknown as TextChannel;
}

function createTrackedQueueMessage(options?: {
  components?: Array<{ toJSON: () => unknown }>;
  embeds?: Array<Record<string, unknown>>;
  id?: string;
}): Message & { edit: jest.Mock } {
  let message!: Message & { edit: jest.Mock };
  message = {
    components:
      options?.components ??
      [
        {
          toJSON: () => ({
            components: [
              {
                custom_id: "joinQueue",
                label: "Join",
                style: ButtonStyle.Success,
                type: 2,
              },
            ],
            type: 1,
          }),
        },
      ],
    edit: jest.fn(async () => message),
    embeds: options?.embeds ?? [{ title: "Current Queue" }],
    id: options?.id ?? "queue-message-1",
  } as unknown as Message & { edit: jest.Mock };

  return message;
}

function createTextChannelWithQueueMessage(message: Message): TextChannel {
  return {
    guild: {
      name: "Guild guild-1",
    },
    id: "guild-1-queue",
    messages: {
      fetch: jest.fn(async (messageId: string) => {
        if (messageId !== message.id) {
          throw new Error("missing message");
        }

        return message;
      }),
    },
    type: ChannelType.GuildText,
  } as unknown as TextChannel;
}

function createClientWithChannel(channel: TextChannel): Client {
  return {
    channels: {
      fetch: jest.fn(async () => channel),
    },
  } as unknown as Client;
}

function createDeferred<T = void>(): {
  promise: Promise<T>;
  resolve: (value: T | PromiseLike<T>) => void;
} {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((innerResolve) => {
    resolve = innerResolve;
  });

  return {
    promise,
    resolve,
  };
}

async function flushPromises(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

function createSetupInteraction(options?: {
  booleans?: Partial<Record<string, boolean>>;
  channels?: Partial<Record<"api_status_channel" | "chat_channel" | "leaderboard_channel" | "queue_channel", TextChannel>>;
  guildId?: string;
  guildRoleFetchError?: Error;
  guildRoles?: Array<{ id: string; name: string }>;
  hasAdministrator?: boolean;
  hasManageGuild?: boolean;
  memberRoleIds?: string[];
  memberRoleNames?: string[];
  missingMember?: boolean;
  strings?: Partial<Record<"conversation_id" | "database_url", string>>;
  subcommand?: "disable" | "set" | "show";
}) {
  const booleans = options?.booleans ?? {};
  const channels = options?.channels ?? {};
  const strings = options?.strings ?? {};

  return {
    editReply: jest.fn(async () => undefined),
    guild: options?.guildRoles || options?.guildRoleFetchError ? {
      roles: {
        fetch: jest.fn(async () => {
          if (options.guildRoleFetchError) throw options.guildRoleFetchError;
          return new Collection((options.guildRoles ?? []).map((role) => [role.id, role]));
        }),
      },
    } : null,
    guildId: options?.guildId ?? "guild-1",
    id: `setup-${options?.subcommand ?? "set"}`,
    member: options?.missingMember ? null : {
      roles: options?.memberRoleIds ?? {
        cache: new Collection((options?.memberRoleNames ?? ["Bot Admin"]).map((name, index) => [
          `role-${index}`,
          { id: `role-${index}`, name },
        ])),
      },
    },
    memberPermissions: new PermissionsBitField([
      ...(options?.hasManageGuild ?? true ? [PermissionFlagsBits.ManageGuild] : []),
      ...(options?.hasAdministrator ? [PermissionFlagsBits.Administrator] : []),
    ]),
    options: {
      getBoolean: jest.fn((name: string) => booleans[name as keyof typeof booleans] ?? null),
      getChannel: jest.fn((name: string) => channels[name as keyof typeof channels] ?? null),
      getString: jest.fn((name: string) => strings[name as keyof typeof strings] ?? null),
      getSubcommand: jest.fn(() => options?.subcommand ?? "set"),
    },
  } as unknown as Parameters<GuildRuntimeManager["handleSetupCommand"]>[0];
}

describe("GuildRuntimeManager", () => {
  describe("host replay training", () => {
    function createHost() {
      const client = Object.assign(new EventEmitter(), { guilds: { cache: new Map([["guild-1", {}]]) } });
      const first = createConfigResult("guild-1");
      const second = createConfigResult("guild-2");
      second.config!.rocketLeagueStats = true;
      const store = {
        getGuildConfigResult: jest.fn(() => first),
        getGuildConfigResults: jest.fn(() => [first, second]),
        setGuildConfig: jest.fn(({ rocketLeagueStats }) => {
          first.config!.rocketLeagueStats = rocketLeagueStats;
        }),
        disableGuild: jest.fn(() => {
          first.enabled = first.config!.enabled = false;
          return first.config;
        }),
      };
      const stats = new RocketStats(store, {});
      const close = jest.spyOn(stats, "dispose");
      const manager = new GuildRuntimeManager(
        client as unknown as Client, {} as OpenAI, store as unknown as GuildConfigStore,
        new DiscordWorkScheduler(1, 0), undefined, undefined, undefined, stats
      );
      const checks: boolean[] = [];
      const inbox = {
        start: jest.fn(() => { checks.push(enabled()); }),
        refresh: jest.fn(() => { checks.push(enabled()); }),
        dispose: jest.fn(async (): Promise<void> => undefined),
      };
      let enabled: () => boolean;
      let database: () => unknown;
      const create = jest.mocked(TrainingInbox).mockClear().mockImplementation((gate, connect) => {
        enabled = gate;
        database = connect;
        return inbox as unknown as TrainingInbox;
      });
      return { manager, client, first, store, create, inbox, checks, close,
        enabled: () => enabled(), database: () => database() };
    }

    it("shares one inbox across joined guilds and rechecks membership and config without a stats pool", async () => {
      const { manager, client, first, store, create, inbox, checks, enabled, database } = createHost();
      first.config!.rocketLeagueStats = true;
      manager.startRocketStatsSync();
      manager.startRocketStatsSync();
      expect(database()).toBeUndefined();
      expect(create).toHaveBeenCalledTimes(1);
      expect(inbox.start).toHaveBeenCalledTimes(1);
      client.guilds.cache.set("guild-2", {});
      client.emit("guildCreate");
      client.guilds.cache.delete("guild-2");
      client.emit("guildDelete");
      client.guilds.cache.delete("guild-1");
      client.emit("guildDelete");
      expect(checks).toEqual([true, true, true, true, false]);
      client.guilds.cache.set("guild-1", {});
      store.getGuildConfigResults.mockImplementationOnce(() => { throw new Error("unreadable"); });
      expect(enabled()).toBe(false);
      first.enabled = false;
      expect(enabled()).toBe(false);
      first.enabled = true;
      first.config!.queueChannelId = "";
      expect(enabled()).toBe(false);
      first.error = new Error("invalid config");
      first.config = null;
      expect(enabled()).toBe(false);
      await manager.dispose();
    });

    it("rechecks a saved disable even if returning the decrypted config fails", async () => {
      const { first, manager, store, checks } = createHost();
      first.config!.rocketLeagueStats = true;
      manager.startRocketStatsSync();
      store.disableGuild.mockImplementationOnce(() => {
        first.enabled = false;
        throw new Error("decryption failed");
      });
      await expect(manager.handleSetupCommand(createSetupInteraction({ subcommand: "disable" })))
        .rejects.toThrow("decryption failed");
      expect(checks).toEqual([true, false]);
      await manager.dispose();
    });

    it("applies setup toggles and guild disable before reloading the runtime", async () => {
      const { manager, checks } = createHost();
      const beforeReload: boolean[] = [];
      jest.spyOn(manager, "reloadContext").mockImplementation(async () => {
        beforeReload.push(checks[checks.length - 1]);
        return null;
      });
      manager.startRocketStatsSync();
      for (const value of [true, false, true]) {
        await manager.handleSetupCommand(createSetupInteraction({ booleans: { rocket_league_stats: value } }));
      }
      await manager.handleSetupCommand(createSetupInteraction({ subcommand: "disable" }));
      expect(checks).toEqual([false, true, false, true, false]);
      expect(beforeReload).toEqual([true, false, true, false]);
      await manager.dispose();
    });

    it("stops new work and waits for training to finish before closing the stats pool", async () => {
      const { manager, first, client, inbox, enabled, create, close } = createHost();
      first.config!.rocketLeagueStats = true;
      manager.startRocketStatsSync();
      const stopped = createDeferred();
      inbox.dispose.mockReturnValueOnce(stopped.promise);
      const done = manager.dispose();
      expect(enabled()).toBe(false);
      expect(client.listenerCount("guildCreate")).toBe(0);
      expect(client.listenerCount("guildDelete")).toBe(0);
      expect(close).not.toHaveBeenCalled();
      stopped.resolve();
      await done;
      expect(close).toHaveBeenCalledTimes(1);
      manager.startRocketStatsSync();
      expect(create).toHaveBeenCalledTimes(1);
    });
  });

  describe("automatic Rocket League stats in /norm", () => {
    const usage = { input_tokens: 10, output_tokens: 2, total_tokens: 12 };
    const lookup = {
      arguments: '{"players":["$self"],"detail":"totals"}', call_id: "lookup-call", id: "lookup-item",
      name: "get_rocket_league_stats", status: "completed", type: "function_call",
    };
    const riley = "111111111111111111";
    const sol = "222222222222222222";
    const outside = "888888888888888888";

    function selectPlayers(players: string[], detail: "totals" | "playstyle" | "series" = "totals", seriesPostId: string | null = null) {
      return { output: [{ ...lookup, arguments: JSON.stringify({ detail, players, seriesPostId }) }], status: "completed", usage };
    }

    function coach(player: string, options: object = {}) {
      const args = { detail: "coaching", players: [player], seriesPostId: null, seriesGame: null,
        teamSize: null, recent: null, atSeconds: null, ...options };
      return { output: [{ ...lookup, arguments: JSON.stringify(args) }], status: "completed", usage };
    }

    function chat(enabled = true, configured = true, guildId = "guild-1") {
      const context = createContext(guildId);
      const members = [
        [riley, "riley123", "Riley", "Red"],
        [sol, "solaris", "Sol", "Blue"],
        ["333333333333333333", "solstice", "Blue", "Solstice"],
        ["444444444444444444", "blue", "Blue", "B"],
      ].map(([id, username, displayName, globalName]) => ({
        displayName, guild: { id: guildId }, id, nickname: displayName, user: { bot: false, globalName, id, username },
      }));
      const guild = {
        id: guildId,
        members: {
          fetch: jest.fn(async ({ user }: { user: string }) => {
            const member = members.find(member => member.id === user);
            if (!member) throw Object.assign(new Error("Unknown Member"), { code: 10007, status: 404 });
            return member;
          }),
          search: jest.fn(async ({ query }: { query: string }) => new Collection(members.filter(member =>
            [member.nickname, member.user.username].some(name =>
              name.toLowerCase().startsWith(query.toLowerCase())
            )
          ).map(member => [member.id, member]))),
        },
      };
      context.config.rocketLeagueStats = enabled;
      const conversationId = `${guildId}-conversation`;
      context.config.openAiConversationId = conversationId;
      const charge = jest.fn((_id: string, delta: { tokens: number; costMicros: number }) => delta);
      context.configStore = {
        getGuildConfig: () => context.config,
        getConversationUsage: () => ({ tokens: 0, costMicros: 0 }),
        addConversationUsage: charge,
        replaceConversationIfCurrent: (_guild: string, expected: string, fresh: string) => {
          if (context.config.openAiConversationId === expected) context.config.openAiConversationId = fresh;
          return context.config;
        },
      } as unknown as GuildConfigStore;
      const create = jest.fn<Promise<unknown>, [Record<string, unknown>, { maxRetries: number }]>();
      const retrieve = jest.fn(async () => ({ id: conversationId, metadata: { norm_stats_guild: guildId } }));
      const createConversation = jest.fn(async () => ({ id: conversationId + "-new" }));
      const listItems = jest.fn<unknown[], []>().mockReturnValue([]);
      const createItems = jest.fn();
      context.openai = {
        responses: { create }, conversations: { create: createConversation, retrieve, items: { create: createItems, list: listItems } },
      } as unknown as OpenAI;
      const stats = jest.fn(async (_guild: string, _player: string, _label?: string) => "14 goals across 5 recordings");
      const playstyle = jest.fn(async (_guild: string, _player: string): Promise<object> => ({
        carSnapshots: {}, coverage: { observedPlaytime: "0 seconds", recordingsSeen: 0, source: "recent uploads" },
      }));
      const recentSeries = jest.fn(async (_guild: string, _players: readonly string[], _post?: string) => ({ recordedGames: 2 }));
      const coaching = jest.fn(async (_guild: string, _member: string, _options: object): Promise<object | null> => ({
        learning: { games: 8, focus: "Practice controlling the first touch." },
        moments: [{ elapsedSeconds: 36, role: "first", reference: "In high-level matches, players kept the ball close." }],
      }));
      const service = { configured, start: jest.fn(), dispose: jest.fn(), coaching, playstyle, recentSeries, stats };
      const manager = new GuildRuntimeManager({} as Client, context.openai, context.configStore, context.scheduler,
        undefined, undefined, undefined, service as unknown as RocketStats);
      jest.spyOn(manager, "ensureContext").mockResolvedValue(context);
      async function ask(prompt: string, user = "player-1", optionsData?: { name: string; type: number; value: boolean }[]) {
        const interaction = {
          channelId: context.config.chatChannelId, commandName: "norm", guild, guildId: context.guildId,
          id: `chat-${user}`, user: { id: user, username: user },
          options: { data: optionsData, getString: () => prompt, getAttachment: () => null },
          reply: jest.fn(), deferReply: jest.fn(), editReply: jest.fn(), followUp: jest.fn(), deleteReply: jest.fn(),
        };
        await manager.handleSlashCommand(interaction as unknown as Parameters<typeof manager.handleSlashCommand>[0]);
        return interaction;
      }
      return { ask, charge, coaching, create, createConversation, createItems, guild, listItems, manager, playstyle, recentSeries, stats };
    }

    function toolResult(request: Record<string, unknown>) {
      const inputs = request.input as Array<{ type: string; call_id: string; output: string }>;
      expect(inputs).toHaveLength(1);
      expect(inputs[0]).toMatchObject({ type: "function_call_output", call_id: lookup.call_id });
      return JSON.parse(inputs[0].output);
    }

    function textResponse(message: string) {
      return { output_text: message, status: "completed", usage };
    }

    it("lets Norm request its caller's totals, meters both responses and posts all chunks in the channel", async () => {
      const { ask, charge, create, manager, playstyle, recentSeries, stats } = chat();
      create.mockResolvedValueOnce(selectPlayers(["$self"]))
        .mockResolvedValueOnce(textResponse("You have 14 goals. " + "a".repeat(2200)));
      try {
        const reply = await ask("How many goals have I scored?");
        expect(stats.mock.calls).toEqual([["guild-1", "player-1"]]);
        expect(playstyle).not.toHaveBeenCalled();
        expect(recentSeries).not.toHaveBeenCalled();
        expect(create).toHaveBeenCalledTimes(2);
        const [[first, firstOptions], [answer, answerOptions]] = create.mock.calls;
        expect(first.instructions).toContain("give distances in meters");
        expect(first.tools).toContainEqual(expect.objectContaining({
          type: "function", name: lookup.name, strict: true,
          parameters: expect.objectContaining({
            additionalProperties: false,
            properties: expect.objectContaining({
              detail: expect.objectContaining({ enum: expect.arrayContaining(["totals", "playstyle"]) }),
              players: expect.anything(),
            }),
            required: expect.arrayContaining(["players", "detail"]),
          }),
        }));
        expect(firstOptions).toEqual({ maxRetries: 0 });
        expect(answerOptions).toEqual({ maxRetries: 0 });
        expect(JSON.stringify(first)).not.toContain("14 goals");
        expect(answer.conversation).toBe(first.conversation);
        expect(toolResult(answer).players).toEqual([
          expect.objectContaining({ isRequester: true, label: "you", totals: "14 goals across 5 recordings" }),
        ]);
        expect(charge.mock.calls.reduce((sum, [, delta]) => sum + delta.tokens, 0)).toBe(24);
        expect(reply.deferReply).toHaveBeenCalledWith();
        expect(JSON.stringify(reply.editReply.mock.calls)).toContain("14 goals");
        expect(reply.followUp).toHaveBeenCalled();
        for (const [part] of reply.followUp.mock.calls) {
          expect(part.content).toBeTruthy();
          expect((part.flags ?? 0) & MessageFlags.Ephemeral).toBe(0);
        }
        expect(reply.deleteReply).not.toHaveBeenCalled();
      } finally {
        await manager.dispose();
      }
    });

    it("uses the current speaker's walkthrough for a simple practice question with no filters", async () => {
      const { ask, coaching, create, manager, stats, playstyle } = chat();
      try {
        create.mockResolvedValueOnce(coach("$self")).mockResolvedValueOnce(textResponse("Work on your first touch."));
        await ask("What should I work on?", riley);
        expect(coaching.mock.calls).toEqual([["guild-1", riley, {}]]);
        const request = create.mock.calls[0][0];
        expect(request.instructions).toContain("request coaching");
        const tools = request.tools as { name: string; parameters: { properties: object; required: string[] } }[];
        const schema = tools.find(t => t.name === lookup.name)!.parameters;
        expect(schema.required.slice().sort()).toEqual(Object.keys(schema.properties).sort());
        expect(schema.properties).toMatchObject({ detail: { enum: expect.arrayContaining(["coaching"]) } });
        expect(JSON.stringify(schema)).not.toMatch(/benchmark|trainingSource|SSL/i);
        expect(toolResult(create.mock.calls[1][0])).toMatchObject({
          status: "ok", member: `<@${riley}>`, coaching: {
            learning: { games: 8, focus: "Practice controlling the first touch." },
            moments: [{ elapsedSeconds: 36, reference: expect.stringContaining("high-level matches") }],
          },
        });
        expect(stats).not.toHaveBeenCalled();
        expect(playstyle).not.toHaveBeenCalled();
      } finally {
        await manager.dispose();
      }
    });

    it("selects the named member's match and handles series follow-ups without guessing missing evidence", async () => {
      const { ask, coaching, create, manager } = chat();
      try {
        const position = { recent: 2, teamSize: 2, atSeconds: 36 };
        const game = { seriesPostId: "123456789012345678", seriesGame: 2, atSeconds: 0 };
        create.mockResolvedValueOnce(coach("Sol", position)).mockResolvedValueOnce(textResponse("Take the space."))
          .mockResolvedValueOnce(coach(`<@${sol}>`, game)).mockResolvedValueOnce(textResponse("No recording."))
          .mockResolvedValueOnce(coach("Blue")).mockResolvedValueOnce(textResponse("Which Blue?"));
        await ask("At 0:36 in his previous doubles game, what could Sol do?", riley);
        expect(toolResult(create.mock.calls[1][0]).member).toEqual(`<@${sol}>`);
        coaching.mockResolvedValueOnce(null);
        await ask("What about the start of his second game in this series?", riley);
        expect(toolResult(create.mock.calls[3][0]).status).toBe("no_matching_walkthrough");
        await ask("Review Blue too.", riley);
        expect(toolResult(create.mock.calls[5][0]).status).toBe("needs_clarification");
        expect(coaching.mock.calls).toEqual([["guild-1", sol, position], ["guild-1", sol, game]]);
      } finally {
        await manager.dispose();
      }
    });

    it("looks up one guild's series only when Norm requests it and resolves all named members first", async () => {
      const { ask, create, manager, playstyle, recentSeries, stats } = chat();
      const post = "111222333444555666";
      try {
        create.mockResolvedValueOnce(selectPlayers(["$self", "Sol"], "series", post)).mockResolvedValueOnce(textResponse("Two games."));
        await ask("How did Sol and I do in this series?", riley);
        expect(recentSeries.mock.calls).toEqual([["guild-1", [riley, sol], post]]);
        expect(toolResult(create.mock.calls[1][0])).toEqual({ status: "ok", series: { recordedGames: 2 } });
        create.mockResolvedValueOnce(selectPlayers([], "series")).mockResolvedValueOnce(textResponse("Two games in the newest series."));
        await ask("Tell me about the server's latest series.");
        expect(recentSeries).toHaveBeenLastCalledWith("guild-1", [], undefined);
        create.mockResolvedValueOnce(selectPlayers([`<@${outside}>`], "series")).mockResolvedValueOnce(textResponse("Which member?"));
        await ask("Review that player's series.");
        expect(toolResult(create.mock.calls[5][0]).status).toBe("needs_clarification");
        expect(recentSeries).toHaveBeenCalledTimes(2);
        expect(playstyle).not.toHaveBeenCalled();
        expect(stats).not.toHaveBeenCalled();
      } finally {
        await manager.dispose();
      }
    });

    it("compares playstyles using measured evidence for each member and continues the conversation without another lookup", async () => {
      const { ask, create, guild, manager, playstyle, stats } = chat();
      const rileyMention = `<@${riley}>`;
      stats.mockImplementation(async (_guild, player) => player === riley ? "18 goals" : "5 goals");
      function boostEvidence(lowBoost: number) {
        return {
          carSnapshots: { percentOfSnapshotsWithBoostBelow25: { average: lowBoost, samples: 180 } },
          coverage: { observedPlaytime: "3 minutes", recordingsSeen: 2, source: "recent uploads" },
        };
      }
      playstyle.mockImplementation(async (_guild, player) => boostEvidence(player === riley ? 12 : 64));
      const analysis = "Sol was low on boost in 64% of the samples. Those small pads on the way back are free, you know.";
      const followUp = "Try rotating through two small pads and see whether you're ready for the next challenge.";
      try {
        create.mockResolvedValueOnce(selectPlayers([rileyMention, "Sol"], "playstyle")).mockResolvedValueOnce(textResponse(analysis));
        const reply = await ask(`How do ${rileyMention} and Sol differ in playstyle?`, "comparison-player");
        expect(reply.deferReply).toHaveBeenCalledWith();
        expect(JSON.stringify(reply.editReply.mock.calls)).toContain(analysis);
        expect(stats.mock.calls.map(call => call.slice(0, 2))).toEqual([["guild-1", riley], ["guild-1", sol]]);
        expect(playstyle.mock.calls).toEqual([["guild-1", riley], ["guild-1", sol]]);
        expect(guild.members.search).toHaveBeenCalledWith(expect.objectContaining({ query: "Sol" }));
        const [[first], [continued]] = create.mock.calls;
        expect(toolResult(continued).players).toEqual([
          expect.objectContaining({ isRequester: false, label: "Riley", totals: "18 goals", playstyle: boostEvidence(12) }),
          expect.objectContaining({ isRequester: false, label: "Sol", totals: "5 goals", playstyle: boostEvidence(64) }),
        ]);
        create.mockResolvedValueOnce(textResponse(followUp));
        const follow = await ask("Fine, so what should Sol work on?", "teammate");
        expect(create).toHaveBeenCalledTimes(3);
        expect(first.conversation).toBe("guild-1-conversation");
        expect(continued.conversation).toBe(first.conversation);
        expect(create.mock.calls[2][0].conversation).toBe(first.conversation);
        expect(JSON.stringify(follow.editReply.mock.calls)).toContain(followUp);
        expect(stats).toHaveBeenCalledTimes(2);
        expect(playstyle).toHaveBeenCalledTimes(2);
      } finally {
        await manager.dispose();
      }
    });

    it.each([
      { name: "ambiguous", players: ["Blue"], prompt: "How many assists does Blue have?" },
      { name: "unknown", players: ["Nobody"], prompt: "How many saves does Nobody have?" },
      { name: "partial name", players: ["Ril"], prompt: "How many saves does Ril have?" },
      { name: "non-member", players: [`<@${outside}>`], prompt: `What are <@${outside}>'s goals?` },
      { name: "unresolved comparison", players: ["$self", "Nobody"], prompt: "Compare my goals and Nobody's." },
    ])("lets Norm ask about a $name target without reading any player's totals", async ({ name, players, prompt }) => {
      const { ask, create, manager, playstyle, stats } = chat();
      const question = "Which player did you mean? Give me their Discord mention.";
      try {
        create.mockResolvedValueOnce(selectPlayers(players, "playstyle")).mockResolvedValueOnce(textResponse(question));
        const reply = await ask(prompt, `missing-${name}`);
        expect(stats).not.toHaveBeenCalled();
        expect(playstyle).not.toHaveBeenCalled();
        expect(create).toHaveBeenCalledTimes(2);
        expect(toolResult(create.mock.calls[1][0])).toMatchObject({ status: "needs_clarification" });
        expect(reply.deferReply).toHaveBeenCalledWith();
        expect(JSON.stringify(reply.editReply.mock.calls)).toContain(question);
      } finally {
        await manager.dispose();
      }
    });

    it("recognizes an exact Discord username regardless of case", async () => {
      const { ask, create, manager, stats } = chat();
      try {
        create.mockResolvedValueOnce(selectPlayers(["RILEY123"])).mockResolvedValueOnce(textResponse("Riley scored 14 goals."));
        await ask("How many goals has RILEY123 scored?");
        expect(stats.mock.calls.map(call => call.slice(0, 2))).toEqual([["guild-1", riley]]);
      } finally {
        await manager.dispose();
      }
    });

    it("distinguishes two explicitly mentioned players with the same nickname", async () => {
      const { ask, create, manager, stats } = chat();
      const first = "<@333333333333333333>";
      const second = "<@444444444444444444>";
      stats.mockResolvedValueOnce("10 shots").mockResolvedValueOnce("4 shots");
      create.mockResolvedValueOnce(selectPlayers([first, second])).mockResolvedValueOnce(textResponse("The first player took more shots."));
      try {
        await ask(`Who has more shots, ${first} or ${second}?`);
        expect(toolResult(create.mock.calls[1][0]).players).toEqual([
          { isRequester: false, label: "Blue (@solstice)", member: first, totals: "10 shots", username: "solstice" },
          { isRequester: false, label: "Blue (@blue)", member: second, totals: "4 shots", username: "blue" },
        ]);
      } finally {
        await manager.dispose();
      }
    });

    it.each([[true, true], [false, true], [true, false]])(
      "lets ordinary conversation go straight to Norm without reading stats (enabled %s, configured %s)",
      async (enabled, configured) => {
        const { ask, create, manager, stats } = chat(enabled, configured);
        try {
          const answer = "Rotation means covering the space your teammate just left.";
          create.mockResolvedValueOnce(textResponse(answer));
          const reply = await ask("What is rotation in Rocket League?");
          expect(create).toHaveBeenCalledTimes(1);
          const request = create.mock.calls[0][0];
          const tool = expect.objectContaining({ name: lookup.name });
          if (enabled && configured) expect(request.tools).toContainEqual(tool);
          else expect(request.tools).not.toContainEqual(tool);
          expect(stats).not.toHaveBeenCalled();
          expect(reply.editReply).toHaveBeenCalledWith(answer);
        } finally {
          await manager.dispose();
        }
      }
    );

    it.each([true, false])("keeps cached explicitly private commands private during rollout (enabled %s)", async (enabled) => {
      const { ask, create, manager, stats } = chat(enabled);
      try {
        const reply = await ask("A private question", "older-client", [{ name: "private_stats", type: 5, value: true }]);
        expect(reply.reply).toHaveBeenCalledWith(expect.objectContaining({
          flags: MessageFlags.Ephemeral, content: expect.stringContaining("/norm"),
        }));
        expect(reply.deferReply).not.toHaveBeenCalled();
        expect(create).not.toHaveBeenCalled();
        expect(stats).not.toHaveBeenCalled();
      } finally {
        await manager.dispose();
      }
    });

    it.each([
      '{"userId":"another-player"}', '{"players":"123","detail":"totals"}',
      '{"players":[],"detail":"totals"}', '{"players":["$self"],"detail":"everything"}',
      ...[{ players: [] }, { players: ["$self", "Sol"] }, { seriesGame: 1, recent: 1 },
        { seriesGame: 6 }, { seriesGame: 0 }, { seriesPostId: riley }, { teamSize: 2.5 },
        { atSeconds: -1 }, { atSeconds: "36" }, { recent: 0 }, { recent: 101 },
        { detail: "series", recent: 1 }, { guild: "another" }, { gameKey: "hidden" }].map(options =>
        JSON.stringify({ players: ["$self"], detail: "coaching", ...options })),
    ])("returns malformed tool arguments to the model without a database read (%s)", async (args) => {
      const { ask, coaching, create, manager, stats, recentSeries } = chat();
      const message = "Which recorded stat do you want me to check?";
      create.mockResolvedValueOnce({ output: [{ ...lookup, arguments: args }], status: "completed", usage })
        .mockResolvedValueOnce(textResponse(message));
      try {
        const reply = await ask("How are my stats?");
        expect(stats).not.toHaveBeenCalled();
        expect(coaching).not.toHaveBeenCalled();
        expect(recentSeries).not.toHaveBeenCalled();
        expect(create).toHaveBeenCalledTimes(2);
        expect(toolResult(create.mock.calls[1][0])).toMatchObject({ status: "invalid_arguments" });
        expect(JSON.stringify(reply.editReply.mock.calls)).toContain(message);
      } finally {
        await manager.dispose();
      }
    });

    it("lets Norm handle failed lookups without exposing the database error", async () => {
      const { ask, create, manager, stats } = chat();
      const answer = "I couldn't get those stats right now.";
      stats.mockRejectedValueOnce(new Error("postgres-connection-detail"));
      create.mockResolvedValueOnce(selectPlayers(["$self"])).mockResolvedValueOnce(textResponse(answer));
      try {
        const reply = await ask("What were my shooting stats?");
        expect(stats).toHaveBeenCalledWith("guild-1", "player-1");
        expect(create).toHaveBeenCalledTimes(2);
        expect(toolResult(create.mock.calls[1][0])).toMatchObject({ status: "stats_unavailable" });
        expect(JSON.stringify(create.mock.calls)).not.toContain("postgres-connection-detail");
        expect(JSON.stringify(reply.editReply.mock.calls)).toContain(answer);
      } finally {
        await manager.dispose();
      }
    });

    it("closes an interrupted function call without looking up a previous speaker's stats", async () => {
      const { ask, create, createItems, listItems, manager, stats } = chat();
      const failure = Object.assign(new Error("No tool output found for function call pending"), { status: 400 });
      listItems.mockReturnValueOnce([
        { type: "function_call_output", call_id: "answered" },
        { ...lookup, call_id: "answered" }, { ...lookup, call_id: "pending" },
        { type: "message", role: "user" }, { ...lookup, call_id: "older-turn" },
      ]);
      create.mockRejectedValueOnce(failure).mockResolvedValueOnce(textResponse("Fresh conversation reply."));
      try {
        const reply = await ask("Tell me about kickoff rotations.", "next-speaker");
        expect(createItems).toHaveBeenCalledWith("guild-1-conversation", { items: [
          { type: "function_call_output", call_id: "pending", output: JSON.stringify({ status: "interrupted" }) },
        ] }, { maxRetries: 0 });
        expect(stats).not.toHaveBeenCalled();
        expect(create.mock.calls[0][0].input).toEqual(create.mock.calls[1][0].input);
        expect(reply.editReply).toHaveBeenCalledWith("Fresh conversation reply.");
      } finally {
        await manager.dispose();
      }
    });

    it("finishes a stats answer on its original conversation before rotating a spent budget", async () => {
      const { ask, charge, create, createConversation, manager, stats } = chat();
      charge.mockImplementation((_id, delta) => ({ ...delta, costMicros: 50_000_001 }));
      create.mockResolvedValueOnce(selectPlayers(["$self"])).mockResolvedValueOnce(textResponse("You have 14 goals."));
      try {
        const reply = await ask("How many goals have I scored?");
        expect(create.mock.calls.map(([request]) => request.conversation)).toEqual([
          "guild-1-conversation", "guild-1-conversation",
        ]);
        expect(create.mock.calls[1][0].tool_choice).toBe("none");
        expect(charge).toHaveBeenCalledTimes(2);
        expect(stats).toHaveBeenCalledTimes(1);
        expect(createConversation).toHaveBeenCalledTimes(1);
        expect(reply.editReply).toHaveBeenCalledWith("You have 14 goals.");
        expect(JSON.stringify(reply.followUp.mock.calls)).toContain("new conversation");
      } finally {
        await manager.dispose();
      }
    });
  });

  it("posts Rocket League totals publicly while keeping linking, unlinking and admin actions private", async () => {
    const config = { ...createConfig("guild-1"), rocketLeagueStats: false };
    const store = { getGuildConfig: () => config } as unknown as GuildConfigStore;
    const epicId = "0123456789abcdef0123456789abcdef";
    const player = `Epic|${epicId}|0`;
    const claimUrl = "https://relay.example.org/verify/epic-companion#test";
    const stats = {
      configured: true,
      start: jest.fn(),
      dispose: jest.fn(async () => undefined),
      authorize: jest.fn(async () => undefined),
      claimEpicAccount: jest.fn(async (): ReturnType<RocketStats["claimEpicAccount"]> => ({ player, url: claimUrl })),
      startVerification: jest.fn(async () => ({
        finishUrl: "https://relay.example.org/verify/finish#private-finish",
        id: "test-request",
        url: "https://relay.example.org/verify/test-request#private-start",
      })),
      finishVerification: jest.fn(async () => ({
        player: "Steam|76561198000000001|0", status: "confirmed", url: "https://relay.example.org/verify/companion#test",
      })),
      pair: jest.fn(async () => "private-test-code"),
      openAnalytics: jest.fn(async () => "https://relay.example.org/analytics#ticket"),
      updateDiscordUsername: jest.fn(async () => undefined),
      stats: jest.fn(async (_guild: string, _user: string, label?: string) =>
        label ? `Recorded Rocket League stats for ${label}` : "Your recorded Rocket League stats"),
      unlink: jest.fn(async () => undefined),
    };
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, store, new DiscordWorkScheduler(1, 0),
      undefined, undefined, undefined, stats as unknown as RocketStats);
    const editReply = jest.fn(async (_payload: { content: string; components?: ActionRowBuilder<ButtonBuilder>[] }) => undefined);
    async function command(
      action: string, admin = false, submitted: string | null = null, player?: { id: string; inGuild: boolean }
    ) {
      editReply.mockClear();
      const base = createSetupInteraction({ memberRoleNames: admin ? ["Bot Admin"] : [] });
      const interaction = {
        ...base,
        commandName: "rl",
        deferReply: jest.fn(async () => undefined),
        editReply,
        user: { id: "caller", username: "caller.name" },
        options: {
          getSubcommand: () => action,
          getUser: (name: string) => name === "player"
            ? (player ? { bot: false, id: player.id, username: "teammate" } : null)
            : { id: "verified", bot: false, username: "verified.name" },
          getMember: (name: string) => name === "player"
            ? (player?.inGuild ? { id: player.id, user: { bot: false, id: player.id } } : null)
            : { id: "verified" },
          getString: (name: string) => name === "epic_id" ? submitted : "Epic|123|0",
        },
      };
      await manager.handleSlashCommand(interaction as unknown as Parameters<typeof manager.handleSlashCommand>[0]);
      if (action === "stats") expect(interaction.deferReply).toHaveBeenCalledWith();
      else expect(interaction.deferReply).toHaveBeenCalledWith({ flags: MessageFlags.Ephemeral });
      return editReply.mock.lastCall![0].content;
    }
    try {
      expect(await command("stats")).toContain("disabled");
      expect(stats.stats).not.toHaveBeenCalled();
      expect(await command("analytics")).toContain("disabled");
      expect(stats.openAnalytics).not.toHaveBeenCalled();
      expect(await command("verify")).toContain("disabled");
      expect(await command("verify", false, epicId)).toContain("disabled");
      expect(stats.claimEpicAccount).not.toHaveBeenCalled();
      expect(stats.startVerification).not.toHaveBeenCalled();
      config.rocketLeagueStats = true;
      expect(await command("analytics")).toContain("personal link");
      expect(stats.openAnalytics).toHaveBeenCalledWith("guild-1", "caller");
      const signIn = await command("verify");
      expect(signIn.match(/^\d\. /gm)).toEqual(["1. ", "2. ", "3. "]);
      expect(signIn).toMatch(/Game Accounts\.\n[^\S\n]+If everything looks correct/);
      expect(signIn).toContain("**Sign in with Steam**");
      expect(editReply.mock.lastCall![0].components?.[0].toJSON().components).toMatchObject([
        { label: "1. Sign in", url: "https://relay.example.org/verify/test-request#private-start" },
        { label: "2. Confirm account", url: "https://relay.example.org/verify/finish#private-finish" },
        { label: "3. Get companion link", custom_id: "rl-verify:test-request" },
      ]);
      expect(stats.startVerification).toHaveBeenCalledWith("guild-1", "caller");
      expect(await command("verify", false, epicId)).toContain("self-reported Epic account");
      expect(stats.claimEpicAccount).toHaveBeenCalledWith("guild-1", "caller", epicId, "caller.name");
      expect(stats.startVerification).toHaveBeenCalledTimes(1);
      stats.claimEpicAccount.mockResolvedValueOnce({ code: "private-legacy-code", player });
      expect(await command("verify", false, epicId)).toContain("private-legacy-code");
      stats.claimEpicAccount.mockRejectedValueOnce(new Error("private-relay-error"));
      expect(await command("verify", false, epicId)).toBe("Could not link your Epic account. Please try again.");
      const button = {
        customId: "rl-verify:test-request", deferReply: jest.fn(), editReply: jest.fn(),
        guildId: "guild-1", user: { id: "caller", username: "caller.name" },
      };
      await manager.handleVerificationButton(button as unknown as Parameters<typeof manager.handleVerificationButton>[0]);
      expect(button.deferReply).toHaveBeenCalledWith({ flags: MessageFlags.Ephemeral });
      expect(stats.finishVerification).toHaveBeenCalledWith("guild-1", "caller", "test-request", "caller.name");
      const handoff = button.editReply.mock.calls[0][0];
      expect(handoff.content).toContain("76561198000000001");
      expect(handoff.content).toContain("@caller.name (`caller`)");
      expect(handoff.components[0].toJSON().components[0].url).toBe("https://relay.example.org/verify/companion#test");
      expect(await command("authorize")).toContain("Bot Admin");
      expect(stats.authorize).not.toHaveBeenCalled();
      await command("authorize", true);
      expect(stats.authorize).toHaveBeenCalledWith("guild-1", "verified", "Epic|123|0", "verified.name");
      expect(await command("pair")).toContain("private-test-code");
      expect(stats.pair).toHaveBeenCalledWith("guild-1", "caller", "caller.name");
      expect(await command("stats")).toContain("@caller.name (`caller`)");
      expect(stats.stats).toHaveBeenCalledWith("guild-1", "caller", "@caller.name (`caller`)");
      const picked = "111111111111111111";
      const pickedStats = await command("stats", false, null, { id: picked, inGuild: true });
      const pickedLabel = `@teammate (\`${picked}\`)`;
      expect(pickedStats).toContain(pickedLabel);
      expect(stats.stats).toHaveBeenLastCalledWith("guild-1", picked, pickedLabel);
      const count = stats.stats.mock.calls.length;
      await command("stats", false, null, { id: "888888888888888888", inGuild: false });
      expect(stats.stats).toHaveBeenCalledTimes(count);
      stats.stats.mockRejectedValueOnce(new Error("internal-database-detail"));
      const statsError = await command("stats");
      expect(statsError).toMatch(/try again/i);
      expect(statsError).not.toContain("internal-database-detail");
      stats.pair.mockRejectedValueOnce(new Error("private-error-payload"));
      expect(await command("pair")).not.toContain("private-error-payload");
      config.rocketLeagueStats = false;
      await command("unlink");
      expect(stats.unlink).toHaveBeenLastCalledWith("guild-1", "caller");
      await command("revoke");
      expect(stats.unlink).toHaveBeenCalledTimes(1);
      await command("revoke", true);
      expect(stats.unlink).toHaveBeenLastCalledWith("guild-1", "verified");
    } finally {
      await manager.dispose();
    }
  });
  it("prepares startup queue surfaces before registering slash commands and loading guild contexts", async () => {
    const calls: string[] = [];
    const runtimeManager = {
      initializeConfiguredGuilds: jest.fn(async () => {
        calls.push("initialize");
      }),
      prepareStartupQueueSurfaces: jest.fn(async () => {
        calls.push("prepare");
      }),
    } as unknown as GuildRuntimeManager;
    const registerSlashCommands = jest.fn(async () => {
      calls.push("register");
    });
    const readyClient = {
      guilds: {
        fetch: jest.fn(async () => {
          calls.push("fetch-guilds");
          return [{ id: "guild-1" }];
        }),
      },
      user: {
        id: "bot-user",
      },
    } as unknown as Client;
    const configStore = {
      getConfigPath: jest.fn(() => "config.json"),
    } as unknown as GuildConfigStore;
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await runClientReadyStartup({
        configStore,
        discordToken: "discord-token",
        readyClient,
        registerSlashCommands,
        runtimeManager,
      });

      expect(calls).toEqual(["prepare", "fetch-guilds", "register", "initialize"]);
      expect(registerSlashCommands).toHaveBeenCalledWith("bot-user", "discord-token", ["guild-1"]);
    } finally {
      infoSpy.mockRestore();
    }
  });

  it("formats interaction audit logs with the guild name when one is available", () => {
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      logInteractionAudit({
        action: "Join Queue",
        guildId: "guild-1",
        guildName: "Norm Central",
        reason: "joined the queue",
        status: "processed",
        username: "Destroyer",
      });

      expect(infoSpy).toHaveBeenCalledWith(
        expect.stringContaining("[Norm Central (guild-1)]")
      );
    } finally {
      infoSpy.mockRestore();
    }
  });

  it("falls back to the guild id in interaction audit logs when the guild name is unavailable", () => {
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      logInteractionAudit({
        action: "Join Queue",
        guildId: "guild-1",
        reason: "joined the queue",
        status: "processed",
        username: "Destroyer",
      });

      expect(infoSpy).toHaveBeenCalledWith(expect.stringContaining("[guild-1]"));
    } finally {
      infoSpy.mockRestore();
    }
  });

  it("continues initializing later guilds when an earlier guild context fails to load", async () => {
    const configs = [createConfigResult("guild-1"), createConfigResult("guild-2")];
    const configStore = {
      getGuildConfigResults: jest.fn(() => configs),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const loadedContext = createContext("guild-2");
    const errorSpy = jest.spyOn(console, "error").mockImplementation(() => undefined);

    try {
      jest
        .spyOn(
          manager as unknown as { createContext: (config: GuildInstanceConfig) => Promise<GuildContext> },
          "createContext"
        )
        .mockRejectedValueOnce(new Error("database unavailable"))
        .mockResolvedValueOnce(loadedContext);
      jest
        .spyOn(manager as unknown as { bootstrapContext: (context: GuildContext) => Promise<void> }, "bootstrapContext")
        .mockResolvedValue(undefined);

      await manager.initializeConfiguredGuilds();

      expect(errorSpy).toHaveBeenCalledTimes(1);
      expect((manager as unknown as { contexts: Map<string, GuildContext> }).contexts.get("guild-1")).toBeUndefined();
      expect((manager as unknown as { contexts: Map<string, GuildContext> }).contexts.get("guild-2")).toBe(
        loadedContext
      );
    } finally {
      errorSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("shares a startup guild load with interactions instead of bootstrapping twice", async () => {
    const config = {
      ...createConfigResult("guild-1"),
      config: {
        ...createConfig("guild-1"),
        apiStatusChannelId: "guild-1-status",
      },
    };
    const configStore = {
      getGuildConfigResult: jest.fn(() => config),
      getGuildConfigResults: jest.fn(() => [config]),
    } as unknown as GuildConfigStore;
    const apiStatusRegistration = createDeferred();
    const apiStatusRuntime = {
      isGuildRegistered: jest.fn(() => false),
      registerGuild: jest.fn(async () => await apiStatusRegistration.promise),
      unregisterGuild: jest.fn(),
    } as unknown as ApiStatusRuntime;
    const manager = new GuildRuntimeManager(
      {} as Client,
      {} as OpenAI,
      configStore,
      new DiscordWorkScheduler(1, 0),
      apiStatusRuntime
    );
    const context = createContext("guild-1");
    context.channels = {
      apiStatusChannel: createTextChannel("guild-1-status"),
      chatChannel: null,
      leaderboardChannel: createTextChannel("guild-1-leaderboard"),
      queueChannel: createTextChannel("guild-1-queue"),
    };
    context.repositories = {
      event: {
        ensureCurrentEvent: jest.fn(async () => ({ created: false, event: { name: "Default" } })),
      },
    } as unknown as GuildContext["repositories"];
    let ensureResolved = false;

    try {
      const createContextSpy = jest
        .spyOn(
          manager as unknown as { createContext: (guildConfig: GuildInstanceConfig) => Promise<GuildContext> },
          "createContext"
        )
        .mockResolvedValue(context);
      jest
        .spyOn(manager as unknown as { refreshLeaderboard: (guildContext: GuildContext) => Promise<void> }, "refreshLeaderboard")
        .mockResolvedValue(undefined);
      const refreshQueueSurfaceSpy = jest
        .spyOn(manager as unknown as { refreshQueueSurface: (guildContext: GuildContext) => Promise<void> }, "refreshQueueSurface")
        .mockResolvedValue(undefined);
      jest
        .spyOn(manager as unknown as { startQueueTimer: (guildContext: GuildContext) => void }, "startQueueTimer")
        .mockImplementation(() => undefined);

      const startupLoad = manager.initializeConfiguredGuilds();
      await flushPromises();
      expect(apiStatusRuntime.registerGuild).toHaveBeenCalledTimes(1);
      expect(refreshQueueSurfaceSpy).not.toHaveBeenCalled();

      const interactionLoad = manager.ensureContext("guild-1").then((loadedContext) => {
        ensureResolved = true;
        return loadedContext;
      });
      await flushPromises();

      expect(ensureResolved).toBe(false);
      expect(createContextSpy).toHaveBeenCalledTimes(1);

      apiStatusRegistration.resolve();

      await expect(interactionLoad).resolves.toBe(context);
      await startupLoad;

      expect(createContextSpy).toHaveBeenCalledTimes(1);
      expect(apiStatusRuntime.registerGuild).toHaveBeenCalledTimes(1);
      expect(refreshQueueSurfaceSpy).toHaveBeenCalledWith(context);
    } finally {
      apiStatusRegistration.resolve();
      await manager.dispose();
    }
  });

  it("skips a single unreadable stored guild config during startup without blocking later guilds", async () => {
    const configStore = {
      getGuildConfigResults: jest.fn(() => [
        {
          config: null,
          enabled: true,
          error: new Error("bad decrypt"),
          guildId: "guild-1",
        },
        createConfigResult("guild-2"),
      ]),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const errorSpy = jest.spyOn(console, "error").mockImplementation(() => undefined);
    const loadedContext = createContext("guild-2");

    try {
      jest
        .spyOn(
          manager as unknown as {
            loadContext: (config: GuildInstanceConfig) => Promise<{ context: GuildContext | null }>;
          },
          "loadContext"
        )
        .mockResolvedValue({
          context: loadedContext,
        } as { context: GuildContext | null });

      await manager.initializeConfiguredGuilds();

      expect(errorSpy).toHaveBeenCalledTimes(1);
      expect((manager as unknown as { contexts: Map<string, GuildContext> }).contexts.get("guild-2")).toBeUndefined();
      expect(
        (
          manager as unknown as {
            loadContext: jest.Mock;
          }
        ).loadContext
      ).toHaveBeenCalledTimes(1);
    } finally {
      errorSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("reports repeated guild initialization failures once and logs recovery when loading succeeds", async () => {
    const guildId = "guild-recovery";
    const context = createContext(guildId);
    const configStore = { getGuildConfigResult: () => createConfigResult(guildId) } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const error = Object.assign(new Error("Connection refused"), { code: "ECONNREFUSED" });
    manager["createContext"] = jest.fn().mockRejectedValueOnce(error).mockRejectedValueOnce(error).mockResolvedValue(context);
    manager["bootstrapContext"] = jest.fn().mockResolvedValue(undefined);
    const errors = jest.spyOn(console, "error").mockImplementation(() => undefined);
    const info = jest.spyOn(console, "info").mockImplementation(() => undefined);

    await expect(manager.ensureContext(guildId)).resolves.toBeNull();
    await expect(manager.ensureContext(guildId)).resolves.toBeNull();
    expect(errors).toHaveBeenCalledTimes(1);
    expect(errors).toHaveBeenCalledWith(expect.stringContaining("ECONNREFUSED"));
    await expect(manager.ensureContext(guildId)).resolves.toBe(context);
    expect(info).toHaveBeenCalledWith(expect.stringMatching(/Guild initialization recovered after 2/));
    await manager.dispose();
  });

  it("automatically loads a guild after temporary database downtime at startup", async () => {
    jest.useFakeTimers();
    const guildId = "guild-auto-recovery";
    const context = createContext(guildId);
    const config = createConfigResult(guildId);
    const configStore = {
      getGuildConfigResult: () => config, getGuildConfigResults: () => [config],
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const lost = Object.assign(new Error("Connection refused"), { code: "ECONNREFUSED" });
    const load = jest.fn().mockResolvedValue(context);
    manager["createContext"] = load;
    manager["bootstrapContext"] = jest.fn().mockRejectedValueOnce(lost).mockRejectedValueOnce(lost)
      .mockResolvedValue(undefined);
    const errors = jest.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      await manager.initializeConfiguredGuilds();
      expect(load).toHaveBeenCalledTimes(1);
      await jest.advanceTimersByTimeAsync(1999);
      expect(load).toHaveBeenCalledTimes(1);
      await jest.advanceTimersByTimeAsync(1);
      expect(load).toHaveBeenCalledTimes(2);
      await jest.advanceTimersByTimeAsync(4000);
      expect(load).toHaveBeenCalledTimes(3);
      expect(manager["contexts"].get(guildId)).toBe(context);
      await jest.advanceTimersByTimeAsync(60000);
      expect(load).toHaveBeenCalledTimes(3);
    } finally {
      await manager.dispose();
      errors.mockRestore();
      jest.useRealTimers();
    }
  });

  it("clears a stale stored queue message id when the message no longer exists", async () => {
    const configStore = {
      updateGuildRuntimeFields: jest.fn(),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const warningSpy = jest.spyOn(console, "warn").mockImplementation(() => undefined);
    const queueChannel = {
      guild: {
        name: "Guild guild-1",
      },
      messages: {
        fetch: jest.fn().mockRejectedValue({ code: 10008 }),
      },
    } as unknown as TextChannel;

    try {
      const result = await (
        manager as unknown as {
          restoreQueueMessage: (config: GuildInstanceConfig, channel: TextChannel) => Promise<Message | null>;
        }
      ).restoreQueueMessage(
        {
          ...createConfig("guild-1"),
          queueMessageId: "queue-message-1",
        },
        queueChannel
      );

      expect(result).toBeNull();
      expect(configStore.updateGuildRuntimeFields).toHaveBeenCalledWith("guild-1", {
        queueMessageId: null,
      });
    } finally {
      warningSpy.mockRestore();
    }
  });

  it.each([
    new Error("Discord connection timed out"),
    { code: 50001, status: 403 },
    { status: 404 },
  ])("keeps stored queue and leaderboard message IDs when fetching fails with %p", async (error) => {
    const configStore = { updateGuildRuntimeFields: jest.fn() } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const config = {
      ...createConfig("guild-1"),
      leaderboardMessageIds: ["leaderboard-1", "leaderboard-2"],
      queueMessageId: "queue-1",
    };
    const fetch = jest.fn().mockRejectedValue(error);
    const channel = { guild: { name: "Test guild" }, messages: { fetch } } as unknown as TextChannel;

    await expect(manager["restoreQueueMessage"](config, channel)).rejects.toBe(error);
    fetch.mockRejectedValueOnce({ code: 10008 });
    await expect(manager["restoreLeaderboardMessages"](config, channel)).rejects.toBe(error);
    expect(configStore.updateGuildRuntimeFields).not.toHaveBeenCalled();
    await manager.dispose();
  });

  it("temporarily replaces only tracked startup queue message components with a disabled wait button", async () => {
    const queueMessage = createTrackedQueueMessage();
    const queueChannel = createTextChannelWithQueueMessage(queueMessage);
    const config = {
      ...createConfig("guild-1"),
      queueMessageId: queueMessage.id,
    };
    const configStore = {
      getGuildConfigResults: jest.fn(() => [
        {
          config,
          enabled: true,
          guildId: "guild-1",
        },
      ]),
      updateGuildRuntimeFields: jest.fn(),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager(
      createClientWithChannel(queueChannel),
      {} as OpenAI,
      configStore,
      new DiscordWorkScheduler(1, 0)
    );

    try {
      await manager.prepareStartupQueueSurfaces();

      expect(queueMessage.edit).toHaveBeenCalledTimes(1);
      const payload = queueMessage.edit.mock.calls[0]?.[0] as {
        components: Array<{ toJSON: () => { components: Array<Record<string, unknown>> } }>;
        embeds?: unknown;
      };
      expect(payload.embeds).toBeUndefined();
      expect(payload.components).toHaveLength(1);

      const row = payload.components[0]!.toJSON();
      expect(row.components).toHaveLength(1);
      expect(row.components[0]).toMatchObject({
        custom_id: "queueStartupLoading",
        disabled: true,
        label: "Please Wait...",
        style: ButtonStyle.Secondary,
      });
    } finally {
      await manager.dispose();
    }
  });

  it("restores original queue components when startup fails after applying the wait button", async () => {
    const originalComponent = {
      components: [
        {
          custom_id: "joinQueue",
          label: "Join",
          style: ButtonStyle.Success,
          type: 2,
        },
      ],
      type: 1,
    };
    const queueMessage = createTrackedQueueMessage({
      components: [
        {
          toJSON: () => originalComponent,
        },
      ],
    });
    const queueChannel = createTextChannelWithQueueMessage(queueMessage);
    const config = {
      ...createConfig("guild-1"),
      queueMessageId: queueMessage.id,
    };
    const configStore = {
      getGuildConfigResults: jest.fn(() => [
        {
          config,
          enabled: true,
          guildId: "guild-1",
        },
      ]),
      updateGuildRuntimeFields: jest.fn(),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager(
      createClientWithChannel(queueChannel),
      {} as OpenAI,
      configStore,
      new DiscordWorkScheduler(1, 0)
    );
    const context = createContext("guild-1");
    const errorSpy = jest.spyOn(console, "error").mockImplementation(() => undefined);

    try {
      jest
        .spyOn(
          manager as unknown as { createContext: (guildConfig: GuildInstanceConfig) => Promise<GuildContext> },
          "createContext"
        )
        .mockResolvedValue(context);
      jest
        .spyOn(manager as unknown as { bootstrapContext: (guildContext: GuildContext) => Promise<void> }, "bootstrapContext")
        .mockRejectedValue(new Error("bootstrap failed"));

      await manager.prepareStartupQueueSurfaces();
      await manager.initializeConfiguredGuilds();

      expect(queueMessage.edit).toHaveBeenCalledTimes(2);
      expect(queueMessage.edit.mock.calls[1]?.[0]).toEqual({
        components: [originalComponent],
      });
    } finally {
      errorSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("persists only the surviving leaderboard message ids when some stored messages are stale", async () => {
    const configStore = {
      updateGuildRuntimeFields: jest.fn(),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const warningSpy = jest.spyOn(console, "warn").mockImplementation(() => undefined);
    const keptMessage = { id: "leaderboard-message-1" } as Message;
    const leaderboardChannel = {
      guild: {
        name: "Guild guild-1",
      },
      messages: {
        fetch: jest.fn(async (messageId: string) => {
          if (messageId === "leaderboard-message-1") {
            return keptMessage;
          }

          throw Object.assign(new Error("Unknown Message"), { code: 10008 });
        }),
      },
    } as unknown as TextChannel;

    try {
      const result = await (
        manager as unknown as {
          restoreLeaderboardMessages: (config: GuildInstanceConfig, channel: TextChannel) => Promise<Message[]>;
        }
      ).restoreLeaderboardMessages(
        {
          ...createConfig("guild-1"),
          leaderboardMessageIds: ["leaderboard-message-1", "leaderboard-message-2"],
        },
        leaderboardChannel
      );

      expect(result).toEqual([keptMessage]);
      expect(configStore.updateGuildRuntimeFields).toHaveBeenCalledWith("guild-1", {
        leaderboardMessageIds: ["leaderboard-message-1"],
      });
    } finally {
      warningSpy.mockRestore();
    }
  });

  it("persists a replacement leaderboard page when a later edit fails and keeps unresolved IDs", async () => {
    const context = createContext("guild-1");
    const ids = ["deleted", "temporarily-unavailable", "untouched"];
    context.config.leaderboardMessageIds = ids;
    const [deleted, unavailable, untouched] = ids.map((id) => createTrackedQueueMessage({ id }));
    const replacement = createTrackedQueueMessage({ id: "replacement" });
    deleted.edit.mockRejectedValue({ code: 10008 });
    const error = new Error("Discord connection interrupted");
    unavailable.edit.mockRejectedValueOnce(error);
    context.leaderboardMessages = [deleted, unavailable, untouched];
    context.channels.leaderboardChannel = { send: jest.fn(async () => replacement) } as unknown as TextChannel;
    const save = jest.fn((_guildId: string, fields: Partial<GuildInstanceConfig>) => ({ ...context.config, ...fields }));
    context.configStore = { updateGuildRuntimeFields: save } as unknown as GuildConfigStore;
    context.repositories = { leaderboard: { getPlayersStats: async () => [] } } as unknown as GuildContext["repositories"];
    jest.spyOn(MessageBuilder, "leaderboardMessage").mockReturnValue(ids.map((id) => ({ content: id })));
    const manager = new GuildRuntimeManager(context.client, context.openai, context.configStore, context.scheduler);

    await expect(manager["refreshLeaderboard"](context)).rejects.toBe(error);
    expect(save).toHaveBeenCalledWith(context.guildId, { leaderboardMessageIds: [replacement.id, unavailable.id, untouched.id] });
    expect(untouched.edit).not.toHaveBeenCalled();
    await manager["refreshLeaderboard"](context);
    expect(save).toHaveBeenCalledTimes(1);
    expect(context.channels.leaderboardChannel.send).toHaveBeenCalledTimes(1);
    await manager.dispose();
  });

  it("returns a config failure when reload cannot decrypt the stored guild config", async () => {
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: null,
        enabled: true,
        error: new Error("decrypt failed"),
        guildId: "guild-1",
      })),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const errorSpy = jest.spyOn(console, "error").mockImplementation(() => undefined);

    try {
      const result = await manager.reloadContext("guild-1");

      expect(result).toEqual({
        code: "config",
        message: "stored configuration could not be decrypted",
      });
      expect(errorSpy).toHaveBeenCalledTimes(1);
    } finally {
      errorSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("creates a default event during bootstrap when the guild database has none", async () => {
    const manager = new GuildRuntimeManager(
      {} as Client,
      {} as OpenAI,
      {} as GuildConfigStore,
      new DiscordWorkScheduler(1, 0)
    );
    const context = createContext("guild-1");
    const ensureCurrentEvent = jest.fn(async () => ({
      created: true,
      event: {
        endDate: null,
        id: 1,
        mmrMult: 1,
        name: "Default Event 123",
        startDate: new Date("2026-01-01T00:00:00.000Z"),
      },
    }));
    context.repositories = {
      event: {
        ensureCurrentEvent,
      },
    } as unknown as GuildContext["repositories"];

    const refreshLeaderboardSpy = jest
      .spyOn(
        manager as unknown as { refreshLeaderboard: (guildContext: GuildContext) => Promise<void> },
        "refreshLeaderboard"
      )
      .mockResolvedValue(undefined);
    const refreshQueueSurfaceSpy = jest
      .spyOn(
        manager as unknown as {
          refreshQueueSurface: (guildContext: GuildContext, players?: unknown) => Promise<void>;
        },
        "refreshQueueSurface"
      )
      .mockResolvedValue(undefined);
    const startQueueTimerSpy = jest
      .spyOn(manager as unknown as { startQueueTimer: (guildContext: GuildContext) => void }, "startQueueTimer")
      .mockImplementation(() => undefined);
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await (
        manager as unknown as {
          bootstrapContext: (guildContext: GuildContext) => Promise<void>;
        }
      ).bootstrapContext(context);

      expect(ensureCurrentEvent).toHaveBeenCalledTimes(1);
      expect(refreshLeaderboardSpy).toHaveBeenCalledWith(context);
      expect(refreshQueueSurfaceSpy).toHaveBeenCalledWith(context);
      expect(startQueueTimerSpy).toHaveBeenCalledWith(context);
      expect(infoSpy).toHaveBeenCalledWith(
        '[Guild guild-1 (guild-1)] No active event was found in the guild database. Created default event "Default Event 123".'
      );
    } finally {
      refreshLeaderboardSpy.mockRestore();
      refreshQueueSurfaceSpy.mockRestore();
      startQueueTimerSpy.mockRestore();
      infoSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("refreshes the queue surface on the minute even when no players expire", async () => {
    const manager = new GuildRuntimeManager(
      {} as Client,
      {} as OpenAI,
      {} as GuildConfigStore,
      new DiscordWorkScheduler(1, 0)
    );
    const context = createContext("guild-1");
    const queuedPlayers = [
      {
        id: "player-1",
        isCap: false,
        mmr: 100,
        name: "Player One",
        queueTime: DateTime.now().plus({ minutes: 30 }),
        team: null,
      },
    ];
    const release = jest.fn();
    context.queueMutex = {
      acquire: jest.fn(async () => release),
    } as unknown as GuildContext["queueMutex"];
    context.repositories = {
      queue: {
        getAllBallChasersInQueue: jest.fn(async () => queuedPlayers),
        removeBallChaserFromQueue: jest.fn(async () => undefined),
      },
    } as unknown as GuildContext["repositories"];

    const refreshQueueSurfaceSpy = jest
      .spyOn(
        manager as unknown as {
          refreshQueueSurface: (guildContext: GuildContext, players?: typeof queuedPlayers) => Promise<void>;
        },
        "refreshQueueSurface"
      )
      .mockResolvedValue(undefined);

    try {
      await (
        manager as unknown as {
          runQueueTimer: (guildContext: GuildContext) => Promise<void>;
        }
      ).runQueueTimer(context);

      expect(refreshQueueSurfaceSpy).toHaveBeenCalledWith(context, queuedPlayers);
      expect(release).toHaveBeenCalledTimes(1);
    } finally {
      refreshQueueSurfaceSpy.mockRestore();
      await manager.dispose();
    }
  });

  describe("setup authorization", () => {
    let configStore: {
      disableGuild: jest.Mock;
      getGuildConfigResult: jest.Mock;
      setGuildConfig: jest.Mock;
    };
    let fetchGuild: jest.Mock;
    let manager: GuildRuntimeManager;
    let reloadSpy: jest.SpyInstance;

    beforeEach(() => {
      configStore = {
        disableGuild: jest.fn(() => createConfig("guild-1")),
        getGuildConfigResult: jest.fn(() => createConfigResult("guild-1")),
        setGuildConfig: jest.fn(() => createConfig("guild-1")),
      };
      fetchGuild = jest.fn();
      const client = { guilds: { fetch: fetchGuild } } as unknown as Client;
      manager = new GuildRuntimeManager(
        client,
        {} as OpenAI,
        configStore as unknown as GuildConfigStore,
        new DiscordWorkScheduler(1, 0)
      );
      reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);
    });

    afterEach(async () => {
      reloadSpy.mockRestore();
      await manager.dispose();
    });

    it.each([
      { label: "Bot Admin role", memberRoleNames: ["Bot Admin"], subcommand: "set" as const },
      ...(["show", "disable"] as const).flatMap((subcommand) => [
        { hasManageGuild: true, label: "Manage Server", subcommand },
        { hasAdministrator: true, label: "Administrator", subcommand },
      ]),
    ])("allows $label to use /setup $subcommand", async (options) => {
      const interaction = createSetupInteraction({ hasManageGuild: false, memberRoleNames: [], ...options });

      await manager.handleSetupCommand(interaction);

      if (options.subcommand === "set") {
        expect(configStore.setGuildConfig).toHaveBeenCalledTimes(1);
        expect(reloadSpy).toHaveBeenCalledWith("guild-1");
        expect(interaction.editReply).toHaveBeenCalledWith("Guild configuration saved and runtime refreshed.");
      } else if (options.subcommand === "show") {
        expect(configStore.getGuildConfigResult).toHaveBeenCalledWith("guild-1");
        expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("Guild: guild-1"));
      } else {
        expect(configStore.disableGuild).toHaveBeenCalledWith("guild-1");
        expect(reloadSpy).toHaveBeenCalledWith("guild-1");
        expect(interaction.editReply).toHaveBeenCalledWith("Guild configuration disabled.");
      }
      expect(fetchGuild).not.toHaveBeenCalled();
    });

    it.each([
      ...(["set", "show", "disable"] as const).map((subcommand) => ({
        label: "ordinary member",
        subcommand,
      })),
      ...(["show", "disable"] as const).map((subcommand) => ({
        label: "Bot Admin role only",
        memberRoleNames: ["Bot Admin"],
        subcommand,
      })),
      ...["bot admin", "Bot Admin Helper", "BotAdmin"].map((roleName) => ({
        label: roleName,
        memberRoleNames: [roleName],
        subcommand: "set" as const,
      })),
      { label: "missing member", missingMember: true, subcommand: "set" as const },
      { hasManageGuild: true, label: "Manage Server without Bot Admin", subcommand: "set" as const },
      { hasAdministrator: true, label: "Administrator without Bot Admin", subcommand: "set" as const },
      ...[true, false].flatMap((enableRolePing) => [
        {
          booleans: { enable_role_ping: enableRolePing },
          hasManageGuild: true,
          label: `Manage Server changing role pings to ${enableRolePing}`,
          subcommand: "set" as const,
        },
        {
          booleans: { enable_role_ping: enableRolePing },
          hasAdministrator: true,
          label: `Administrator changing role pings to ${enableRolePing}`,
          subcommand: "set" as const,
        },
      ]),
      {
        guildRoles: [{ id: "bot-admin-id", name: "Bot Admin" }],
        label: "role name supplied as a raw role ID",
        memberRoleIds: ["Bot Admin"],
        subcommand: "set" as const,
      },
      {
        guildRoles: [{ id: "other-id", name: "Member" }],
        label: "unprivileged raw role ID",
        memberRoleIds: ["other-id"],
        subcommand: "set" as const,
      },
    ])("denies $label /setup $subcommand before accessing configuration", async (options) => {
      const interaction = createSetupInteraction({ hasManageGuild: false, memberRoleNames: [], ...options });

      await manager.handleSetupCommand(interaction);

      expect(interaction.editReply).toHaveBeenCalledWith(
        options.subcommand === "set"
          ? "You need the Bot Admin role to run /setup set."
          : `You need Manage Server permissions to run /setup ${options.subcommand}.`
      );
      expect(configStore.getGuildConfigResult).not.toHaveBeenCalled();
      expect(configStore.setGuildConfig).not.toHaveBeenCalled();
      expect(configStore.disableGuild).not.toHaveBeenCalled();
      expect(reloadSpy).not.toHaveBeenCalled();
      expect(fetchGuild).not.toHaveBeenCalled();
    });

    it.each([true, false])("resolves raw role IDs with a cached guild: %s", async (cachedGuild) => {
      const roles = [{ id: "bot-admin-id", name: "Bot Admin" }];
      const interaction = createSetupInteraction({
        guildRoles: cachedGuild ? roles : undefined,
        hasManageGuild: false,
        memberRoleIds: ["bot-admin-id"],
      });
      const fetchRoles = jest.fn(async () => new Collection(roles.map((role) => [role.id, role])));
      fetchGuild.mockResolvedValue({ roles: { fetch: fetchRoles } });

      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).toHaveBeenCalledTimes(1);
      expect(interaction.editReply).toHaveBeenCalledWith("Guild configuration saved and runtime refreshed.");
      if (cachedGuild) {
        expect(fetchGuild).not.toHaveBeenCalled();
        expect(interaction.guild?.roles.fetch).toHaveBeenCalledTimes(1);
      } else {
        expect(fetchGuild).toHaveBeenCalledWith("guild-1");
        expect(fetchRoles).toHaveBeenCalledTimes(1);
      }
    });

    it.each(["role fetch fails", "guild unavailable"])("denies raw role access when %s", async (failure) => {
      const interaction = createSetupInteraction({
        guildRoleFetchError: failure === "role fetch fails" ? new Error("Role fetch failed") : undefined,
        hasManageGuild: false,
        memberRoleIds: ["bot-admin-id"],
      });
      jest.spyOn(console, "warn").mockImplementation(() => undefined);
      fetchGuild.mockRejectedValue(new Error("Guild unavailable"));

      await manager.handleSetupCommand(interaction);

      expect(interaction.editReply).toHaveBeenCalledWith(
        "You need the Bot Admin role to run /setup set."
      );
      expect(configStore.getGuildConfigResult).not.toHaveBeenCalled();
      expect(configStore.setGuildConfig).not.toHaveBeenCalled();
      expect(configStore.disableGuild).not.toHaveBeenCalled();
      expect(reloadSpy).not.toHaveBeenCalled();
    });
  });

  it("allows first-time /setup set when all required fields are provided", async () => {
    const configStore = {
      getGuildConfigResult: jest.fn(() => null),
      setGuildConfig: jest.fn(() => createConfig("guild-1")),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      channels: {
        chat_channel: createTextChannel("guild-1-chat-new"),
        leaderboard_channel: createTextChannel("guild-1-leaderboard-new"),
        queue_channel: createTextChannel("guild-1-queue-new"),
      },
      strings: {
        database_url: "postgres:///guild-1-new",
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.getGuildConfigResult).toHaveBeenCalledWith("guild-1");
      expect(configStore.setGuildConfig).toHaveBeenCalledWith({
        rocketLeagueStats: false,
        enableRolePing: false,
        apiStatusChannelId: undefined,
        chatChannelId: "guild-1-chat-new",
        databaseUrl: "postgres:///guild-1-new",
        enabledMatchSizes: [2, 3],
        guildId: "guild-1",
        leaderboardChannelId: "guild-1-leaderboard-new",
        openAiConversationId: undefined,
        queueChannelId: "guild-1-queue-new",
      });
      expect(reloadSpy).toHaveBeenCalledWith("guild-1");
      expect(interaction.editReply).toHaveBeenCalledWith("Guild configuration saved and runtime refreshed.");
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("allows first-time /setup set without a chat channel", async () => {
    const configStore = {
      getGuildConfigResult: jest.fn(() => null),
      setGuildConfig: jest.fn(() => createConfig("guild-1")),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      channels: {
        leaderboard_channel: createTextChannel("guild-1-leaderboard-new"),
        queue_channel: createTextChannel("guild-1-queue-new"),
      },
      strings: {
        database_url: "postgres:///guild-1-new",
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).toHaveBeenCalledWith({
        rocketLeagueStats: false,
        enableRolePing: false,
        apiStatusChannelId: undefined,
        chatChannelId: undefined,
        databaseUrl: "postgres:///guild-1-new",
        enabledMatchSizes: [2, 3],
        guildId: "guild-1",
        leaderboardChannelId: "guild-1-leaderboard-new",
        openAiConversationId: undefined,
        queueChannelId: "guild-1-queue-new",
      });
      expect(interaction.editReply).toHaveBeenCalledWith("Guild configuration saved and runtime refreshed.");
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("requires the missing core fields on first-time /setup set", async () => {
    const configStore = {
      getGuildConfigResult: jest.fn(() => null),
      setGuildConfig: jest.fn(),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      channels: {
        leaderboard_channel: createTextChannel("guild-1-leaderboard-new"),
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).not.toHaveBeenCalled();
      expect(reloadSpy).not.toHaveBeenCalled();
      expect(interaction.editReply).toHaveBeenCalledWith(
        "This guild is not configured yet. Provide these required options: queue_channel, database_url."
      );
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("updates only the leaderboard channel when /setup set omits the other stored fields", async () => {
    const existingConfig = {
      ...createConfig("guild-1"),
      apiStatusChannelId: "guild-1-status-old",
      openAiConversationId: "conversation-1",
    };
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: existingConfig,
        enabled: true,
        guildId: "guild-1",
      })),
      setGuildConfig: jest.fn(() => existingConfig),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      channels: {
        leaderboard_channel: createTextChannel("guild-1-leaderboard-new"),
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).toHaveBeenCalledWith({
        rocketLeagueStats: false,
        enableRolePing: false,
        apiStatusChannelId: "guild-1-status-old",
        chatChannelId: "guild-1-chat",
        databaseUrl: "postgres:///guild-1",
        enabledMatchSizes: [2, 3],
        guildId: "guild-1",
        leaderboardChannelId: "guild-1-leaderboard-new",
        openAiConversationId: "conversation-1",
        queueChannelId: "guild-1-queue",
      });
      expect(interaction.editReply).toHaveBeenCalledWith("Guild configuration saved and runtime refreshed.");
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("updates only the database URL when /setup set omits the other stored fields", async () => {
    const existingConfig = {
      ...createConfig("guild-1"),
      apiStatusChannelId: "guild-1-status-old",
      openAiConversationId: "conversation-1",
    };
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: existingConfig,
        enabled: true,
        guildId: "guild-1",
      })),
      setGuildConfig: jest.fn(() => existingConfig),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      strings: {
        database_url: "postgres:///guild-1-replacement",
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).toHaveBeenCalledWith({
        rocketLeagueStats: false,
        enableRolePing: false,
        apiStatusChannelId: "guild-1-status-old",
        chatChannelId: "guild-1-chat",
        databaseUrl: "postgres:///guild-1-replacement",
        enabledMatchSizes: [2, 3],
        guildId: "guild-1",
        leaderboardChannelId: "guild-1-leaderboard",
        openAiConversationId: "conversation-1",
        queueChannelId: "guild-1-queue",
      });
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("updates only the API status channel when /setup set omits the other stored fields", async () => {
    const existingConfig = {
      ...createConfig("guild-1"),
      apiStatusChannelId: "guild-1-status-old",
    };
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: existingConfig,
        enabled: true,
        guildId: "guild-1",
      })),
      setGuildConfig: jest.fn(() => existingConfig),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      channels: {
        api_status_channel: createTextChannel("guild-1-status-new"),
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).toHaveBeenCalledWith({
        rocketLeagueStats: false,
        enableRolePing: false,
        apiStatusChannelId: "guild-1-status-new",
        chatChannelId: "guild-1-chat",
        databaseUrl: "postgres:///guild-1",
        enabledMatchSizes: [2, 3],
        guildId: "guild-1",
        leaderboardChannelId: "guild-1-leaderboard",
        openAiConversationId: undefined,
        queueChannelId: "guild-1-queue",
      });
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("enables and disables individual match tiers without overwriting omitted ones", async () => {
    const existingConfig = {
      ...createConfig("guild-1"),
      enabledMatchSizes: [2, 3],
    };
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: existingConfig,
        enabled: true,
        guildId: "guild-1",
      })),
      setGuildConfig: jest.fn(() => ({
        ...existingConfig,
        enabledMatchSizes: [3, 4],
      })),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      booleans: {
        enable_2v2: false,
        enable_4v4: true,
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).toHaveBeenCalledWith({
        rocketLeagueStats: false,
        enableRolePing: false,
        apiStatusChannelId: undefined,
        chatChannelId: "guild-1-chat",
        databaseUrl: "postgres:///guild-1",
        enabledMatchSizes: [3, 4],
        guildId: "guild-1",
        leaderboardChannelId: "guild-1-leaderboard",
        openAiConversationId: undefined,
        queueChannelId: "guild-1-queue",
      });
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("preserves stored match tiers when /setup set omits the tier toggles", async () => {
    const existingConfig = {
      ...createConfig("guild-1"),
      enabledMatchSizes: [1, 4, 6],
    };
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: existingConfig,
        enabled: true,
        guildId: "guild-1",
      })),
      setGuildConfig: jest.fn(() => existingConfig),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      channels: {
        queue_channel: createTextChannel("guild-1-queue-new"),
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).toHaveBeenCalledWith({
        rocketLeagueStats: false,
        enableRolePing: false,
        apiStatusChannelId: undefined,
        chatChannelId: "guild-1-chat",
        databaseUrl: "postgres:///guild-1",
        enabledMatchSizes: [1, 4, 6],
        guildId: "guild-1",
        leaderboardChannelId: "guild-1-leaderboard",
        openAiConversationId: undefined,
        queueChannelId: "guild-1-queue-new",
      });
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it.each([
    { stored: undefined, requested: undefined, expected: false },
    { stored: false, requested: true, expected: true },
    { stored: true, requested: false, expected: false },
    { stored: true, requested: undefined, expected: true },
    { stored: false, requested: undefined, expected: false },
  ])("merges role ping setting $stored with $requested as $expected", async ({ stored, requested, expected }) => {
    const existingConfig = { ...createConfig("guild-1"), enableRolePing: stored };
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({ config: existingConfig, enabled: true, guildId: "guild-1" })),
      setGuildConfig: jest.fn(() => existingConfig),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      booleans: requested === undefined ? {} : { enable_role_ping: requested },
      hasManageGuild: false,
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).toHaveBeenCalledWith(expect.objectContaining({ enableRolePing: expected }));
      expect(reloadSpy).toHaveBeenCalledWith("guild-1");
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("rejects disabling every match tier in /setup set", async () => {
    const existingConfig = {
      ...createConfig("guild-1"),
      enabledMatchSizes: [2],
    };
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: existingConfig,
        enabled: true,
        guildId: "guild-1",
      })),
      setGuildConfig: jest.fn(),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      booleans: {
        enable_2v2: false,
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).not.toHaveBeenCalled();
      expect(reloadSpy).not.toHaveBeenCalled();
      expect(interaction.editReply).toHaveBeenCalledWith("At least one match type must stay enabled.");
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("preserves the stored conversation id when /setup set omits conversation_id", async () => {
    const existingConfig = {
      ...createConfig("guild-1"),
      openAiConversationId: "conversation-keep",
    };
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: existingConfig,
        enabled: true,
        guildId: "guild-1",
      })),
      setGuildConfig: jest.fn(() => existingConfig),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      channels: {
        queue_channel: createTextChannel("guild-1-queue-new"),
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).toHaveBeenCalledWith({
        rocketLeagueStats: false,
        enableRolePing: false,
        apiStatusChannelId: undefined,
        chatChannelId: "guild-1-chat",
        databaseUrl: "postgres:///guild-1",
        enabledMatchSizes: [2, 3],
        guildId: "guild-1",
        leaderboardChannelId: "guild-1-leaderboard",
        openAiConversationId: "conversation-keep",
        queueChannelId: "guild-1-queue-new",
      });
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("returns an actionable error when stored setup data cannot be decrypted for a partial update", async () => {
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: null,
        enabled: true,
        error: new Error("decrypt failed"),
        guildId: "guild-1",
      })),
      setGuildConfig: jest.fn(),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      channels: {
        leaderboard_channel: createTextChannel("guild-1-leaderboard-new"),
      },
    });
    const reloadSpy = jest.spyOn(manager, "reloadContext").mockResolvedValue(null);

    try {
      await manager.handleSetupCommand(interaction);

      expect(configStore.setGuildConfig).not.toHaveBeenCalled();
      expect(reloadSpy).not.toHaveBeenCalled();
      expect(interaction.editReply).toHaveBeenCalledWith(
        "This guild already has stored setup data, but I couldn't read it. Check CONFIG_ENCRYPTION_KEY and rerun /setup set with queue_channel, leaderboard_channel, and database_url."
      );
    } finally {
      reloadSpy.mockRestore();
      await manager.dispose();
    }
  });

  it.each([true, false, undefined])("shows the current guild configuration and role ping setting %s", async (enableRolePing) => {
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: {
          ...createConfig("guild-1"),
          apiStatusChannelId: "guild-1-status",
          enableRolePing,
          openAiConversationId: "conversation-1",
          queueMessageId: "queue-message-1",
        },
        enabled: true,
        guildId: "guild-1",
      })),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = createSetupInteraction({
      subcommand: "show",
    });

    try {
      await manager.handleSetupCommand(interaction);

      expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("Match types: 2v2, 3v3"));
      expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining(`Role pings: ${enableRolePing ?? false}`));
      expect(interaction.editReply).toHaveBeenCalledWith(
        expect.stringContaining("Chat channel: guild-1-chat")
      );
    } finally {
      await manager.dispose();
    }
  });

  it("acknowledges disabled /6mans privately without loading the queue database", async () => {
    const configStore = {
      getGuildConfigResult: jest.fn(() => ({
        config: { ...createConfig("guild-1"), enableRolePing: false },
        enabled: true,
        guildId: "guild-1",
      })),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager({} as Client, {} as OpenAI, configStore, new DiscordWorkScheduler(1, 0));
    const interaction = {
      commandName: "6mans",
      deferReply: jest.fn(async () => undefined),
      editReply: jest.fn(async () => undefined),
      guild: { id: "guild-1" },
      guildId: "guild-1",
      id: "6mans-interaction",
      user: { id: "ordinary-member", username: "Player" },
    } as unknown as Parameters<GuildRuntimeManager["handleSlashCommand"]>[0];
    const ensureContextSpy = jest.spyOn(manager, "ensureContext");

    try {
      await manager.handleSlashCommand(interaction);

      expect(interaction.deferReply).toHaveBeenCalledWith({ flags: MessageFlags.Ephemeral });
      expect(interaction.editReply).toHaveBeenCalledWith(expect.stringContaining("6 Mans role notifications are disabled"));
      expect(ensureContextSpy).not.toHaveBeenCalled();
    } finally {
      ensureContextSpy.mockRestore();
      await manager.dispose();
    }
  });

  it("rejects /norm outside the configured chat channel", async () => {
    const manager = new GuildRuntimeManager(
      {} as Client,
      {} as OpenAI,
      {} as GuildConfigStore,
      new DiscordWorkScheduler(1, 0)
    );
    const context = createContext("guild-1");
    const interaction = {
      channelId: "wrong-channel",
      commandName: "norm",
      guildId: "guild-1",
      reply: jest.fn(async () => undefined),
      user: {
        username: "Destroyer",
      },
    } as unknown as Parameters<GuildRuntimeManager["handleSlashCommand"]>[0];
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      jest.spyOn(manager, "ensureContext").mockResolvedValue(context);

      await manager.handleSlashCommand(interaction);

      expect(interaction.reply).toHaveBeenCalledWith({
        content: "Use this command in <#guild-1-chat>.",
        flags: MessageFlags.Ephemeral,
      });
      expect(infoSpy).toHaveBeenCalledWith(expect.stringContaining("Destroyer | /norm | IGNORED | wrong channel"));
    } finally {
      infoSpy.mockRestore();
    }
  });

  it("rejects /norm when the guild has not configured an OpenAI chat channel yet", async () => {
    const manager = new GuildRuntimeManager(
      {} as Client,
      {} as OpenAI,
      {} as GuildConfigStore,
      new DiscordWorkScheduler(1, 0)
    );
    const context = createContext("guild-1");
    context.config.chatChannelId = undefined;
    const interaction = {
      channelId: "guild-1-chat",
      commandName: "norm",
      user: { username: "Destroyer" },
      guildId: "guild-1",
      reply: jest.fn(async () => undefined),
    } as unknown as Parameters<GuildRuntimeManager["handleSlashCommand"]>[0];

    jest.spyOn(manager, "ensureContext").mockResolvedValue(context);

    await manager.handleSlashCommand(interaction);

    expect(interaction.reply).toHaveBeenCalledWith({
      content: "This guild is missing its OpenAI chat channel. A Bot Admin needs to rerun /setup set.",
      flags: MessageFlags.Ephemeral,
    });
  });

  it("allows /norm in the configured chat channel", async () => {
    const manager = new GuildRuntimeManager(
      {} as Client,
      {} as OpenAI,
      {} as GuildConfigStore,
      new DiscordWorkScheduler(1, 0)
    );
    const context = createContext("guild-1");
    const interaction = {
      channelId: "guild-1-chat",
      commandName: "norm",
      deferReply: jest.fn(async () => undefined),
      guildId: "guild-1",
      options: { getBoolean: () => null },
      user: {
        username: "Destroyer",
      },
    } as unknown as Parameters<GuildRuntimeManager["handleSlashCommand"]>[0];
    const handlerSpy = jest.spyOn(EasterEggsController, "handleEasterEggSlashInteraction").mockResolvedValue(undefined);
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      jest.spyOn(manager, "ensureContext").mockResolvedValue(context);

      await manager.handleSlashCommand(interaction);

      expect(interaction.deferReply).toHaveBeenCalledTimes(1);
      expect(handlerSpy).toHaveBeenCalledWith(context, interaction, undefined);
      expect(infoSpy).toHaveBeenCalledWith(expect.stringContaining("Destroyer | /norm | PROCESSED | OpenAI"));
    } finally {
      infoSpy.mockRestore();
      handlerSpy.mockRestore();
    }
  });

  describe("/rl inspect", () => {
    function inspector() {
      const studio = {
        launchForGuild: jest.fn(async () => undefined),
        launchForPlayerStats: jest.fn(async () => undefined),
      };
      const configs = { getGuildConfigResult: jest.fn(() => createConfigResult("guild-1")) };
      const gate = new PrismaStudioAccessGate({ env: { PRISMA_STUDIO_PASSWORD: "studio-test" } });
      const manager = new GuildRuntimeManager(
        {} as Client, {} as OpenAI, configs as unknown as GuildConfigStore, new DiscordWorkScheduler(1, 0),
        undefined, studio as unknown as PrismaStudioManager, gate, {} as RocketStats
      );
      async function run(commandName = "rl", password = "studio-test", roleName = "Bot Admin") {
        const interaction = {
          commandName,
          deferReply: jest.fn(async () => undefined),
          editReply: jest.fn(async (_message: string) => undefined),
          guildId: "guild-1",
          id: "studio-test-interaction",
          member: { roles: { cache: new Collection([["role", { name: roleName }]]) } },
          options: {
            getString: jest.fn((name: string) => name === "password" ? password : null),
            getSubcommand: jest.fn(() => "inspect"),
          },
        };
        await manager.handleSlashCommand(interaction as unknown as Parameters<typeof manager.handleSlashCommand>[0]);
        expect(interaction.deferReply).toHaveBeenCalledWith({ flags: MessageFlags.Ephemeral });
        return interaction.editReply;
      }
      return { configs, run, studio };
    }

    it("opens the host stats database and shares its launch cooldown with /prisma", async () => {
      const { run, studio } = inspector();
      const reply = await run();
      expect(studio.launchForPlayerStats.mock.calls).toEqual([[]]);
      expect(reply).toHaveBeenCalledWith(expect.stringMatching(/NormPlayerStats.*host/i));
      expect(await run("prisma")).toHaveBeenCalledWith(expect.stringContaining("recently"));
      expect(studio.launchForGuild).not.toHaveBeenCalled();
    });

    it("requires the Bot Admin role, the host password and an enabled guild", async () => {
      const { configs, run, studio } = inspector();
      expect(await run("rl", "studio-test", "Moderator")).toHaveBeenCalledWith(expect.stringContaining("Bot Admin"));
      expect(await run("rl", "wrong")).toHaveBeenCalledWith(expect.stringContaining("rejected"));
      expect(configs.getGuildConfigResult).not.toHaveBeenCalled();
      configs.getGuildConfigResult.mockReturnValueOnce({ ...createConfigResult("guild-1"), enabled: false });
      expect(await run()).toHaveBeenCalledWith(expect.stringContaining("/setup set"));
      expect(studio.launchForPlayerStats).not.toHaveBeenCalled();
      expect(studio.launchForGuild).not.toHaveBeenCalled();
    });

    it("keeps a launch failure private and allows a retry", async () => {
      const { run, studio } = inspector();
      const consoleError = jest.spyOn(console, "error").mockImplementation(() => undefined);
      try {
        studio.launchForPlayerStats.mockRejectedValueOnce(new Error("postgresql://fixture.invalid/NormPlayerStats"));
        const reply = await run();
        expect(reply).toHaveBeenCalledWith(expect.stringContaining("could not be completed"));
        expect(JSON.stringify(reply.mock.calls)).not.toContain("fixture.invalid");
        await run();
        expect(studio.launchForPlayerStats).toHaveBeenCalledTimes(2);
      } finally {
        consoleError.mockRestore();
      }
    });
  });

  it("rejects /prisma for users who are not Bot Admins", async () => {
    const prismaStudioManager = {
      launchForGuild: jest.fn(async () => undefined),
    } as unknown as PrismaStudioManager;
    const manager = new GuildRuntimeManager(
      {} as Client,
      {} as OpenAI,
      {} as GuildConfigStore,
      new DiscordWorkScheduler(1, 0),
      undefined,
      prismaStudioManager
    );
    const interaction = {
      editReply: jest.fn(async () => undefined),
      guildId: "guild-1",
      id: "interaction-1",
      options: {
        getString: jest.fn(() => "secret"),
      },
      member: {
        roles: {
          cache: [],
        },
      },
    } as unknown as Parameters<GuildRuntimeManager["handlePrismaCommand"]>[0];

    await manager.handlePrismaCommand(interaction);

    expect(interaction.editReply).toHaveBeenCalledWith(
      "What do you think you're doing? Trying to run an admin command when you're not a Bot Admin. Typical."
    );
    expect(prismaStudioManager.launchForGuild as jest.Mock).not.toHaveBeenCalled();
  });

  it("launches Prisma Studio for the configured guild database without leaking the URL in Discord", async () => {
    const prismaStudioManager = {
      launchForGuild: jest.fn(async () => undefined),
    } as unknown as PrismaStudioManager;
    const prismaStudioAccessGate = {
      authorize: jest.fn(() => ({ allowed: true })),
      recordSuccessfulLaunch: jest.fn(),
    } as unknown as PrismaStudioAccessGate;
    const configStore = {
      getGuildConfigResult: jest.fn(() => createConfigResult("guild-1")),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager(
      {} as Client,
      {} as OpenAI,
      configStore,
      new DiscordWorkScheduler(1, 0),
      undefined,
      prismaStudioManager,
      prismaStudioAccessGate
    );
    const interaction = {
      editReply: jest.fn(async () => undefined),
      guildId: "guild-1",
      id: "interaction-2",
      options: {
        getString: jest.fn(() => "secret"),
      },
      member: {
        roles: {
          cache: [{ name: "Bot Admin" }],
          some: (predicate: (role: { name: string }) => boolean) => predicate({ name: "Bot Admin" }),
        },
      },
    } as unknown as Parameters<GuildRuntimeManager["handlePrismaCommand"]>[0];

    await manager.handlePrismaCommand(interaction);

    expect(prismaStudioAccessGate.authorize as jest.Mock).toHaveBeenCalledWith("secret");
    expect(prismaStudioAccessGate.recordSuccessfulLaunch as jest.Mock).toHaveBeenCalledTimes(1);
    expect(prismaStudioManager.launchForGuild as jest.Mock).toHaveBeenCalledWith(createConfig("guild-1"));
    expect(interaction.editReply).toHaveBeenCalledWith("Prisma Studio was launched on the host machine.");
    expect(interaction.editReply).not.toHaveBeenCalledWith(expect.stringContaining("postgresql://"));
  });

  it("rejects /prisma when the password gate denies the request", async () => {
    const prismaStudioManager = {
      launchForGuild: jest.fn(async () => undefined),
    } as unknown as PrismaStudioManager;
    const prismaStudioAccessGate = {
      authorize: jest.fn(() => ({
        allowed: false,
        message: "Prisma Studio request was rejected.",
        reason: "rejected",
      })),
      recordSuccessfulLaunch: jest.fn(),
    } as unknown as PrismaStudioAccessGate;
    const configStore = {
      getGuildConfigResult: jest.fn(() => createConfigResult("guild-1")),
    } as unknown as GuildConfigStore;
    const manager = new GuildRuntimeManager(
      {} as Client,
      {} as OpenAI,
      configStore,
      new DiscordWorkScheduler(1, 0),
      undefined,
      prismaStudioManager,
      prismaStudioAccessGate
    );
    const interaction = {
      editReply: jest.fn(async () => undefined),
      guildId: "guild-1",
      id: "interaction-3",
      options: {
        getString: jest.fn(() => "wrong"),
      },
      member: {
        roles: {
          cache: [{ name: "Bot Admin" }],
          some: (predicate: (role: { name: string }) => boolean) => predicate({ name: "Bot Admin" }),
        },
      },
    } as unknown as Parameters<GuildRuntimeManager["handlePrismaCommand"]>[0];

    await manager.handlePrismaCommand(interaction);

    expect(interaction.editReply).toHaveBeenCalledWith("Prisma Studio request was rejected.");
    expect(prismaStudioManager.launchForGuild as jest.Mock).not.toHaveBeenCalled();
    expect(prismaStudioAccessGate.recordSuccessfulLaunch as jest.Mock).not.toHaveBeenCalled();
  });
});
