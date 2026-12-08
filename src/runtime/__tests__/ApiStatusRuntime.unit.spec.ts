import { Collection, Message, TextChannel } from "discord.js";
import {
  ApiStatusCatalog,
  ServiceConfig,
  ServiceStatus,
  createUnknownServiceStatus,
} from "../../services/ApiStatusService";
import { ApiStatusRuntime } from "../ApiStatusRuntime";
import { DiscordWorkScheduler } from "../DiscordWorkScheduler";
import { reconcileKeyedTrackedMessages } from "../reconcileTrackedMessages";

type FakeMessage = Message & {
  delete: jest.Mock<Promise<void>, []>;
  edit: jest.Mock<Promise<Message>, [unknown]>;
};

type FakeChannel = TextChannel & {
  __sentMessages: FakeMessage[];
};

type EmbedPayload = {
  embeds: Array<{ toJSON: () => any }>;
};

function asEmbedPayload(value: unknown): EmbedPayload {
  return value as EmbedPayload;
}

function createEmbedPayload(footerText = "NormJS Status Incident", title = "Incident"): EmbedPayload {
  return {
    embeds: [
      {
        toJSON: () => ({
          footer: { text: footerText },
          title,
        }),
      },
    ],
  };
}

function createManagedMessage(id: string, channelId: string, footerText = "NormJS Status Summary | Page 1"): FakeMessage {
  let message: FakeMessage;
  message = {
    author: { id: "bot-user" },
    channelId,
    createdTimestamp: Date.now(),
    delete: jest.fn(async () => undefined),
    edit: jest.fn(async (payload) => {
      const embed = (payload as EmbedPayload).embeds?.[0];
      if (embed) {
        const nextFooterText = embed.toJSON().footer?.text ?? footerText;
        message.embeds = [{ footer: { text: nextFooterText } }] as Message["embeds"];
      }
      return message as unknown as Message;
    }),
    embeds: [{ footer: { text: footerText } }],
    id,
  } as unknown as FakeMessage;

  return message;
}

function createChannel(id: string, existingMessages: Message[] = []): FakeChannel {
  const sentMessages: FakeMessage[] = [];

  return {
    __sentMessages: sentMessages,
    client: { user: { id: "bot-user" } },
    id,
    messages: {
      fetch: jest.fn(async (options?: { before?: string; limit?: number }) => {
        const limit = options?.limit ?? 50;
        const sortedMessages = [...existingMessages].sort((left, right) => right.createdTimestamp - left.createdTimestamp);
        let startIndex = 0;
        if (options?.before) {
          const beforeIndex = sortedMessages.findIndex((message) => message.id === options.before);
          startIndex = beforeIndex >= 0 ? beforeIndex + 1 : sortedMessages.length;
        }

        const pageMessages = sortedMessages.slice(startIndex, startIndex + limit);
        const collection = new Collection<string, Message>();
        for (const message of pageMessages) {
          collection.set(message.id, message);
        }
        return collection;
      }),
    },
    send: jest.fn(async (payload) => {
      const embed = (payload as EmbedPayload).embeds?.[0];
      const footerText = embed?.toJSON().footer?.text ?? "NormJS Status Summary | Page 1";
      const message = createManagedMessage(`sent-${id}-${sentMessages.length + 1}`, id, footerText);
      sentMessages.push(message);
      return message;
    }),
  } as unknown as FakeChannel;
}

function createService(
  overrides: Partial<ServiceConfig> & Pick<ServiceConfig, "id" | "name" | "pageUrl" | "type">
): ServiceConfig {
  return {
    ...overrides,
  };
}

function createStatus(service: ServiceConfig, overrides: Partial<ServiceStatus> = {}): ServiceStatus {
  return {
    ...createUnknownServiceStatus(service, ""),
    lastChecked: new Date("2026-01-01T00:00:00.000Z"),
    ...overrides,
  };
}

function createCatalog(
  displayCategories: ApiStatusCatalog["displayCategories"],
  generalServices: Array<{ categoryName: string; service: ServiceConfig }>,
  awsRoot: ApiStatusCatalog["awsRoot"] = null,
  awsChildren: ApiStatusCatalog["awsChildren"] = []
): ApiStatusCatalog {
  return {
    awsChildren,
    awsRoot,
    displayCategories,
    generalServices,
  };
}

function estimateEmbedLength(embed: { toJSON?: () => any } | any): number {
  const json = typeof embed?.toJSON === "function" ? embed.toJSON() : embed;
  const titleLength = json.title?.length ?? 0;
  const descriptionLength = json.description?.length ?? 0;
  const footerLength = json.footer?.text?.length ?? 0;
  const fieldLength = Array.isArray(json.fields)
    ? json.fields.reduce(
        (total: number, field: { name?: string; value?: string }) =>
          total + (field.name?.length ?? 0) + (field.value?.length ?? 0),
        0
      )
    : 0;

  return titleLength + descriptionLength + footerLength + fieldLength;
}

async function flushScheduler(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
}

function createDeferred<T>(): {
  promise: Promise<T>;
  reject: (error?: unknown) => void;
  resolve: (value: T | PromiseLike<T>) => void;
} {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (error?: unknown) => void;
  const promise = new Promise<T>((innerResolve, innerReject) => {
    resolve = innerResolve;
    reject = innerReject;
  });

  return {
    promise,
    reject,
    resolve,
  };
}

describe("ApiStatusRuntime", () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it("fans out one shared status snapshot to multiple guild channels", async () => {
    const service = createService({
      id: "openai",
      name: "OpenAI",
      pageUrl: "https://status.openai.com/",
      type: "statuspage",
    });
    const catalog = createCatalog(
      [{ name: "Developer Tools", services: [service] }],
      [{ categoryName: "Developer Tools", service }]
    );
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog,
      checkService: async () => createStatus(service, { status: "operational" }),
      publishDebounceMs: 0,
    });
    const firstChannel = createChannel("channel-1");
    const secondChannel = createChannel("channel-2");

    try {
      expect(runtime.isGuildRegistered("guild-1", firstChannel.id)).toBe(false);
      await runtime.registerGuild("guild-1", firstChannel);
      await runtime.registerGuild("guild-2", secondChannel);

      expect(firstChannel.send).toHaveBeenCalledTimes(1);
      expect(secondChannel.send).toHaveBeenCalledTimes(1);
      expect(runtime.isGuildRegistered("guild-1", firstChannel.id)).toBe(true);
      expect(runtime.isGuildRegistered("guild-1", secondChannel.id)).toBe(false);
      expect(runtime.isGuildRegistered("guild-2", secondChannel.id)).toBe(true);
      runtime.unregisterGuild("guild-1");
      expect(runtime.isGuildRegistered("guild-1", firstChannel.id)).toBe(false);
      expect(runtime.isGuildRegistered("guild-2", secondChannel.id)).toBe(true);
    } finally {
      await runtime.dispose();
    }
  });

  it("replaces bot-owned managed status messages during startup self-heal", async () => {
    const service = createService({
      id: "openai",
      name: "OpenAI",
      pageUrl: "https://status.openai.com/",
      type: "statuspage",
    });
    const catalog = createCatalog(
      [{ name: "Developer Tools", services: [service] }],
      [{ categoryName: "Developer Tools", service }]
    );
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog,
      checkService: async () => createStatus(service, { status: "operational" }),
      publishDebounceMs: 0,
    });
    const existingMessage = createManagedMessage("existing-summary", "channel-1");
    const channel = createChannel("channel-1", [existingMessage]);

    try {
      await runtime.registerGuild("guild-1", channel);

      expect(existingMessage.delete).toHaveBeenCalledTimes(1);
      expect(channel.send).toHaveBeenCalledTimes(1);
    } finally {
      await runtime.dispose();
    }
  });

  it("retries only failed publications during unchanged polls and reports recovery once", async () => {
    const service = createService({ id: "test", name: "Test", pageUrl: "https://example.com", type: "generic" });
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Services", services: [service] }], [{ categoryName: "Services", service }]),
      checkService: async () => createStatus(service, { status: "operational" }),
      generalSweepMs: 10,
      retryMs: 100,
    });
    const healthy = createChannel("healthy");
    const offline = createChannel("offline");
    const error = new Error("Discord offline");
    const errorSpy = jest.spyOn(console, "error").mockImplementation(() => undefined);
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);
    const send = (offline.send as jest.Mock).mockRejectedValueOnce(error).mockRejectedValueOnce(error);

    try {
      await runtime.registerGuild("healthy", healthy);
      await runtime.registerGuild("offline", offline);
      const healthyMessage = healthy.__sentMessages[0]!;
      healthyMessage.edit.mockClear();

      await jest.advanceTimersByTimeAsync(99);
      expect(send).toHaveBeenCalledTimes(1);
      await jest.advanceTimersByTimeAsync(100);
      expect(send).toHaveBeenCalledTimes(2);
      expect(errorSpy).toHaveBeenCalledTimes(1);
      expect(infoSpy).not.toHaveBeenCalled();

      await jest.advanceTimersByTimeAsync(301);
      expect(send).toHaveBeenCalledTimes(3);
      expect(infoSpy).toHaveBeenCalledTimes(1);
      expect(healthyMessage.edit).not.toHaveBeenCalled();
      expect(offline.__sentMessages[0]!.edit).not.toHaveBeenCalled();

      send.mockRejectedValue(error);
      runtime.unregisterGuild("offline");
      await runtime.registerGuild("offline", offline);
      runtime.unregisterGuild("offline");
      await jest.advanceTimersByTimeAsync(500);
      expect(send).toHaveBeenCalledTimes(4);
    } finally {
      await runtime.dispose();
      errorSpy.mockRestore();
      infoSpy.mockRestore();
    }
  });

  it("reports a thrown service check once and recovers only after a usable poll", async () => {
    const service = createService({ id: "test", name: "Test", pageUrl: "https://example.com", type: "generic" });
    const timeout = new Error("Request timeout");
    const checkService = jest.fn()
      .mockRejectedValueOnce(timeout)
      .mockRejectedValueOnce(timeout)
      .mockResolvedValueOnce(createStatus(service, { status: "unknown" }))
      .mockResolvedValue(createStatus(service, { status: "operational" }));
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Services", services: [service] }], [{ categoryName: "Services", service }]),
      checkService,
      generalSweepMs: 50,
    });
    const errorSpy = jest.spyOn(console, "error").mockImplementation(() => undefined);
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await runtime.registerGuild("guild", createChannel("channel"));
      await jest.advanceTimersByTimeAsync(100);
      expect(checkService).toHaveBeenCalledTimes(3);
      expect(errorSpy).toHaveBeenCalledTimes(1);
      expect(infoSpy).not.toHaveBeenCalled();

      await jest.advanceTimersByTimeAsync(100);
      expect(checkService).toHaveBeenCalledTimes(5);
      expect(infoSpy).toHaveBeenCalledTimes(1);
    } finally {
      await runtime.dispose();
      errorSpy.mockRestore();
      infoSpy.mockRestore();
    }
  });

  it("backs off failed snapshot construction on a pending Discord retry and publishes the repaired snapshot", async () => {
    const service = createService({ id: "test", name: "Test", pageUrl: "https://example.com", type: "generic" });
    const healthy = createStatus(service, { status: "operational" });
    let status = healthy;
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Services", services: [service] }], [{ categoryName: "Services", service }]),
      checkService: async () => status,
      generalSweepMs: 50,
      publishDebounceMs: 1,
      retryMs: 100,
    });
    const build = jest.spyOn(runtime as unknown as { buildDisplayCategories(): unknown[] }, "buildDisplayCategories");
    const channel = createChannel("channel");
    const send = (channel.send as jest.Mock).mockRejectedValueOnce(new Error("Discord unavailable"));
    const errorSpy = jest.spyOn(console, "error").mockImplementation(() => undefined);
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);
    try {
      await runtime.registerGuild("guild", channel);
      const failBuild = () => {
        throw new Error("Test snapshot construction failure");
      };
      build.mockImplementationOnce(failBuild).mockImplementationOnce(failBuild);
      status = createStatus(service, {
        incidents: [{ id: "incident", name: "Incident", status: "identified" }],
        status: "partial_outage",
      });
      await jest.advanceTimersByTimeAsync(199);
      expect(build).toHaveBeenCalledTimes(2);
      expect(send).toHaveBeenCalledTimes(1);
      await jest.advanceTimersByTimeAsync(1);
      expect(build).toHaveBeenCalledTimes(3);
      expect(errorSpy).toHaveBeenCalledTimes(2);

      status = healthy;
      await jest.advanceTimersByTimeAsync(200);
      expect(build).toHaveBeenCalledTimes(4);
      expect(send).toHaveBeenCalledTimes(2);
      expect(infoSpy).toHaveBeenCalledTimes(2);
    } finally {
      await runtime.dispose();
      errorSpy.mockRestore();
      infoSpy.mockRestore();
    }
  });

  it.each(["unregister", "dispose"])("does not revive a pending registration after %s", async (operation) => {
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), { catalog: createCatalog([], []) });
    const channel = createChannel("channel");
    const pending = runtime.registerGuild("guild", channel);
    if (operation === "unregister") runtime.unregisterGuild("guild");
    else await runtime.dispose();
    await pending;

    expect(runtime.isGuildRegistered("guild", channel.id)).toBe(false);
    expect(channel.messages.fetch).not.toHaveBeenCalled();
    expect(channel.send).not.toHaveBeenCalled();
    await runtime.dispose();
  });

  it("waits for startup history and stale message cleanup to succeed before posting", async () => {
    const service = createService({ id: "test", name: "Test", pageUrl: "https://example.com", type: "generic" });
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Services", services: [service] }], [{ categoryName: "Services", service }]),
      checkService: async () => createStatus(service, { status: "operational" }),
      retryMs: 100,
    });
    const stale = createManagedMessage("old-summary", "channel");
    const channel = createChannel("channel", [stale]);
    const timeout = new Error("Discord request timed out");
    (channel.messages.fetch as jest.Mock).mockRejectedValueOnce(timeout);
    stale.delete.mockRejectedValueOnce(timeout).mockRejectedValueOnce(Object.assign(new Error(), { code: 10008 }));
    const errorSpy = jest.spyOn(console, "error").mockImplementation(() => undefined);
    const infoSpy = jest.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await runtime.registerGuild("guild", channel);
      expect(stale.delete).not.toHaveBeenCalled();
      expect(channel.send).not.toHaveBeenCalled();
      await jest.advanceTimersByTimeAsync(100);
      expect(stale.delete).toHaveBeenCalledTimes(1);
      expect(channel.send).not.toHaveBeenCalled();
      await jest.advanceTimersByTimeAsync(100);
      expect(channel.messages.fetch).toHaveBeenCalledTimes(3);
      expect(stale.delete).toHaveBeenCalledTimes(2);
      expect(channel.send).toHaveBeenCalledTimes(1);
      expect(infoSpy).toHaveBeenCalledTimes(1);
    } finally {
      await runtime.dispose();
      errorSpy.mockRestore();
      infoSpy.mockRestore();
    }
  });

  it("self-heals stale API status messages on startup before publishing a clean set", async () => {
    const service = createService({
      id: "openai",
      name: "OpenAI",
      pageUrl: "https://status.openai.com/",
      type: "statuspage",
    });
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Developer Tools", services: [service] }], [{ categoryName: "Developer Tools", service }]),
      checkService: async () => createStatus(service, { status: "operational" }),
      publishDebounceMs: 0,
    });
    const staleSummary = createManagedMessage("stale-summary", "channel-1");
    const staleIncident = createManagedMessage("stale-incident", "channel-1", "NormJS Status Incident");
    const channel = createChannel("channel-1", [staleSummary, staleIncident]);

    try {
      await runtime.registerGuild("guild-1", channel);

      expect(staleSummary.delete).toHaveBeenCalledTimes(1);
      expect(staleIncident.delete).toHaveBeenCalledTimes(1);
      expect(channel.send).toHaveBeenCalledTimes(1);
    } finally {
      await runtime.dispose();
    }
  });

  it("serializes concurrent guild registration so startup status messages are sent once", async () => {
    const service = createService({
      id: "openai",
      name: "OpenAI",
      pageUrl: "https://status.openai.com/",
      type: "statuspage",
    });
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog(
        [{ name: "Developer Tools", services: [service] }],
        [{ categoryName: "Developer Tools", service }]
      ),
      checkService: async () => createStatus(service, { status: "operational" }),
      publishDebounceMs: 0,
    });
    const channel = createChannel("channel-1");

    try {
      await Promise.all([runtime.registerGuild("guild-1", channel), runtime.registerGuild("guild-1", channel)]);

      expect(channel.messages.fetch).toHaveBeenCalledTimes(1);
      expect(channel.send).toHaveBeenCalledTimes(1);
    } finally {
      await runtime.dispose();
    }
  });

  it("retains created status messages when a later incident publish fails", async () => {
    const service = createService({
      id: "elastic",
      name: "Elastic Cloud",
      pageUrl: "https://status.elastic.co/",
      type: "statuspage",
    });
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Monitoring", services: [service] }], [{ categoryName: "Monitoring", service }]),
      checkService: async () =>
        createStatus(service, {
          description: "Elastic incident",
          incidents: [
            {
              created_at: "2026-04-04T18:00:00.000Z",
              id: "incident-1",
              incident_updates: [],
              name: "Elastic incident",
              shortlink: "https://status.elastic.co/incidents/incident-1",
              status: "identified",
            },
          ],
          status: "partial_outage",
        }),
      publishDebounceMs: 0,
    });
    const channel = createChannel("channel-1");
    const send = channel.send as jest.Mock;
    const defaultSend = send.getMockImplementation();
    let failedIncidentCreate = false;
    const errorSpy = jest.spyOn(console, "error").mockImplementation(() => undefined);

    try {
      send.mockImplementation(async (payload) => {
        const title = asEmbedPayload(payload).embeds?.[0]?.toJSON().title;
        if (title === "Incident - Elastic Cloud" && !failedIncidentCreate) {
          failedIncidentCreate = true;
          throw new Error("Discord send failed");
        }

        return await defaultSend!(payload);
      });

      await runtime.registerGuild("guild-1", channel);

      const summaryMessages = channel.__sentMessages.filter((message) =>
        message.embeds[0]?.footer?.text?.includes("NormJS Status Summary")
      );
      expect(summaryMessages).toHaveLength(1);
      expect(channel.__sentMessages).toHaveLength(1);

      await runtime.registerGuild("guild-1", channel);

      const summarySendCalls = send.mock.calls.filter((call) => {
        const title = asEmbedPayload(call[0]).embeds?.[0]?.toJSON().title;
        return typeof title === "string" && title.startsWith("API and Platform Status");
      });
      const incidentSendCalls = send.mock.calls.filter((call) => {
        const title = asEmbedPayload(call[0]).embeds?.[0]?.toJSON().title;
        return title === "Incident - Elastic Cloud";
      });

      expect(summarySendCalls).toHaveLength(1);
      expect(incidentSendCalls).toHaveLength(2);
      expect(summaryMessages[0]!.edit).toHaveBeenCalledTimes(1);
      expect(channel.__sentMessages).toHaveLength(2);
    } finally {
      errorSpy.mockRestore();
      await runtime.dispose();
    }
  });

  it("cleans up more than 50 pre-existing status messages on startup", async () => {
    const service = createService({
      id: "openai",
      name: "OpenAI",
      pageUrl: "https://status.openai.com/",
      type: "statuspage",
    });
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Developer Tools", services: [service] }], [{ categoryName: "Developer Tools", service }]),
      checkService: async () => createStatus(service, { status: "operational" }),
      publishDebounceMs: 0,
    });
    const existingMessages = Array.from({ length: 120 }, (_, index) => {
      const footerText = index % 2 === 0 ? "NormJS Status Summary | Page 1" : "NormJS Status Incident";
      const message = createManagedMessage(`managed-${index}`, "channel-1", footerText);
      message.createdTimestamp = index;
      return message;
    });
    const channel = createChannel("channel-1", existingMessages);

    try {
      await runtime.registerGuild("guild-1", channel);

      expect(channel.messages.fetch).toHaveBeenCalledTimes(2);
      for (const message of existingMessages) {
        expect(message.delete).toHaveBeenCalledTimes(1);
      }
    } finally {
      await runtime.dispose();
    }
  });

  it("renders the summary embed and collapses AWS child checks into one visible row", async () => {
    const awsRoot = createService({
      id: "aws",
      isGroupRoot: true,
      name: "AWS",
      pageUrl: "https://health.aws.amazon.com/health/status",
      type: "generic",
    });
    const awsChild = createService({
      groupId: "aws",
      id: "aws-ec2-us-east-1",
      name: "AWS ec2-us-east-1",
      pageUrl: "https://health.aws.amazon.com/health/status",
      type: "generic",
    });
    const zendesk = createService({
      id: "zendesk",
      name: "Zendesk",
      pageUrl: "https://status.zendesk.com/",
      type: "statuspage",
    });
    const lastpass = createService({
      id: "lastpass",
      name: "LastPass",
      pageUrl: "https://status.lastpass.com/",
      type: "statuspage",
    });
    const catalog = createCatalog(
      [
        {
          name: "Cloud Platforms",
          services: [awsRoot, zendesk, lastpass],
        },
      ],
      [
        { categoryName: "Cloud Platforms", service: zendesk },
        { categoryName: "Cloud Platforms", service: lastpass },
      ],
      { categoryName: "Cloud Platforms", service: awsRoot },
      [{ categoryName: "Cloud Platforms", service: awsChild }]
    );
    const checkService = jest.fn(async (service: ServiceConfig) => {
      switch (service.id) {
        case "aws":
        case "aws-ec2-us-east-1":
        case "zendesk":
          return createStatus(service, {
            description: service.id === "zendesk" ? "All Systems Operational" : "",
            status: "operational",
          });
        case "lastpass":
          return createStatus(service, {
            description: "Partially Degraded Service",
            status: "degraded_performance",
          });
        default:
          throw new Error(`Unexpected service ${service.id}`);
      }
    });
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      awsSweepMs: 3,
      catalog,
      checkService,
      generalSweepMs: 4,
      publishDebounceMs: 0,
    });
    const channel = createChannel("channel-1");

    try {
      await runtime.registerGuild("guild-1", channel);
      await jest.advanceTimersByTimeAsync(20);
      await flushScheduler();

      const summaryPayload =
        channel.__sentMessages[0].edit.mock.calls.at(-1)?.[0] ??
        (channel.send as jest.Mock).mock.calls.at(-1)?.[0];
      const summaryEmbed = summaryPayload.embeds[0].toJSON();

      expect(summaryEmbed.title).toBe("API and Platform Status (Page 1)");
      expect(summaryEmbed.description).toContain("Last updated:");
      expect(summaryEmbed.description).toContain("Operational:");
      expect(summaryEmbed.fields[0].name).toBe("Cloud Platforms");
      expect(summaryEmbed.fields[0].value.split("\n")).toEqual(["✅ AWS", "✅ Zendesk", "🟡 LastPass - Degraded"]);
    } finally {
      await runtime.dispose();
    }
  });

  it("shows one canonical row per service and keeps provider details in the incident card", async () => {
    const googleDescription = [
      "UPDATE: Some users are receiving duplicate notifications.",
      "Title: Google Calendar notifications",
      "Description: Events and invites continue to work normally.",
    ].join("\n");
    const googleIncidentUrl = "https://www.google.com/appsstatus/dashboard/incidents/calendar";
    const update = "A fix for duplicate notifications is rolling out.";
    const statuses: Array<Pick<ServiceStatus, "id" | "name" | "status" | "description" | "incidents">> = [
      { id: "storage", name: "  Cloud\r\n \t Storage  ", status: "operational", description: "Major outage" },
      { id: "search", name: "Search", status: "degraded_performance", description: "All systems operational" },
      { id: "voice", name: "Voice", status: "partial_outage", description: "Maintenance complete" },
      { id: "auth", name: "Identity", status: "major_outage", description: "A few requests are slow" },
      { id: "dns", name: "DNS", status: "under_maintenance", description: "All services online" },
      { id: "mail", name: "Mail", status: "unknown", description: "No known issues" },
      {
        id: "google",
        name: "Google Workspace",
        status: "advisory",
        description: googleDescription,
        incidents: [
          {
            id: "calendar",
            name: "Google Calendar notifications",
            shortlink: googleIncidentUrl,
            incident_updates: [{ body: update, created_at: "2026-01-01T01:00:00Z" }],
          },
        ],
      },
      { id: "region", name: "Regional " + "x".repeat(1300), status: "major_outage" },
    ];
    const services = statuses.map(({ id, name }) =>
      createService({
        id,
        name,
        pageUrl: `https://example.com/${id}`,
        type: "statuspage",
      })
    );
    const byId = new Map(statuses.map((status) => [status.id, status]));
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog(
        [{ name: "Services", services }],
        services.map((service) => ({ categoryName: "Services", service }))
      ),
      checkService: async (service) => createStatus(service, byId.get(service.id)),
    });
    const channel = createChannel("channel-1");

    try {
      await runtime.registerGuild("guild-1", channel);
      const embeds = (channel.send as jest.Mock).mock.calls.map(([payload]) => payload.embeds[0].toJSON());
      expect(embeds.map((embed) => embed.title)).toEqual([
        "API and Platform Status (Page 1)",
        "Incident - Google Workspace",
      ]);
      const [summary, incident] = embeds;
      const rows = summary.fields.flatMap((field: { value: string }) => field.value.split("\n"));
      expect(rows).toEqual([
        "✅ Cloud Storage",
        "🟡 Search - Degraded",
        "🟠 Voice - Partial outage",
        "🔴 Identity - Major outage",
        "🛠️ DNS - Maintenance",
        "⚪ Mail - Status unavailable",
        "🔵 Google Workspace - Service advisory",
        expect.stringMatching(/^🔴 Regional x+(?:…|\.{3})? - Major outage$/u),
      ]);
      expect(rows.at(-1).length).toBeLessThanOrEqual(1024);
      for (const count of ["Operational: 1", "Issues: 5", "Critical: 2", "Advisories: 1", "Unavailable: 1"]) {
        expect(summary.description).toContain(count);
      }
      expect(incident.description).toContain(`🔵 ${googleDescription}`);
      expect(incident.url).toBe(googleIncidentUrl);
      expect(incident.fields).toEqual([
        expect.objectContaining({
          name: "Google Calendar notifications",
          value: expect.stringContaining(googleIncidentUrl),
        }),
        expect.objectContaining({ name: "Updates", value: expect.stringContaining(update) }),
      ]);
    } finally {
      await runtime.dispose();
    }
  });

  it("keeps the last good service status on the first failed retry and marks it unavailable on the second failure", async () => {
    const service = createService({
      id: "openai",
      name: "OpenAI",
      pageUrl: "https://status.openai.com/",
      type: "statuspage",
    });
    const checkService = jest
      .fn<Promise<ServiceStatus>, [ServiceConfig]>()
      .mockResolvedValueOnce(createStatus(service, { status: "operational" }))
      .mockResolvedValueOnce(createStatus(service, { description: "Unreachable", status: "unknown" }))
      .mockResolvedValueOnce(createStatus(service, { description: "Unreachable", status: "unknown" }));
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Developer Tools", services: [service] }], [{ categoryName: "Developer Tools", service }]),
      checkService,
      generalSweepMs: 10,
      hotPollMs: 1_000,
      hotSpreadMs: 1,
      publishDebounceMs: 0,
      retryMs: 5,
    });
    const channel = createChannel("channel-1");

    try {
      await runtime.registerGuild("guild-1", channel);
      await jest.advanceTimersByTimeAsync(1);
      await flushScheduler();

      const editsAfterSuccess = channel.__sentMessages[0].edit.mock.calls.length;
      await jest.advanceTimersByTimeAsync(10);
      await flushScheduler();

      expect(channel.__sentMessages[0].edit.mock.calls.length).toBe(editsAfterSuccess);

      await jest.advanceTimersByTimeAsync(5);
      await flushScheduler();

      const finalPayload = asEmbedPayload(channel.__sentMessages[0].edit.mock.calls.at(-1)?.[0]);
      const finalEmbed = finalPayload.embeds[0].toJSON();

      expect(finalEmbed.fields[0].value).toBe("⚪ OpenAI - Status unavailable");
    } finally {
      await runtime.dispose();
    }
  });

  it("hot-rechecks non-operational services before the normal 15 minute sweep", async () => {
    const service = createService({
      id: "lastpass",
      name: "LastPass",
      pageUrl: "https://status.lastpass.com/",
      type: "statuspage",
    });
    const checkService = jest
      .fn<Promise<ServiceStatus>, [ServiceConfig]>()
      .mockResolvedValueOnce(
        createStatus(service, {
          description: "Partially Degraded Service",
          status: "degraded_performance",
        })
      )
      .mockResolvedValueOnce(createStatus(service, { status: "operational" }));
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog(
        [{ name: "Communication & Identity APIs", services: [service] }],
        [{ categoryName: "Communication & Identity APIs", service }]
      ),
      checkService,
      generalSweepMs: 10_000,
      hotPollMs: 5,
      hotSpreadMs: 1,
      publishDebounceMs: 0,
    });
    const channel = createChannel("channel-1");

    try {
      await runtime.registerGuild("guild-1", channel);
      const degradedPayload = asEmbedPayload((channel.send as jest.Mock).mock.calls.at(-1)?.[0]);
      expect(degradedPayload.embeds[0].toJSON().fields[0].value).toBe("🟡 LastPass - Degraded");

      await jest.advanceTimersByTimeAsync(6);
      await flushScheduler();

      const recoveredPayload = asEmbedPayload(channel.__sentMessages[0].edit.mock.calls.at(-1)?.[0]);
      expect(recoveredPayload.embeds[0].toJSON().fields[0].value).toBe("✅ LastPass");
    } finally {
      await runtime.dispose();
    }
  });

  it("keeps one incident card per service and edits it in place across polls", async () => {
    const service = createService({
      id: "elastic",
      name: "Elastic Cloud",
      pageUrl: "https://status.elastic.co/",
      type: "statuspage",
    });
    const firstStatus = createStatus(service, {
      description: "Connectivity disruption for AWS Bahrain (me-south-1)",
      incidents: [
        {
          created_at: "2026-04-04T18:00:00.000Z",
          id: "incident-1",
          incident_updates: [
            {
              body: "Initial update",
              created_at: "2026-04-04T18:00:00.000Z",
            },
          ],
          name: "Connectivity disruption for AWS Bahrain (me-south-1)",
          shortlink: "https://status.elastic.co/incidents/incident-1",
          status: "identified",
        },
      ],
      status: "partial_outage",
    });
    const secondStatus = createStatus(service, {
      description: "Connectivity disruption for AWS Bahrain (me-south-1)",
      incidents: [
        {
          created_at: "2026-04-04T18:00:00.000Z",
          id: "incident-1",
          incident_updates: [
            {
              body: "Follow-up update",
              created_at: "2026-04-04T18:05:00.000Z",
            },
            {
              body: "Initial update",
              created_at: "2026-04-04T18:00:00.000Z",
            },
          ],
          name: "Connectivity disruption for AWS Bahrain (me-south-1)",
          shortlink: "https://status.elastic.co/incidents/incident-1",
          status: "identified",
        },
      ],
      status: "partial_outage",
    });
    const checkService = jest
      .fn<Promise<ServiceStatus>, [ServiceConfig]>()
      .mockResolvedValueOnce(firstStatus)
      .mockResolvedValueOnce(secondStatus);
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Monitoring", services: [service] }], [{ categoryName: "Monitoring", service }]),
      checkService,
      generalSweepMs: 10,
      publishDebounceMs: 0,
    });
    const channel = createChannel("channel-1");

    try {
      await runtime.registerGuild("guild-1", channel);
      await jest.advanceTimersByTimeAsync(1);
      await flushScheduler();
      await jest.advanceTimersByTimeAsync(10);
      await flushScheduler();

      const incidentCreates = (channel.send as jest.Mock).mock.calls.filter(
        (call) => call[0].embeds[0].toJSON().title === "Incident - Elastic Cloud"
      );

      expect(incidentCreates).toHaveLength(1);
      expect(channel.__sentMessages[1].edit).toHaveBeenCalled();
    } finally {
      await runtime.dispose();
    }
  });

  const providerPage = "https://status.example.com/";
  const longestIncidentUrl = "https://example.com/".padEnd(1024 - "[Status Page]()".length, "x");
  it.each<[string, string, string, string | null]>([
    ["malformed shortlink", "not a URL", providerPage, providerPage],
    ["unsupported protocol", "ftp://example.com/item", "http://status.example.com/", "http://status.example.com/"],
    ["shortlink beyond the field limit", longestIncidentUrl + "x", providerPage, providerPage],
    ["shortlink at the field limit", longestIncidentUrl, providerPage, longestIncidentUrl],
    ["neither link usable", "data:text/plain,incident", longestIncidentUrl + "x", null],
  ])("publishes the summary and incident with %s", async (_case, shortlink, pageUrl, expectedUrl) => {
    const service = createService({ id: "provider", name: "Provider", pageUrl, type: "statuspage" });
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Cloud", services: [service] }], [{ categoryName: "Cloud", service }]),
      checkService: async () =>
        createStatus(service, {
          incidents: [{ id: "one", name: "Connectivity issue", shortlink }],
          status: "partial_outage",
        }),
    });
    const channel = createChannel("channel-1");
    try {
      await runtime.registerGuild("guild-1", channel);
      const embeds = (channel.send as jest.Mock).mock.calls.map(([payload]) => payload.embeds[0].toJSON());
      expect(embeds.map((embed) => embed.title)).toEqual(["API and Platform Status (Page 1)", "Incident - Provider"]);
      expect(embeds[1].fields[0].value).toBe(
        expectedUrl ? `[Status Page](${expectedUrl})` : "Status page link unavailable."
      );
      expect(embeds[1].url).toBe(expectedUrl ?? undefined);
    } finally {
      await runtime.dispose();
    }
  });

  it("renders one incident card for noisy services and summarizes older updates", async () => {
    const service = createService({
      id: "ibmsecurity",
      name: "IBM Security",
      pageUrl: "https://statuspage.ibmcloudsecurity.com/",
      type: "statuspage",
    });
    const incidentUpdates = Array.from({ length: 10 }, (_, index) => ({
      body: `Incident update ${index + 1} ${"x".repeat(120)}`,
      created_at: `2026-04-04T1${index}:00:00.000Z`,
    }));
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Monitoring", services: [service] }], [{ categoryName: "Monitoring", service }]),
      checkService: async () =>
        createStatus(service, {
          description: "US & EU - Issues with AI Chatbot",
          incidents: [
            {
              created_at: "2026-04-04T10:00:00.000Z",
              id: "incident-ibm-1",
              incident_updates: incidentUpdates,
              name: "US & EU - Issues with AI Chatbot",
              shortlink: "https://statuspage.ibmcloudsecurity.com/incidents/incident-ibm-1",
              status: "investigating",
            },
          ],
          status: "major_outage",
        }),
      generalSweepMs: 10,
      publishDebounceMs: 0,
    });
    const channel = createChannel("channel-1");

    try {
      await runtime.registerGuild("guild-1", channel);
      await jest.advanceTimersByTimeAsync(1);
      await flushScheduler();

      const incidentCreate = (channel.send as jest.Mock).mock.calls.find(
        (call) => call[0].embeds[0].toJSON().title === "Incident - IBM Security"
      );
      const incidentEmbed = incidentCreate?.[0].embeds[0].toJSON();

      expect(incidentEmbed).toBeDefined();
      expect(incidentEmbed.fields).toHaveLength(2);
      expect(incidentEmbed.fields[1].name).toBe("Updates (latest 3)");
      expect(incidentEmbed.fields[1].value).toContain("+7 older updates on the status page");
    } finally {
      await runtime.dispose();
    }
  });

  it("paginates all service rows in order within Discord's message and field limits", async () => {
    const services = Array.from({ length: 96 }, (_, index) =>
      createService({
        id: `service-${index}`,
        name: `Service ${index} - Worldwide document collaboration and file synchronization`,
        pageUrl: `https://example.com/${index}`,
        type: "statuspage",
      })
    );
    const categories = ["Cloud", "Hosting", "Communications"].map((name, index) => ({
      name,
      services: services.slice(index * 32, (index + 1) * 32),
    }));
    const catalog = createCatalog(
      categories,
      categories.flatMap(({ name, services: members }) => members.map((service) => ({ categoryName: name, service })))
    );
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog,
      checkService: async (service) => createStatus(service, { status: "degraded_performance" }),
      generalSweepMs: 80,
      publishDebounceMs: 0,
    });
    const channel = createChannel("channel-1");

    try {
      await runtime.registerGuild("guild-1", channel);
      const initialPages = (channel.send as jest.Mock).mock.calls.map(([payload]) => {
        expect(payload.embeds).toHaveLength(1);
        return payload.embeds[0].toJSON();
      });
      expect(initialPages.length).toBeGreaterThan(1);
      const rows = initialPages.flatMap((embed, index) => {
        expect(embed.title).toBe(`API and Platform Status (Page ${index + 1})`);
        return embed.fields.flatMap((field: { value: string }) => field.value.split("\n"));
      });
      expect(rows).toEqual(services.map((service) => `🟡 ${service.name} - Degraded`));
      await jest.advanceTimersByTimeAsync(200);
      await flushScheduler();

      const embeds = [
        ...(channel.send as jest.Mock).mock.calls.map((call) => call[0].embeds[0]),
        ...channel.__sentMessages.flatMap((message) =>
          message.edit.mock.calls.map((call) => asEmbedPayload(call[0]).embeds[0])
        ),
      ];

      for (const embed of embeds) {
        expect(estimateEmbedLength(embed)).toBeLessThanOrEqual(6000);
        const fields = embed.toJSON().fields;
        expect(fields.length).toBeLessThanOrEqual(25);
        for (const field of fields) {
          expect(field.name.length).toBeLessThanOrEqual(256);
          expect(field.value.length).toBeLessThanOrEqual(1024);
        }
      }
    } finally {
      await runtime.dispose();
    }
  });

  it("uses Norm's last checked time in incident embeds instead of the provider incident timestamp", async () => {
    const service = createService({
      id: "linode",
      name: "Linode",
      pageUrl: "https://status.linode.com/",
      type: "statuspage",
    });
    const lastChecked = new Date("2026-04-04T21:00:00.000Z");
    const incidentCreatedAt = "2026-01-01T00:00:00.000Z";
    const catalog = createCatalog(
      [{ name: "Hosting & DNS / CDN", services: [service] }],
      [{ categoryName: "Hosting & DNS / CDN", service }]
    );
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog,
      checkService: async () =>
        createStatus(service, {
          description: "Service Issue - GPU and VPU Booting issues",
          incidents: [
            {
              created_at: incidentCreatedAt,
              id: "incident-1",
              incident_updates: [
                {
                  body: "We are investigating this issue.",
                  created_at: incidentCreatedAt,
                },
              ],
              name: "Service Issue - GPU and VPU Booting issues",
              shortlink: "https://status.linode.com/incidents/incident-1",
              status: "investigating",
            },
          ],
          lastChecked,
          status: "degraded_performance",
        }),
      generalSweepMs: 1,
      publishDebounceMs: 0,
    });
    const channel = createChannel("channel-1");

    try {
      await runtime.registerGuild("guild-1", channel);
      await jest.advanceTimersByTimeAsync(5);
      await flushScheduler();

      const allEmbeds = [
        ...(channel.send as jest.Mock).mock.calls.map((call) => call[0].embeds[0].toJSON()),
        ...channel.__sentMessages.flatMap((message) =>
          message.edit.mock.calls.map((call) => asEmbedPayload(call[0]).embeds[0].toJSON())
        ),
      ];
      const incidentEmbed = allEmbeds.find((embed) => embed.title === "Incident - Linode");

      expect(incidentEmbed).toBeDefined();
      expect(incidentEmbed.description).toContain(
        `Last updated: <t:${Math.floor(lastChecked.getTime() / 1000)}:R>`
      );
      expect(incidentEmbed.description).not.toContain(
        `Last updated: <t:${Math.floor(new Date(incidentCreatedAt).getTime() / 1000)}:R>`
      );
    } finally {
      await runtime.dispose();
    }
  });

  it("deletes duplicate tracked messages that share the same reconciliation key", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    const channel = createChannel("channel-1");
    const firstMessage = createManagedMessage("incident-1", "channel-1", "NormJS Status Incident");
    const duplicateMessage = createManagedMessage("incident-2", "channel-1", "NormJS Status Incident");

    const nextMessages = await reconcileKeyedTrackedMessages({
      channel,
      labelPrefix: "api-status:guild-1",
      payloads: [
        {
          key: "incident:service:elastic",
          payload: createEmbedPayload("NormJS Status Incident", "Incident - Elastic Cloud"),
        },
      ],
      priority: "low",
      scheduler,
      trackedMessages: [
        { key: "incident:service:elastic", message: firstMessage },
        { key: "incident:service:elastic", message: duplicateMessage },
      ],
    });

    expect(firstMessage.edit).toHaveBeenCalledTimes(1);
    expect(duplicateMessage.delete).toHaveBeenCalledTimes(1);
    expect(nextMessages).toHaveLength(1);
    expect(nextMessages[0]?.message).toBe(firstMessage);
  });

  it("serializes overlapping publish passes so one incident key cannot be posted twice", async () => {
    const service = createService({
      id: "elastic",
      name: "Elastic Cloud",
      pageUrl: "https://status.elastic.co/",
      type: "statuspage",
    });
    const firstStatus = createStatus(service, {
      description: "Elastic incident 1",
      incidents: [
        {
          created_at: "2026-04-04T18:00:00.000Z",
          id: "incident-1",
          incident_updates: [],
          name: "Elastic incident 1",
          shortlink: "https://status.elastic.co/incidents/incident-1",
          status: "identified",
        },
      ],
      status: "partial_outage",
    });
    const secondStatus = createStatus(service, {
      description: "Elastic incident 1 updated",
      incidents: [
        {
          created_at: "2026-04-04T18:00:00.000Z",
          id: "incident-1",
          incident_updates: [
            {
              body: "Updated incident body",
              created_at: "2026-04-04T18:05:00.000Z",
            },
          ],
          name: "Elastic incident 1",
          shortlink: "https://status.elastic.co/incidents/incident-1",
          status: "identified",
        },
      ],
      status: "partial_outage",
    });
    const secondIncident = secondStatus.incidents?.[0];
    const thirdStatus = {
      ...secondStatus,
      incidents: secondIncident
        ? [
            {
              ...secondIncident,
              incident_updates: [
                {
                  body: "Second follow-up body",
                  created_at: "2026-04-04T18:10:00.000Z",
                },
                ...(secondIncident.incident_updates ?? []),
              ],
            },
          ]
        : [],
    };
    const runtime = new ApiStatusRuntime(new DiscordWorkScheduler(1, 0), {
      catalog: createCatalog([{ name: "Monitoring", services: [service] }], [{ categoryName: "Monitoring", service }]),
      checkService: async () => firstStatus,
      generalSweepMs: 5,
      publishDebounceMs: 0,
    });
    const channel = createChannel("channel-1");
    const blockedSummaryEdit = createDeferred<Message>();
    let summaryEditReleased = false;

    try {
      await runtime.registerGuild("guild-1", channel);
      const originalSend = channel.send as jest.Mock;
      const summaryMessage = channel.__sentMessages.find(
        (message) => message.embeds[0]?.footer?.text?.includes("NormJS Status Summary")
      );
      const incidentMessage = channel.__sentMessages.find(
        (message) => message.embeds[0]?.footer?.text === "NormJS Status Incident"
      );
      expect(summaryMessage).toBeDefined();
      expect(incidentMessage).toBeDefined();
      (summaryMessage!.edit as jest.Mock).mockImplementation(async () => {
        return await blockedSummaryEdit.promise;
      });

      const record = (
        runtime as unknown as {
          recordsById: Map<string, { displayed: ServiceStatus }>;
          publishAllGuilds: () => Promise<void>;
        }
      ).recordsById.get(service.id);
      expect(record).toBeDefined();

      record!.displayed = secondStatus;
      const firstPublish = (runtime as unknown as { publishAllGuilds: () => Promise<void> }).publishAllGuilds();
      await flushScheduler();
      expect(summaryMessage!.edit).toHaveBeenCalledTimes(1);

      record!.displayed = thirdStatus;
      await (runtime as unknown as { publishAllGuilds: () => Promise<void> }).publishAllGuilds();

      summaryEditReleased = true;
      blockedSummaryEdit.resolve(summaryMessage as unknown as Message);
      await firstPublish;
      await flushScheduler();
      await jest.advanceTimersByTimeAsync(0);
      await flushScheduler();

      const incidentCreates = originalSend.mock.calls.filter((call) => {
        const embed = asEmbedPayload(call[0]).embeds?.[0];
        return embed?.toJSON().title === "Incident - Elastic Cloud";
      });

      expect(incidentCreates).toHaveLength(1);
      expect(incidentMessage!.edit).toHaveBeenCalled();
    } finally {
      const summaryMessage =
        channel.__sentMessages.find((message) => message.embeds[0]?.footer?.text?.includes("NormJS Status Summary")) ??
        createManagedMessage("elastic-cleanup-summary", "channel-1", "NormJS Status Summary | Page 1");
      if (!summaryEditReleased) {
        summaryEditReleased = true;
        blockedSummaryEdit.resolve(summaryMessage as unknown as Message);
      }
      await runtime.dispose();
    }
  });
});
