import { ChatInputCommandInteraction } from "discord.js";
import fs from "fs";
import os from "os";
import path from "path";
import OpenAI from "openai";
import type { ConversationUsage, GuildConfigStore } from "../../runtime/GuildConfigStore";
import { DiscordWorkScheduler } from "../../runtime/DiscordWorkScheduler";
import { GuildContext, GuildInstanceConfig } from "../../runtime/types";
import { handleEasterEggSlashInteraction } from "../EasterEggs";

type TestAttachment = {
  contentType?: string | null;
  size: number;
  url: string;
};

type TestConversationItem = {
  content: Array<Record<string, unknown>>;
  id: string;
  role?: "user";
  type: "message";
};

function createUnattributedFileDownloadError() {
  return new OpenAI.BadRequestError(
    400,
    { code: "invalid_value", message: "Error while downloading file. Upstream status code: 404." },
    undefined,
    new Headers()
  );
}

function createOpenAIDownloadError(url: string, upstreamStatus = 404) {
  const error = new Error(`400 Error while downloading ${url}. Upstream status code: ${upstreamStatus}.`) as Error & {
    code: string;
    status: number;
  };
  error.code = "invalid_value";
  error.status = 400;
  return error;
}

function tokenUsage(input = 40, output = 10, cached = 0) {
  return {
    input_tokens: input,
    input_tokens_details: { cached_tokens: cached },
    output_tokens: output,
    output_tokens_details: { reasoning_tokens: 0 },
    total_tokens: input + output,
  };
}

type TestResponse = {
  model: string;
  output?: Array<Record<string, unknown>>;
  output_text?: string;
  usage: ReturnType<typeof tokenUsage>;
};

function textResponse(text: string, usage = tokenUsage()): TestResponse {
  return { model: "gpt-6.2-astra", output_text: text, usage };
}

function createNormContext(
  response: Partial<TestResponse> = { output_text: "I read it." },
  conversationItems: TestConversationItem[] = []
) {
  const responsesCreate = jest.fn(
    async (_payload: Record<string, unknown>, _options: { maxRetries: number }): Promise<TestResponse> => ({
      model: "gpt-6.2-astra",
      usage: tokenUsage(),
      ...response,
    })
  );
  const conversationsRetrieve = jest.fn(async (id: string) => ({ id }));
  const conversationsItemsDelete = jest.fn(async () => ({ id: "conversation-1" }));
  const conversationsItemsList = jest.fn(() => conversationItems);
  let storedConfig = {
    guildId: "guild-1",
    openAiConversationId: "conversation-1",
  } as GuildInstanceConfig;
  const usageByConversation = new Map<string, ConversationUsage>();
  const getConversationUsage = jest.fn(
    (id: string): ConversationUsage => ({
      ...(usageByConversation.get(id) ?? { tokens: 0, costMicros: 0 }),
    })
  );
  const addConversationUsage = jest.fn((id: string, delta: ConversationUsage): ConversationUsage => {
    const previous = getConversationUsage(id);
    const total: ConversationUsage = {
      tokens: previous.tokens + delta.tokens,
      costMicros: previous.costMicros + delta.costMicros,
    };
    if (previous.unpriced || delta.unpriced) total.unpriced = true;
    usageByConversation.set(id, total);
    return { ...total };
  });
  const replaceConversationIfCurrent = jest.fn((guildId: string, expectedId: string | undefined, newId: string) => {
    if (guildId !== storedConfig.guildId) throw new Error("Unknown guild");
    if (storedConfig.openAiConversationId === expectedId)
      storedConfig = { ...storedConfig, openAiConversationId: newId };
    return { ...storedConfig };
  });
  const configStore = {
    addConversationUsage,
    getConversationUsage,
    getGuildConfig: jest.fn((guildId: string) => (guildId === storedConfig.guildId ? { ...storedConfig } : null)),
    replaceConversationIfCurrent,
    updateGuildRuntimeFields: jest.fn((_guildId: string, fields: { openAiConversationId: string | null }) => {
      storedConfig = { ...storedConfig, openAiConversationId: fields.openAiConversationId ?? undefined };
      return { ...storedConfig };
    }),
  };
  let nextConversation = 2;
  const conversationsCreate = jest.fn(async () => ({ id: `conversation-${nextConversation++}` }));

  const context = {
    config: { ...storedConfig },
    configStore: configStore as unknown as GuildConfigStore,
    guildId: "guild-1",
    normProcessing: false,
    normQueue: [],
    openai: {
      conversations: {
        create: conversationsCreate,
        items: {
          delete: conversationsItemsDelete,
          list: conversationsItemsList,
        },
        retrieve: conversationsRetrieve,
      },
      responses: {
        create: responsesCreate,
      },
    } as unknown as OpenAI,
    scheduler: new DiscordWorkScheduler(1, 0),
  } as unknown as GuildContext;

  return {
    context,
    configStore,
    conversationsCreate,
    conversationsItemsDelete,
    conversationsItemsList,
    conversationsRetrieve,
    responsesCreate,
  };
}

let nextInteractionId = 1;
function createNormInteraction(attachments: Partial<Record<string, TestAttachment | null>>, prompt = "summarize this") {
  const editReply = jest.fn(async () => undefined);
  const followUp = jest.fn(async () => undefined);
  const getAttachment = jest.fn((name: string) => attachments[name] ?? null);
  const getString = jest.fn((name: string) => (name === "prompt" ? prompt : null));

  const interaction = {
    commandName: "norm",
    editReply,
    followUp,
    id: `interaction-${nextInteractionId++}`,
    options: {
      getAttachment,
      getString,
    },
    user: {
      id: "user-1",
      username: "Destroyer",
    },
  } as unknown as ChatInputCommandInteraction;

  return {
    editReply,
    followUp,
    getAttachment,
    getString,
    interaction,
  };
}

describe("handleEasterEggSlashInteraction", () => {
  const originalTokenLimit = process.env["conversation_token_limit"];
  const originalBudget = process.env["conversation_budget_usd"];

  beforeEach(() => {
    delete process.env["conversation_token_limit"];
    delete process.env["conversation_budget_usd"];
    jest.spyOn(console, "error").mockImplementation(() => undefined);
    jest.spyOn(console, "info").mockImplementation(() => undefined);
  });

  afterAll(() => {
    if (originalTokenLimit === undefined) delete process.env["conversation_token_limit"];
    else process.env["conversation_token_limit"] = originalTokenLimit;
    if (originalBudget === undefined) delete process.env["conversation_budget_usd"];
    else process.env["conversation_budget_usd"] = originalBudget;
  });

  it.each([false, true])(
    "serializes compatible model parameters through the SDK (attachments: %s)",
    async (withAttachments) => {
      const { context } = createNormContext();
      const fetchMock = jest.fn(
        async () =>
          new Response(
            JSON.stringify({
              id: "response-1",
              model: "gpt-6.2-astra",
              object: "response",
              output: [
                {
                  content: [{ annotations: [], text: "Ready.", type: "output_text" }],
                  id: "message-1",
                  role: "assistant",
                  status: "completed",
                  type: "message",
                },
              ],
              status: "completed",
              usage: tokenUsage(),
            }),
            { headers: { "Content-Type": "application/json" } }
          )
      );
      const client = new OpenAI({ apiKey: "test-key", fetch: fetchMock });
      context.openai.responses = client.responses;
      const { editReply, interaction } = createNormInteraction(
        withAttachments
          ? {
              file1: { contentType: "image/png", size: 4096, url: "https://example.com/reference.png" },
            }
          : {},
        "hello"
      );

      await handleEasterEggSlashInteraction(context, interaction);

      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(fetchMock).toHaveBeenCalledWith(
        "https://api.openai.com/v1/responses",
        expect.objectContaining({ method: "POST" })
      );
      const request = JSON.parse((fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1].body as string);
      expect(request.model).toBe("gpt-6.2-astra");
      expect(request).not.toHaveProperty("reasoning");
      expect(request.stream).toBe(false);
      expect(request.service_tier).toBe("default");
      expect(request.conversation).toBe("conversation-1");
      for (const parameter of ["temperature", "top_p", "top_logprobs", "max_tokens", "response_format"]) {
        expect(request).not.toHaveProperty(parameter);
      }
      expect(request.tools).toContainEqual({ type: "web_search" });
      expect(request.tools.find((tool: { type: string }) => tool.type === "image_generation")).toEqual({
        model: "gpt-image-2.6-sunburst",
        moderation: "low",
        output_format: "png",
        type: "image_generation",
      });
      expect(editReply).toHaveBeenCalledWith("Ready.");
    }
  );

  it("sends one paid POST when the SDK loses its connection before receiving a response", async () => {
    const { configStore, context } = createNormContext();
    const fetchMock = jest.fn(async () => {
      throw new TypeError("Connection reset");
    });
    const client = new OpenAI({ apiKey: "test-key", fetch: fetchMock, maxRetries: 2 });
    context.openai.responses = client.responses;
    const { editReply, interaction } = createNormInteraction({}, "hello");

    await handleEasterEggSlashInteraction(context, interaction);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith(
      "https://api.openai.com/v1/responses",
      expect.objectContaining({ method: "POST" })
    );
    expect(configStore.addConversationUsage).not.toHaveBeenCalled();
    expect(editReply).toHaveBeenCalledWith(expect.stringMatching(/try again/i));
  });

  it("delivers a generated PNG returned by the Responses API", async () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "norm-image-"));
    const originalNormHome = process.env["NORM_HOME"];
    process.env["NORM_HOME"] = directory;

    try {
      const { configStore, context } = createNormContext();
      const imageBytes = Buffer.from("generated-image");
      context.openai.responses.create = jest.fn().mockResolvedValue({
        ...textResponse("Here's your image."),
        output: [
          { id: "image-1", result: imageBytes.toString("base64"), status: "completed", type: "image_generation_call" },
        ],
        tool_usage: {
          image_gen: {
            input_tokens: 20,
            input_tokens_details: { text_tokens: 20, image_tokens: 0 },
            output_tokens: 1024,
            total_tokens: 1044,
          },
        },
      });
      const { editReply, interaction } = createNormInteraction({}, "draw a mascot");

      await handleEasterEggSlashInteraction(context, interaction);

      const reply = (
        editReply.mock.calls[0] as unknown as [{ content: string; files: Array<{ attachment: string }> }]
      )[0];
      expect(reply.content).toBe("Here's your image.");
      expect(reply.files).toHaveLength(1);
      expect(path.extname(reply.files[0].attachment)).toBe(".png");
      expect(fs.readFileSync(reply.files[0].attachment)).toEqual(imageBytes);
      expect(configStore.getConversationUsage("conversation-1")).toEqual({ costMicros: 31_540, tokens: 1094 });
    } finally {
      if (originalNormHome === undefined) delete process.env["NORM_HOME"];
      else process.env["NORM_HOME"] = originalNormHome;
      fs.rmSync(directory, { force: true, recursive: true });
    }
  });

  it("keeps the stored conversation and replies when its lookup fails temporarily", async () => {
    const { context, conversationsRetrieve, responsesCreate } = createNormContext();
    conversationsRetrieve.mockRejectedValueOnce(new OpenAI.InternalServerError(503, {}, "unavailable", new Headers()));
    const { editReply, interaction } = createNormInteraction({});

    await handleEasterEggSlashInteraction(context, interaction);

    expect(context.openai.conversations.create).not.toHaveBeenCalled();
    expect(context.configStore.replaceConversationIfCurrent).not.toHaveBeenCalled();
    expect(responsesCreate).not.toHaveBeenCalled();
    expect(editReply).toHaveBeenCalledWith(expect.stringContaining("try again"));
    expect(console.error).toHaveBeenCalledTimes(1);
    expect(console.error).toHaveBeenCalledWith(expect.stringContaining("503"));
  });

  it("replaces a missing conversation and uses its new ID for the response", async () => {
    const { context, conversationsCreate, conversationsRetrieve, responsesCreate } = createNormContext();
    conversationsRetrieve.mockRejectedValueOnce(new OpenAI.NotFoundError(404, {}, "missing", new Headers()));
    const { editReply, interaction } = createNormInteraction({});

    await handleEasterEggSlashInteraction(context, interaction);

    expect(context.config.openAiConversationId).toBe("conversation-2");
    expect(conversationsCreate).toHaveBeenCalledWith(expect.objectContaining({
      items: [expect.objectContaining({
        role: "system", content: expect.stringContaining("TARS robot from the Interstellar movie"),
      })],
    }));
    expect(responsesCreate).toHaveBeenCalledWith(expect.objectContaining({ conversation: "conversation-2" }), {
      maxRetries: 0,
    });
    expect(editReply).toHaveBeenCalledWith("I read it.");
    expect(console.error).not.toHaveBeenCalled();
  });

  it("answers the deferred command when a new conversation cannot be created", async () => {
    const { context, responsesCreate } = createNormContext();
    context.configStore.updateGuildRuntimeFields(context.guildId, { openAiConversationId: null });
    jest
      .mocked(context.openai.conversations.create)
      .mockRejectedValueOnce(
        new OpenAI.AuthenticationError(401, { code: "invalid_api_key" }, undefined, new Headers())
      );
    const { editReply, interaction } = createNormInteraction({});

    await handleEasterEggSlashInteraction(context, interaction);

    expect(context.configStore.replaceConversationIfCurrent).not.toHaveBeenCalled();
    expect(responsesCreate).not.toHaveBeenCalled();
    expect(editReply).toHaveBeenCalledWith(expect.stringContaining("try again"));
    expect(console.error).toHaveBeenCalledTimes(1);
    expect(console.error).toHaveBeenCalledWith(expect.stringContaining("invalid_api_key"));
  });

  it("starts a fresh conversation when text and web search together reach the default $50 budget", async () => {
    const { configStore, context, conversationsCreate, responsesCreate } = createNormContext();
    configStore.addConversationUsage("conversation-1", { costMicros: 49_980_000, tokens: 2_000_000 });
    configStore.addConversationUsage.mockClear();
    responsesCreate.mockResolvedValueOnce(textResponse("First answer.", tokenUsage(500, 100))).mockResolvedValueOnce({
      ...textResponse("Search results.", tokenUsage(125, 25)),
      output: [
        { action: { query: "scores", type: "search" }, id: "search-1", status: "completed", type: "web_search_call" },
      ],
    });

    const first = createNormInteraction({}, "first question");
    await handleEasterEggSlashInteraction(context, first.interaction);
    expect(configStore.getConversationUsage("conversation-1")).toEqual({ costMicros: 49_988_000, tokens: 2_000_600 });
    expect(conversationsCreate).not.toHaveBeenCalled();
    expect(first.followUp).not.toHaveBeenCalled();

    const second = createNormInteraction({}, "find scores");
    await handleEasterEggSlashInteraction(context, second.interaction);
    expect(second.editReply).toHaveBeenCalledWith("Search results.");
    expect(second.followUp).toHaveBeenCalledTimes(1);
    expect(configStore.getConversationUsage("conversation-1")).toEqual({ costMicros: 50_000_000, tokens: 2_000_750 });
    expect(configStore.getGuildConfig("guild-1")?.openAiConversationId).toBe("conversation-2");
    expect(configStore.getConversationUsage("conversation-2")).toEqual({ costMicros: 0, tokens: 0 });

    await handleEasterEggSlashInteraction(context, createNormInteraction({}, "next question").interaction);
    expect(responsesCreate.mock.calls.map(([request]) => request.conversation)).toEqual([
      "conversation-1",
      "conversation-1",
      "conversation-2",
    ]);
    expect(configStore.getConversationUsage("conversation-2")).toEqual({ costMicros: 720, tokens: 50 });
    expect(configStore.addConversationUsage).toHaveBeenCalledTimes(3);
    expect(conversationsCreate).toHaveBeenCalledTimes(1);
  });

  it("counts input and output tokens across turns for an explicit raw token limit", async () => {
    process.env["conversation_token_limit"] = "100";
    const { configStore, context, conversationsCreate } = createNormContext();

    await handleEasterEggSlashInteraction(context, createNormInteraction({}, "first question").interaction);
    expect(conversationsCreate).not.toHaveBeenCalled();
    await handleEasterEggSlashInteraction(context, createNormInteraction({}, "second question").interaction);

    expect(configStore.getConversationUsage("conversation-1")).toEqual({ costMicros: 1_440, tokens: 100 });
    expect(configStore.getGuildConfig("guild-1")?.openAiConversationId).toBe("conversation-2");
    expect(conversationsCreate).toHaveBeenCalledTimes(1);
  });

  it("applies an explicitly configured dollar budget", async () => {
    process.env["conversation_budget_usd"] = "0.001";
    const { configStore, context, conversationsCreate } = createNormContext();

    await handleEasterEggSlashInteraction(context, createNormInteraction({}, "first question").interaction);
    expect(conversationsCreate).not.toHaveBeenCalled();
    await handleEasterEggSlashInteraction(context, createNormInteraction({}, "second question").interaction);

    expect(configStore.getGuildConfig("guild-1")?.openAiConversationId).toBe("conversation-2");
    expect(conversationsCreate).toHaveBeenCalledTimes(1);
  });

  it("records a successful response exactly once before Discord attempts delivery", async () => {
    const { configStore, context, responsesCreate } = createNormContext();
    const { editReply, interaction } = createNormInteraction({});
    let usageAtDelivery: ConversationUsage | undefined;
    editReply.mockImplementationOnce(async () => {
      usageAtDelivery = configStore.getConversationUsage("conversation-1");
      throw new Error("Discord unavailable");
    });

    await handleEasterEggSlashInteraction(context, interaction);

    expect(editReply).toHaveBeenCalledWith("I read it.");
    expect(usageAtDelivery).toEqual({ costMicros: 720, tokens: 50 });
    expect(configStore.addConversationUsage).toHaveBeenCalledTimes(1);
    expect(responsesCreate).toHaveBeenCalledTimes(1);
  });

  it("rechecks the shared budget when another runtime context has a paid response in flight", async () => {
    const { configStore, context, conversationsCreate, responsesCreate } = createNormContext();
    const reloadedContext: GuildContext = { ...context, config: { ...context.config }, normQueue: [] };
    configStore.addConversationUsage("conversation-1", { costMicros: 49_999_280, tokens: 2_000_000 });
    const firstRequestStarted = Promise.withResolvers<void>();
    const firstResponse = Promise.withResolvers<TestResponse>();
    responsesCreate.mockImplementationOnce(async () => {
      firstRequestStarted.resolve();
      return firstResponse.promise;
    });

    const first = createNormInteraction({}, "before reload");
    const second = createNormInteraction({}, "after reload");
    const firstTurn = handleEasterEggSlashInteraction(context, first.interaction);
    await firstRequestStarted.promise;
    const secondTurn = handleEasterEggSlashInteraction(reloadedContext, second.interaction);
    await new Promise<void>((resolve) => setImmediate(resolve));
    const requestsWhilePending = responsesCreate.mock.calls.length;
    firstResponse.resolve(textResponse("First answer."));
    await Promise.all([firstTurn, secondTurn]);

    expect(requestsWhilePending).toBe(1);
    expect(responsesCreate.mock.calls.map(([request]) => request.conversation)).toEqual([
      "conversation-1",
      "conversation-2",
    ]);
    expect(first.editReply).toHaveBeenCalledWith("First answer.");
    expect(second.editReply).toHaveBeenCalledWith("I read it.");
    expect(configStore.getConversationUsage("conversation-1")).toEqual({ costMicros: 50_000_000, tokens: 2_000_050 });
    expect(configStore.getConversationUsage("conversation-2")).toEqual({ costMicros: 720, tokens: 50 });
    expect(conversationsCreate).toHaveBeenCalledTimes(1);
  });

  it("blocks new responses on a persisted limit until replacement succeeds", async () => {
    const { configStore, context, conversationsCreate, responsesCreate } = createNormContext();
    const existing = { costMicros: 50_000_000, tokens: 2_000_000 };
    configStore.addConversationUsage("conversation-1", existing);
    configStore.addConversationUsage.mockClear();
    conversationsCreate.mockRejectedValueOnce(new Error("OpenAI conversation creation unavailable"));
    const first = createNormInteraction({}, "while unavailable");

    await handleEasterEggSlashInteraction(context, first.interaction);
    expect(responsesCreate).not.toHaveBeenCalled();
    expect(configStore.addConversationUsage).not.toHaveBeenCalled();
    expect(configStore.getConversationUsage("conversation-1")).toEqual(existing);
    expect(configStore.getGuildConfig("guild-1")?.openAiConversationId).toBe("conversation-1");
    expect(first.editReply).toHaveBeenCalledWith(expect.stringMatching(/try again|retry/i));

    await handleEasterEggSlashInteraction(context, createNormInteraction({}, "after recovery").interaction);
    expect(responsesCreate).toHaveBeenCalledTimes(1);
    expect(responsesCreate).toHaveBeenCalledWith(expect.objectContaining({ conversation: "conversation-2" }), {
      maxRetries: 0,
    });
    expect(configStore.getConversationUsage("conversation-1")).toEqual(existing);
    expect(configStore.getConversationUsage("conversation-2")).toEqual({ costMicros: 720, tokens: 50 });
  });

  it("delivers the paid answer even if replacement fails and retries rotation before the next response", async () => {
    process.env["conversation_token_limit"] = "50";
    const { configStore, context, conversationsCreate, responsesCreate } = createNormContext();
    conversationsCreate.mockRejectedValueOnce(new Error("OpenAI conversation creation unavailable"));
    responsesCreate
      .mockResolvedValueOnce(textResponse("Paid answer."))
      .mockResolvedValueOnce(textResponse("Later answer.", tokenUsage(20, 5)));
    const first = createNormInteraction({}, "cross the limit");
    const second = createNormInteraction({}, "after recovery");

    await handleEasterEggSlashInteraction(context, first.interaction);
    expect(first.editReply).toHaveBeenCalledWith("Paid answer.");
    expect(configStore.getConversationUsage("conversation-1")).toEqual({ costMicros: 720, tokens: 50 });
    expect(configStore.getGuildConfig("guild-1")?.openAiConversationId).toBe("conversation-1");
    await handleEasterEggSlashInteraction(context, second.interaction);

    expect(second.editReply).toHaveBeenCalledWith("Later answer.");
    expect(responsesCreate.mock.calls.map(([request]) => request.conversation)).toEqual([
      "conversation-1",
      "conversation-2",
    ]);
    expect(configStore.getConversationUsage("conversation-2")).toEqual({ costMicros: 360, tokens: 25 });
    expect(conversationsCreate).toHaveBeenCalledTimes(2);
  });

  it("retries a failed usage write before issuing another paid response", async () => {
    const { configStore, context, responsesCreate } = createNormContext();
    const writeFails = () => {
      throw new Error("Usage ledger unavailable");
    };
    configStore.addConversationUsage.mockImplementationOnce(writeFails).mockImplementationOnce(writeFails);
    const first = createNormInteraction({}, "first question");
    const blocked = createNormInteraction({}, "while the ledger is down");

    await handleEasterEggSlashInteraction(context, first.interaction);
    expect(first.editReply).toHaveBeenCalledWith("I read it.");
    await handleEasterEggSlashInteraction(context, blocked.interaction);
    expect(blocked.editReply).toHaveBeenCalledWith(expect.stringMatching(/try again|retry/i));
    expect(responsesCreate).toHaveBeenCalledTimes(1);
    expect(configStore.getConversationUsage("conversation-1")).toEqual({ costMicros: 0, tokens: 0 });

    await handleEasterEggSlashInteraction(context, createNormInteraction({}, "after the ledger recovers").interaction);
    expect(responsesCreate).toHaveBeenCalledTimes(2);
    expect(configStore.getConversationUsage("conversation-1")).toEqual({ costMicros: 1_440, tokens: 100 });
  });

  it("sends mixed images and files to OpenAI as multimodal input", async () => {
    const { context, responsesCreate } = createNormContext();
    const { editReply, interaction } = createNormInteraction({
      file1: {
        contentType: "image/png",
        size: 4096,
        url: "https://cdn.discordapp.com/attachments/1/2/queue.png?ex=1",
      },
      file2: {
        contentType: "application/pdf",
        size: 8192,
        url: "https://cdn.discordapp.com/attachments/1/3/rules.pdf?ex=1",
      },
    });

    await handleEasterEggSlashInteraction(context, interaction);

    expect(responsesCreate).toHaveBeenCalledTimes(1);
    expect(responsesCreate).toHaveBeenCalledWith(
      expect.objectContaining({
        input: [
          {
            content: [
              { text: "user-1 Destroyer: summarize this", type: "input_text" },
              {
                detail: "auto",
                image_url: "https://cdn.discordapp.com/attachments/1/2/queue.png?ex=1",
                type: "input_image",
              },
              {
                file_url: "https://cdn.discordapp.com/attachments/1/3/rules.pdf?ex=1",
                type: "input_file",
              },
            ],
            role: "user",
          },
        ],
      }),
      { maxRetries: 0 }
    );
    const payload = responsesCreate.mock.calls[0]?.[0] as {
      input: Array<{ content: Array<Record<string, unknown>> }>;
    };
    expect(payload.input[0]?.content[2]).not.toHaveProperty("filename");
    expect(editReply).toHaveBeenCalledWith("I read it.");
  });

  it("removes stale Discord attachment items and retries text-only prompts", async () => {
    const staleUrl = "https://cdn.discordapp.com/ephemeral-attachments/1/2/chapter.pdf?ex=1&hm=gone";
    const { context, conversationsItemsDelete, conversationsItemsList, responsesCreate } = createNormContext(
      { output_text: "unused" },
      [
        {
          content: [
            { text: "user-1 Destroyer: old file", type: "input_text" },
            { file_url: staleUrl, type: "input_file" },
          ],
          id: "item-stale-file",
          type: "message",
        },
      ]
    );
    responsesCreate
      .mockRejectedValueOnce(createOpenAIDownloadError(staleUrl))
      .mockResolvedValueOnce(textResponse("Hello from clean history."));
    const { editReply, followUp, interaction } = createNormInteraction({}, "hi");

    await handleEasterEggSlashInteraction(context, interaction);

    expect(responsesCreate).toHaveBeenCalledTimes(2);
    expect(console.error).not.toHaveBeenCalled();
    expect(console.info).toHaveBeenCalledWith(expect.stringContaining("History items removed: 1"));
    expect(conversationsItemsList).toHaveBeenCalledWith(
      "conversation-1",
      expect.objectContaining({ include: ["message.input_image.image_url"], order: "asc" })
    );
    expect(global.fetch).not.toHaveBeenCalled();
    expect(conversationsItemsDelete).toHaveBeenCalledWith("item-stale-file", { conversation_id: "conversation-1" });
    expect(editReply).toHaveBeenCalledWith("Hello from clean history.");
    expect(followUp).not.toHaveBeenCalled();
  });

  it("skips an inaccessible current attachment and retries with the remaining input", async () => {
    const badUrl = "https://cdn.discordapp.com/attachments/1/2/missing.pdf?ex=1&hm=gone";
    const goodUrl = "https://cdn.discordapp.com/attachments/1/3/rules.pdf?ex=1&hm=ok";
    const { configStore, context, responsesCreate } = createNormContext();
    responsesCreate
      .mockRejectedValueOnce(createOpenAIDownloadError(badUrl))
      .mockResolvedValueOnce(textResponse("I read the available file."));
    const { editReply, followUp, interaction } = createNormInteraction({
      file1: {
        contentType: "application/pdf",
        size: 8192,
        url: badUrl,
      },
      file2: {
        contentType: "application/pdf",
        size: 4096,
        url: goodUrl,
      },
    });

    await handleEasterEggSlashInteraction(context, interaction);

    expect(responsesCreate).toHaveBeenCalledTimes(2);
    expect(responsesCreate.mock.calls.map(([, options]) => options)).toEqual([{ maxRetries: 0 }, { maxRetries: 0 }]);
    expect(configStore.addConversationUsage).toHaveBeenCalledTimes(1);
    expect(configStore.getConversationUsage("conversation-1")).toEqual({ costMicros: 720, tokens: 50 });
    const retryPayload = responsesCreate.mock.calls[1]?.[0] as {
      input: Array<{ content: Array<Record<string, unknown>> }>;
    };
    expect(JSON.stringify(retryPayload)).not.toContain(badUrl);
    expect(retryPayload.input[0]?.content).toEqual([
      { text: "user-1 Destroyer: summarize this", type: "input_text" },
      { file_url: goodUrl, type: "input_file" },
    ]);
    expect(editReply).toHaveBeenCalledWith("I read the available file.");
    expect(followUp).not.toHaveBeenCalled();
  });

  it("skips all inaccessible current attachments and still sends the text prompt", async () => {
    const badImageUrl = "https://cdn.discordapp.com/attachments/1/2/missing.png?ex=1&hm=gone";
    const badFileUrl = "https://cdn.discordapp.com/attachments/1/3/missing.pdf?ex=1&hm=gone";
    const { context, responsesCreate } = createNormContext();
    responsesCreate
      .mockRejectedValueOnce(createOpenAIDownloadError(badImageUrl))
      .mockRejectedValueOnce(createOpenAIDownloadError(badFileUrl))
      .mockResolvedValueOnce(textResponse("Text still works."));
    const { editReply, followUp, interaction } = createNormInteraction({
      file1: {
        contentType: "image/png",
        size: 4096,
        url: badImageUrl,
      },
      file2: {
        contentType: "application/pdf",
        size: 8192,
        url: badFileUrl,
      },
    });

    await handleEasterEggSlashInteraction(context, interaction);

    expect(responsesCreate).toHaveBeenCalledTimes(3);
    expect(console.error).not.toHaveBeenCalled();
    expect(console.info).toHaveBeenCalledTimes(1);
    expect(console.info).toHaveBeenCalledWith(expect.stringContaining("Current attachments skipped: 2"));
    expect(jest.mocked(console.info).mock.calls.flat().join(" ")).not.toContain("discordapp.com");
    expect(responsesCreate.mock.calls[2]?.[0]).toEqual(
      expect.objectContaining({ input: "user-1 Destroyer: summarize this" })
    );
    expect(editReply).toHaveBeenCalledWith("Text still works.");
    expect(followUp).not.toHaveBeenCalled();
  });

  it("drops a confirmed missing current file when OpenAI omits the URL", async () => {
    const missingUrl = "https://cdn.discordapp.com/attachments/1/2/expired.pdf?ex=1";
    const healthyUrl = "https://cdn.discordapp.com/attachments/1/3/rules.pdf?ex=2";
    const probe = jest.mocked(global.fetch).mockImplementation(async (url) => {
      return new Response(null, { status: String(url) === missingUrl ? 404 : 200 });
    });
    const { context, conversationsItemsDelete, conversationsItemsList, responsesCreate } = createNormContext();
    responsesCreate.mockRejectedValueOnce(createUnattributedFileDownloadError());
    const { interaction, editReply } = createNormInteraction({
      file1: { contentType: "application/pdf", size: 1024, url: missingUrl },
      file2: { contentType: "application/pdf", size: 1024, url: healthyUrl },
    });

    await handleEasterEggSlashInteraction(context, interaction);

    expect(probe).toHaveBeenCalledWith(missingUrl, expect.objectContaining({ method: "HEAD" }));
    expect(responsesCreate).toHaveBeenCalledTimes(2);
    expect(responsesCreate.mock.calls[1][0].input).toEqual([
      {
        content: [
          { text: "user-1 Destroyer: summarize this", type: "input_text" },
          { file_url: healthyUrl, type: "input_file" },
        ],
        role: "user",
      },
    ]);
    expect(conversationsItemsList).not.toHaveBeenCalled();
    expect(conversationsItemsDelete).not.toHaveBeenCalled();
    expect(editReply).toHaveBeenCalledWith("I read it.");
  });

  it.each([false, true])("removes only confirmed missing history (current attachment: %s)", async (withAttachment) => {
    const missingUrl = "https://cdn.discordapp.com/ephemeral-attachments/1/2/old.pdf?ex=1";
    const currentUrl = "https://cdn.discordapp.com/attachments/1/3/current.pdf?ex=2";
    const historyUrl = "https://cdn.discordapp.com/attachments/1/4/other.pdf?ex=3";
    const unknownUrl = "https://cdn.discordapp.com/attachments/1/5/unavailable.pdf?ex=4";
    const externalUrl = "https://example.com/attachments/1/2/external.pdf";
    const probe = jest.mocked(global.fetch).mockImplementation(async (url) => {
      if (String(url) === unknownUrl) throw new Error("CDN temporarily unavailable");
      return new Response(null, { status: String(url) === missingUrl ? 410 : 200 });
    });
    const { context, conversationsItemsDelete, responsesCreate } = createNormContext(
      { output_text: "Current file read." },
      [historyUrl, missingUrl, unknownUrl, externalUrl].map((url, index) => ({
        content: [{ file_url: url, type: "input_file" }],
        id: `message-${index}`,
        role: "user",
        type: "message",
      }))
    );
    responsesCreate.mockRejectedValueOnce(createUnattributedFileDownloadError());
    const { interaction, editReply } = createNormInteraction(
      withAttachment ? { file1: { contentType: "application/pdf", size: 1024, url: currentUrl } } : {}
    );

    await handleEasterEggSlashInteraction(context, interaction);

    if (withAttachment) {
      expect(probe).toHaveBeenCalledWith(currentUrl, expect.objectContaining({ method: "HEAD" }));
    }
    expect(probe).toHaveBeenCalledWith(missingUrl, expect.objectContaining({ method: "HEAD" }));
    expect(probe.mock.calls.map(([url]) => String(url))).not.toContain(externalUrl);
    expect(conversationsItemsDelete).toHaveBeenCalledTimes(1);
    expect(conversationsItemsDelete).toHaveBeenCalledWith("message-1", { conversation_id: "conversation-1" });
    expect(responsesCreate).toHaveBeenCalledTimes(2);
    expect(responsesCreate.mock.calls[1][0]).toEqual(responsesCreate.mock.calls[0][0]);
    expect(editReply).toHaveBeenCalledWith("Current file read.");
  });

  it.each([
    ["inconclusive CDN probe", createUnattributedFileDownloadError(), 1],
    ["unrelated OpenAI 404", new OpenAI.NotFoundError(404, { code: "model_not_found" }, undefined, new Headers()), 0],
  ] as const)("does not drop files or retry on %s", async (_label, error, expectedProbes) => {
    const probe = jest.mocked(global.fetch).mockRejectedValue(new Error("timeout"));
    const { context, conversationsItemsDelete, responsesCreate } = createNormContext();
    responsesCreate.mockRejectedValue(error);
    const { interaction, editReply } = createNormInteraction({
      file1: { contentType: "application/pdf", size: 1024, url: "https://cdn.discordapp.com/attachments/1/2/file.pdf" },
    });

    await handleEasterEggSlashInteraction(context, interaction);

    expect(probe).toHaveBeenCalledTimes(expectedProbes);
    expect(responsesCreate).toHaveBeenCalledTimes(1);
    expect(conversationsItemsDelete).not.toHaveBeenCalled();
    expect(editReply).toHaveBeenCalledTimes(1);
  });

  it("keeps attachments on temporary upstream download failures", async () => {
    const url = "https://cdn.discordapp.com/attachments/1/2/rules.pdf?hm=signed";
    const { context, conversationsItemsList, responsesCreate } = createNormContext();
    responsesCreate.mockRejectedValueOnce(createOpenAIDownloadError(url, 503));
    const { editReply, interaction } = createNormInteraction({
      file1: { contentType: "application/pdf", size: 1024, url },
    });

    await handleEasterEggSlashInteraction(context, interaction);

    expect(responsesCreate).toHaveBeenCalledTimes(1);
    expect(conversationsItemsList).not.toHaveBeenCalled();
    expect(editReply).toHaveBeenCalledTimes(1);
    expect(console.error).toHaveBeenCalledTimes(1);
    expect(jest.mocked(console.error).mock.calls[0].join(" ")).not.toContain("rules.pdf");
  });

  it("stops after three history cleanup passes even if each response reports a different missing URL", async () => {
    const urls = ["one", "two", "three", "four"].map(
      (name) => `https://cdn.discordapp.com/attachments/1/2/${name}.pdf`
    );
    const history = urls.map((url, index) => ({
      content: [{ file_url: url, type: "input_file" }],
      id: `item-${index}`,
      type: "message" as const,
    }));
    const { context, conversationsItemsList, responsesCreate } = createNormContext({}, history);
    for (const url of urls) responsesCreate.mockRejectedValueOnce(createOpenAIDownloadError(url));
    const { editReply, interaction } = createNormInteraction({});

    await handleEasterEggSlashInteraction(context, interaction);

    expect(conversationsItemsList).toHaveBeenCalledTimes(3);
    expect(responsesCreate).toHaveBeenCalledTimes(4);
    expect(editReply).toHaveBeenCalledWith(expect.stringContaining("fresh copy"));
    expect(console.error).toHaveBeenCalledTimes(1);
    expect(console.info).not.toHaveBeenCalled();
  });

  it("does not retry forever when stale conversation cleanup fails", async () => {
    const staleUrl = "https://cdn.discordapp.com/ephemeral-attachments/1/2/chapter.pdf?ex=1&hm=gone";
    const { context, conversationsItemsDelete, conversationsItemsList, responsesCreate } = createNormContext();
    conversationsItemsList.mockImplementation(() => {
      throw new Error("list failed");
    });
    responsesCreate.mockRejectedValueOnce(createOpenAIDownloadError(staleUrl));
    const { editReply, interaction } = createNormInteraction({}, "hi");

    await handleEasterEggSlashInteraction(context, interaction);

    expect(responsesCreate).toHaveBeenCalledTimes(1);
    expect(console.error).toHaveBeenCalledTimes(1);
    expect(console.error).toHaveBeenCalledWith(expect.stringContaining("History cleanup failed"));
    const loggedError = jest.mocked(console.error).mock.calls[0].join(" ");
    expect(loggedError).not.toContain("chapter.pdf");
    expect(loggedError).not.toContain("hm=gone");
    expect(console.info).not.toHaveBeenCalled();
    expect(conversationsItemsDelete).not.toHaveBeenCalled();
    expect(editReply).toHaveBeenCalledWith(expect.stringContaining("file"));
  });

  it("rejects known non-image file attachments over the OpenAI request limit", async () => {
    const { context, conversationsRetrieve, responsesCreate } = createNormContext();
    const { editReply, interaction } = createNormInteraction({
      file1: {
        contentType: "application/pdf",
        size: 50 * 1024 * 1024 + 1,
        url: "https://cdn.discordapp.com/attachments/1/2/huge.pdf?ex=1",
      },
    });

    await handleEasterEggSlashInteraction(context, interaction);

    expect(conversationsRetrieve).not.toHaveBeenCalled();
    expect(responsesCreate).not.toHaveBeenCalled();
    expect(editReply).toHaveBeenCalledWith(expect.stringContaining("50 MB total"));
  });
});
