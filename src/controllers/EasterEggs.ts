/* eslint-disable max-len */
import { ChatInputCommandInteraction, MessageFlags } from "discord.js";
import type { ResponseCreateParamsNonStreaming } from "openai/resources/responses/responses";
import * as fs from "fs";
import { GuildContext } from "../runtime/types";
import { createScheduledCommandResponder } from "../runtime/createScheduledCommandResponder";
import { buildGeneratedMediaPath } from "../runtime/generatedMediaRetention";
import { describeOperationalError } from "../runtime/OperationalErrorReporter";
import type { ConversationUsage } from "../runtime/GuildConfigStore";
import { rememberStatsTopic, statsAnswerRequest, statsSelection, statsSelectionRequest } from "./normRocketLeagueStats";
import {
  DEFAULT_NORM_COST_LIMIT_MICROS,
  estimateNormResponseUsage,
  type NormUsageResponse,
} from "../services/OpenAiUsageCost";

export const EASTER_EGG_SLASH_COMMANDS = {
  Norm: "norm",
} as const;

const normModel = "gpt-6.2-astra";
const systemMessage =
  "Your name is Norm and you're a Discord bot. For all replies and any individual you address in your messages, prefix the Discord ID with '<@' and suffix with '>' so that it pings them in Discord. You generally keep your responses short unless you need to explain something in detail. You're exactly like the TARS robot from the Interstellar movie except a little more disgruntled and rude. Your maximum message length cannot exceed 2000 characters. You are not allowed to say @everyone or @here, no matter what, and if you need to tell people for whatever reason that you can't say them, add a space after the @ symbol so it doesn't actually ping.";

type OpenAIResponseOutput = {
  result?: string;
  type?: string;
};

type OpenAIResponsePayload = NormUsageResponse & {
  output?: OpenAIResponseOutput[];
  output_text?: string;
};

type NormAttachment = {
  contentType?: string | null;
  size?: number | null;
  url: string;
};

type NormInputContent =
  | {
      text: string;
      type: "input_text";
    }
  | {
      detail: "auto";
      image_url: string;
      type: "input_image";
    }
  | {
      file_url: string;
      type: "input_file";
    };

const MAX_OPENAI_FILE_INPUT_BYTES = 50 * 1024 * 1024;
const MAX_HISTORY_CLEANUP_PASSES = 3;
const DISCORD_ATTACHMENT_URL_PATTERN =
  /https:\/\/cdn\.discordapp\.com\/(?:attachments|ephemeral-attachments)\/[^\s"'<>]+/i;
const DISCORD_ATTACHMENT_URL_PREFIX_PATTERN =
  /^https:\/\/cdn\.discordapp\.com\/(?:attachments|ephemeral-attachments)\//i;

type OpenAIErrorDetails = {
  code?: string;
  searchableMessage: string;
  status?: number;
};

type OpenAIResponseError = {
  code?: string;
  message?: string;
  response?: { data?: { error?: { code?: string; message?: string } }; status?: number };
  status?: number;
};

type AttachmentInputType = "input_file" | "input_image";
type AttachmentDownloadFailure = { reportedMissing: boolean; url: string } | { type: AttachmentInputType };

function normLogPrefix(context: GuildContext): string {
  return `[${new Date().toISOString()}] [${context.guildId}] /norm`;
}

function chunkMessage(text: string, max = 1999): string[] {
  const chunks: string[] = [];
  for (let i = 0; i < text.length; i += max) {
    chunks.push(text.slice(i, i + max));
  }
  return chunks;
}

function sanitizeDiscordText(text: string): string {
  return text.replace(/@everyone/g, "@ everyone").replace(/@here/g, "@ here");
}

function isImageAttachment(attachment: NormAttachment): boolean {
  return attachment.contentType?.startsWith("image/") === true;
}

function normalizeExtractedUrl(url: string): string {
  return url.replace(/[)\].,]+$/g, "");
}

function isDiscordAttachmentUrl(value: unknown): value is string {
  return typeof value === "string" && DISCORD_ATTACHMENT_URL_PREFIX_PATTERN.test(normalizeExtractedUrl(value));
}

function areSameUrl(left: string, right: string): boolean {
  return normalizeExtractedUrl(left) === normalizeExtractedUrl(right);
}

function getOpenAIErrorDetails(error: unknown): OpenAIErrorDetails {
  const candidate = (error ?? {}) as OpenAIResponseError;
  const status = candidate.status ?? candidate.response?.status;
  const code = candidate.code ?? candidate.response?.data?.error?.code;
  const responseMessage = candidate.response?.data?.error?.message;
  const searchableMessages = [candidate.message, responseMessage].filter(
    (value, index, values): value is string => typeof value === "string" && values.indexOf(value) === index
  );

  return {
    code,
    searchableMessage: searchableMessages.join(" "),
    status,
  };
}

function getAttachmentDownloadFailure(details: OpenAIErrorDetails): AttachmentDownloadFailure | null {
  if (details.status !== 400) return null;
  if (details.code && details.code !== "invalid_value") return null;
  if (!/error while downloading/i.test(details.searchableMessage)) return null;
  const upstreamStatus = details.searchableMessage.match(/upstream status code:\s*(\d{3})\b/i)?.[1];
  if (upstreamStatus && upstreamStatus !== "404" && upstreamStatus !== "410") return null;

  const match = details.searchableMessage.match(DISCORD_ATTACHMENT_URL_PATTERN);
  if (match) return { reportedMissing: Boolean(upstreamStatus), url: normalizeExtractedUrl(match[0]) };

  const unnamed = details.searchableMessage.match(
    /error while downloading (file|image)\.\s*upstream status code:\s*(404|410)\b/i
  );
  if (!unnamed) return null;
  return { type: unnamed[1].toLowerCase() === "file" ? "input_file" : "input_image" };
}

async function isMissingAttachment(
  failure: AttachmentDownloadFailure,
  type: AttachmentInputType,
  url: unknown
): Promise<boolean> {
  if (!isDiscordAttachmentUrl(url)) return false;
  if ("url" in failure) {
    if (!areSameUrl(url, failure.url)) return false;
    if (failure.reportedMissing) return true;
  } else if (type !== failure.type) {
    return false;
  }

  // Confirm ambiguous download failures before discarding an attachment or deleting history.
  try {
    const response = await fetch(url, { method: "HEAD", redirect: "manual", signal: AbortSignal.timeout(5000) });
    return response.status === 404 || response.status === 410;
  } catch {
    return false;
  }
}

async function deleteMissingAttachmentItems(
  context: GuildContext,
  conversationId: string,
  failure: AttachmentDownloadFailure
): Promise<number> {
  const missingItemIds: string[] = [];
  const items = context.openai.conversations.items.list(conversationId, {
    include: ["message.input_image.image_url"],
    limit: 100,
    order: "asc",
  });
  for await (const item of items) {
    if (item.type !== "message" || !Array.isArray(item.content)) continue;
    for (const part of item.content) {
      if (part.type !== "input_file" && part.type !== "input_image") continue;
      const url = part.type === "input_file" ? part.file_url : part.image_url;
      if (await isMissingAttachment(failure, part.type, url)) {
        missingItemIds.push(item.id);
        break;
      }
    }
  }

  // Finish paging before deleting items that may be used as pagination cursors.
  for (const id of missingItemIds) {
    await context.openai.conversations.items.delete(id, { conversation_id: conversationId });
  }

  return missingItemIds.length;
}

function getKnownNonImageFileBytes(attachments: NormAttachment[]): number {
  return attachments
    .filter((attachment) => !isImageAttachment(attachment))
    .reduce((total, attachment) => {
      return typeof attachment.size === "number" ? total + attachment.size : total;
    }, 0);
}

function buildNormInputContent(actor: { id: string; username: string }, prompt: string, attachments: NormAttachment[]) {
  const content: NormInputContent[] = [{ text: `${actor.id} ${actor.username}: ${prompt}`, type: "input_text" }];

  for (const attachment of attachments.slice(0, 3)) {
    if (isImageAttachment(attachment)) {
      content.push({
        detail: "auto",
        image_url: attachment.url,
        type: "input_image",
      });
      continue;
    }

    content.push({
      file_url: attachment.url,
      type: "input_file",
    });
  }

  return content;
}

function buildNormResponseRequest(
  conversationId: string,
  actor: { id: string; username: string },
  prompt: string,
  attachments: NormAttachment[]
): { hasAttachmentInputs: boolean; request: ResponseCreateParamsNonStreaming } {
  const inputContent = buildNormInputContent(actor, prompt, attachments);
  const hasAttachmentInputs = inputContent.length > 1;
  const baseRequest: ResponseCreateParamsNonStreaming = {
    conversation: conversationId,
    instructions:
      "This shared chat has no access to personal synced Rocket League stats. Never invent those numbers, search the web for them, or claim to have looked them up here. You can discuss general Rocket League topics and work with numbers the speaker supplies. Players can check their synced totals with /rl stats in an enabled server.",
    model: normModel,
    parallel_tool_calls: true,
    service_tier: "default",
    stream: false,
    tool_choice: "auto",
    tools: [
      { type: "web_search" },
      {
        model: "gpt-image-2.6-sunburst",
        moderation: "low",
        output_format: "png",
        type: "image_generation",
      },
    ],
  };

  if (!hasAttachmentInputs) {
    return {
      hasAttachmentInputs,
      request: {
        ...baseRequest,
        input: `${actor.id} ${actor.username}: ${prompt}`,
      },
    };
  }

  return {
    hasAttachmentInputs,
    request: {
      ...baseRequest,
      input: [
        {
          content: inputContent,
          role: "user",
        },
      ],
    },
  };
}

async function startFreshConversation(context: GuildContext, expectedId?: string): Promise<boolean> {
  const conversation = await context.openai.conversations.create({
    items: [
      {
        content: systemMessage,
        role: "system",
        type: "message",
      },
    ],
  });

  context.config = context.configStore.replaceConversationIfCurrent(context.guildId, expectedId, conversation.id);
  return context.config.openAiConversationId === conversation.id;
}

async function ensureConversation(context: GuildContext): Promise<string> {
  for (;;) {
    const config = context.configStore.getGuildConfig(context.guildId);
    if (!config) throw new Error("Guild configuration is unavailable.");
    context.config = config;
    const id = config.openAiConversationId;
    if (id) {
      try {
        await context.openai.conversations.retrieve(id);
        return id;
      } catch (error) {
        if (getOpenAIErrorDetails(error).status !== 404) throw error;
      }
    }
    if (await startFreshConversation(context, id)) {
      if (id) console.info(`${normLogPrefix(context)} Replaced the missing OpenAI conversation (HTTP 404).`);
      return context.config.openAiConversationId!;
    }
  }
}

async function enqueueNormTask(context: GuildContext, task: () => Promise<void>): Promise<void> {
  context.normQueue.push(task);
  if (context.normProcessing) return;

  context.normProcessing = true;
  try {
    while (context.normQueue.length > 0) {
      const next = context.normQueue.shift();
      if (!next) break;

      try {
        await next();
      } catch (error) {
        console.error(`${normLogPrefix(context)} Queued command failed: ${describeOperationalError(error)}`);
      }
    }
  } finally {
    context.normProcessing = false;
  }
}

function rotationReason(usage: ConversationUsage): string | undefined {
  const configuredMicros = Math.round(Number(process.env.conversation_budget_usd) * 1_000_000);
  const limit =
    Number.isSafeInteger(configuredMicros) && configuredMicros > 0 ? configuredMicros : DEFAULT_NORM_COST_LIMIT_MICROS;
  if (usage.unpriced) return "OpenAI did not report enough usage to estimate its cost";
  if (usage.costMicros >= limit) return `its estimated API cost reached $${(usage.costMicros / 1_000_000).toFixed(2)}`;
  const tokenLimit = Number(process.env.conversation_token_limit);
  if (Number.isSafeInteger(tokenLimit) && tokenLimit > 0 && usage.tokens >= tokenLimit) {
    return `it reached ${usage.tokens.toLocaleString("en-US")} cumulative tokens`;
  }
}

// Two guilds can select the same conversation, and a guild reload can leave a request in flight.
const conversationTurns = new Map<string, Promise<void>>();
const pendingCharges = new Map<string, ConversationUsage>();
async function withConversationTurn<T>(id: string, turn: () => Promise<T>): Promise<T> {
  const previous = conversationTurns.get(id) ?? Promise.resolve();
  const result = previous.then(turn);
  const finished = result.then(
    () => undefined,
    () => undefined
  );
  conversationTurns.set(id, finished);
  try {
    return await result;
  } finally {
    if (conversationTurns.get(id) === finished) conversationTurns.delete(id);
  }
}

type NormTurnResult<T = OpenAIResponsePayload> = { completion: T; notice?: string } | { error: string };

function saveCharge(context: GuildContext, id: string, delta: ConversationUsage): ConversationUsage {
  // If the atomic write fails, retry this charge before allowing another paid turn on the same conversation.
  pendingCharges.set(id, delta);
  const total = context.configStore.addConversationUsage(id, delta);
  pendingCharges.delete(id);
  return total;
}

async function meteredNormResponse<T extends NormUsageResponse>(
  context: GuildContext,
  request: (conversationId: string) => Promise<NormTurnResult<T>>
): Promise<NormTurnResult<T>> {
  let notice: string | undefined;
  for (;;) {
    const id = await ensureConversation(context);
    const result = await withConversationTurn(id, async (): Promise<NormTurnResult<T> | undefined> => {
      if (context.configStore.getGuildConfig(context.guildId)?.openAiConversationId !== id) return;
      const pending = pendingCharges.get(id);
      const usage = pending ? saveCharge(context, id, pending) : context.configStore.getConversationUsage(id);
      const reason = rotationReason(usage);
      if (reason) {
        if (await startFreshConversation(context, id)) notice = `I started a new conversation because ${reason}.`;
        return;
      }
      const turn = await request(id);
      if ("error" in turn) return turn;
      const delta = estimateNormResponseUsage(turn.completion);
      try {
        const total = saveCharge(context, id, delta);
        const reached = rotationReason(total);
        if (reached && (await startFreshConversation(context, id))) {
          notice = `I started a new conversation because ${reached}.`;
        }
      } catch (error) {
        console.error(
          `${normLogPrefix(context)} Conversation budget update failed: ${describeOperationalError(error)}`
        );
        notice = "I'll retry the conversation budget update before answering another prompt.";
      }
      return { completion: turn.completion, notice };
    });
    if (result) return result;
  }
}

async function requestNormResponse(
  context: GuildContext,
  conversationId: string,
  actor: { id: string; username: string },
  prompt: string,
  attachments: NormAttachment[]
): Promise<NormTurnResult> {
  const unavailableReply = `<@${actor.id}> I couldn't reach OpenAI right now. Please try again in a bit.`;
  let activeAttachments = attachments.slice(0, 3);
  let completion: OpenAIResponsePayload | undefined;
  const checkedHistory = new Set<string>();
  let removedHistoryItems = 0;

  while (!completion) {
    const request = buildNormResponseRequest(conversationId, actor, prompt, activeAttachments);
    const hasAttachmentInputs = request.hasAttachmentInputs;

    try {
      completion = (await context.openai.responses.create(request.request, { maxRetries: 0 })) as OpenAIResponsePayload;
    } catch (error: unknown) {
      const details = getOpenAIErrorDetails(error);
      const failure = getAttachmentDownloadFailure(details);
      let cleanupFailure = "";
      if (failure) {
        const missing = await Promise.all(
          activeAttachments.map((attachment) =>
            isMissingAttachment(failure, isImageAttachment(attachment) ? "input_image" : "input_file", attachment.url)
          )
        );
        if (missing.some(Boolean)) {
          activeAttachments = activeAttachments.filter((_, index) => !missing[index]);
          continue;
        }

        const historyKey = "url" in failure ? failure.url : failure.type;
        if (!checkedHistory.has(historyKey) && checkedHistory.size < MAX_HISTORY_CLEANUP_PASSES) {
          checkedHistory.add(historyKey);
          try {
            const deletedCount = await deleteMissingAttachmentItems(context, conversationId, failure);
            if (deletedCount > 0) {
              removedHistoryItems += deletedCount;
              continue;
            }
          } catch (cleanupError) {
            cleanupFailure = ` History cleanup failed: ${describeOperationalError(cleanupError)}`;
          }
        }
      }

      console.error(
        `${normLogPrefix(context)} OpenAI responses.create failed: ${describeOperationalError(error)}${cleanupFailure}`
      );
      let reply = unavailableReply;
      if (failure) {
        reply = `<@${actor.id}> OpenAI couldn't download a file from this conversation. Try attaching a fresh copy.`;
      } else if (details.status === 400 && hasAttachmentInputs) {
        reply = `<@${actor.id}> I couldn't read one or more attached files. The file link may have expired, or OpenAI may not support that file type. Try reattaching it or sending a PDF/text file.`;
      }
      return { error: reply };
    }
  }

  const skippedAttachments = attachments.length - activeAttachments.length;
  if (skippedAttachments || removedHistoryItems) {
    console.info(
      `${normLogPrefix(context)} Recovered from an attachment download failure. Current attachments skipped: ${skippedAttachments}. History items removed: ${removedHistoryItems}.`
    );
  }

  return { completion };
}

async function runNormPrompt(
  context: GuildContext,
  prompt: string,
  attachments: NormAttachment[],
  respond: {
    edit: (payload: string | { content?: string; files?: Array<{ attachment: string }> }) => Promise<void>;
    followUp: (payload: string) => Promise<void>;
  },
  actor: { id: string; username: string }
): Promise<void> {
  if (getKnownNonImageFileBytes(attachments) > MAX_OPENAI_FILE_INPUT_BYTES) {
    await respond.edit(
      `<@${actor.id}> I can read attached files up to 50 MB total. This set is too large; try fewer or smaller files.`
    );
    return;
  }
  let turn: NormTurnResult;
  try {
    turn = await meteredNormResponse(context, (id) => requestNormResponse(context, id, actor, prompt, attachments));
  } catch (error) {
    console.error(`${normLogPrefix(context)} OpenAI conversation setup failed: ${describeOperationalError(error)}`);
    await respond.edit(
      `<@${actor.id}> I couldn't prepare the OpenAI conversation right now. Please try again in a bit.`
    );
    return;
  }
  if ("error" in turn) {
    await respond.edit(turn.error);
    return;
  }
  const { completion } = turn;
  const outputText = sanitizeDiscordText((completion.output_text || "").trim());
  const imageOutputs = Array.isArray(completion.output)
    ? completion.output.filter((output: OpenAIResponseOutput) => output.type === "image_generation_call")
    : [];

  if (imageOutputs.length > 0) {
    const files: Array<{ attachment: string }> = [];
    let count = 0;
    for (const imageOutput of imageOutputs) {
      if (count >= 4) break;
      const imageBase64 = imageOutput.result;
      if (!imageBase64) continue;

      const imageFile = buildGeneratedMediaPath("images", `${actor.username}-${count}`, "png");
      fs.writeFileSync(imageFile, Buffer.from(imageBase64, "base64"));
      files.push({ attachment: imageFile });
      count += 1;
    }

    const chunks = outputText ? chunkMessage(outputText) : [];
    await respond.edit({ content: chunks.shift(), files });
    for (const chunk of chunks) {
      await respond.followUp(chunk);
    }
  } else if (outputText) {
    const parts = chunkMessage(outputText);
    await respond.edit(parts.shift() as string);
    for (const part of parts) {
      await respond.followUp(part);
    }
  } else {
    await respond.edit(`<@${actor.id}> I didn't get anything back from OpenAI.`);
  }

  if (turn.notice) await respond.followUp(turn.notice);
}

async function tryRocketStatsQuestion(
  context: GuildContext,
  actor: { id: string; username: string },
  prompt: string,
  attachments: NormAttachment[],
  readOwnRocketStats: () => Promise<string>,
  responder: ReturnType<typeof createScheduledCommandResponder>
): Promise<{ handled: boolean; notice?: string }> {
  const key = `${context.guildId}:${actor.id}`;
  let notice: string | undefined;
  let answer: string;
  let stage = "stats selection";
  try {
    const route = await meteredNormResponse(context, async () => ({
      completion: await context.openai.responses.create(statsSelectionRequest(normModel, key, prompt), {
        maxRetries: 0,
      }),
    }));
    if ("error" in route) throw new Error("Could not route this question.");
    notice = route.notice;
    const selection = statsSelection(route.completion);
    if (selection === "chat") {
      rememberStatsTopic(key);
      return { handled: false, notice };
    }
    if (selection === "clarify") {
      rememberStatsTopic(key, "clarification");
      answer = "Do you mean your own synced Rocket League stats? Let me know which stat you want to check.";
    } else if (getKnownNonImageFileBytes(attachments) > MAX_OPENAI_FILE_INPUT_BYTES) {
      answer = "I can read attached files up to 50 MB total. Try fewer or smaller files.";
    } else {
      rememberStatsTopic(key, "stats");
      stage = "stats lookup";
      const result = await meteredNormResponse(context, async () => {
        const totals = await readOwnRocketStats();
        const files = buildNormInputContent(actor, prompt, attachments).slice(1);
        stage = "stats answer";
        return {
          completion: await context.openai.responses.create(
            statsAnswerRequest(normModel, systemMessage, prompt, files, selection, totals),
            { maxRetries: 0 }
          ),
        };
      });
      if ("error" in result) throw new Error("No stats response.");
      notice = result.notice ?? notice;
      answer = result.completion.output_text?.trim() || "I couldn't answer from your synced stats. Try /rl stats.";
    }
  } catch (error) {
    // The decision may be incomplete or the lookup unavailable. Keep this question out of shared chat.
    const status = getOpenAIErrorDetails(error).status;
    console.warn(`${normLogPrefix(context)} ${stage} failed${status ? ` (HTTP ${status})` : ""}.`);
    answer = "I couldn't process this question right now. Try again, or use /rl stats for your synced totals.";
  }
  const chunks = chunkMessage(sanitizeDiscordText(answer));
  await responder.edit({ allowedMentions: { parse: [] }, content: chunks.shift()! });
  for (const content of chunks) {
    await responder.followUp({ allowedMentions: { parse: [] }, content, flags: MessageFlags.Ephemeral });
  }
  return { handled: true, notice };
}

export async function handleEasterEggSlashInteraction(
  context: GuildContext,
  interaction: ChatInputCommandInteraction,
  readOwnRocketStats?: () => Promise<string>
): Promise<void> {
  const responder = createScheduledCommandResponder(
    interaction,
    context.scheduler,
    `easter-egg-${interaction.commandName}`
  );

  switch (interaction.commandName) {
    case EASTER_EGG_SLASH_COMMANDS.Norm: {
      const prompt = interaction.options.getString("prompt");
      if (!prompt) {
        await responder.edit("Prompt was empty.");
        return;
      }

      const attachments = [1, 2, 3]
        .map((index) => {
          return (
            interaction.options.getAttachment(`file${index}`) ?? interaction.options.getAttachment(`image${index}`)
          );
        })
        .filter((attachment): attachment is NonNullable<typeof attachment> => Boolean(attachment))
        .map((attachment) => ({
          contentType: attachment.contentType,
          size: attachment.size,
          url: attachment.url,
        }));

      await enqueueNormTask(context, async () => {
        const actor = { id: interaction.user.id, username: interaction.user.username };
        const stats = readOwnRocketStats
          ? await tryRocketStatsQuestion(context, actor, prompt, attachments, readOwnRocketStats, responder)
          : undefined;
        if (!stats?.handled) {
          await runNormPrompt(
            context,
            prompt,
            attachments,
            {
              edit: async (payload) => {
                if (!readOwnRocketStats) return responder.edit(payload);
                // Discord fixes visibility on defer. Resolve the private original first so the next message can be public.
                await responder.edit("Posting my reply in this channel…");
                await responder.followUp(typeof payload === "string" ? { content: payload } : payload);
                try {
                  await context.scheduler.enqueue(() => interaction.deleteReply(), {
                    label: "norm-remove-acknowledgement",
                    priority: "normal",
                    rateLimitKey: `interaction:${interaction.id}`,
                  });
                } catch {
                  // The public reply succeeded. Still deliver any remaining text and attachments.
                  console.warn(`${normLogPrefix(context)} Could not remove the temporary Discord acknowledgement.`);
                }
              },
              followUp: (content) => responder.followUp({ allowedMentions: { parse: [] }, content }),
            },
            actor
          );
        }
        if (stats?.notice) await responder.followUp({ content: stats.notice, flags: MessageFlags.Ephemeral });
      });
      break;
    }
  }
}
