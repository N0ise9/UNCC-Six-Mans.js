import { BaseMessageOptions, Message, TextChannel } from "discord.js";
import { DiscordWorkScheduler } from "./DiscordWorkScheduler";
import { isUnknownDiscordMessage } from "./OperationalErrorReporter";

interface ReconcileTrackedMessagesOptions {
  channel: TextChannel;
  labelPrefix: string;
  payloads: BaseMessageOptions[];
  priority?: "high" | "normal" | "low";
  scheduler: DiscordWorkScheduler;
  trackedMessages: Message[];
}

interface KeyedTrackedMessage {
  key: string;
  message: Message;
}

interface ReconcileKeyedTrackedMessagesOptions {
  channel: TextChannel;
  labelPrefix: string;
  payloads: Array<{ key: string; payload: BaseMessageOptions }>;
  priority?: "high" | "normal" | "low";
  scheduler: DiscordWorkScheduler;
  trackedMessages: KeyedTrackedMessage[];
}

async function updateTrackedMessage(
  {
    scheduler,
    channel,
    labelPrefix,
    priority = "normal",
  }: Pick<ReconcileTrackedMessagesOptions, "scheduler" | "channel" | "labelPrefix" | "priority">,
  message: Message | undefined,
  payload: BaseMessageOptions,
  key: string
): Promise<Message | undefined> {
  if (message) {
    try {
      const edited = await scheduler.enqueue(async () => await message.edit(payload), {
        coalesce: "replace",
        dedupeKey: `message-edit:${message.id}`,
        label: `${labelPrefix}-edit-${key}`,
        priority,
        rateLimitKey: `message:${message.id}:edit`,
      });
      return edited ?? message;
    } catch (error) {
      if (!isUnknownDiscordMessage(error)) throw error;
    }
  }

  return await scheduler.enqueue(async () => await channel.send(payload), {
    label: `${labelPrefix}-create-${key}`,
    priority,
    rateLimitKey: `channel:${channel.id}:send`,
  });
}

async function deleteTrackedMessage(message: Message): Promise<void> {
  try {
    await message.delete();
  } catch (error) {
    if (!isUnknownDiscordMessage(error)) throw error;
  }
}

export async function reconcileTrackedMessages(options: ReconcileTrackedMessagesOptions): Promise<Message[]> {
  const { labelPrefix, payloads, priority = "normal", scheduler, trackedMessages } = options;
  const nextMessages: Message[] = [];
  const total = Math.max(trackedMessages.length, payloads.length);

  for (let index = 0; index < total; index += 1) {
    const message = trackedMessages[index];
    const payload = payloads[index];

    if (payload) {
      const updated = await updateTrackedMessage(options, message, payload, String(index));
      if (updated) {
        trackedMessages[index] = updated;
        nextMessages.push(updated);
      }
      continue;
    }

    if (message) {
      await scheduler.enqueue(() => deleteTrackedMessage(message), {
        coalesce: "replace",
        dedupeKey: `message-delete:${message.id}`,
        label: `${labelPrefix}-delete-${index}`,
        priority,
        rateLimitKey: `message:${message.id}:delete`,
      });
    }
  }

  return nextMessages;
}

export async function reconcileKeyedTrackedMessages(
  options: ReconcileKeyedTrackedMessagesOptions
): Promise<KeyedTrackedMessage[]> {
  const { labelPrefix, payloads, priority = "normal", scheduler, trackedMessages } = options;
  const normalizedPayloads = normalizeKeyedPayloads(payloads);
  const trackedByKey = new Map<string, KeyedTrackedMessage>();
  const duplicateTrackedMessages: KeyedTrackedMessage[] = [];
  const usedKeys = new Set<string>();
  const nextMessages: KeyedTrackedMessage[] = [];

  for (const trackedMessage of trackedMessages) {
    if (trackedByKey.has(trackedMessage.key)) {
      duplicateTrackedMessages.push(trackedMessage);
      continue;
    }

    trackedByKey.set(trackedMessage.key, trackedMessage);
  }

  for (const keyedPayload of normalizedPayloads) {
    const trackedMessage = trackedByKey.get(keyedPayload.key);
    const updated = await updateTrackedMessage(
      options,
      trackedMessage?.message,
      keyedPayload.payload,
      keyedPayload.key
    );
    if (updated) {
      nextMessages.push({
        key: keyedPayload.key,
        message: updated,
      });
      checkpointKeyedTrackedMessage(trackedMessages, keyedPayload.key, updated);
    }
    usedKeys.add(keyedPayload.key);
  }

  for (const duplicateTrackedMessage of duplicateTrackedMessages) {
    await scheduler.enqueue(() => deleteTrackedMessage(duplicateTrackedMessage.message), {
      coalesce: "replace",
      dedupeKey: `message-delete:${duplicateTrackedMessage.message.id}`,
      label: `${labelPrefix}-delete-duplicate-${duplicateTrackedMessage.key}`,
      priority,
      rateLimitKey: `message:${duplicateTrackedMessage.message.id}:delete`,
    });
  }

  for (const trackedMessage of trackedMessages) {
    if (!trackedByKey.has(trackedMessage.key)) {
      continue;
    }

    if (trackedByKey.get(trackedMessage.key)?.message.id !== trackedMessage.message.id) {
      continue;
    }

    if (usedKeys.has(trackedMessage.key)) {
      continue;
    }

    await scheduler.enqueue(() => deleteTrackedMessage(trackedMessage.message), {
      coalesce: "replace",
      dedupeKey: `message-delete:${trackedMessage.message.id}`,
      label: `${labelPrefix}-delete-${trackedMessage.key}`,
      priority,
      rateLimitKey: `message:${trackedMessage.message.id}:delete`,
    });
  }

  return nextMessages;
}

function checkpointKeyedTrackedMessage(trackedMessages: KeyedTrackedMessage[], key: string, message: Message): void {
  const existingIndex = trackedMessages.findIndex((trackedMessage) => trackedMessage.key === key);
  const checkpoint = { key, message };

  if (existingIndex >= 0) {
    trackedMessages[existingIndex] = checkpoint;
    return;
  }

  trackedMessages.push(checkpoint);
}

function normalizeKeyedPayloads(
  payloads: Array<{ key: string; payload: BaseMessageOptions }>
): Array<{ key: string; payload: BaseMessageOptions }> {
  const orderedKeys: string[] = [];
  const payloadByKey = new Map<string, BaseMessageOptions>();

  for (const keyedPayload of payloads) {
    if (!payloadByKey.has(keyedPayload.key)) {
      orderedKeys.push(keyedPayload.key);
    }

    payloadByKey.set(keyedPayload.key, keyedPayload.payload);
  }

  return orderedKeys.map((key) => ({
    key,
    payload: payloadByKey.get(key)!,
  }));
}
