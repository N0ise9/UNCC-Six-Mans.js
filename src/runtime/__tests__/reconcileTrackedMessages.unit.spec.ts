import type { Message, TextChannel } from "discord.js";
import { DiscordWorkScheduler } from "../DiscordWorkScheduler";
import { reconcileKeyedTrackedMessages, reconcileTrackedMessages } from "../reconcileTrackedMessages";

function message(id: string) {
  const edit = jest.fn();
  const remove = jest.fn().mockResolvedValue(undefined);
  const value = { delete: remove, edit, id } as unknown as Message;
  edit.mockResolvedValue(value);
  return { edit, remove, value };
}

function destination() {
  const send = jest.fn();
  const channel = { id: "channel", send } as unknown as TextChannel;
  return { channel, labelPrefix: "status", scheduler: new DiscordWorkScheduler(1, 0), send };
}

const unknownMessage = { code: 10008, status: 404 };
const timeout = { code: "UND_ERR_CONNECT_TIMEOUT" };
const payload = { content: "Updated status" };

describe("Discord message reconciliation", () => {
  it("replaces a deleted status message under its existing key", async () => {
    const target = destination();
    const original = message("deleted");
    const replacement = message("replacement");
    original.edit.mockRejectedValue(unknownMessage);
    target.send.mockResolvedValue(replacement.value);
    const options = {
      ...target,
      payloads: [{ key: "summary", payload }],
      trackedMessages: [{ key: "summary", message: original.value }],
    };

    const first = await reconcileKeyedTrackedMessages(options);
    expect(first).toEqual([{ key: "summary", message: replacement.value }]);
    await reconcileKeyedTrackedMessages({ ...options, trackedMessages: first });
    expect(replacement.edit).toHaveBeenCalledWith(payload);
    expect(target.send).toHaveBeenCalledTimes(1);
  });

  it("retains a replaced leaderboard page when a later edit fails and the operation retries", async () => {
    const target = destination();
    const deleted = message("deleted");
    const replacement = message("replacement");
    const second = message("second");
    deleted.edit.mockRejectedValue(unknownMessage);
    target.send.mockResolvedValue(replacement.value);
    second.edit.mockRejectedValueOnce(timeout);
    const options = {
      ...target,
      payloads: [payload, { content: "Second page" }],
      trackedMessages: [deleted.value, second.value],
    };

    await expect(reconcileTrackedMessages(options)).rejects.toBe(timeout);
    expect(options.trackedMessages).toEqual([replacement.value, second.value]);
    await expect(reconcileTrackedMessages(options)).resolves.toEqual([replacement.value, second.value]);
    expect(target.send).toHaveBeenCalledTimes(1);
    expect(replacement.edit).toHaveBeenCalledWith(payload);
  });

  it.each([timeout, { code: 50013, status: 403 }, { status: 404 }])(
    "propagates edit failure %j without posting a duplicate",
    async (error) => {
      const target = destination();
      const existing = message("existing");
      existing.edit.mockRejectedValue(error);
      const trackedMessages = [{ key: "summary", message: existing.value }];

      await expect(
        reconcileKeyedTrackedMessages({
          ...target,
          payloads: [{ key: "summary", payload }],
          trackedMessages,
        })
      ).rejects.toBe(error);
      expect(trackedMessages).toEqual([{ key: "summary", message: existing.value }]);
      expect(target.send).not.toHaveBeenCalled();
    }
  );

  it("retries transient deletions and accepts a message already removed on the first pass", async () => {
    const target = destination();
    const first = message("first");
    const second = message("second");
    first.remove.mockResolvedValueOnce(undefined).mockRejectedValueOnce(unknownMessage);
    second.remove.mockRejectedValueOnce(timeout);
    const options = {
      ...target,
      payloads: [],
      trackedMessages: [
        { key: "first", message: first.value },
        { key: "second", message: second.value },
      ],
    };

    await expect(reconcileKeyedTrackedMessages(options)).rejects.toBe(timeout);
    await expect(reconcileKeyedTrackedMessages(options)).resolves.toEqual([]);
    expect(first.remove).toHaveBeenCalledTimes(2);
    expect(second.remove).toHaveBeenCalledTimes(2);
    expect(target.send).not.toHaveBeenCalled();
  });
});
