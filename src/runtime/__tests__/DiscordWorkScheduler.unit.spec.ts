import { RateLimitError } from "discord.js";
import { DiscordWorkScheduler } from "../DiscordWorkScheduler";

describe("DiscordWorkScheduler", () => {
  it("rejects a synchronous execution failure and runs the next task", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    const error = new Error("send failed");
    const execute = jest.fn(() => {
      throw error;
    });
    const failed = scheduler.enqueue(execute);
    expect(execute).toHaveBeenCalledTimes(1);
    const next = scheduler.enqueue(async () => "next");
    await expect(failed).rejects.toBe(error);
    await expect(next).resolves.toBe("next");
    expect(execute).toHaveBeenCalledTimes(1);
  });

  it("rejects a queued task whose shouldRun throws and keeps its successor runnable", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    const gate = Promise.withResolvers<void>();
    const blocker = scheduler.enqueue(() => gate.promise);
    const error = new Error("guard failed");
    const execute = jest.fn(async () => "obsolete");
    const failed = scheduler.enqueue(execute, {
      shouldRun: () => {
        throw error;
      },
    });
    const next = scheduler.enqueue(async () => "next");
    gate.resolve();
    await blocker;
    await expect(failed).rejects.toBe(error);
    expect(execute).not.toHaveBeenCalled();
    await expect(next).resolves.toBe("next");
  });

  it("keeps the lane pause and rejects a task whose rate-limit callback throws", async () => {
    jest.useFakeTimers();
    const scheduler = new DiscordWorkScheduler(1, 0);
    const error = new Error("callback failed");
    const execute = jest.fn(async () => {
      throw { rawError: { retry_after: 0.02 }, status: 429 };
    });
    const failed = scheduler.enqueue(execute, {
      onRateLimit: () => {
        throw error;
      },
      rateLimitKey: "lane",
    });
    const following = jest.fn(async () => "next");
    const next = scheduler.enqueue(following, { rateLimitKey: "lane" });
    await expect(failed).rejects.toBe(error);
    await jest.advanceTimersByTimeAsync(19);
    expect(following).not.toHaveBeenCalled();
    await jest.advanceTimersByTimeAsync(1);
    await expect(next).resolves.toBe("next");
    expect(execute).toHaveBeenCalledTimes(1);
  });

  it("announces the first of repeated SDK rate limits and summarizes recovery", async () => {
    jest.useFakeTimers();
    const scheduler = new DiscordWorkScheduler(1, 0);
    const warn = jest.spyOn(console, "warn").mockImplementation(() => undefined);
    const info = jest.spyOn(console, "info").mockImplementation(() => undefined);
    const limit = new RateLimitError({
      global: true,
      hash: "bucket",
      limit: 1,
      majorParameter: "global",
      method: "GET",
      retryAfter: 25,
      route: "/test",
      scope: "global",
      sublimitTimeout: 0,
      timeToReset: 25,
      url: "https://example.com/test",
    });
    const execute = jest.fn().mockRejectedValueOnce(limit).mockRejectedValueOnce(limit).mockResolvedValueOnce("ok");
    const callback = jest.fn();
    const result = scheduler.enqueue(execute, { label: "queue-edit", onRateLimit: callback, rateLimitKey: "lane" });
    await jest.advanceTimersByTimeAsync(49);
    expect(execute).toHaveBeenCalledTimes(2);
    expect(callback).toHaveBeenCalledTimes(2);
    expect(callback).toHaveBeenCalledWith({ global: true, retryAfterMs: 25 });
    expect(warn).toHaveBeenCalledTimes(1);
    expect(info).not.toHaveBeenCalled();
    await jest.advanceTimersByTimeAsync(1);
    await expect(result).resolves.toBe("ok");
    expect(info).toHaveBeenCalledWith(expect.stringContaining("queue-edit recovered after 2 rate limits"));
  });

  it("does not repeat a send on a non-429 HTTP failure with a retry hint", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    const error = { retryAfter: 0.01, status: 503 };
    const execute = jest.fn().mockRejectedValue(error);
    await expect(scheduler.enqueue(execute)).rejects.toBe(error);
    expect(execute).toHaveBeenCalledTimes(1);
  });

  it("keeps cleanup retries behind higher priority work after a global rate limit", async () => {
    jest.useFakeTimers();
    const scheduler = new DiscordWorkScheduler(1, 0);
    const order: string[] = [];
    let attempts = 0;
    const warnSpy = jest.spyOn(console, "warn").mockImplementation(() => undefined);

    try {
      const cleanup = scheduler.enqueue(async () => {
        if (++attempts === 1) throw { rawError: { global: true, retry_after: 1 } };
        order.push("cleanup");
      }, { priority: "low", rateLimitKey: "message:ping:delete" });
      const normal = scheduler.enqueue(async () => { order.push("queue-update"); }, { priority: "normal" });
      const high = scheduler.enqueue(async () => { order.push("command-reply"); }, { priority: "high" });

      await jest.advanceTimersByTimeAsync(999);
      expect(order).toEqual([]);
      await jest.advanceTimersByTimeAsync(1);
      await Promise.all([cleanup, normal, high]);
      expect(order).toEqual(["command-reply", "queue-update", "cleanup"]);
    } finally {
      warnSpy.mockRestore();
      jest.useRealTimers();
    }
  });

  it("replaces queued edits that share a dedupe key", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    const blockerSignal: { release?: () => void } = {};

    const blocker = scheduler.enqueue(
      async () =>
        await new Promise<void>((resolve) => {
          blockerSignal.release = resolve;
        }),
      {
        label: "blocker",
        priority: "high",
      }
    );

    const firstTask = jest.fn(async () => "first");
    const secondTask = jest.fn(async () => "second");

    const firstPromise = scheduler.enqueue(firstTask, {
      coalesce: "replace",
      dedupeKey: "message-edit:queue",
      label: "queue-edit",
    });
    const secondPromise = scheduler.enqueue(secondTask, {
      coalesce: "replace",
      dedupeKey: "message-edit:queue",
      label: "queue-edit",
    });

    await Promise.resolve();
    const unblock = blockerSignal.release;
    if (typeof unblock === "function") {
      unblock();
    }
    await blocker;
    await scheduler.drain();

    await expect(firstPromise).resolves.toBeUndefined();
    await expect(secondPromise).resolves.toBe("second");
    expect(firstTask).not.toHaveBeenCalled();
    expect(secondTask).toHaveBeenCalledTimes(1);
  });

  it("drops obsolete work when shouldRun fails before dispatch", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    const execute = jest.fn(async () => "stale");

    const result = await scheduler.enqueue(execute, {
      label: "obsolete-edit",
      shouldRun: () => false,
    });

    await scheduler.drain();

    expect(result).toBeUndefined();
    expect(execute).not.toHaveBeenCalled();
  });

  it("retries rate-limited work and resumes processing after retry_after", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    let attempts = 0;
    const warnSpy = jest.spyOn(console, "warn").mockImplementation(() => undefined);

    try {
      const result = await scheduler.enqueue(
        async () => {
          attempts += 1;
          if (attempts === 1) {
            throw { retryAfter: 0.001 };
          }

          return "ok";
        },
        {
          label: "rate-limited-edit",
        }
      );

      await scheduler.drain();

      expect(result).toBe("ok");
      expect(attempts).toBe(2);
      expect(warnSpy).toHaveBeenCalledTimes(1);
    } finally {
      warnSpy.mockRestore();
    }
  });

  it("does not pause unrelated lanes when one lane is rate limited", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    let laneAAttempts = 0;
    const executionOrder: string[] = [];
    const warnSpy = jest.spyOn(console, "warn").mockImplementation(() => undefined);

    try {
      const laneAPromise = scheduler.enqueue(
        async () => {
          laneAAttempts += 1;
          if (laneAAttempts === 1) {
            throw { retryAfter: 0.05 };
          }

          executionOrder.push("lane-a");
          return "lane-a";
        },
        {
          label: "lane-a-edit",
          rateLimitKey: "lane:a",
        }
      );

      const laneBTask = jest.fn(async () => {
        executionOrder.push("lane-b");
        return "lane-b";
      });

      const laneBPromise = scheduler.enqueue(laneBTask, {
        label: "lane-b-edit",
        rateLimitKey: "lane:b",
      });

      await expect(laneBPromise).resolves.toBe("lane-b");
      await expect(laneAPromise).resolves.toBe("lane-a");
      await scheduler.drain();

      expect(laneBTask).toHaveBeenCalledTimes(1);
      expect(executionOrder[0]).toBe("lane-b");
    } finally {
      warnSpy.mockRestore();
    }
  });

  it("still pauses all lanes for a global rate limit", async () => {
    const scheduler = new DiscordWorkScheduler(1, 0);
    let laneAAttempts = 0;
    const executionOrder: string[] = [];
    const warnSpy = jest.spyOn(console, "warn").mockImplementation(() => undefined);

    try {
      const laneAPromise = scheduler.enqueue(
        async () => {
          laneAAttempts += 1;
          if (laneAAttempts === 1) {
            throw {
              rawError: {
                global: true,
                retry_after: 0.05,
              },
            };
          }

          executionOrder.push("lane-a");
          return "lane-a";
        },
        {
          label: "lane-a-edit",
          rateLimitKey: "lane:a",
        }
      );

      const laneBTask = jest.fn(async () => {
        executionOrder.push("lane-b");
        return "lane-b";
      });

      const laneBPromise = scheduler.enqueue(laneBTask, {
        label: "lane-b-edit",
        rateLimitKey: "lane:b",
      });

      await new Promise((resolve) => setTimeout(resolve, 10));
      expect(laneBTask).not.toHaveBeenCalled();

      await expect(laneAPromise).resolves.toBe("lane-a");
      await expect(laneBPromise).resolves.toBe("lane-b");
      await scheduler.drain();

      expect(executionOrder).toEqual(["lane-a", "lane-b"]);
    } finally {
      warnSpy.mockRestore();
    }
  });
});
