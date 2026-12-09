import type { Client } from "discord.js";
import { DiscordWorkScheduler } from "../DiscordWorkScheduler";
import { OperationalErrorReporter } from "../OperationalErrorReporter";
import { RocketDiscordUsernames } from "../RocketDiscordUsernames";

function fixture() {
  const members = {
    configured: true,
    missingDiscordUsernameIds: jest.fn<Promise<string[]>, [string?, number?]>().mockResolvedValue([]),
    updateDiscordUsername: jest.fn<Promise<void>, [string, string, boolean?]>().mockResolvedValue(undefined),
  };
  const cache = new Map<string, { id: string; username: string }>();
  const fetch = jest.fn(async (id: string) => ({ id, username: "fetched" }));
  const client = { users: { cache, fetch } } as unknown as Client;
  const errors = new OperationalErrorReporter();
  const failure = jest.spyOn(errors, "failure").mockImplementation(() => {});
  const scheduler = new DiscordWorkScheduler(1, 0);
  const enqueue = jest.spyOn(scheduler, "enqueue");
  const names = new RocketDiscordUsernames(members, client, scheduler, errors);
  return { cache, enqueue, failure, fetch, members, names };
}

describe("Rocket Discord usernames", () => {
  beforeEach(() => { jest.useFakeTimers(); });
  afterEach(() => { jest.useRealTimers(); });

  it("fills missing names with Discord identities, advances past unknown users, and spaces scans", async () => {
    const { names, members, cache, fetch, enqueue } = fixture();
    const ids = Array.from({ length: 25 }, (_, i) => String(100 + i));
    for (const id of ids.slice(2)) cache.set(id, { id, username: "cached" });
    members.missingDiscordUsernameIds.mockResolvedValueOnce(ids).mockResolvedValueOnce(["125"]);
    fetch.mockRejectedValueOnce(new Error("Unknown user")).mockResolvedValueOnce({ id: "wrong", username: "wrong" });
    names.start();
    names.start();
    await jest.advanceTimersByTimeAsync(0);
    expect(members.missingDiscordUsernameIds).toHaveBeenCalledTimes(1);
    expect(members.updateDiscordUsername).toHaveBeenCalledTimes(23);
    expect(members.updateDiscordUsername).toHaveBeenCalledWith("102", "cached", true);
    expect(enqueue).toHaveBeenCalledWith(expect.any(Function), expect.objectContaining({ priority: "low" }));
    await jest.advanceTimersByTimeAsync(30_000);
    expect(members.missingDiscordUsernameIds).toHaveBeenNthCalledWith(2, "124", 25);
    expect(members.updateDiscordUsername).toHaveBeenCalledWith("125", "fetched", true);
    await jest.advanceTimersByTimeAsync(6 * 60 * 60_000);
    expect(members.missingDiscordUsernameIds).toHaveBeenNthCalledWith(3, undefined, 25);
    names.stop();
  });

  it("backs off on database failures while allowing independent updates from Discord interactions", async () => {
    const { names, members, failure } = fixture();
    members.missingDiscordUsernameIds.mockRejectedValueOnce(new Error("Database unavailable"));
    names.start();
    await jest.advanceTimersByTimeAsync(0);
    expect(failure).toHaveBeenCalledTimes(1);
    await names.refresh("123", "renamed");
    expect(members.updateDiscordUsername).toHaveBeenCalledWith("123", "renamed");
    members.updateDiscordUsername.mockRejectedValueOnce(new Error("Database unavailable"));
    await expect(names.refresh("123", "newer")).resolves.toBeUndefined();
    await jest.advanceTimersByTimeAsync(5 * 60_000 - 1);
    expect(members.missingDiscordUsernameIds).toHaveBeenCalledTimes(1);
    await jest.advanceTimersByTimeAsync(1);
    expect(members.missingDiscordUsernameIds).toHaveBeenCalledTimes(2);
    names.stop();
  });

  it("does not write a delayed lookup or schedule further scans after shutdown", async () => {
    const { names, members, fetch } = fixture();
    members.missingDiscordUsernameIds.mockResolvedValueOnce(["123"]);
    let finish!: (user: { id: string; username: string }) => void;
    fetch.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    names.start();
    await jest.advanceTimersByTimeAsync(0);
    names.stop();
    finish({ id: "123", username: "stale" });
    await names.refresh("123", "ignored");
    await jest.advanceTimersByTimeAsync(24 * 60 * 60_000);
    expect(members.updateDiscordUsername).not.toHaveBeenCalled();
    expect(members.missingDiscordUsernameIds).toHaveBeenCalledTimes(1);
  });
});
