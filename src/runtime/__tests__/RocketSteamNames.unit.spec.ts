import { OperationalErrorReporter } from "../OperationalErrorReporter";
import { RocketSteamNames } from "../RocketSteamNames";

const first = "76561198000000001";
const second = "76561198000000002";
const player = (id: string) => `Steam|${id}|0`;

function fixture() {
  const stats = {
    configured: true,
    steamPlayerIds: jest.fn<Promise<string[]>, [string?, number?]>().mockResolvedValue([]),
    updateSteamName: jest.fn<Promise<void>, [string, string]>().mockResolvedValue(undefined),
  };
  const lookup = jest.fn<Promise<string | null>, [string, AbortSignal?]>().mockResolvedValue("Former name");
  const names = new RocketSteamNames(stats, new OperationalErrorReporter(), lookup);
  return { lookup, names, stats };
}

describe("Rocket League Steam profile names", () => {
  beforeEach(() => { jest.useFakeTimers(); });
  afterEach(() => { jest.useRealTimers(); });

  it("fills existing accounts, paces requests and refreshes a renamed Steam profile on a later sweep", async () => {
    const { names, lookup, stats } = fixture();
    stats.steamPlayerIds.mockResolvedValue([player(first), player(second)]);
    lookup.mockResolvedValueOnce(null);
    names.start();
    await jest.advanceTimersByTimeAsync(0);
    expect(lookup).toHaveBeenCalledTimes(1);
    expect(lookup).toHaveBeenCalledWith(first, expect.any(AbortSignal));
    expect(stats.updateSteamName).not.toHaveBeenCalled();
    await jest.advanceTimersByTimeAsync(2_999);
    expect(lookup).toHaveBeenCalledTimes(1);
    await jest.advanceTimersByTimeAsync(1);
    expect(stats.updateSteamName).toHaveBeenCalledWith(player(second), "Former name");
    lookup.mockResolvedValue("Current name");
    await jest.advanceTimersByTimeAsync(24 * 60 * 60_000);
    expect(stats.updateSteamName).toHaveBeenCalledWith(player(second), "Current name");
    names.stop();
  });

  it("wakes for a new verified account without duplicating calls or looking up Epic and guest players", async () => {
    const { names, lookup } = fixture();
    names.start();
    await jest.advanceTimersByTimeAsync(0);
    names.refresh("Epic|" + "c".repeat(32) + "|0");
    names.refresh("Steam|" + first + "|1");
    names.refresh(player(first));
    names.refresh(player(first));
    await jest.advanceTimersByTimeAsync(0);
    names.refresh(player(first));
    await jest.advanceTimersByTimeAsync(60_000);
    expect(lookup).toHaveBeenCalledTimes(1);
    names.stop();
  });

  it("aborts an active lookup on shutdown and never saves its late result", async () => {
    const { names, lookup, stats } = fixture();
    stats.steamPlayerIds.mockResolvedValueOnce([player(first)]);
    let finish!: (name: string) => void;
    lookup.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    names.start();
    await jest.advanceTimersByTimeAsync(0);
    names.stop();
    expect(lookup.mock.calls[0][1]?.aborted).toBe(true);
    finish("Late name");
    await jest.advanceTimersByTimeAsync(24 * 60 * 60_000);
    expect(stats.updateSteamName).not.toHaveBeenCalled();
    expect(stats.steamPlayerIds).toHaveBeenCalledTimes(1);
  });
});
