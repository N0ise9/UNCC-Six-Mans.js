import { lookupSteamPersona, steamIdFromPlayerId } from "../steamPersona";

const steamId = "76561197968575517";
const xml = (name: string, id = steamId) =>
  `<profile><steamID64>${id}</steamID64><steamID>${name}</steamID>` +
  "<privacyState>public</privacyState><visibilityState>3</visibilityState></profile>";

describe("Steam persona lookup", () => {
  const originalKey = process.env.STEAM_WEB_API_KEY;
  beforeEach(() => { delete process.env.STEAM_WEB_API_KEY; });
  afterEach(() => {
    if (originalKey === undefined) delete process.env.STEAM_WEB_API_KEY;
    else process.env.STEAM_WEB_API_KEY = originalKey;
    jest.restoreAllMocks();
  });

  it("only extracts the primary user's exact numeric Steam ID", () => {
    expect(steamIdFromPlayerId(`Steam|${steamId}|0`)).toBe(steamId);
    for (const other of [steamId, null, `Steam|${steamId}|1`, ` Epic|${steamId}|0`, "Steam|demo|0"]) {
      expect(steamIdFromPlayerId(other)).toBeUndefined();
    }
  });

  it("authenticates with the optional key and reads the matching public Steam account", async () => {
    process.env.STEAM_WEB_API_KEY = "fixture-key";
    const fetcher = jest.spyOn(globalThis, "fetch").mockResolvedValue(Response.json({ response: { players: [
      { communityvisibilitystate: 3, personaname: "Different account", steamid: "76561197968575519" },
      { communityvisibilitystate: 3, personaname: "Ada 🚗", steamid: steamId },
    ] } }));
    await expect(lookupSteamPersona(steamId)).resolves.toBe("Ada 🚗");
    expect(fetcher).toHaveBeenCalledWith(
      "https://api.steampowered.com/ISteamUser/GetPlayerSummaries/v2/?steamids=" + steamId,
      expect.objectContaining({ headers: { "x-webapi-key": "fixture-key" }, redirect: "error" })
    );
  });

  it.each([
    ["normal entities", "Player &amp; &#x1F680;", "Player & 🚀"],
    ["literal CDATA", "<![CDATA[A&B <C> &amp;]]>", "A&B <C> &amp;"],
    ["numeric nickname", "000123", "000123"],
  ])("reads %s from public Community XML and preserves the 64-bit ID", async (_, input, name) => {
    const fetcher = jest.spyOn(globalThis, "fetch").mockResolvedValue(new Response(xml(input)));
    await expect(lookupSteamPersona(steamId)).resolves.toBe(name);
    expect(fetcher).toHaveBeenCalledWith(
      `https://steamcommunity.com/profiles/${steamId}/?xml=1`,
      expect.objectContaining({ headers: undefined, redirect: "error" })
    );
  });

  it("skips private profiles, incorrect IDs, oversized and malformed responses", async () => {
    const fetcher = jest.spyOn(globalThis, "fetch");
    const invalid = [
      xml("Hidden").replace("public", "private"), xml("Hidden").replace(">3<", ">1<"),
      xml("Wrong", "76561197968575519"), xml("<unexpected/>"), xml("Missing end").slice(0, -3),
      xml("a".repeat(65536)), "<!DOCTYPE profile>" + xml("Foo"), xml(" "),
    ];
    for (const body of invalid) {
      fetcher.mockResolvedValueOnce(new Response(body));
      await expect(lookupSteamPersona(steamId)).resolves.toBeNull();
    }
    process.env.STEAM_WEB_API_KEY = "fixture-key";
    fetcher.mockResolvedValueOnce(Response.json({ response: { players: [
      { communityvisibilitystate: 1, personaname: "Hidden", steamid: steamId },
    ] } }));
    await expect(lookupSteamPersona(steamId)).resolves.toBeNull();
  });

  it("makes no request for non-Steam IDs or a cancelled task and tolerates remote errors", async () => {
    const fetcher = jest.spyOn(globalThis, "fetch").mockRejectedValue(new Error("request failed"));
    await expect(lookupSteamPersona("https://example.org")).resolves.toBeNull();
    await expect(lookupSteamPersona(steamId, AbortSignal.abort())).resolves.toBeNull();
    expect(fetcher).not.toHaveBeenCalled();
    await expect(lookupSteamPersona(steamId)).resolves.toBeNull();
    fetcher.mockResolvedValueOnce(new Response("try again later", { status: 429 }));
    await expect(lookupSteamPersona(steamId)).resolves.toBeNull();
  });
});
