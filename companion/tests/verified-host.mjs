import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";

export async function testUsernameBackfill(RocketStats, database, pool) {
  const guild = "112233440000000001", secondGuild = "112233440000000002";
  const user = "999999999999999991", peer = "999999999999999992", unknown = "999999999999999993";
  const player = "Steam|76561198000000003|0";
  const host = new RocketStats({ getGuildConfigResult: () => ({ config: { enabled: true, rocketLeagueStats: true } }) },
    { database, origin: "https://relay.example.org", key: randomBytes(32).toString("hex") });
  host.relay = async () => ({ code: randomBytes(32).toString("base64url") });
  const members = async () => (await pool.query(
    "SELECT id,link,discord_username,steam_name FROM norm_stats.members WHERE discord_id=$1 ORDER BY guild_id", [user])).rows;
  try {
    await host.authorize(guild, user, player);
    await host.authorize(secondGuild, user, player);
    await host.authorize(guild, peer, "Steam|76561198000000004|0");
    const original = await members();
    assert.deepEqual(original.map(row => row.discord_username), [null, null]);
    assert.deepEqual(await host.missingDiscordUsernameIds("999999999999999990", 1), [user]);
    assert.deepEqual(await host.missingDiscordUsernameIds(user, 1), [peer]);
    await host.authorize(guild, user, player, "current.name");
    await host.updateDiscordUsername(user, "earlier.lookup", true);
    assert.deepEqual(await members(), original.map((row, index) => ({
      ...row, discord_username: index === 0 ? "current.name" : "earlier.lookup"
    })));
    await host.updateDiscordUsername(user, "RenamedUser");
    for (const invalid of ["   ", "two\nlines", "x".repeat(33)]) {
      await host.updateDiscordUsername(user, invalid);
    }
    assert.deepEqual(await members(), original.map(row => ({ ...row, discord_username: "RenamedUser" })));
    await host.pair(guild, user, "current.handle");
    assert.equal((await members())[0].discord_username, "current.handle");
    await host.updateDiscordUsername(unknown, "never.linked");
    assert.equal((await pool.query("SELECT 1 FROM norm_stats.members WHERE discord_id=$1", [unknown])).rowCount, 0);
    assert.deepEqual(await host.missingDiscordUsernameIds("999999999999999990", 1), [peer]);

    const rival = "Steam|76561198000000004|0";
    assert.deepEqual(await host.steamPlayerIds("Steam|76561198000000002|0", 2), [player, rival]);
    assert.deepEqual(await host.steamPlayerIds(player, 1), [rival]);
    const beforeSteam = await members();
    await host.updateSteamName(player, "Steam 🚀");
    await host.updateSteamName(player, "");
    await host.updateSteamName(player.replace("|0", "|1"), "other local player");
    await host.authorize(guild, user, player);
    assert.deepEqual(await members(), beforeSteam.map(row => ({ ...row, steam_name: "Steam 🚀" })));

    const epic = "Epic|" + "a".repeat(32) + "|0";
    await host.unlink(guild, user);
    await host.authorize(guild, user, epic, "same.discord");
    await host.updateSteamName(player, "Steam renamed"); // Previous account request completing after relink.
    await host.updateSteamName(epic, "ignored");
    assert.deepEqual((await members()).map(row => row.steam_name), [null, "Steam renamed"]);
    assert.ok(!(await host.steamPlayerIds()).includes(epic));
    await host.authorize(secondGuild, unknown, "Steam|76561198000000005|0");
    await host.disableGuild(secondGuild);
    assert.ok(!(await host.steamPlayerIds()).includes(player));
    assert.ok(!(await host.missingDiscordUsernameIds(peer)).includes(unknown));
    await host.updateDiscordUsername(user, "active.guild");
    await host.updateSteamName(player, "late.refresh");
    assert.deepEqual((await members()).map(row => [row.discord_username, row.steam_name]),
      [["active.guild", null], ["RenamedUser", "Steam renamed"]]);
  } finally { await host.dispose(); }
}

export async function testClaimedHost(RocketStats, database, pool) {
  const guild = "777777777777777777", user = "888888888888888888", other = "999999999999999999";
  const id = "abcdef1234567890".repeat(2), player = `Epic|${id}|0`;
  const origin = "https://relay.example.org", ticket = randomBytes(32).toString("base64url");
  const validUrl = origin + "/verify/epic-companion#" + ticket;
  let enabled = false, response = validUrl;
  const host = new RocketStats({ getGuildConfigResult: () => ({ config: { enabled: true, rocketLeagueStats: enabled } }) },
    { database, origin, key: randomBytes(32).toString("hex") });
  const requests = [];
  host.relay = async (path, body, version = 1) => {
    requests.push({ path, body, version });
    if (path === "enroll") return { code: ticket };
    assert.equal(path, "epic-link");
    assert.equal(version, 2);
    if (!response) throw new Error("Relay unavailable.");
    return { url: response };
  };
  const member = async (discord = user) => (await pool.query(
    "SELECT id,link,player_id,self_reported,discord_username FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2",
    [guild, discord])).rows[0];
  try {
    await assert.rejects(host.claimEpicAccount(guild, user, id), /disabled/);
    enabled = true;
    for (const invalid of ["nickname", "Steam|76561198000000001|0", player.slice(0, -1) + "1"]) {
      await assert.rejects(host.claimEpicAccount(guild, user, invalid), /32-character Epic Account ID/);
    }
    assert.equal(requests.length, 0);
    for (const invalidUrl of ["", origin + "/verify/companion#" + ticket, validUrl.replace("relay.", "external.")]) {
      response = invalidUrl;
      await assert.rejects(host.claimEpicAccount(guild, user, id), /unavailable|Invalid private verification link/);
      assert.equal(await member(), undefined);
    }
    response = validUrl;
    assert.deepEqual(await host.claimEpicAccount(guild, user, "  " + id.toUpperCase() + "  ", "epic.member"), { player, url: validUrl });
    const original = await member();
    assert.equal(original.self_reported, true);
    assert.equal(original.discord_username, "epic.member");
    assert.deepEqual(requests.at(-1).body, { guild, user, link: original.link, playerId: player });
    const pending = await pool.query("SELECT 1 FROM norm_stats.verifications WHERE guild_id=$1", [guild]);
    assert.equal(pending.rowCount, 0);
    await host.claimEpicAccount(guild, user, player);
    await host.pair(guild, user);
    assert.deepEqual(await member(), original);
    const requestCount = requests.length;
    await assert.rejects(host.claimEpicAccount(guild, other, id), /already linked/);
    await assert.rejects(host.claimEpicAccount(guild, user, "a".repeat(32), "different.name"), /already linked/);
    assert.equal(requests.length, requestCount);
    assert.deepEqual(await member(), original);
    assert.equal(await member(other), undefined);

    // Manual confirmation can upgrade a self-reported member. Subsequent submissions preserve the existing status.
    await host.authorize(guild, user, player);
    await host.claimEpicAccount(guild, user, id);
    assert.deepEqual(await member(), { ...original, self_reported: false });
    await host.disableGuild(guild);
    await assert.rejects(host.claimEpicAccount(guild, other, id), /already linked/);
    await host.claimEpicAccount(guild, user, id);
    assert.equal((await member()).id, original.id);
    assert.notEqual((await member()).link, original.link);
    await host.unlink(guild, user);

    // Manual grants issued by older bots can use noncanonical casing, even with retained history.
    await pool.query("INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link) VALUES($1,$2,$3,$4,$5)",
      [randomUUID(), guild, user, player.toUpperCase(), randomUUID()]);
    const historical = await member();
    await assert.rejects(host.claimEpicAccount(guild, other, id), /already linked/);
    const compatible = await host.claimEpicAccount(guild, user, id);
    assert.deepEqual(compatible, { player: historical.player_id, code: origin + " " + ticket });
    assert.deepEqual(requests.at(-1), { path: "enroll", version: 1,
      body: { guild, user, link: historical.link, playerId: historical.player_id } });
    assert.deepEqual(await member(), historical);
    await host.unlink(guild, user);
    const race = await Promise.allSettled([host.claimEpicAccount(guild, user, id), host.claimEpicAccount(guild, other, id)]);
    assert.equal(race.filter(r => r.status === "fulfilled").length, 1);
    assert.match(race.find(r => r.status === "rejected").reason.message, /already linked/);
    const otherGuild = "777777777777777778";
    await host.claimEpicAccount(otherGuild, other, id);
    assert.equal(requests.at(-1).body.guild, otherGuild);
    assert.equal(requests.at(-1).body.user, other);
  } finally { await host.dispose(); }
}

// Exercise the bot's real database transactions with deterministic substitutes for external provider sign-ins.
export async function testVerifiedHost(RocketStats, database, pool) {
  const guild = "444444444444444444", user = "555555555555555555", other = "666666666666666666";
  const owner = "Steam|76561198000000001|0", rival = "Steam|76561198000000002|0";
  const origin = "https://relay.example.org";
  let enabled = true, signedInAs, failHandoff = false, binds = 0;
  const host = new RocketStats({ getGuildConfigResult: () => ({ config: { enabled, rocketLeagueStats: enabled } }) },
    { database, origin, key: randomBytes(32).toString("hex") });
  const secret = () => randomBytes(32).toString("base64url");
  host.relay = async (path, { guild: requestedGuild, playerId }, version) => {
    assert.equal(requestedGuild, guild);
    assert.equal(version, 2);
    if (path === "verify") {
      const id = randomUUID();
      return { id, url: origin + "/verify/" + id + "#" + secret(),
        finishUrl: origin + "/verify/finish#" + secret(), expires: Math.floor(Date.now() / 1000) + 900 };
    }
    if (path === "verify/status") return signedInAs ? { status: "verified", playerId: signedInAs } : { status: "pending" };
    assert.equal(path, "verify/confirm");
    assert.equal(playerId, signedInAs);
    binds++;
    if (failHandoff) throw new Error("Relay unavailable.");
    return { url: origin + "/verify/companion#" + secret() };
  };
  const member = async () => (await pool.query(
    "SELECT id,link,player_id,discord_username FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2", [guild, user])).rows[0];
  try {
    const original = await host.startVerification(guild, user);
    const { id } = await host.startVerification(guild, user);
    await assert.rejects(host.finishVerification(guild, user, original.id), /expired/);
    await assert.rejects(host.finishVerification(guild, other, id), /expired/);
    assert.deepEqual(await host.finishVerification(guild, user, id), { status: "pending" });
    assert.equal(await member(), undefined);
    signedInAs = "Steam|76561198000000001|1";
    await assert.rejects(host.finishVerification(guild, user, id), /proof/);
    signedInAs = owner;
    failHandoff = true;
    await assert.rejects(host.finishVerification(guild, user, id), /unavailable/);
    assert.equal(await member(), undefined);
    failHandoff = false;
    const response = await host.finishVerification(guild, user, id, "steam.member");
    assert.equal(response.status, "confirmed");
    assert.equal(response.player, owner);
    const existing = await member();
    assert.equal(existing.player_id, owner);
    assert.equal(existing.discord_username, "steam.member");
    await host.finishVerification(guild, user, id);
    assert.deepEqual(await member(), existing);
    const { id: conflict } = await host.startVerification(guild, other);
    await assert.rejects(host.finishVerification(guild, other, conflict), /already linked/);
    signedInAs = rival;
    const { id: swap } = await host.startVerification(guild, user);
    await assert.rejects(host.finishVerification(guild, user, swap), /already linked/);
    assert.deepEqual(await member(), existing);
    await host.unlink(guild, other);
    await assert.rejects(host.finishVerification(guild, other, conflict), /expired/);
    await host.disableGuild(guild);
    assert.equal((await member()).id, existing.id);
    assert.equal((await member()).link, null);
    enabled = false;
    await assert.rejects(host.startVerification(guild, user), /disabled/);
    enabled = true;
    await assert.rejects(host.finishVerification(guild, user, swap), /expired/);
    assert.equal(binds, 3);
    await host.unlink(guild, user);
    // Completing a real provider flow also preserves the member and promotes its original self-report.
    const previouslyReported = "Epic|" + "b".repeat(32) + "|0", retained = randomUUID();
    await pool.query("INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,self_reported,link) VALUES($1,$2,$3,$4,true,$5)",
      [retained, guild, user, previouslyReported, randomUUID()]);
    const { id: upgrade } = await host.startVerification(guild, user);
    signedInAs = previouslyReported;
    assert.equal((await host.finishVerification(guild, user, upgrade)).status, "confirmed");
    assert.equal((await member()).id, retained);
    assert.equal((await pool.query("SELECT self_reported FROM norm_stats.members WHERE id=$1", [retained])).rows[0].self_reported, false);
  } finally { await host.dispose(); }
}
