import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";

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
    "SELECT id,link,player_id FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2", [guild, user])).rows[0];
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
    const response = await host.finishVerification(guild, user, id);
    assert.equal(response.status, "confirmed");
    assert.equal(response.player, owner);
    const existing = await member();
    assert.equal(existing.player_id, owner);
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
  } finally { await host.dispose(); }
}
