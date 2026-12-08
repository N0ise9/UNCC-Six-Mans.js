import type { GuildContext } from "../../runtime/types";
import { ensureConversation } from "../EasterEggs";

function scopeFixture(metadata: Record<string, string>, shared = false, statsEnabled = true) {
  let stored = { guildId: "guild-a", openAiConversationId: "conv_old", rocketLeagueStats: statsEnabled };
  const retrieve = jest.fn(async () => ({ metadata }));
  const update = jest.fn(async () => undefined);
  const create = jest.fn(async () => ({ id: "conv_fresh" }));
  const context = {
    config: stored,
    configStore: {
      getGuildConfig: () => stored,
      isConversationUsedByAnotherGuild: () => shared,
      replaceConversationIfCurrent: (_guild: string, expected: string, id: string) => {
        if (expected === stored.openAiConversationId) stored = { ...stored, openAiConversationId: id };
        return stored;
      },
    },
    guildId: stored.guildId,
    openai: { conversations: { create, retrieve, update } },
  } as unknown as GuildContext;
  return { context, create, update };
}

describe("Rocket League conversation ownership", () => {
  it("keeps an existing single server's conversation and metadata when enabling stats", async () => {
    const { context, create, update } = scopeFixture({ topic: "Six Mans" });
    await expect(ensureConversation(context)).resolves.toBe("conv_old");
    expect(update).toHaveBeenCalledWith("conv_old", { metadata: { norm_stats_guild: "guild-a", topic: "Six Mans" } });
    expect(create).not.toHaveBeenCalled();
  });

  it("starts a separate conversation before using a lookup in an explicitly shared thread", async () => {
    const { context, create, update } = scopeFixture({}, true);
    await expect(ensureConversation(context)).resolves.toBe("conv_fresh");
    expect(create).toHaveBeenCalledWith(expect.objectContaining({ metadata: { norm_stats_guild: "guild-a" } }));
    expect(update).not.toHaveBeenCalled();
  });

  it.each([true, false])(
    "cannot resume a conversation belonging to a different server (stats enabled %s)",
    async (enabled) => {
      const { context, update } = scopeFixture({ norm_stats_guild: "guild-b" }, false, enabled);
      await expect(ensureConversation(context)).resolves.toBe("conv_fresh");
      expect(update).not.toHaveBeenCalled();
    }
  );
});
