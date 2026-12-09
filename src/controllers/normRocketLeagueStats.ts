import type { FunctionTool } from "openai/resources/responses/responses";

export type StatsDetail = "totals" | "playstyle";
export type StatsClarification =
  "ambiguous_name" | "no_matching_member" | "membership_unavailable" | "name_search_incomplete" | "too_many_targets";
export type ReadRocketStats = (
  players: readonly string[],
  detail: StatsDetail
) => Promise<
  | { players: { reference: string; label: string; username: string; totals: string; playstyle?: object }[] }
  | { clarification: StatsClarification; target?: string }
>;

export const rocketLeagueStatsTool: FunctionTool = {
  description:
    "Look up current synced Rocket League data for one to four members of this Discord server. " +
    "Request totals for scoreboards or playstyle for recent live evidence, replay mechanics and boost pad pickups. " +
    "Replay mechanics are estimates per measured game. Missing moves lack coverage. Double touches include " +
    "goal-bound backboard follow-ups, whiffs are likely missed commitments, and possible own goals are defending " +
    "redirects toward the player's net shortly before an opposing goal. These patterns cannot determine intent.",
  name: "get_rocket_league_stats",
  parameters: {
    additionalProperties: false,
    properties: {
      detail: { enum: ["totals", "playstyle"], type: "string" },
      players: {
        description: "Use $self for this message's author, or the member's Discord mention, username or display name.",
        items: { type: "string" },
        maxItems: 4,
        minItems: 1,
        type: "array",
      },
    },
    required: ["players", "detail"],
    type: "object",
  },
  strict: true,
  type: "function",
};

export async function rocketStatsToolResult(
  read: ReadRocketStats | undefined,
  requester: string,
  encodedArgs: string
): Promise<string> {
  if (!read) return JSON.stringify({ status: "stats_disabled" });
  let args: unknown;
  try {
    args = JSON.parse(encodedArgs);
  } catch {
    return JSON.stringify({ status: "invalid_arguments" });
  }
  if (
    !args ||
    typeof args !== "object" ||
    Object.keys(args).length !== 2 ||
    !("players" in args) ||
    !Array.isArray(args.players) ||
    args.players.length < 1 ||
    args.players.length > 4 ||
    !args.players.every((p): p is string => typeof p === "string" && !!p.trim() && p.length <= 100) ||
    !("detail" in args) ||
    (args.detail !== "totals" && args.detail !== "playstyle")
  )
    return JSON.stringify({ status: "invalid_arguments" });

  try {
    const result = await read(
      args.players.map((p) => p.trim()),
      args.detail
    );
    if ("clarification" in result)
      return JSON.stringify({ reason: result.clarification, status: "needs_clarification", target: result.target });
    return JSON.stringify({
      players: result.players.map(({ label, playstyle, reference, totals, username }) => ({
        isRequester: reference === "$self",
        label,
        member: reference === "$self" ? `<@${requester}>` : reference,
        playstyle,
        totals,
        username,
      })),
      status: "ok",
    });
  } catch {
    // PostgreSQL and Discord lookup errors can contain private connection details.
    return JSON.stringify({ status: "stats_unavailable" });
  }
}
