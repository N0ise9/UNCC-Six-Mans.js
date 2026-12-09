import type { FunctionTool } from "openai/resources/responses/responses";

export type StatsDetail = "totals" | "playstyle" | "series";
export type StatsClarification =
  "ambiguous_name" | "no_matching_member" | "membership_unavailable" | "name_search_incomplete" | "too_many_targets";
export type ReadRocketStats = (
  players: readonly string[],
  detail: StatsDetail,
  seriesPostId?: string
) => Promise<
  | { players: { reference: string; label: string; username: string; totals: string; playstyle?: object }[] }
  | { series: object | null }
  | { clarification: StatsClarification; target?: string }
>;

export const rocketLeagueStatsTool: FunctionTool = {
  description:
    "Look up this Discord server's synced Rocket League data. For individual stats, name one to four members. " +
    "Request totals for scoreboards, playstyle for individual live/replay evidence, or series for the most recent " +
    "Six Mans series containing all named players. Series returns both teams, the first five recognized games, " +
    "observed scores, mechanics and movement. Game numbers are capture order. Players report the official winner. " +
    "Use playstyle for a linked player's support, defensive cover or opponent proximity across recorded games, " +
    "including recent replay teammate scoreboards with coverage for each counter. Use series for the same " +
    "evidence in specific Six Mans games. Spacing and distance are on the pitch plane in " +
    "meters. Use each measure's observed seconds. An opponent's proximity alone cannot establish a challenge. " +
    "Team totals can include anonymous contributions. Do not identify or attribute stats to an unlinked participant. " +
    "Replay mechanics are estimates per measured game. Missing moves lack coverage. Double touches include " +
    "goal-bound backboard follow-ups, whiffs are likely missed commitments, and possible own goals are defending " +
    "redirects toward the player's net shortly before an opposing goal. These patterns cannot determine intent.",
  name: "get_rocket_league_stats",
  parameters: {
    additionalProperties: false,
    properties: {
      detail: { enum: ["totals", "playstyle", "series"], type: "string" },
      players: {
        description: "Use $self for the author or a member's Discord mention, username or display name. " +
          "For the server's latest series, use an empty array.",
        items: { type: "string" },
        maxItems: 4,
        type: "array",
      },
      seriesPostId: {
        description: "For a specific series use its Discord Active Match message ID. Otherwise use null.",
        type: ["string", "null"],
      },
    },
    required: ["players", "detail", "seriesPostId"],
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
    !Object.keys(args).every(key => ["players", "detail", "seriesPostId"].includes(key)) ||
    !("players" in args) ||
    !Array.isArray(args.players) ||
    args.players.length > 4 ||
    !args.players.every((p): p is string => typeof p === "string" && !!p.trim() && p.length <= 100) ||
    !("detail" in args) ||
    (args.detail !== "totals" && args.detail !== "playstyle" && args.detail !== "series") ||
    (args.detail !== "series" && !args.players.length)
  )
    return JSON.stringify({ status: "invalid_arguments" });
  const post = "seriesPostId" in args ? args.seriesPostId : null;
  if (post !== null && (args.detail !== "series" || typeof post !== "string" || !/^\d{17,20}$/.test(post)))
    return JSON.stringify({ status: "invalid_arguments" });

  try {
    const result = await read(
      args.players.map((p) => p.trim()),
      args.detail,
      typeof post === "string" ? post : undefined
    );
    if ("clarification" in result)
      return JSON.stringify({ reason: result.clarification, status: "needs_clarification", target: result.target });
    if ("series" in result)
      return JSON.stringify({ series: result.series, status: result.series ? "ok" : "no_matching_series" });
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
