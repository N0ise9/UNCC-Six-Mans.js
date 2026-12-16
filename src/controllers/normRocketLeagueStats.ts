import type { FunctionTool } from "openai/resources/responses/responses";
import type { CoachingSelection } from "../runtime/walkthrough";
import { object } from "../services/companionProtocol";

export type StatsDetail = "totals" | "playstyle" | "series" | "coaching";
export type StatsClarification =
  "ambiguous_name" | "no_matching_member" | "membership_unavailable" | "name_search_incomplete" | "too_many_targets";
export type ReadRocketStats = (
  players: readonly string[],
  detail: StatsDetail,
  selection?: CoachingSelection
) => Promise<
  | { players: { reference: string; label: string; username: string; totals: string; playstyle?: object }[] }
  | { series: object | null }
  | { coaching: object | null; reference: string }
  | { clarification: StatsClarification; target?: string }
>;

const fields = ["players", "detail", "seriesPostId", "seriesGame", "recent", "teamSize", "atSeconds"];
const bounds = { atSeconds: 21600, recent: 100, seriesGame: 5, teamSize: 4 };

export const rocketLeagueStatsTool: FunctionTool = {
  description:
    "Look up this Discord server's synced Rocket League data. For coaching, name exactly one member. " +
    "Coaching gives Match Walkthrough decisions, rotations, earlier patterns in that format, practice advice " +
    "and relevant high-level examples. It defaults to the latest personal recording involving that member. " +
    "Use null for all unrequested filters. For other stats, name up to four members. " +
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
      atSeconds: {
        description: "Coaching only. Elapsed walkthrough seconds if specified, e.g. 36 for 0:36. Never time remaining.",
        maximum: bounds.atSeconds, minimum: 0, type: ["number", "null"],
      },
      detail: { enum: ["totals", "playstyle", "series", "coaching"], type: "string" },
      players: {
        description: "Use $self for the author or a member's Discord mention, username or display name. " +
          "For the server's latest series, use an empty array.",
        items: { type: "string" },
        maxItems: 4,
        type: "array",
      },
      recent: {
        description: "Personal coaching only. 1 for latest, 2 for previous, etc. after filtering by team size.",
        maximum: bounds.recent, minimum: 1, type: ["integer", "null"],
      },
      seriesGame: {
        description: "Coaching only. Recorded game number in the specified series or the player's latest series.",
        maximum: bounds.seriesGame, minimum: 1, type: ["integer", "null"],
      },
      seriesPostId: {
        description: "For series or coaching on a series game, use the Discord Active Match message ID if known.",
        type: ["string", "null"],
      },
      teamSize: {
        description: "Coaching only. Players per side if specified, e.g. 2 for doubles.",
        maximum: bounds.teamSize, minimum: 1, type: ["integer", "null"],
      },
    },
    required: fields,
    type: "object",
  },
  strict: true,
  type: "function",
};

function selectionFor(args: Record<string, unknown>, detail: StatsDetail): CoachingSelection | null {
  const { seriesPostId, seriesGame, recent, teamSize, atSeconds } = args;
  const result: CoachingSelection = {};
  if (seriesPostId != null) {
    if (typeof seriesPostId !== "string" || !/^\d{17,20}$/.test(seriesPostId) ||
      (detail !== "series" && !(detail === "coaching" && seriesGame != null))) return null;
    result.seriesPostId = seriesPostId;
  }
  if (detail !== "coaching")
    return [seriesGame, recent, teamSize, atSeconds].every(value => value == null) ? result : null;
  if (seriesGame != null && recent != null) return null;
  for (const name of ["seriesGame", "recent", "teamSize"] as const) {
    const value = args[name], max = bounds[name];
    if (value == null) continue;
    if (typeof value !== "number" || !Number.isInteger(value) || value < 1 || value > max) return null;
    result[name] = value;
  }
  if (atSeconds != null) {
    if (typeof atSeconds !== "number" || !Number.isFinite(atSeconds) || atSeconds < 0 || atSeconds > bounds.atSeconds)
      return null;
    result.atSeconds = atSeconds;
  }
  return result;
}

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
    !object(args) ||
    !Object.keys(args).every(key => fields.includes(key)) ||
    !Array.isArray(args.players) ||
    args.players.length > 4 ||
    !args.players.every((p): p is string => typeof p === "string" && !!p.trim() && p.length <= 100) ||
    (args.detail !== "totals" && args.detail !== "playstyle" &&
      args.detail !== "series" && args.detail !== "coaching") ||
    (args.detail === "coaching" && args.players.length !== 1) ||
    (args.detail !== "series" && !args.players.length)
  )
    return JSON.stringify({ status: "invalid_arguments" });
  const selection = selectionFor(args, args.detail);
  if (!selection) return JSON.stringify({ status: "invalid_arguments" });

  try {
    const result = await read(
      args.players.map((p) => p.trim()),
      args.detail,
      selection
    );
    if ("clarification" in result)
      return JSON.stringify({ reason: result.clarification, status: "needs_clarification", target: result.target });
    if ("series" in result)
      return JSON.stringify({ series: result.series, status: result.series ? "ok" : "no_matching_series" });
    if ("coaching" in result)
      return JSON.stringify({
        coaching: result.coaching,
        member: result.reference === "$self" ? `<@${requester}>` : result.reference,
        status: result.coaching ? "ok" : "no_matching_walkthrough",
      });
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
