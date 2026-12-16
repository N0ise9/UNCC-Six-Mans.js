import type { ChatInputCommandInteraction, Guild, GuildMember } from "discord.js";
import type { ReadRocketStats, StatsClarification } from "../controllers/normRocketLeagueStats";
import type { DiscordWorkScheduler } from "./DiscordWorkScheduler";
import type { RocketStats } from "./RocketStats";

const mention = /^<@!?(\d{17,20})>$/;
const searchLimit = 100;
type StatsMember = Pick<GuildMember, "id" | "displayName" | "user">;

async function findMember(
  guild: Guild,
  selector: string,
  scheduler: DiscordWorkScheduler
): Promise<StatsMember | StatsClarification> {
  const userId = mention.exec(selector)?.[1];
  const taskOptions = { label: "rocket-stats-find-member", rateLimitKey: `guild:${guild.id}:members` };
  if (userId) {
    try {
      const member = await scheduler.enqueue(
        () => guild.members.fetch({ cache: false, force: true, user: userId }),
        taskOptions
      );
      return member?.id === userId && !member.user.bot ? member : "no_matching_member";
    } catch (error) {
      if (typeof error === "object" && error !== null && "status" in error && error.status === 404) {
        return "no_matching_member";
      }
      return "membership_unavailable";
    }
  }

  const query = selector.replace(/^@/, "").trim();
  if (!query || query.length > 64 || /[<>\r\n]/u.test(query)) return "no_matching_member";
  let found;
  try {
    found = await scheduler.enqueue(
      () => guild.members.search({ cache: false, limit: searchLimit, query }),
      taskOptions
    );
  } catch {
    return "membership_unavailable";
  }
  // Discord searches by username or nickname prefix. A full page could conceal another exact match.
  if (!found || found.size >= searchLimit) return "name_search_incomplete";
  const exact = query.toLowerCase();
  const matches = found.filter(
    (member) => member.user.username.toLowerCase() === exact || member.nickname?.toLowerCase() === exact
  );
  if (matches.size > 1) return "ambiguous_name";
  const member = matches.first();
  return member && !member.user.bot ? member : "no_matching_member";
}

export function serverPlayerStats(
  interaction: ChatInputCommandInteraction,
  guildId: string,
  scheduler: DiscordWorkScheduler,
  stats: RocketStats
): ReadRocketStats {
  return async (selectors, detail, selection = {}) => {
    if (interaction.guildId !== guildId) return { clarification: "membership_unavailable" };
    if (!selectors.length && detail !== "series") return { clarification: "no_matching_member" };
    if (selectors.length > (detail === "coaching" ? 1 : 4)) return { clarification: "too_many_targets" };
    const targets = new Map<string, { reference: string; label: string; username: string }>();
    const caller = interaction.user.id;
    const self = { label: "you", reference: "$self", username: interaction.user.username };
    for (const selector of new Set(selectors)) {
      if (selector === "$self" || mention.exec(selector)?.[1] === caller) {
        targets.set(caller, self);
        continue;
      }
      const guild = interaction.guild;
      if (!guild || guild.id !== guildId) return { clarification: "membership_unavailable", target: selector };
      const member = await findMember(guild, selector, scheduler);
      if (typeof member === "string") return { clarification: member, target: selector };
      targets.set(
        member.id,
        member.id === caller
          ? self
          : {
              label: member.displayName,
              reference: `<@${member.id}>`,
              username: member.user.username,
            }
      );
    }

    // Resolve the complete comparison before reading anyone's stats.
    if (detail === "series")
      return { series: await stats.recentSeries(guildId, [...targets.keys()], selection.seriesPostId) };
    const members = Array.from(targets);
    if (detail === "coaching") {
      const [[id, target]] = members;
      return { coaching: await stats.coaching(guildId, id, selection), reference: target.reference };
    }
    const players = [];
    for (const [id, target] of members) {
      const name = target.label.toLowerCase();
      const sharedName =
        name === "you" || members.some(([other, peer]) => other !== id && peer.label.toLowerCase() === name);
      players.push({
        label: id !== caller && sharedName ? `${target.label} (@${target.username})` : target.label,
        ...(detail === "playstyle" ? { playstyle: await stats.playstyle(guildId, id) } : {}),
        reference: target.reference,
        totals: id === caller ? await stats.stats(guildId, id) : await stats.stats(guildId, id, "this player"),
        username: target.username,
      });
    }
    return { players };
  };
}
