using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Json = System.Collections.Generic.Dictionary<string, object>;

namespace NormCompanion
{
    internal sealed class SeriesScope
    {
        private static readonly Regex Account = new Regex(@"\A(Steam\|[0-9]{17}|Epic\|[a-fA-F0-9]{32})\|0\z");
        private static readonly Regex OtherPrimaryAccount = new Regex(@"\A[A-Za-z0-9_-]{1,32}\|[A-Za-z0-9_.:-]{1,128}\|0\z");
        internal readonly string Post;
        internal readonly DateTime Opened;
        internal readonly DateTime? Closed;
        internal readonly string[][] Teams;
        internal readonly string[] Players, Digests;
        private readonly DateTime?[][] linkedSince;
        internal readonly bool HasGuests;

        private SeriesScope(string post, DateTime opened, DateTime? closed, string[][] teams, DateTime?[][] since)
        {
            Post = post; Opened = opened; Closed = closed; Teams = teams; linkedSince = since;
            Players = teams.SelectMany(t => t).ToArray();
            HasGuests = Players.Contains(null);
            Digests = Players.Select(id => id == null ? null : Digest("norm-series-player-v1", post, id)).ToArray();
        }

        internal static string Canonical(string id)
        {
            if (id == null || !OtherPrimaryAccount.IsMatch(id)) return null;
            if (id.StartsWith("Epic|", StringComparison.OrdinalIgnoreCase) || id.StartsWith("Steam|", StringComparison.OrdinalIgnoreCase))
            {
                if (!Account.IsMatch(id)) return null;
                return id.StartsWith("Epic|", StringComparison.Ordinal) ? "Epic|" + id.Substring(5).ToLowerInvariant() : id;
            }
            // Only the exact platform account from PrimaryId participates. Local/splitscreen and
            // placeholder IDs cannot establish a console identity.
            string[] parts = id.Split('|');
            if (new[]{"None","Unknown","Local","SplitScreen","Bot"}.Contains(parts[0],StringComparer.OrdinalIgnoreCase) ||
                parts[1].All(c => c == '0')) return null;
            return id;
        }
        internal static string Digest(string domain, string post, string value)
        {
            using (var sha = SHA256.Create())
                return BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(domain + "\n" + post + "\n" + value))).Replace("-", "").ToLowerInvariant();
        }
        internal bool Contains(DateTime start, DateTime when)
        {
            return Opened <= start && when >= start && (!Closed.HasValue || when <= Closed.Value);
        }
        internal bool FullAt(DateTime start)
        {
            return !HasGuests && linkedSince.All(team => team.All(since => since <= start));
        }
        internal SeriesScope AtReplayStart(DateTime start, string owner)
        {
            var teams = Teams.Select((side, t) => side.Select((id, i) =>
                linkedSince[t][i] <= start ? id : null).ToArray()).ToArray();
            string paired = Canonical(owner);
            return paired != null && teams.Any(team => team.Contains(paired))
                ? new SeriesScope(Post, Opened, Closed, teams, linkedSince) : null;
        }
        internal static SeriesScope[] Parse(object scopes, string owner)
        {
            var list = scopes as IList;
            if (list == null || list.Count > 12) throw new FormatException("Invalid series scopes.");
            var result = new List<SeriesScope>();
            foreach (var item in list)
            {
                var row = item as Json;
                if (row == null) continue;
                object post, open, closed, teams;
                DateTime start, end;
                if (!row.TryGetValue("series",out post) || !Regex.IsMatch(post as string ?? "", @"\A[0-9]{17,20}\z") ||
                    !row.TryGetValue("openedAt",out open) || !DateTime.TryParse(open as string,CultureInfo.InvariantCulture,
                        DateTimeStyles.AdjustToUniversal | DateTimeStyles.AssumeUniversal,out start) ||
                    !row.TryGetValue("closedAt",out closed) || !row.TryGetValue("teams",out teams)) continue;
                DateTime? stop = null;
                if (closed != null)
                {
                    if (!DateTime.TryParse(closed as string,CultureInfo.InvariantCulture,DateTimeStyles.AdjustToUniversal |
                        DateTimeStyles.AssumeUniversal,out end) || end < start) continue;
                    stop = end;
                }
                var sides = teams as IList;
                if (sides == null || sides.Count != 2 || !(sides[0] is IList) || !(sides[1] is IList)) continue;
                var raw = sides.Cast<IList>().Select(side => side.Cast<object>().ToArray()).ToArray();
                if (raw.Any(team => team.Any(id => id != null && Canonical(id as string) == null))) continue;
                var roster = raw.Select(side => side.Select(x => Canonical(x as string)).ToArray()).ToArray();
                var ids = roster.SelectMany(t => t).Where(id => id != null).ToArray();
                if (roster[0].Length < 1 || roster[0].Length > 8 || roster[0].Length != roster[1].Length ||
                    !ids.Contains(Canonical(owner)) || ids.Distinct().Count() != ids.Length) continue;
                var since = roster.Select(team => team.Select(id => id == null ? (DateTime?)null : start).ToArray()).ToArray();
                object dated;
                if (row.TryGetValue("linkedSince",out dated))
                {
                    var stamps = dated as IList;
                    if (stamps == null || stamps.Count != 2) continue;
                    bool valid = true;
                    for (int t = 0; t < 2 && valid; t++)
                    {
                        var side = stamps[t] as IList;
                        if (side == null || side.Count != roster[t].Length) { valid = false; break; }
                        for (int i = 0; i < side.Count; i++)
                        {
                            if (side[i] == null && roster[t][i] == null) continue;
                            DateTime stamp;
                            if (roster[t][i] == null || !DateTime.TryParse(side[i] as string,CultureInfo.InvariantCulture,
                                DateTimeStyles.AdjustToUniversal | DateTimeStyles.AssumeUniversal,out stamp) || stamp < start)
                            { valid = false; break; }
                            since[t][i] = stamp;
                        }
                    }
                    if (!valid) continue;
                }
                result.Add(new SeriesScope((string)post,start,stop,roster,since));
            }
            return result.ToArray();
        }

        // Missing, duplicate, substituted and spectator identities cannot establish a series match.
        internal bool Order(string[] ids, int[] sides, out int[] order)
        {
            order = null;
            if (HasGuests || ids.Length != Players.Length || sides.Length != ids.Length) return false;
            var indices = Players.Select(player => Array.IndexOf(ids,player)).ToArray();
            if (indices.Any(i => i < 0)) return false;
            int blue = sides[indices[0]];
            if ((blue != 0 && blue != 1) || indices.Where((index, slot) =>
                sides[index] != (slot < Teams[0].Length ? blue : 1-blue)).Any()) return false;
            order = indices;
            return true;
        }
    }
}
