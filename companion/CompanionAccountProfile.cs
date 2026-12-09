using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace NormCompanion
{
    public sealed partial class PrivateSync
    {
        internal sealed class AccountProfile
        {
            internal string DiscordId, DiscordUsername, PlatformUsername, ObservedUsername;
        }

        private bool profileRequested;
        private DateTime nextProfileCheck;

        internal AccountProfile ProfileFor(string playerId, bool refresh, string observed = null)
        {
            lock (gate)
            {
                if (device == null || !MatchCapture.SamePlayer(playerId, device.Owner)) return null;
                if (refresh && DateTime.UtcNow >= nextProfileCheck) profileRequested = true;
                if (observed != null && observed != device.ObservedUsername)
                {
                    device.ObservedUsername = observed;
                    try { SaveDevice(device); }
                    catch (IOException) { }
                    catch (UnauthorizedAccessException) { }
                    catch (System.Security.Cryptography.CryptographicException) { }
                }
                return new AccountProfile { DiscordId = device.DiscordId, DiscordUsername = device.DiscordUsername,
                    PlatformUsername = device.PlatformUsername, ObservedUsername = device.ObservedUsername };
            }
        }

        internal static string DisplayName(string value)
        {
            if (String.IsNullOrWhiteSpace(value) || value.Length > 256 ||
                value.Length - value.Count(Char.IsLowSurrogate) > 128) return null;
            string clean = String.Concat(value.Where(c => !Char.IsControl(c) &&
                (Char.GetUnicodeCategory(c) != UnicodeCategory.Format || c == '\u200c' || c == '\u200d') &&
                c != '\u2028' && c != '\u2029')).Trim();
            return clean.Length == 0 ? null : clean;
        }

        private static string ProfileString(Dictionary<string, object> profile, string key)
        {
            object value;
            return profile != null && profile.TryGetValue(key, out value) ? value as string : null;
        }

        private async Task RefreshAccountProfile(Device active, CancellationToken cancel)
        {
            lock (gate)
            {
                if (device != active || !profileRequested || DateTime.UtcNow < nextProfileCheck) return;
                profileRequested = false;
                nextProfileCheck = DateTime.UtcNow.AddMinutes(5);
            }
            // An older or unreachable relay should never interrupt capture or upload.
            try
            {
                using (var reply = await SendAsync(new Uri(active.Origin), "/v2/device/profile", HttpMethod.Get,
                    active.Token, null, cancel).ConfigureAwait(false))
                {
                    if (!reply.IsSuccessStatusCode) return;
                    var data = await ResponseJson(reply).ConfigureAwait(false);
                    string discord = ProfileString(data, "discordId");
                    if (!MatchCapture.SamePlayer(active.Owner, ProfileString(data, "playerId")) ||
                        !Regex.IsMatch(discord ?? "", @"\A[0-9]{17,20}\z")) return;
                    string username = DisplayName(ProfileString(data, "discordUsername"));
                    string platform = DisplayName(ProfileString(data, "platformUsername"));
                    lock (gate)
                    {
                        if (disposed || device != active || cancel.IsCancellationRequested) return;
                        nextProfileCheck = username == null || (platform == null && active.Owner.StartsWith("Steam|", StringComparison.Ordinal))
                            ? DateTime.UtcNow.AddMinutes(active.DiscordId == null ? 1 : 15) : DateTime.UtcNow.AddHours(12);
                        if (active.DiscordId == discord && active.DiscordUsername == username && active.PlatformUsername == platform) return;
                        active.DiscordId = discord;
                        active.DiscordUsername = username;
                        active.PlatformUsername = platform;
                        SaveDevice(active);
                    }
                }
            }
            catch (HttpRequestException) { }
            catch (OperationCanceledException) { }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            catch (System.Security.Cryptography.CryptographicException) { }
            catch (InvalidOperationException) { }
            catch (ArgumentException) { }
        }
    }
}
