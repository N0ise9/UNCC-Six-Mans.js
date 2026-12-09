using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;

namespace NormCompanion
{
    internal static class MatchIdentity
    {
        // An observer can recognize their own match after a reconnect; other players and installations get different keys.
        internal static string Derive(string gameKeyPath, string selected, string match)
        {
            if (gameKeyPath == null || String.IsNullOrWhiteSpace(match)) return null;
            Guid guid;
            string matchId = match;
            if (Guid.TryParse(match, out guid))
            {
                if (guid == Guid.Empty) return null;
                matchId = guid.ToString("D");
            }
            byte[] key = null;
            try
            {
                if (!File.Exists(gameKeyPath))
                {
                    key = new byte[32];
                    using (var rng = RandomNumberGenerator.Create()) rng.GetBytes(key);
                    string temp = gameKeyPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
                    try
                    {
                        File.WriteAllBytes(temp, ProtectedData.Protect(key, null, DataProtectionScope.CurrentUser));
                        try { File.Move(temp, gameKeyPath); }
                        catch (IOException) { if (!File.Exists(gameKeyPath)) throw; }
                    }
                    finally { Array.Clear(key, 0, key.Length); File.Delete(temp); }
                }
                key = ProtectedData.Unprotect(File.ReadAllBytes(gameKeyPath), null, DataProtectionScope.CurrentUser);
                if (key.Length != 32) return null;
                byte[] uuid;
                using (var hmac = new HMACSHA256(key))
                    uuid = hmac.ComputeHash(Encoding.UTF8.GetBytes("norm/game/v1\0" + selected + "\0" + matchId)).Take(16).ToArray();
                // Guid's byte array stores its version field in little-endian order.
                uuid[7] = (byte)((uuid[7] & 0x0f) | 0x80);
                uuid[8] = (byte)((uuid[8] & 0x3f) | 0x80);
                return new Guid(uuid).ToString("D");
            }
            catch (CryptographicException) { return null; }
            catch (IOException) { return null; }
            catch (UnauthorizedAccessException) { return null; }
            finally { if (key != null) Array.Clear(key, 0, key.Length); }
        }
    }
}
