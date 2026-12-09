using System;
using System.IO;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;

namespace NormCompanion
{
    internal static class ReplayPreferenceFile
    {
        internal static bool Supported(string id)
        {
            return id != null && Regex.IsMatch(id, @"\A(?:Steam\|[0-9]{17}|Epic\|[a-fA-F0-9]{32})\|0\z");
        }

        internal static string Hash(string text)
        {
            using (var hash = SHA256.Create())
                return BitConverter.ToString(hash.ComputeHash(Encoding.UTF8.GetBytes(text)),0,16).Replace("-", "");
        }

        internal static DateTime? WatchSince(string saved)
        {
            DateTime value;
            return DateTime.TryParseExact(saved, "O", CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out value)
                ? (DateTime?)value.ToUniversalTime() : null;
        }

        internal static string ReadOptional(string path)
        {
            try { return File.ReadAllText(path); }
            catch (FileNotFoundException) { return null; }
            catch (DirectoryNotFoundException) { return null; }
        }

        internal static void Write(string target, string value)
        {
            string directory = Directory.CreateDirectory(Path.GetDirectoryName(target)).FullName;
            string temp = Path.Combine(directory,Guid.NewGuid().ToString("N")+".tmp");
            try
            {
                File.WriteAllText(temp,value,new UTF8Encoding(false));
                if (File.Exists(target)) File.Replace(temp,target,null);
                else File.Move(temp,target);
            }
            finally { File.Delete(temp); }
        }
    }
}
