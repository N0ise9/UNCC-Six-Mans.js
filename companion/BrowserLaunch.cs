using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using Microsoft.Win32;

namespace NormCompanion
{
    internal static class BrowserLaunch
    {
        private const string Scheme = "normcompanion";
        private const string VerifyPrefix = "normcompanion://verify/";
        private static readonly Regex Handoff = new Regex(@"\A[A-Za-z0-9_-]{43}\z");

        internal static string VerifiedHandoff(string argument)
        {
            if (argument == null || argument.Length != VerifyPrefix.Length + 43 ||
                !argument.StartsWith(VerifyPrefix, StringComparison.Ordinal)) return null;
            string value = argument.Substring(VerifyPrefix.Length);
            return Handoff.IsMatch(value) ? value : null;
        }

        // Only the release builder supplies this public origin. Browser arguments never select the relay.
        internal static Uri VerifiedRelay()
        {
            var metadata = typeof(BrowserLaunch).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>()
                .SingleOrDefault(a => a.Key == "NormRelayOrigin");
            Uri uri;
            return metadata != null && Uri.TryCreate(metadata.Value, UriKind.Absolute, out uri) &&
                uri.Scheme == Uri.UriSchemeHttps && uri.GetLeftPart(UriPartial.Authority) == metadata.Value &&
                uri.UserInfo.Length == 0 ? uri : null;
        }

        internal static bool Accepts(string[] args)
        {
            return args.Length == 0 || (args.Length == 1 &&
                (String.Equals(args[0], "normcompanion://open", StringComparison.Ordinal) || VerifiedHandoff(args[0]) != null));
        }

        internal static bool Enabled(RegistryKey classes, string executable)
        {
            if (classes == null) return false;
            using (var scheme = classes.OpenSubKey(Scheme))
            using (var command = classes.OpenSubKey(Scheme + @"\shell\open\command"))
                return scheme != null && scheme.GetValue("URL Protocol") != null && command != null &&
                    String.Equals(command.GetValue(null) as string, Command(executable), StringComparison.OrdinalIgnoreCase);
        }

        internal static bool RestoreEnabled(RegistryKey classes, string executable)
        {
            if (Enabled(classes, executable)) return true;
            if (!String.Equals(Path.GetFileName(executable), "Norm Companion App.exe", StringComparison.OrdinalIgnoreCase))
                return false;
            // Upgrade only the previous opt-in for this same installation directory.
            string previous = Path.Combine(Path.GetDirectoryName(executable), "NormCompanion.exe");
            if (!Enabled(classes, previous)) return false;
            using (var scheme = classes.OpenSubKey(Scheme))
                if (scheme == null || !String.Equals(scheme.GetValue("") as string, "URL:Norm Companion", StringComparison.Ordinal))
                    return false;
            SetEnabled(classes, executable, true);
            return true;
        }

        internal static void SetEnabled(RegistryKey classes, string executable, bool enable)
        {
            if (!enable)
            {
                if (Enabled(classes, executable)) classes.DeleteSubKeyTree(Scheme);
                return;
            }
            using (var scheme = classes.CreateSubKey(Scheme))
            using (var command = scheme.CreateSubKey(@"shell\open\command"))
            {
                command.SetValue("", Command(executable), RegistryValueKind.String);
                scheme.SetValue("", "URL:Norm Companion App", RegistryValueKind.String);
                scheme.SetValue("URL Protocol", "", RegistryValueKind.String);
            }
        }

        private static string Command(string executable) { return "\"" + executable + "\" \"%1\""; }
    }
}
