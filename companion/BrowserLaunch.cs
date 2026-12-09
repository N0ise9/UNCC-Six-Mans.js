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
        private const string ClassesKey = @"Software\Classes";
        private const string SettingsKey = @"Software\Norm Companion App";
        private const string Preference = "BrowserLinksEnabled";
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

        internal static bool RestoreEnabled(RegistryKey currentUser, string executable, RegistryKey mergedClasses = null)
        {
            if (currentUser == null) return false;
            object preference;
            using (var settings = currentUser.OpenSubKey(SettingsKey))
                preference = settings == null ? null : settings.GetValue(Preference);
            using (var classes = currentUser.OpenSubKey(ClassesKey))
            using (var scheme = classes == null ? null : classes.OpenSubKey(Scheme))
            {
                bool registered = Enabled(classes, executable);
                if (Object.Equals(preference, 0))
                {
                    if (registered) SetEnabled(currentUser, executable, false);
                    return false;
                }
                if (registered)
                {
                    if (preference == null)
                        using (var settings = currentUser.CreateSubKey(SettingsKey))
                            settings.SetValue(Preference, 1, RegistryValueKind.DWord);
                    return true;
                }
                if (scheme == null)
                {
                    // A missing registration after initialization also respects removal through Windows.
                    if (preference != null) return false;
                    using (var existing = mergedClasses == null ? null : mergedClasses.OpenSubKey(Scheme))
                        if (existing != null) return false;
                }
                else
                {
                    // Only migrate the known old executable in this installation's directory.
                    string previous = Path.Combine(Path.GetDirectoryName(executable), "NormCompanion.exe");
                    if (!String.Equals(Path.GetFileName(executable), "Norm Companion App.exe", StringComparison.OrdinalIgnoreCase) ||
                        !String.Equals(scheme.GetValue("") as string, "URL:Norm Companion", StringComparison.Ordinal) ||
                        !Enabled(classes, previous)) return false;
                }
            }
            SetEnabled(currentUser, executable, true);
            return true;
        }

        internal static void SetEnabled(RegistryKey currentUser, string executable, bool enable)
        {
            using (var settings = currentUser.CreateSubKey(SettingsKey))
            using (var classes = currentUser.CreateSubKey(ClassesKey))
            {
                if (!enable)
                {
                    using (var existing = classes.OpenSubKey(Scheme))
                        if (existing != null && !Enabled(classes, executable)) return;
                    classes.DeleteSubKeyTree(Scheme, false);
                }
                else
                {
                    using (var scheme = classes.CreateSubKey(Scheme))
                    using (var command = scheme.CreateSubKey(@"shell\open\command"))
                    {
                        command.SetValue("", Command(executable), RegistryValueKind.String);
                        scheme.SetValue("", "URL:Norm Companion App", RegistryValueKind.String);
                        scheme.SetValue("URL Protocol", "", RegistryValueKind.String);
                    }
                }
                settings.SetValue(Preference, enable ? 1 : 0, RegistryValueKind.DWord);
            }
        }

        private static string Command(string executable) { return "\"" + executable + "\" \"%1\""; }
    }
}
