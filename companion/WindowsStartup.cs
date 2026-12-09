using System;
using System.IO;
using Microsoft.Win32;

namespace NormCompanion
{
    internal sealed class WindowsStartup
    {
        internal const string SignInArgument = "--norm-windows-startup";
        private const string RunKey = @"Software\Microsoft\Windows\CurrentVersion\Run";
        private const string SettingsKey = @"Software\Norm Companion App";
        private const string Entry = "Norm Companion App";
        private const string Initialized = "StartupConfigured";
        private readonly RegistryKey currentUser;
        private readonly string executable;

        internal WindowsStartup(RegistryKey currentUser, string executable)
        {
            this.currentUser = currentUser;
            this.executable = Path.GetFullPath(executable);
        }

        private string Command { get { return "\"" + executable + "\" " + SignInArgument; } }

        private string RegisteredCommand()
        {
            using (var run = currentUser.OpenSubKey(RunKey))
                return run == null ? null : run.GetValue(Entry) as string;
        }

        internal bool RegisteredForThisCopy()
        {
            return String.Equals(RegisteredCommand(), Command, StringComparison.OrdinalIgnoreCase);
        }

        internal bool Restore()
        {
            string existing = RegisteredCommand();
            using (var settings = currentUser.OpenSubKey(SettingsKey))
                if (existing == null && settings != null && Object.Equals(settings.GetValue(Initialized), 1))
                    return false;
            if (!String.Equals(existing, Command, StringComparison.OrdinalIgnoreCase)) SetEnabled(true);
            return true;
        }

        internal void SetEnabled(bool enable)
        {
            string command = Command;
            if (enable && command.Length > 260)
                throw new IOException("Move the companion to a shorter folder path to start it with Windows.");
            // The OS entry is the effective setting. The marker distinguishes a new install from a removed entry.
            using (var settings = currentUser.CreateSubKey(SettingsKey))
                settings.SetValue(Initialized, 1, RegistryValueKind.DWord);
            using (var run = currentUser.CreateSubKey(RunKey))
            {
                if (enable) run.SetValue(Entry, command, RegistryValueKind.String);
                else run.DeleteValue(Entry, false);
            }
        }

        internal static bool RegistryUnavailable(Exception ex)
        {
            return ex is UnauthorizedAccessException || ex is System.Security.SecurityException || ex is IOException;
        }
    }
}
