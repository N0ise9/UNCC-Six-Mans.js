using System;
using System.IO;
using System.Windows.Forms;

namespace NormCompanion
{
    internal static class ReplayLaunchReminderTests
    {
        internal static void Check(string root)
        {
            var path = Path.Combine(root, "launch-reminder-tests");
            var state = new ReplaySavePreferences.Settings {
                Player = "player", Device = "device", Enabled = true, Detected = Keys.Back
            };
            Func<string, Keys, bool> unverified = (device, key) => false;
            var first = new DateTime(2026, 12, 11, 12, 0, 0, DateTimeKind.Utc);
            var next = first.AddMinutes(1);
            var third = next.AddMinutes(1);
            var reminder = new ReplayLaunchReminder(path);
            Check(!reminder.TryClaim(null, state, unverified), "Notification before Rocket League launch.");
            Check(!reminder.TryClaim(DateTime.MinValue, state, unverified), "No unique launch identity.");
            Check(!reminder.TryClaim(first, null, unverified), "Notification without pairing.");
            state.Enabled = false;
            Check(!reminder.TryClaim(first, state, unverified), "Notification with autosave off.");
            state.Enabled = true;
            state.Override = Keys.F11;
            Check(!reminder.TryClaim(first, state, (device, key) => device == "device" && key == Keys.F11),
                "Notification for an already verified key override.");
            Check(reminder.TryClaim(first, state, unverified), "Missing the first unverified launch notification.");
            Check(!reminder.TryClaim(first, state, unverified), "Repeated notification in the same game process.");
            Check(!new ReplayLaunchReminder(path).TryClaim(first, state, unverified),
                "Restarting Companion repeated the notification for the same game process.");
            Check(reminder.TryClaim(next, state, unverified), "Missing the next unverified launch notification.");
            Check(!reminder.TryClaim(first, state, unverified), "Resuming an older process repeated the notification.");
            state.Override = Keys.None;
            Check(!reminder.TryClaim(third, state, (device, key) => device == "device" && key == Keys.Back),
                "A verified binding did not stop notifications on later launches.");
        }

        private static void Check(bool correct, string reason)
        {
            if (!correct) throw new Exception(reason);
        }
    }
}
