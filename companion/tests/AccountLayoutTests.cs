using System;
using System.Drawing;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace NormCompanion
{
    internal static partial class TrayUiTests
    {
        private static void CheckPairedAccountLayout(string fixture)
        {
            foreach (var account in new[] { LauncherConfigFixture.SteamPlayer, LauncherConfigFixture.EpicPlayer })
            {
                var parts = account.Split('|');
                var state = Directory.CreateDirectory(Path.Combine(fixture, "account-layout-" + parts[0]));
                var pairing = state.CreateSubdirectory("private-sync");
                string name = new string('W', 128), discord = new string('m', 32);
                var device = new { Origin = "http://127.0.0.1:9", Token = new string('Q', 43), Owner = account,
                    Id = Guid.NewGuid().ToString("N"), Verified = parts[0] == "Steam", SelfReported = parts[0] == "Epic",
                    Protocol = 2, PlatformUsername = parts[0] == "Steam" ? name : null,
                    ObservedUsername = name, DiscordUsername = discord, DiscordId = "1234567890123456789" };
                File.WriteAllBytes(Path.Combine(pairing.FullName, "pair.dpapi"), ProtectedData.Protect(
                    Encoding.UTF8.GetBytes(new JavaScriptSerializer().Serialize(device)), null, DataProtectionScope.CurrentUser));
                using (var form = new CompanionWindow(state.FullName, discoverConfig: (launcher, saved, chosen) => null))
                {
                    typeof(CompanionWindow).GetField("started", Private).SetValue(form, true);
                    Field<NotifyIcon>(form, "tray").Visible = false;
                    form.ShowInTaskbar = false;
                    form.Opacity = 0;
                    form.Show();
                    var dashboard = Named<Panel>(form, "dashboard");
                    var accounts = Named<TableLayoutPanel>(form, "accountDetails");
                    var warning = Named<TableLayoutPanel>(form, "replayBindingReminder");
                    var captureStatus = Field<Label>(form, "status");
                    var banner = warning.Parent as CaptureBanner;
                    Expect(warning.Visible && banner != null && captureStatus.Parent == banner &&
                        banner.GetRow(warning) > banner.GetRow(captureStatus) && Object.Equals(warning.Tag, ThemeRole.Warning),
                        "The unverified replay warning belongs below the live capture status.");
                    var platformName = Named<Label>(form, "platformUsername");
                    var platformId = Named<Label>(form, "platformAccountId");
                    var discordName = Named<Label>(form, "discordUsername");
                    var discordId = Named<Label>(form, "discordAccountId");
                    Expect(platformName.Text == (parts[0] == "Steam" ? name : name + "  ·  In-game") &&
                        platformId.Text == "ID  " + parts[1] && discordName.Text == "@" + discord &&
                        discordId.Text == "ID  " + device.DiscordId, "Display the restored paired account details");
                    foreach (var size in new[] { form.Size, form.MinimumSize })
                    {
                        form.Size = size;
                        Application.DoEvents();
                        foreach (var text in new[] { platformName, platformId, discordName, discordId })
                        {
                            dashboard.ScrollControlIntoView(text);
                            Expect(IsFullyInView(text) && !dashboard.HorizontalScroll.Visible,
                                parts[0] + " " + text.Name + " overflows the account grid at " + form.ClientSize);
                            CheckFittedText(text);
                        }
                        var first = accounts.GetControlFromPosition(1, 0);
                        var second = accounts.GetControlFromPosition(1, 1);
                        Expect(first.Left == second.Left && first.Bottom <= second.Top &&
                            first.Right <= accounts.ClientSize.Width && second.Right <= accounts.ClientSize.Width,
                            "Keep both paired accounts aligned inside the grid");
                        var status = Field<Label>(form, "status");
                        typeof(CompanionWindow).GetMethod("ShowUpdateNotice", Private).Invoke(form, new object[] {
                            "The update couldn't be installed. The companion will try again.", false });
                        dashboard.ScrollControlIntoView(status);
                        CheckFittedText(status);
                        foreach (Control child in warning.Controls)
                            if (child is Label) CheckFittedText((Label)child);
                        Expect(IsFullyInView(status), "Show the full multi-sentence capture status at " + form.ClientSize);
                    }
                }
            }
        }

        private static void CheckFittedText(Label label)
        {
            var space = label.ClientSize - label.Padding.Size;
            var measured = TextRenderer.MeasureText(label.Text, label.Font, new Size(space.Width, Int32.MaxValue),
                TextFormatFlags.WordBreak | TextFormatFlags.TextBoxControl | TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding);
            Expect(measured.Width <= space.Width && measured.Height <= space.Height,
                label.Name + " needs " + measured + " but has " + space);
        }
    }
}
