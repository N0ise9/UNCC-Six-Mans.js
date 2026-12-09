using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows.Forms;

namespace NormCompanion
{
    internal static partial class TrayUiTests
    {
        private static void CheckThemePreferences()
        {
            Expect(CompanionStyle.ResolveMode(false, 0) == CompanionThemeMode.Dark &&
                CompanionStyle.ResolveMode(false, 1) == CompanionThemeMode.Light &&
                CompanionStyle.ResolveMode(false, null) == CompanionThemeMode.Light &&
                CompanionStyle.ResolveMode(false, "0") == CompanionThemeMode.Light &&
                CompanionStyle.ResolveMode(true, 0) == CompanionThemeMode.HighContrast &&
                CompanionStyle.ResolveMode(true, 1) == CompanionThemeMode.HighContrast,
                "Follow the Windows app preference, with contrast themes taking precedence");
            try
            {
                using (var button = new CompanionButton())
                    foreach (var mode in new[] { CompanionThemeMode.Dark, CompanionThemeMode.Light })
                        foreach (var accent in new[] { Color.Yellow, Color.Black, Color.White, Color.Purple })
                        {
                            CompanionStyle.SetMode(mode, accent);
                            CompanionStyle.StyleButton(button, true);
                            foreach (var background in new[] { button.BackColor, button.FlatAppearance.MouseOverBackColor,
                                button.FlatAppearance.MouseDownBackColor })
                                Expect(Contrast(button.ForeColor, background) >= 4.5,
                                    "Primary button text must stay readable with " + accent.Name + " in " + mode);
                            Expect(Contrast(CompanionStyle.Accent, CompanionStyle.Canvas) >= 4.5 &&
                                Contrast(CompanionStyle.Accent, CompanionStyle.Banner) >= 4.5,
                                "Links and banner captions must stay readable with " + accent.Name + " in " + mode);
                        }
            }
            finally { CompanionStyle.SetMode(CompanionStyle.DetectMode()); }
        }

        private static double Luminance(Color color)
        {
            Func<byte, double> linear = channel => {
                double srgb = channel / 255.0;
                return srgb <= 0.04045 ? srgb / 12.92 : Math.Pow((srgb + 0.055) / 1.055, 2.4);
            };
            return 0.2126 * linear(color.R) + 0.7152 * linear(color.G) + 0.0722 * linear(color.B);
        }

        private static double Contrast(Color first, Color second)
        {
            double a = Luminance(first), b = Luminance(second);
            return (Math.Max(a, b) + 0.05) / (Math.Min(a, b) + 0.05);
        }

        [DllImport("dwmapi.dll", ExactSpelling = true)]
        private static extern int DwmGetWindowAttribute(IntPtr window, int attribute, out int value, int size);

        private static void CheckLiveDashboardThemes(CompanionWindow form, Action<CompanionThemeMode> changeTheme)
        {
            var version = Named<Label>(form, "companionVersion");
            var more = Named<Button>(form, "moreOptions");
            var settings = Named<TableLayoutPanel>(form, "advancedOptions");
            var startup = Named<CheckBox>(settings, "startWithWindows");
            var rate = Field<ComboBox>(form, "captureRate");
            var banner = (CaptureBanner)Field<Label>(form, "status").Parent;
            var button = Named<Button>(form, "serverAnalytics");
            var menu = Field<ContextMenuStrip>(form, "menu");
            var preview = Environment.GetEnvironmentVariable("NORM_THEME_PREVIEW_DIR");
            foreach (var mode in new[] { CompanionThemeMode.Light, CompanionThemeMode.Dark, CompanionThemeMode.HighContrast })
            {
                changeTheme(mode);
                bool highContrast = mode == CompanionThemeMode.HighContrast;
                Expect(CompanionStyle.Mode == mode && form.BackColor == CompanionStyle.Canvas &&
                    form.ForeColor == CompanionStyle.Ink && version.ForeColor == CompanionStyle.Muted &&
                    startup.Parent.BackColor == CompanionStyle.Surface && startup.ForeColor == CompanionStyle.Ink &&
                    rate.ForeColor == CompanionStyle.Ink && rate.BackColor == CompanionStyle.Canvas,
                    mode + " must reach dashboard text, option cards, and dropdowns");
                int titleBar;
                if (DwmGetWindowAttribute(form.Handle, 20, out titleBar, sizeof(int)) == 0)
                    Expect((titleBar != 0) == (mode == CompanionThemeMode.Dark), mode + " title bar preference");
                if (highContrast)
                    Expect(form.BackColor == SystemColors.Window && form.ForeColor == SystemColors.WindowText &&
                        button.FlatStyle == FlatStyle.System && menu.RenderMode == ToolStripRenderMode.System,
                        "Contrast themes must use Windows colors and native menu and buttons");
                else
                    Expect((form.BackColor.GetBrightness() > 0.5) == (mode == CompanionThemeMode.Light) &&
                        button.BackColor == CompanionStyle.Accent && menu.BackColor == CompanionStyle.Surface &&
                        Contrast(version.ForeColor, form.BackColor) >= 4.5, mode + " palette has unreadable or stale colors");

                using (var bitmap = new Bitmap(banner.Width, banner.Height))
                {
                    banner.DrawToBitmap(bitmap, banner.ClientRectangle);
                    var left = bitmap.GetPixel(banner.Width / 4, banner.Height - 7);
                    Expect(left.ToArgb() == CompanionStyle.Banner.ToArgb(),
                        mode + " must draw the banner in the current theme");
                    if (highContrast)
                        Expect(bitmap.GetPixel(banner.Width * 9 / 10, banner.Height / 2).ToArgb() == SystemColors.Window.ToArgb(),
                            "High contrast must remove the background image");
                }
                if (!String.IsNullOrEmpty(preview) && !highContrast)
                {
                    Directory.CreateDirectory(preview);
                    using (var bitmap = new Bitmap(form.Width, form.Height))
                    {
                        form.DrawToBitmap(bitmap, new Rectangle(Point.Empty, form.Size));
                        bitmap.Save(Path.Combine(preview, mode + ".png"), ImageFormat.Png);
                    }
                }
            }
            more.PerformClick();
            var selectedRate = rate.SelectedItem;
            changeTheme(CompanionThemeMode.Light);
            Expect(settings.Visible && more.Text == "Fewer options" && Object.Equals(rate.SelectedItem, selectedRate) &&
                Named<CheckBox>(settings, "startWithWindows") == startup,
                "A live theme change must preserve the expanded section, controls, and selected capture rate");
            more.PerformClick();
        }
    }
}
