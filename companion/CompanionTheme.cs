using System;
using System.Drawing;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using Microsoft.Win32;

namespace NormCompanion
{
    internal enum CompanionThemeMode { Light, Dark, HighContrast }

    internal static class CompanionStyle
    {
        private const string Personalize = @"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize";
        private const string Dwm = @"Software\Microsoft\Windows\DWM";
        private const int GetHighContrast = 0x0042;
        private const int HighContrastOn = 0x0001;
        private const int ImmersiveDarkMode = 20;
        private const int LegacyImmersiveDarkMode = 19;
        private const int InvalidArgument = unchecked((int)0x80070057);
        private static CompanionThemeMode mode;
        private static Color accent, accentHover, accentPressed;

        static CompanionStyle() { SetMode(DetectMode(), DetectAccent()); }

        internal static CompanionThemeMode Mode { get { return mode; } }
        internal static bool IsHighContrast { get { return mode == CompanionThemeMode.HighContrast; } }

        internal static CompanionThemeMode DetectMode()
        {
            // WinForms caches HighContrast until its own UserPreferenceChanged callback. A window
            // receiving the original Windows broadcast can be notified before that cache refresh.
            var contrast = new HighContrastInfo { Size = Marshal.SizeOf(typeof(HighContrastInfo)) };
            bool highContrast = SystemParametersInfo(GetHighContrast, contrast.Size, ref contrast, 0)
                ? (contrast.Flags & HighContrastOn) != 0 : SystemInformation.HighContrast;
            return ResolveMode(highContrast, highContrast ? null : ReadWindowsValue(Personalize, "AppsUseLightTheme"));
        }

        internal static Color? DetectAccent()
        {
            // DWM stores the user's selected accent as a DWORD in AABBGGRR order.
            object value = ReadWindowsValue(Dwm, "AccentColor");
            if (!(value is int)) return null;
            int bgr = (int)value;
            return Color.FromArgb(bgr & 255, (bgr >> 8) & 255, (bgr >> 16) & 255);
        }

        private static object ReadWindowsValue(string path, string name)
        {
            try
            {
                using (var key = Registry.CurrentUser.OpenSubKey(path))
                    return key == null ? null : key.GetValue(name);
            }
            catch (Exception ex)
            {
                if (!WindowsStartup.RegistryUnavailable(ex)) throw;
                return null;
            }
        }

        internal static CompanionThemeMode ResolveMode(bool highContrast, object appsUseLightTheme)
        {
            if (highContrast) return CompanionThemeMode.HighContrast;
            return Object.Equals(appsUseLightTheme, 0) ? CompanionThemeMode.Dark : CompanionThemeMode.Light;
        }

        internal static void SetMode(CompanionThemeMode value, Color? windowsAccent = null)
        {
            mode = value;
            if (IsHighContrast) return;
            Color seed = windowsAccent ?? Pick(0x365F26, 0xC2E987, SystemColors.Highlight);
            // The banner has the least contrast of the three surfaces that carry accent text.
            accent = ReadableTint(seed, Banner);
            accentHover = ReadableTint(Mix(accent, 255, 12), AccentInk);
            accentPressed = ReadableTint(Mix(accent, 0, 14), AccentInk);
        }

        private static Color Mix(Color color, int shade, int percent)
        {
            int keep = 100 - percent;
            return Color.FromArgb((color.R * keep + shade * percent) / 100,
                (color.G * keep + shade * percent) / 100, (color.B * keep + shade * percent) / 100);
        }

        private static double Linear(byte component)
        {
            double value = component / 255d;
            return value <= 0.04045 ? value / 12.92 : Math.Pow((value + 0.055) / 1.055, 2.4);
        }

        private static double Luminance(Color color)
        {
            return .2126 * Linear(color.R) + .7152 * Linear(color.G) + .0722 * Linear(color.B);
        }

        private static Color ReadableTint(Color seed, Color against)
        {
            // Retain the selected hue and change its brightness only as far as text contrast requires.
            double background = Luminance(against) + .05;
            int target = mode == CompanionThemeMode.Dark ? 255 : 0;
            for (int percent = 0; percent < 100; percent += 2)
            {
                Color tint = Mix(seed, target, percent);
                double foreground = Luminance(tint) + .05;
                if (Math.Max(background, foreground) / Math.Min(background, foreground) >= 4.5) return tint;
            }
            return Color.FromArgb(target, target, target);
        }

        private static Color Pick(int light, int dark, Color highContrast)
        {
            if (IsHighContrast) return highContrast;
            int rgb = mode == CompanionThemeMode.Dark ? dark : light;
            return Color.FromArgb(255, (rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255);
        }

        internal static Color Canvas      { get { return Pick(0xF4F6F3, 0x121615, SystemColors.Window); } }
        internal static Color Surface     { get { return Pick(0xFFFFFF, 0x1D2320, SystemColors.Window); } }
        internal static Color Ink         { get { return Pick(0x18231C, 0xF1F5EF, SystemColors.WindowText); } }
        internal static Color Muted       { get { return Pick(0x46564B, 0xB4C0B8, SystemColors.WindowText); } }
        internal static Color Accent      { get { return IsHighContrast ? SystemColors.Highlight : accent; } }
        internal static Color AccentInk   { get { return Pick(0xFFFFFF, 0x121615, SystemColors.HighlightText); } }
        internal static Color Border      { get { return Pick(0x7A887D, 0x687B6D, SystemColors.WindowText); } }
        internal static Color Divider     { get { return Pick(0xC9D2CB, 0x38423C, SystemColors.WindowText); } }
        internal static Color DisabledInk { get { return Pick(0x637066, 0x98A69B, SystemColors.GrayText); } }
        internal static Color Banner      { get { return Pick(0xE5EFE1, 0x162620, SystemColors.Window); } }
        internal static Color WarningSurface { get { return Pick(0xFFE6A3, 0x422B09, SystemColors.Highlight); } }
        internal static Color WarningInk     { get { return Pick(0x452600, 0xFFF1BF, SystemColors.HighlightText); } }

        internal static void StyleButton(Button button, bool primary)
        {
            button.AutoSize = true;
            button.AutoSizeMode = AutoSizeMode.GrowAndShrink;
            button.Padding = new Padding(11, 4, 11, 4);
            var themed = button as CompanionButton;
            if (themed != null) themed.Primary = primary;
            ApplyButtonColors(button, primary);
        }

        internal static void ApplyButtonColors(Button button, bool primary)
        {
            if (IsHighContrast)
            {
                button.FlatStyle = FlatStyle.System;
                button.ForeColor = SystemColors.ControlText;
                button.BackColor = SystemColors.Control;
                return;
            }
            button.FlatStyle = FlatStyle.Flat;
            button.BackColor = primary ? Accent : Surface;
            button.ForeColor = primary ? AccentInk : Ink;
            button.FlatAppearance.BorderColor = primary ? Accent : Border;
            button.FlatAppearance.MouseOverBackColor = primary ? accentHover : Pick(0xECF2EB, 0x2C362F, SystemColors.Control);
            button.FlatAppearance.MouseDownBackColor = primary ? accentPressed : Pick(0xDCE6DA, 0x3A463E, SystemColors.Control);
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct HighContrastInfo
        {
            internal int Size;
            internal int Flags;
            internal IntPtr DefaultScheme;
        }

        [DllImport("user32.dll", EntryPoint = "SystemParametersInfoW", ExactSpelling = true)]
        private static extern bool SystemParametersInfo(int action, int parameter, ref HighContrastInfo info, int flags);

        [DllImport("dwmapi.dll", ExactSpelling = true)]
        private static extern int DwmSetWindowAttribute(IntPtr window, int attribute, ref int value, int size);

        internal static void ApplyTitleBar(IntPtr window, CompanionThemeMode theme)
        {
            if (window == IntPtr.Zero) return;
            int dark = theme == CompanionThemeMode.Dark ? 1 : 0;
            try
            {
                // Early Windows 10 dark title bars used the previous attribute number.
                if (DwmSetWindowAttribute(window, ImmersiveDarkMode, ref dark, sizeof(int)) == InvalidArgument)
                    DwmSetWindowAttribute(window, LegacyImmersiveDarkMode, ref dark, sizeof(int));
            }
            catch (DllNotFoundException) { }
            catch (EntryPointNotFoundException) { }
        }
    }
}
