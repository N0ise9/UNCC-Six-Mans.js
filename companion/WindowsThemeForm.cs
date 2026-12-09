using System;
using System.Drawing;
using System.Windows.Forms;

namespace NormCompanion
{
    internal class WindowsThemeForm : Form
    {
        private const int WM_SYSCOLORCHANGE = 0x0015;
        private const int WM_SETTINGCHANGE = 0x001A;
        private const int WM_THEMECHANGED = 0x031A;
        private const int WM_DWMCOLORIZATIONCOLORCHANGED = 0x0320;
        internal readonly Func<CompanionThemeMode> DetectWindowsTheme;
        internal readonly Func<Color?> DetectWindowsAccent;
        private Action applyTheme;
        private CompanionThemeMode? appliedMode;
        private Color? appliedAccent;
        private bool applying;

        internal WindowsThemeForm(Func<CompanionThemeMode> detectTheme, Func<Color?> detectAccent)
        {
            DetectWindowsTheme = detectTheme ?? CompanionStyle.DetectMode;
            DetectWindowsAccent = detectAccent ?? CompanionStyle.DetectAccent;
        }

        // Call once the form's controls exist, including controls on hidden pages.
        protected internal void FollowWindowsTheme(Action applyControls)
        {
            applyTheme = applyControls;
            RefreshWindowsTheme();
        }

        internal void RefreshWindowsTheme(bool systemColorsChanged = false)
        {
            if (applying || applyTheme == null || Disposing || IsDisposed) return;
            var mode = DetectWindowsTheme();
            var accent = mode == CompanionThemeMode.HighContrast ? null : DetectWindowsAccent();
            if (mode == appliedMode && accent == appliedAccent && !systemColorsChanged) return;
            applying = true;
            try
            {
                CompanionStyle.SetMode(mode, accent);
                appliedMode = mode;
                appliedAccent = accent;
                if (IsHandleCreated) CompanionStyle.ApplyTitleBar(Handle, mode);
                applyTheme();
            }
            finally { applying = false; }
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            // WinForms can recreate the native handle without changing the current theme.
            if (DetectWindowsTheme != null) CompanionStyle.ApplyTitleBar(Handle, DetectWindowsTheme());
        }

        protected override void OnVisibleChanged(EventArgs e)
        {
            if (Visible) RefreshWindowsTheme();
            base.OnVisibleChanged(e);
        }

        protected override void WndProc(ref Message m)
        {
            base.WndProc(ref m);
            if (m.Msg == WM_SETTINGCHANGE || m.Msg == WM_THEMECHANGED || m.Msg == WM_SYSCOLORCHANGE ||
                m.Msg == WM_DWMCOLORIZATIONCOLORCHANGED)
                RefreshWindowsTheme(m.Msg == WM_SYSCOLORCHANGE);
        }
    }
}
