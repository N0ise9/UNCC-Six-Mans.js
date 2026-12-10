using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Runtime.InteropServices;
using System.Windows.Forms;

namespace NormCompanion
{
    internal enum ThemeRole { Muted, Caption, Section, Divider, Warning }

    internal static class CompanionControls
    {
        internal static void ApplyTheme(Control control)
        {
            var button = control as CompanionButton;
            var link = control as LinkLabel;
            if (control is Form || control is SetupWizard || control is CaptureBanner)
            {
                control.BackColor = CompanionStyle.Canvas;
                control.ForeColor = CompanionStyle.Ink;
            }
            else if (control is ThemeCard || Object.Equals(control.Tag, ThemeRole.Section))
                control.BackColor = CompanionStyle.Surface;
            else if (Object.Equals(control.Tag, ThemeRole.Warning))
            {
                control.BackColor = CompanionStyle.WarningSurface;
                control.ForeColor = CompanionStyle.WarningInk;
            }
            else if (Object.Equals(control.Tag, ThemeRole.Divider))
                control.BackColor = CompanionStyle.Divider;
            else if (Object.Equals(control.Tag, ThemeRole.Muted))
                control.ForeColor = CompanionStyle.Muted;
            else if (Object.Equals(control.Tag, ThemeRole.Caption))
                control.ForeColor = CompanionStyle.IsHighContrast ? CompanionStyle.Ink : CompanionStyle.Accent;
            else if (link != null)
            {
                link.LinkColor = CompanionStyle.IsHighContrast ? SystemColors.HotTrack : CompanionStyle.Accent;
                link.ActiveLinkColor = link.VisitedLinkColor = link.LinkColor;
                link.DisabledLinkColor = CompanionStyle.DisabledInk;
            }
            else if (button != null)
                CompanionStyle.ApplyButtonColors(button, button.Primary);
            else if (control is ComboBox || control is TextBox)
            {
                control.BackColor = control is ComboBox ? CompanionStyle.Canvas : CompanionStyle.Surface;
                control.ForeColor = CompanionStyle.Ink;
            }
            var scrollable = control as ScrollableControl;
            if ((scrollable != null && scrollable.AutoScroll) || control is CheckBox || control is RadioButton ||
                control is ComboBox || control is TextBox)
            {
                // Apply native scrollbars and input glyphs even when a hidden page creates its handle later.
                control.HandleCreated -= ApplyNativeTheme;
                control.HandleCreated += ApplyNativeTheme;
                if (control.IsHandleCreated) ApplyNativeTheme(control, EventArgs.Empty);
            }
            foreach (Control child in control.Controls) ApplyTheme(child);
            control.Invalidate();
        }

        [DllImport("uxtheme.dll", ExactSpelling = true, CharSet = CharSet.Unicode)]
        private static extern int SetWindowTheme(IntPtr window, string application, string classes);

        private static void ApplyNativeTheme(object sender, EventArgs e)
        {
            var control = (Control)sender;
            string style = null;
            if (CompanionStyle.Mode == CompanionThemeMode.Dark)
                style = control is ComboBox ? "DarkMode_CFD" : "DarkMode_Explorer";
            // Passing null restores the user's native theme, including their chosen contrast scheme.
            if (SetWindowTheme(control.Handle, style, null) < 0 && style != null)
                SetWindowTheme(control.Handle, null, null);
        }

        internal static void ApplyMenuTheme(ContextMenuStrip menu)
        {
            if (CompanionStyle.IsHighContrast)
            {
                menu.RenderMode = ToolStripRenderMode.System;
                menu.ResetBackColor();
                menu.ResetForeColor();
            }
            else
            {
                menu.Renderer = new ToolStripProfessionalRenderer(new MenuColors());
                menu.BackColor = CompanionStyle.Surface;
                menu.ForeColor = CompanionStyle.Ink;
            }
            menu.Invalidate(true);
        }

        private sealed class MenuColors : ProfessionalColorTable
        {
            public override Color ToolStripDropDownBackground { get { return CompanionStyle.Surface; } }
            public override Color ImageMarginGradientBegin { get { return CompanionStyle.Surface; } }
            public override Color ImageMarginGradientMiddle { get { return CompanionStyle.Surface; } }
            public override Color ImageMarginGradientEnd { get { return CompanionStyle.Surface; } }
            public override Color MenuBorder { get { return CompanionStyle.Border; } }
            public override Color MenuItemBorder { get { return CompanionStyle.Border; } }
            public override Color MenuItemSelected { get { return CompanionStyle.Divider; } }
        }
    }

    internal static class CompanionDrawing
    {
        internal static GraphicsPath RoundedRect(RectangleF bounds, float radius)
        {
            var path = new GraphicsPath();
            float size = Math.Min(Math.Min(bounds.Width, bounds.Height), radius * 2);
            if (size <= 0) return path;
            path.AddArc(bounds.Left, bounds.Top, size, size, 180, 90);
            path.AddArc(bounds.Right - size, bounds.Top, size, size, 270, 90);
            path.AddArc(bounds.Right - size, bounds.Bottom - size, size, size, 0, 90);
            path.AddArc(bounds.Left, bounds.Bottom - size, size, size, 90, 90);
            path.CloseFigure();
            return path;
        }

        internal static void Surface(Control control, Graphics g, float radius, Color fill, Color edge)
        {
            if (control.Width < 2 || control.Height < 2) return;
            Color outside = control.Parent == null ? CompanionStyle.Canvas : control.Parent.BackColor;
            if (outside.A == 0) outside = CompanionStyle.Canvas;
            using (var surround = new SolidBrush(outside))
                g.FillRectangle(surround, control.ClientRectangle);
            var smoothing = g.SmoothingMode;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            var bounds = new RectangleF(.5f, .5f, control.Width - 1, control.Height - 1);
            using (var shape = RoundedRect(bounds, radius))
            using (var brush = new SolidBrush(fill))
            using (var pen = new Pen(edge))
            {
                g.FillPath(brush, shape);
                g.DrawPath(pen, shape);
            }
            g.SmoothingMode = smoothing;
        }
    }

    internal sealed class ThemeCard : TableLayoutPanel
    {
        internal ThemeCard()
        {
            BackColor = CompanionStyle.Surface;
            DoubleBuffered = true;
            ResizeRedraw = true;
        }

        protected override void OnPaintBackground(PaintEventArgs e)
        {
            CompanionDrawing.Surface(this, e.Graphics, Font.Height * .65f, BackColor, CompanionStyle.Divider);
        }
    }

    // Keep WinForms' native button activation, accessibility and layout, and customize only the face.
    internal sealed class CompanionButton : Button
    {
        internal bool Primary { get; set; }
        private bool spaceHeld;

        internal CompanionButton()
        {
            DoubleBuffered = true;
            ResizeRedraw = true;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            if (CompanionStyle.IsHighContrast)
            {
                base.OnPaint(e);
                return;
            }
            bool hovered = Enabled && ClientRectangle.Contains(PointToClient(MousePosition));
            bool pressed = Enabled && (spaceHeld || (hovered && Capture && (MouseButtons & MouseButtons.Left) != 0));
            Color fill = !Enabled ? CompanionStyle.Surface : pressed ? FlatAppearance.MouseDownBackColor :
                hovered ? FlatAppearance.MouseOverBackColor : BackColor;
            Color border = Enabled ? FlatAppearance.BorderColor : CompanionStyle.Divider;
            Color text = Enabled ? ForeColor : CompanionStyle.DisabledInk;
            CompanionDrawing.Surface(this, e.Graphics, Font.Height * .40f, fill, border);
            var flags = TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine;
            if (!UseMnemonic) flags |= TextFormatFlags.NoPrefix;
            else if (!ShowKeyboardCues) flags |= TextFormatFlags.HidePrefix;
            TextRenderer.DrawText(e.Graphics, Text, Font, ClientRectangle, text, flags);
            if (Focused && ShowFocusCues)
                ControlPaint.DrawFocusRectangle(e.Graphics, Rectangle.Inflate(ClientRectangle, -4, -4), text, fill);
        }

        protected override void OnKeyDown(KeyEventArgs e)
        {
            if (e.KeyCode == Keys.Space) spaceHeld = true;
            base.OnKeyDown(e);
        }

        protected override void OnKeyUp(KeyEventArgs e)
        {
            if (e.KeyCode == Keys.Space) spaceHeld = false;
            base.OnKeyUp(e);
        }

        protected override void OnLostFocus(EventArgs e)
        {
            spaceHeld = false;
            base.OnLostFocus(e);
        }
    }
}
