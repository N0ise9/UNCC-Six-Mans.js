using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Windows.Forms;

namespace NormCompanion
{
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
            if (SystemInformation.HighContrast)
            {
                base.OnPaint(e);
                return;
            }
            bool hovered = Enabled && ClientRectangle.Contains(PointToClient(MousePosition));
            bool pressed = Enabled && (spaceHeld || (hovered && Capture && (MouseButtons & MouseButtons.Left) != 0));
            Color fill = !Enabled ? CompanionStyle.Surface : pressed ? FlatAppearance.MouseDownBackColor :
                hovered ? FlatAppearance.MouseOverBackColor : BackColor;
            Color border = Enabled ? FlatAppearance.BorderColor : CompanionStyle.Divider;
            Color text = Enabled ? ForeColor : Color.FromArgb(152, 166, 155);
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

        protected override void OnSystemColorsChanged(EventArgs e)
        {
            base.OnSystemColorsChanged(e);
            CompanionStyle.StyleButton(this, Primary);
        }
    }
}
