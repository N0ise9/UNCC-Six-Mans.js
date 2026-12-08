using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed class CaptureBanner : TableLayoutPanel
    {
        private readonly Bitmap arena;

        internal CaptureBanner()
        {
            DoubleBuffered = true;
            ResizeRedraw = true;
            BackColor = CompanionStyle.Canvas;
            using (Stream stream = typeof(CaptureBanner).Assembly.GetManifestResourceStream("NormCompanion.Arena.jpg"))
            using (var source = new Bitmap(stream)) arena = new Bitmap(source);
        }

        protected override void OnPaintBackground(PaintEventArgs e)
        {
            if (SystemInformation.HighContrast || Width < 3 || Height < 3)
            {
                base.OnPaintBackground(e);
                return;
            }
            var g = e.Graphics;
            g.Clear(CompanionStyle.Canvas);
            var bounds = new RectangleF(0.5f, 0.5f, Width - 1, Height - 1);
            using (var shape = CompanionDrawing.RoundedRect(bounds, Font.Height * .65f))
            {
                var state = g.Save();
                g.SetClip(shape, CombineMode.Intersect);
                var backdrop = Color.FromArgb(22, 38, 32);
                using (var fill = new SolidBrush(backdrop)) g.FillRectangle(fill, ClientRectangle);
                float scale = Math.Max(Width * .65f / arena.Width, (float)Height / arena.Height);
                float w = arena.Width * scale, h = arena.Height * scale;
                g.InterpolationMode = InterpolationMode.HighQualityBilinear;
                g.DrawImage(arena, new RectangleF(Width - w, (Height - h) * .42f, w, h));
                using (var shade = new LinearGradientBrush(ClientRectangle, backdrop, Color.Transparent, 0f))
                {
                    shade.InterpolationColors = new ColorBlend {
                        Positions = new float[] { 0f, .40f, .62f, .82f, 1f },
                        Colors = new Color[] { backdrop, backdrop, Color.FromArgb(224, backdrop),
                            Color.FromArgb(48, backdrop), Color.FromArgb(18, backdrop) }
                    };
                    g.FillRectangle(shade, ClientRectangle);
                }
                g.Restore(state);
                state = g.Save();
                g.SmoothingMode = SmoothingMode.AntiAlias;
                using (var line = new Pen(CompanionStyle.Divider)) g.DrawPath(line, shape);
                g.Restore(state);
            }
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && arena != null) arena.Dispose();
            base.Dispose(disposing);
        }
    }
}
