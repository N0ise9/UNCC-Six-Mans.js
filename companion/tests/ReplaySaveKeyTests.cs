using System;
using System.Collections.Generic;
using System.Threading;
using System.Windows.Forms;

namespace NormCompanion
{
    internal static class ReplaySaveKeyTests
    {
        private sealed class FakeWindow : ReplaySaveKey.Target
        {
            internal bool Same = true, Focused = true, KeyFree = true, ModifiersFree = true;
            internal bool DownAccepted = true, UpAccepted = true;
            internal Action AfterDown;
            internal List<string> Messages = new List<string>();
            protected override bool SameWindow() { return Same; }
            protected override bool AcceptsInput(Keys key) { return Focused && KeyFree && ModifiersFree; }
            protected override bool SendToWindow(Keys key, bool down)
            {
                Messages.Add((down ? "down " : "up ") + key);
                if (down && AfterDown != null) AfterDown();
                return down ? DownAccepted : UpAccepted;
            }
        }
        private static void Expect(bool good, string message)
        {
            if (!good) throw new InvalidOperationException(message);
        }
        private static bool Try(FakeWindow window, Func<bool> allowed = null, CancellationToken stop = default(CancellationToken))
        {
            return ReplaySaveKey.TryHold(Keys.F8, allowed ?? (() => true), stop, () => window, 1);
        }
        internal static void Check()
        {
            foreach (Keys key in new[] { Keys.Back, Keys.F1, Keys.F9, Keys.F11, Keys.A, Keys.Z,
                Keys.D0, Keys.D9, Keys.NumPad0, Keys.NumPad9 })
                Expect(ReplaySaveKey.IsSupported(key), "Expected save shortcut " + key);
            foreach (Keys key in new[] { Keys.F10, Keys.F12, Keys.Tab, Keys.Return, Keys.Delete, Keys.LWin,
                Keys.Menu, Keys.Control | Keys.S, Keys.None, Keys.Escape })
                Expect(!ReplaySaveKey.IsSupported(key), "Unsafe or unrecognized shortcut " + key);
            var target = new FakeWindow();
            Expect(Try(target) && String.Join(",", target.Messages) == "down F8,up F8", "Normal save hold");
            foreach (var unavailable in new[] { new FakeWindow { Same = false }, new FakeWindow { Focused = false },
                new FakeWindow { KeyFree = false }, new FakeWindow { ModifiersFree = false } })
                Expect(!Try(unavailable) && unavailable.Messages.Count == 0, "Not ready before key-down");

            target = new FakeWindow();
            int checks = 0;
            Expect(!Try(target, () => { if (++checks == 2) target.Focused = false; return true; }) &&
                target.Messages.Count == 0, "Focus change immediately before down");
            target = new FakeWindow();
            target.AfterDown = () => target.Focused = false;
            Expect(!Try(target) && String.Join(",", target.Messages) == "down F8,up F8",
                "Focus loss must release only the captured window");
            target = new FakeWindow();
            target.AfterDown = () => target.Same = false;
            Expect(!Try(target) && String.Join(",", target.Messages) == "down F8", "Never release to a replaced window");

            using (var stop = new CancellationTokenSource())
            {
                target = new FakeWindow { AfterDown = stop.Cancel };
                Expect(!Try(target, null, stop.Token) && target.Messages.Count == 2,
                    "Cancellation while down must release");
                target = new FakeWindow();
                Expect(!Try(target, null, stop.Token) && target.Messages.Count == 0, "Pre-cancelled request");
            }
            target = new FakeWindow();
            Expect(!Try(target, () => { if (target.Messages.Count > 0) throw new ObjectDisposedException("test");
                return true; }) && target.Messages.Count == 2, "Release on failed match/consent check");
            target = new FakeWindow { DownAccepted = false };
            Expect(!Try(target) && target.Messages.Count == 1, "Rejected down should not send a release");
            target = new FakeWindow { UpAccepted = false };
            Expect(!Try(target) && target.Messages.Count == 2, "Rejected release cannot count as successful hold");
        }
    }
}
