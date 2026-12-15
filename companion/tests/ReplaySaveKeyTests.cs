using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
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
            protected override bool AcceptsInput(Keys key, bool holding)
            {
                return Focused && ReplaySaveKey.KeyboardAvailable(key, holding,
                    pressed => (pressed == key && !KeyFree) || (pressed == Keys.ShiftKey && !ModifiersFree));
            }
            protected override bool SendKey(Keys key, bool down)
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
            return ReplaySaveKey.TryHold(Keys.F8, allowed ?? (() => true), stop, () => window, 1) == ReplayShortcutResult.Sent;
        }
        internal static void Check()
        {
            Expect(Marshal.SizeOf(typeof(ReplaySaveKey.Input)) == (IntPtr.Size == 8 ? 40 : 28),
                "SendInput rejected the native INPUT structure size");
            var back = ReplaySaveKey.ScanInput(0x0e,true);
            var release = ReplaySaveKey.ScanInput(0x0e,false);
            Expect(back.type == 1 && back.data.keyboard.vk == 0 && back.data.keyboard.scan == 0x0e &&
                back.data.keyboard.flags == 8 && release.data.keyboard.scan == 0x0e && release.data.keyboard.flags == 10,
                "Backspace must use a matching keyboard scan-code down and up");
            Expect(ReplaySaveKey.ScanInput(0xe01d,true).data.keyboard.flags == 9 &&
                ReplaySaveKey.ScanInput(0xe01d,false).data.keyboard.flags == 11,
                "Lost extended scan-code prefix");
            foreach (Keys key in new[] { Keys.Back, Keys.F1, Keys.F9, Keys.F11, Keys.A, Keys.Z,
                Keys.D0, Keys.D9, Keys.NumPad0, Keys.NumPad9, Keys.Oemtilde, Keys.OemMinus, Keys.Oemplus, Keys.OemOpenBrackets, Keys.OemCloseBrackets, Keys.OemPipe, Keys.OemSemicolon, Keys.OemQuotes, Keys.Oemcomma, Keys.OemPeriod, Keys.OemQuestion })
                Expect(ReplaySaveKey.IsSupported(key), "Expected save shortcut " + key);
            foreach (Keys key in new[] { Keys.F10, Keys.F12, Keys.Tab, Keys.Return, Keys.Delete, Keys.LWin,
                Keys.Menu, Keys.Control | Keys.S, Keys.None, Keys.Escape })
                Expect(!ReplaySaveKey.IsSupported(key), "Unsafe or unrecognized shortcut " + key);
            var tildeWindow = new FakeWindow();
            Expect(ReplaySaveKey.TryHold(Keys.Oemtilde, () => true, CancellationToken.None, () => tildeWindow, 1) ==
                ReplayShortcutResult.Sent && tildeWindow.Messages.Count == 2 &&
                tildeWindow.Messages[0] == "down " + Keys.Oemtilde && tildeWindow.Messages[1] == "up " + Keys.Oemtilde,
                "Grave/Tilde must send a single balanced hold without a modifier.");
            var target = new FakeWindow();
            Expect(Try(target) && String.Join(",", target.Messages) == "down F8,up F8", "Normal save hold");
            target = new FakeWindow();
            target.AfterDown = () => target.ModifiersFree = false; // Controller-mapped powerslide starts mid-hold.
            Expect(Try(target) && String.Join(",", target.Messages) == "down F8,up F8",
                "A controller-mapped modifier interrupted the save or generated an extra key press");
            Expect(ReplaySaveKey.KeyboardAvailable(Keys.Back, false, k => k == Keys.W),
                "A mapped driving control prevented the initial save shortcut");
            target = new FakeWindow();
            target.AfterDown = () => target.KeyFree = false;
            Expect(Try(target) && target.Messages.Count == 2,
                "The Windows key-down state produced by SendInput canceled its own hold");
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
                "Focus loss must release the held key without sending another key-down");
            target = new FakeWindow();
            target.AfterDown = () => target.Same = false;
            Expect(!Try(target) && String.Join(",", target.Messages) == "down F8,up F8",
                "Closing the original game window must release the Windows key state");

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
            Func<FakeWindow,ReplayShortcutResult> result = window =>
                ReplaySaveKey.TryHold(Keys.F8, () => true, CancellationToken.None, () => window, 1);
            Expect(result(null) == ReplayShortcutResult.NoGameWindow &&
                result(new FakeWindow { KeyFree = false }) == ReplayShortcutResult.InputBusy &&
                result(new FakeWindow { DownAccepted = false }) == ReplayShortcutResult.InputRejected,
                "The local diagnostic must distinguish a missing game window, busy controls and rejected input");
        }
    }
}
