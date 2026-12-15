using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;

namespace NormCompanion
{
    internal enum ReplayShortcutResult { Interrupted, NoGameWindow, InputBusy, InputRejected, Sent }

    internal static class ReplaySaveKey
    {
        private const int HoldMilliseconds = 2000;
        private static int holding;

        // Windows OEM keys are mapped using the game's keyboard layout. These labels
        // describe the key on a US keyboard, not a shifted character to type.
        private sealed class PunctuationKey
        {
            internal readonly Keys Key;
            internal readonly string Label;
            internal readonly string[] Names;

            internal PunctuationKey(Keys key, string label, params string[] names)
            {
                Key = key; Label = label; Names = names;
            }
        }

        private static readonly PunctuationKey[] Punctuation =
        {
            new PunctuationKey(Keys.Oemtilde, "Grave / Tilde (` / ~)", "Tilde", "Grave", "Backtick", "`", "~"),
            new PunctuationKey(Keys.OemMinus, "Minus (-)", "Hyphen", "Minus", "-"),
            new PunctuationKey(Keys.Oemplus, "Equals (=)", "Equals", "Equal", "="),
            new PunctuationKey(Keys.OemOpenBrackets, "Left Bracket ([)", "LeftBracket", "["),
            new PunctuationKey(Keys.OemCloseBrackets, "Right Bracket (])", "RightBracket", "]"),
            new PunctuationKey(Keys.OemPipe, "Backslash (\\)", "Backslash", "\\"),
            new PunctuationKey(Keys.OemSemicolon, "Semicolon (;)", "Semicolon", ";"),
            new PunctuationKey(Keys.OemQuotes, "Apostrophe (')", "Apostrophe", "Quote", "'"),
            new PunctuationKey(Keys.Oemcomma, "Comma (,)", "Comma", ","),
            new PunctuationKey(Keys.OemPeriod, "Period (.)", "Period", "."),
            new PunctuationKey(Keys.OemQuestion, "Slash (/)", "Slash", "ForwardSlash", "/"),
        };

        internal static string PunctuationLabel(Keys key)
        {
            foreach (var entry in Punctuation)
                if (entry.Key == key) return entry.Label;
            return null;
        }

        internal static Keys ParsePunctuation(string name)
        {
            foreach (var entry in Punctuation)
                foreach (string alias in entry.Names)
                    if (String.Equals(name, alias, StringComparison.OrdinalIgnoreCase)) return entry.Key;
            return Keys.None;
        }

        internal static bool IsSupported(Keys key)
        {
            int code = (int)key;
            return key == Keys.Back || key == Keys.F11 || PunctuationLabel(key) != null ||
                (code >= (int)Keys.F1 && code <= (int)Keys.F9) ||
                (code >= (int)Keys.A && code <= (int)Keys.Z) ||
                (code >= (int)Keys.D0 && code <= (int)Keys.D9) ||
                (code >= (int)Keys.NumPad0 && code <= (int)Keys.NumPad9);
        }

        internal static ReplayShortcutResult TryHold(Keys key, Func<bool> allowed, CancellationToken stop)
        {
            return TryHold(key, allowed, stop, NativeTarget.Find, HoldMilliseconds);
        }

        // "Sent" means Windows accepted the hold. Only a matching replay file confirms a save.
        internal static ReplayShortcutResult TryHold(Keys key, Func<bool> allowed, CancellationToken stop,
            Func<Target> findTarget, int holdMilliseconds)
        {
            if (!IsSupported(key) || Interlocked.CompareExchange(ref holding, 1, 0) != 0) return ReplayShortcutResult.InputBusy;
            try
            {
                if (stop.IsCancellationRequested || !allowed()) return ReplayShortcutResult.Interrupted;
                var target = findTarget();
                if (target == null) return ReplayShortcutResult.NoGameWindow;
                if (!target.Ready(key)) return ReplayShortcutResult.InputBusy;
                if (stop.IsCancellationRequested || !allowed()) return ReplayShortcutResult.Interrupted;
                if (!target.Press(key)) return target.Ready(key) ? ReplayShortcutResult.InputRejected : ReplayShortcutResult.InputBusy;

                bool completed = false, released;
                try
                {
                    var clock = Stopwatch.StartNew();
                    while (!stop.IsCancellationRequested && allowed() && target.Ready(key, true))
                    {
                        long left = holdMilliseconds - clock.ElapsedMilliseconds;
                        if (left <= 0) { completed = true; break; }
                        if (stop.WaitHandle.WaitOne((int)Math.Min(50, left))) break;
                    }
                }
                finally
                {
                    // The keyboard state belongs to Windows. Balance our down even if the game closed.
                    released = target.Release(key);
                }
                if (!released) return ReplayShortcutResult.InputRejected;
                return completed ? ReplayShortcutResult.Sent : ReplayShortcutResult.Interrupted;
            }
            catch (InvalidOperationException) { return ReplayShortcutResult.Interrupted; }
            catch (Win32Exception) { return ReplayShortcutResult.InputRejected; }
            catch (ArgumentException) { return ReplayShortcutResult.Interrupted; }
            finally { Interlocked.Exchange(ref holding, 0); }
        }

        internal abstract class Target
        {
            internal bool Ready(Keys key, bool holding = false) { return SameWindow() && AcceptsInput(key, holding); }
            internal bool Press(Keys key) { return Ready(key) && SendKey(key, true); }
            internal bool Release(Keys key) { return SendKey(key, false); }
            protected abstract bool SameWindow();
            protected abstract bool AcceptsInput(Keys key, bool holding);
            protected abstract bool SendKey(Keys key, bool down);
        }

        private sealed class NativeTarget : Target
        {
            private readonly IntPtr window;
            private readonly uint thread, process;
            private uint scanCode;
            private NativeTarget(IntPtr window, uint thread, uint process)
            {
                this.window = window; this.thread = thread; this.process = process;
            }

            internal static Target Find()
            {
                IntPtr window = GetForegroundWindow();
                if (window == IntPtr.Zero) return null;
                uint pid;
                uint thread = GetWindowThreadProcessId(window, out pid);
                if (thread == 0 || pid == 0) return null;
                using (var game = Process.GetProcessById((int)pid))
                {
                    if (!String.Equals(game.ProcessName, "RocketLeague", StringComparison.OrdinalIgnoreCase) ||
                        game.MainWindowHandle != window) return null;
                }
                return new NativeTarget(window, thread, pid);
            }

            protected override bool SameWindow()
            {
                uint pid;
                return GetWindowThreadProcessId(window, out pid) == thread && pid == process;
            }

            protected override bool AcceptsInput(Keys key, bool holding)
            {
                if (window != GetForegroundWindow()) return false;
                var info = new GuiThreadInfo { size = Marshal.SizeOf(typeof(GuiThreadInfo)) };
                if (!GetGUIThreadInfo(thread, ref info) || info.active != window || info.focus != window ||
                    info.caret != IntPtr.Zero || (info.flags & 0x1e) != 0) return false;
                // Windows exposes native text/menu focus. In-game overlays rendered by the game
                // may share its HWND; only the gameplay scheduler can limit attempts to live matches.
                return KeyboardAvailable(key, holding, Held);
            }
            private static bool Held(Keys key) { return (GetAsyncKeyState((int)key) & 0x8000) != 0; }

            protected override bool SendKey(Keys key, bool down)
            {
                if (down) scanCode = MapVirtualKeyEx((uint)key, 4, GetKeyboardLayout(thread));
                if (scanCode == 0) return false;
                var input = ScanInput(scanCode, down);
                // Reuse the original scan code for key-up, even after a layout or focus change.
                if (down && !Ready(key)) return false;
                return SendInput(1, ref input, Marshal.SizeOf(typeof(Input))) == 1;
            }

            [StructLayout(LayoutKind.Sequential)]
            private struct GuiThreadInfo
            {
                public int size;
                public uint flags;
                public IntPtr active, focus, capture, menu, moveSize, caret;
                public int left, top, right, bottom;
            }
            [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
            [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr window, out uint pid);
            [DllImport("user32.dll")] private static extern bool GetGUIThreadInfo(uint thread, ref GuiThreadInfo info);
            [DllImport("user32.dll")] private static extern short GetAsyncKeyState(int key);
            [DllImport("user32.dll")] private static extern IntPtr GetKeyboardLayout(uint thread);
            [DllImport("user32.dll", CharSet = CharSet.Unicode)]
            private static extern uint MapVirtualKeyEx(uint code, uint type, IntPtr layout);
            [DllImport("user32.dll", ExactSpelling = true)]
            private static extern uint SendInput(uint count, ref Input input, int bytes);
        }

        // INPUT has an architecture-dependent union. Its largest member is MOUSEINPUT,
        // even when SendInput is called with a single KEYBDINPUT on a 32-bit client.
        [StructLayout(LayoutKind.Sequential)]
        internal struct Input { public uint type; public InputData data; }
        [StructLayout(LayoutKind.Explicit)]
        internal struct InputData
        {
            [FieldOffset(0)] public KeyInput keyboard;
            [FieldOffset(0)] public MouseInput mouse;
        }
        [StructLayout(LayoutKind.Sequential)]
        internal struct KeyInput { public ushort vk, scan; public uint flags, time; public UIntPtr extra; }
        [StructLayout(LayoutKind.Sequential)]
        internal struct MouseInput { public int x, y; public uint data, flags, time; public UIntPtr extra; }

        internal static Input ScanInput(uint scan, bool down)
        {
            const uint extendedKey = 0x0001, keyUp = 0x0002, scanCode = 0x0008;
            var keyboard = new KeyInput { scan = (ushort)(scan & 0xff),
                flags = scanCode | ((scan >> 8) == 0xe0 ? extendedKey : 0) | (down ? 0 : keyUp) };
            return new Input { type = 1, data = new InputData { keyboard = keyboard } };
        }

        internal static bool KeyboardAvailable(Keys key, bool holding, Func<Keys,bool> pressed)
        {
            // Steam Input can map a controller action to a modifier, e.g. Shift for powerslide.
            // Guard the initial key-down against shortcuts. An unrelated modifier pressed
            // afterward does not end the hold or generate another keyboard event.
            // GetAsyncKeyState also observes our own synthetic key-down during the hold.
            return holding || (!pressed(key) && !pressed(Keys.ShiftKey) && !pressed(Keys.ControlKey) &&
                !pressed(Keys.Menu) && !pressed(Keys.LWin) && !pressed(Keys.RWin));
        }
    }
}
