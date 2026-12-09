using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;

namespace NormCompanion
{
    internal static class ReplaySaveKey
    {
        private const int HoldMilliseconds = 2000;
        private static int holding;

        internal static bool IsSupported(Keys key)
        {
            int code = (int)key;
            return key == Keys.Back || key == Keys.F11 ||
                (code >= (int)Keys.F1 && code <= (int)Keys.F9) ||
                (code >= (int)Keys.A && code <= (int)Keys.Z) ||
                (code >= (int)Keys.D0 && code <= (int)Keys.D9) ||
                (code >= (int)Keys.NumPad0 && code <= (int)Keys.NumPad9);
        }

        internal static bool TryHold(Keys key, Func<bool> allowed, CancellationToken stop)
        {
            return TryHold(key, allowed, stop, NativeTarget.Find, HoldMilliseconds);
        }

        // "Sent" means both messages were queued. Only a newly written replay confirms a save.
        internal static bool TryHold(Keys key, Func<bool> allowed, CancellationToken stop,
            Func<Target> findTarget, int holdMilliseconds)
        {
            if (!IsSupported(key) || Interlocked.CompareExchange(ref holding, 1, 0) != 0) return false;
            try
            {
                if (stop.IsCancellationRequested || !allowed()) return false;
                var target = findTarget();
                if (target == null || !target.Ready(key) || stop.IsCancellationRequested || !allowed()) return false;
                if (!target.Post(key, true)) return false;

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
                    // Release only the original game window, including after an Alt+Tab or cancellation.
                    released = target.Post(key, false);
                }
                return completed && released;
            }
            catch (InvalidOperationException) { return false; }
            catch (Win32Exception) { return false; }
            catch (ArgumentException) { return false; }
            finally { Interlocked.Exchange(ref holding, 0); }
        }

        internal abstract class Target
        {
            internal bool Ready(Keys key, bool holding = false) { return SameWindow() && AcceptsInput(key, holding); }
            internal bool Post(Keys key, bool down)
            {
                return (down ? Ready(key) : SameWindow()) && SendToWindow(key, down);
            }
            protected abstract bool SameWindow();
            protected abstract bool AcceptsInput(Keys key, bool holding);
            protected abstract bool SendToWindow(Keys key, bool down);
        }

        private sealed class NativeTarget : Target
        {
            private readonly IntPtr window;
            private readonly uint thread, process;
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

            protected override bool SendToWindow(Keys key, bool down)
            {
                uint scan = MapVirtualKeyEx((uint)key, 4, GetKeyboardLayout(thread)); // VK to scan code, including E0/E1.
                if (scan == 0) return false;
                uint flags = 1 | ((scan & 0xff) << 16);
                if ((scan >> 8) == 0xe0) flags |= 1u << 24;
                if (!down) flags |= 3u << 30;
                // Address the HWND directly. Desktop-wide input can land in another application
                // even if it was still the game a moment before sending it.
                if (!SameWindow() || (down && GetForegroundWindow() != window)) return false;
                return PostMessageW(window, down ? 0x100u : 0x101u, new UIntPtr((uint)key),
                    new IntPtr(unchecked((int)flags)));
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
            private static extern bool PostMessageW(IntPtr window, uint message, UIntPtr wparam, IntPtr lparam);
        }

        internal static bool KeyboardAvailable(Keys key, bool holding, Func<Keys,bool> pressed)
        {
            // Steam Input can map a controller action to a modifier, e.g. Shift for powerslide.
            // Guard the initial key-down against shortcuts. An unrelated modifier pressed
            // afterward does not end the hold or generate another keyboard event.
            return !pressed(key) && (holding || (!pressed(Keys.ShiftKey) && !pressed(Keys.ControlKey) &&
                !pressed(Keys.Menu) && !pressed(Keys.LWin) && !pressed(Keys.RWin)));
        }
    }
}
