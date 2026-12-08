using System;
using System.Diagnostics;
using System.IO;
using System.IO.Pipes;
using System.Security.AccessControl;
using System.Security.Principal;
using System.Text;
using System.Threading.Tasks;

namespace NormCompanion
{
    // A browser starts a second process even when the recorder is already in the tray.
    internal sealed class VerifyLaunchPipe : IDisposable
    {
        private readonly NamedPipeServerStream server;
        private readonly Task listener;
        private volatile bool closed;

        internal static string Name
        {
            get { return "NormCompanion.Verify." + WindowsIdentity.GetCurrent().User.Value + "." + Process.GetCurrentProcess().SessionId; }
        }

        internal VerifyLaunchPipe(string name, Action<string> launch)
        {
            var user = WindowsIdentity.GetCurrent().User;
            var security = new PipeSecurity();
            security.SetAccessRuleProtection(true, false);
            security.SetOwner(user);
            security.AddAccessRule(new PipeAccessRule(new SecurityIdentifier(WellKnownSidType.NetworkSid, null),
                PipeAccessRights.FullControl, AccessControlType.Deny));
            security.AddAccessRule(new PipeAccessRule(user, PipeAccessRights.FullControl, AccessControlType.Allow));
            server = new NamedPipeServerStream(name, PipeDirection.In, 1, PipeTransmissionMode.Message,
                PipeOptions.Asynchronous, 256, 0, security);
            listener = ListenAsync(launch);
        }

        internal static bool Forward(string name, string handoff)
        {
            if (BrowserLaunch.VerifiedHandoff("normcompanion://verify/" + handoff) == null) return false;
            try
            {
                using (var pipe = new NamedPipeClientStream(".", name,
                    PipeAccessRights.WriteData | PipeAccessRights.ReadPermissions | PipeAccessRights.Synchronize,
                    PipeOptions.None, TokenImpersonationLevel.Identification, HandleInheritability.None))
                {
                    pipe.Connect(2500);
                    if (!Equals(pipe.GetAccessControl().GetOwner(typeof(SecurityIdentifier)), WindowsIdentity.GetCurrent().User))
                        return false;
                    byte[] bytes = Encoding.ASCII.GetBytes(handoff);
                    pipe.Write(bytes, 0, bytes.Length);
                    return true;
                }
            }
            catch (IOException) { return false; }
            catch (TimeoutException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
        }

        private async Task ListenAsync(Action<string> launch)
        {
            byte[] bytes = new byte[44];
            while (!closed)
            {
                try
                {
                    await server.WaitForConnectionAsync().ConfigureAwait(false);
                    var read = server.ReadAsync(bytes, 0, bytes.Length);
                    if (await Task.WhenAny(read, Task.Delay(2500)).ConfigureAwait(false) != read)
                    {
                        server.Disconnect();
                        try { await read.ConfigureAwait(false); } catch (IOException) { }
                        continue;
                    }
                    if (await read.ConfigureAwait(false) == 43 && server.IsMessageComplete)
                    {
                        string code = BrowserLaunch.VerifiedHandoff("normcompanion://verify/" + Encoding.ASCII.GetString(bytes, 0, 43));
                        if (code != null && !closed) launch(code);
                    }
                }
                catch (ObjectDisposedException) { break; }
                catch (OperationCanceledException) { if (closed) break; }
                catch (IOException) { if (closed) break; }
                finally
                {
                    Array.Clear(bytes, 0, bytes.Length);
                    if (!closed && server.IsConnected)
                    {
                        try { server.Disconnect(); } catch (ObjectDisposedException) { }
                    }
                }
            }
        }

        public void Dispose()
        {
            closed = true;
            server.Dispose();
            try { listener.GetAwaiter().GetResult(); } catch (ObjectDisposedException) { }
        }
    }
}
