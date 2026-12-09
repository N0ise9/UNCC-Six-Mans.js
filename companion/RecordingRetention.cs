using System;
using System.IO;

namespace NormCompanion
{
    internal sealed class RecordingRetention
    {
        private readonly string marker;
        private readonly object gate = new object();
        private bool keep;

        internal RecordingRetention(string profile)
        {
            marker = Path.Combine(profile, "keep-synced-recordings");
            // Only a missing marker means the default. A read error must never enable deletion.
            try { File.GetAttributes(marker); keep = true; }
            catch (FileNotFoundException) { }
            catch (DirectoryNotFoundException) { }
        }

        internal bool Keep
        {
            get { lock (gate) return keep; }
            set
            {
                lock (gate)
                {
                    if (keep == value) return;
                    if (value)
                    {
                        Directory.CreateDirectory(Path.GetDirectoryName(marker));
                        using (File.Open(marker, FileMode.OpenOrCreate, FileAccess.Write, FileShare.Read)) { }
                    }
                    else File.Delete(marker);
                    keep = value;
                }
            }
        }

        // Verification can take time. Only the final handle disposition must be atomic with the user's choice.
        internal void DeleteUnlessKept(Action delete)
        {
            lock (gate) if (!keep) delete();
        }
    }
}
