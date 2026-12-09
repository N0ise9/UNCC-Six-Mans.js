using System;
using System.Globalization;
using System.Reflection;

namespace NormCompanion
{
    internal static class CompanionVersion
    {
        private static readonly Assembly App = typeof(CompanionVersion).Assembly;
        internal static readonly string Display = "v" + App.GetName().Version.ToString(3);
        internal static readonly string BuildDetail = ReadBuildDetail();

        private static string ReadBuildDetail()
        {
            foreach (AssemblyMetadataAttribute attribute in App.GetCustomAttributes(typeof(AssemblyMetadataAttribute), false))
            {
                long build;
                if (attribute.Key != "NormUpdateBuild" ||
                    !Int64.TryParse(attribute.Value, NumberStyles.None, CultureInfo.InvariantCulture, out build)) continue;
                // Production release IDs are monotonically increasing Unix milliseconds.
                if (build <= 0 || build > 253402300799999L) continue;
                string date = DateTimeOffset.FromUnixTimeMilliseconds(build).UtcDateTime
                    .ToString("yyyy-MM-dd HH:mm 'UTC'", CultureInfo.InvariantCulture);
                return Display + " · Build " + attribute.Value + " · " + date;
            }
            return Display;
        }
    }
}
