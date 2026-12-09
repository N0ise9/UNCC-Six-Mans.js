using System;
using System.IO;
using System.Web.Script.Serialization;

namespace NormCompanion
{
    internal sealed class LauncherConfigFixture
    {
        internal readonly string SteamDefault, SteamUser, EpicDefault;
        internal const string SteamPlayer = "Steam|76561198012345678|0";
        internal const string EpicPlayer = "Epic|00112233445566778899aabbccddeeff|0";
        internal const string InitialIni = "[TAGame.MatchStatsExporter_TA]\r\nPacketSendRate=0\r\nPort=0\r\nWebPort=49124\r\n";
        private readonly string steamRoot, epicManifests;

        internal LauncherConfigFixture(string root)
        {
            steamRoot = Path.Combine(root, "client");
            string libraries = Directory.CreateDirectory(Path.Combine(steamRoot, "steamapps")).FullName;
            string library = Path.Combine(root, "custom library");
            File.WriteAllText(Path.Combine(libraries, "libraryfolders.vdf"), "\"libraryfolders\"\n{\n\"1\"\n{\n\"path\" \"" +
                library.Replace(@"\", @"\\") + "\"\n}\n}");
            string apps = Directory.CreateDirectory(Path.Combine(library, "steamapps")).FullName;
            File.WriteAllText(Path.Combine(apps, "appmanifest_252950.acf"), "\"AppState\"\n{\n\"installdir\" \"SL Game\"\n}");
            string steam = Directory.CreateDirectory(Path.Combine(apps, "common", "SL Game", "TAGame", "Config")).FullName;
            SteamDefault = Path.Combine(steam, "DefaultStatsAPI.ini");
            SteamUser = Path.Combine(steam, "TAStatsAPI.ini");
            File.WriteAllText(SteamDefault, InitialIni);
            File.WriteAllText(SteamUser, InitialIni);

            epicManifests = Directory.CreateDirectory(Path.Combine(root, "manifests")).FullName;
            string epic = Path.Combine(root, "custom second install");
            File.WriteAllText(Path.Combine(epicManifests, "custom.item"), new JavaScriptSerializer().Serialize(
                new { InstallLocation = epic, LaunchExecutable = @"Binaries\Win64\RocketLeague.exe" }));
            string config = Directory.CreateDirectory(Path.Combine(epic, "TAGame", "Config")).FullName;
            EpicDefault = Path.Combine(config, "DefaultStatsAPI.ini");
            File.WriteAllText(EpicDefault, InitialIni);
        }

        internal string Find(GameLauncher launcher, string saved = null, bool explicitChoice = false)
        {
            return RocketLeagueSettings.FindConfig(launcher, saved, explicitChoice, new[] { steamRoot }, epicManifests, new string[0]);
        }

        internal void CheckDiscovery()
        {
            Expect(RocketLeagueSettings.LauncherForPlayer(SteamPlayer) == GameLauncher.Steam &&
                RocketLeagueSettings.LauncherForPlayer(EpicPlayer) == GameLauncher.Epic &&
                RocketLeagueSettings.LauncherForPlayer(null) == GameLauncher.Unknown, "Player-to-launcher mapping");
            Expect(Find(GameLauncher.Unknown) == null, "Two installations should require a launcher or a choice");
            Expect(Find(GameLauncher.Steam) == SteamUser && Find(GameLauncher.Epic) == EpicDefault,
                "Discovery must select the requested launcher and prefer TAStatsAPI.ini within that installation");
            Expect(Find(GameLauncher.Steam, EpicDefault) == SteamUser && Find(GameLauncher.Epic, SteamUser) == EpicDefault,
                "A saved config from the opposite launcher must be replaced during discovery");
            Expect(Find(GameLauncher.Steam, EpicDefault, true) == null && Find(GameLauncher.Epic, SteamUser, true) == null,
                "An explicit config from a different launcher must never be edited");
            Expect(Find(GameLauncher.Steam, SteamDefault, true) == SteamUser, "A manual choice must use the same install's preferred INI");
            string custom = Directory.CreateDirectory(Path.Combine(Path.GetDirectoryName(epicManifests), "unlisted", "TAGame", "Config")).FullName;
            string customIni = Path.Combine(custom, "TAStatsAPI.ini");
            File.WriteAllText(customIni, InitialIni);
            Expect(Find(GameLauncher.Steam, customIni, true) == customIni, "Permit an explicitly selected unregistered installation");
            File.Delete(SteamUser);
            Expect(Find(GameLauncher.Steam, SteamUser) == SteamDefault, "A missing user INI must fall back to its installation's default");
            File.Delete(SteamDefault);
            Expect(Find(GameLauncher.Steam, EpicDefault) == null && Find(GameLauncher.Unknown) == EpicDefault,
                "An unlinked player can use the sole install, but a Steam player must not fall back to Epic");
        }

        private static void Expect(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException(message);
        }
    }
}
