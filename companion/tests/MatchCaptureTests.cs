using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Json = System.Collections.Generic.Dictionary<string, object>;

namespace NormCompanion
{
    internal static partial class TrayUiTests
    {
        private static void CheckLiveMatches(string root)
        {
            const string owner = "Steam|76561198000000000|0";
            var path = Path.Combine(root, "live-match-boundaries");
            var rows = new List<string>();
            int seen = 0, contexts = 0, seriesChecks = 0;
            string save = null;
            var capture = new MatchCapture(path, r => {}, s => {}, (id,n,row) => rows.Add(row), null,
                (p,key) => save = key, (p,key) => seen++);
            capture.ContextGeneration = p => 1;
            capture.ContextFrame = (id,row,p,g) => contexts++;
            capture.SeriesScopes = (id,guid,at) => { seriesChecks++; return new SeriesScope[0]; };
            capture.SeriesFrame = (id,n,row,p) => {};
            var self = new Json { {"PrimaryId",owner},{"Name","Owner"},{"TeamNum",0},{"Shortcut",1},{"Score",2} };
            var opponent = new Json { {"TeamNum",1},{"Score",4} };
            var roster = new[] {self, opponent};
            var game = new Json { {"bReplay",false},{"bHasWinner",false},{"PlaylistId",10} };
            var frame = new Json { {"MatchGuid",Guid.NewGuid().ToString("D")},{"Game",game},{"Players",roster} };
            var now = DateTime.UtcNow;
            Action<string> emit = kind => {
                now = now.AddSeconds(1);
                capture.Process(new Json { {"Event",kind},{"Data",frame} }, owner, now);
            };
            Action<int> tick = sec => { game["TimeSeconds"] = sec; emit("UpdateState"); };
            try
            {
                emit("MatchCreated"); tick(300); tick(300);
                frame["Players"] = new[] {self};
                emit("RoundStarted"); tick(300); tick(299);
                opponent["TeamNum"] = 0;
                frame["Players"] = roster; tick(298); tick(297);
                opponent["TeamNum"] = 1;
                game["bHasTarget"] = true;
                game["Target"] = new Json { {"Name","Other"},{"TeamNum",1},{"Shortcut",2} };
                tick(296); tick(295);
                game.Remove("bHasTarget"); game.Remove("Target");
                self["bHasCar"] = false; tick(294); tick(293); self.Remove("bHasCar");
                game.Remove("bReplay"); tick(292); tick(291);
                game["bReplay"] = true; tick(290); tick(289);
                game["bReplay"] = false;
                foreach (var key in new[] { "Frame", "Elapsed" })
                {
                    game[key] = 120; tick(288); tick(287); game.Remove(key);
                }
                game["bHasWinner"] = true; tick(0); game["bHasWinner"] = false;
                // A history replay may carry a different game ID, repeat MatchCreated
                // on a seek and temporarily lack a replay flag.
                frame["MatchGuid"] = Guid.NewGuid().ToString("D");
                emit("ReplayCreated"); emit("MatchCreated"); emit("RoundStarted");
                tick(300); tick(299); emit("BallHit"); emit("MatchEnded"); emit("MatchDestroyed");
                frame["MatchGuid"] = Guid.Parse((string)frame["MatchGuid"]).ToString("N").ToUpperInvariant();
                emit("MatchCreated"); emit("RoundStarted"); tick(190); tick(189); emit("MatchDestroyed");
                Expect(rows.Count == 0 && !Directory.Exists(path) && seen == 0 && save == null &&
                    contexts == 0 && seriesChecks == 0, "A waiting room, spectator, practice or playback wrote telemetry");

                frame["MatchGuid"] = Guid.NewGuid().ToString("D");
                emit("MatchCreated"); emit("RoundStarted"); tick(300); tick(299);
                Expect(rows.Count == 3 && seen == 1 && save != null && contexts == 2 && seriesChecks == 2,
                    "A live duel must include the selected player's samples and match context");
                emit("GoalScored"); emit("GoalReplayStart"); emit("BallHit"); tick(298);
                game["bReplay"] = true; frame["Players"] = new Json[0]; tick(298);
                frame["Players"] = roster; tick(297); emit("GoalScored"); emit("BallHit");
                Expect(rows.Count == 4 && save == null && contexts == 2 && seriesChecks == 2,
                    "Goal playback added events, frames or a partial finish");
                game["bReplay"] = false;
                emit("GoalReplayEnd"); emit("CountdownBegin"); emit("RoundStarted"); tick(298);
                Expect(seen == 1 && contexts == 3 && rows.Last().Contains("\"kind\":\"sample\""),
                    "A goal replay split the match or prevented play resuming");

                int liveRows = rows.Count;
                game["PlaylistId"] = 73; tick(0); emit("RoundStarted"); tick(1);
                game.Remove("PlaylistId"); tick(2); tick(3); emit("BallHit");
                Expect(rows.Count == liveRows + 1 && rows.Last().Contains("\"partial\":true") && contexts == 3 &&
                    seriesChecks == 3 && save == null && seen == 1, "Online free play leaked into an open match");

                // Reconnecting without MatchCreated or kickoff still works in overtime.
                frame["MatchGuid"] = Guid.NewGuid().ToString("D");
                game["PlaylistId"] = 6; game["bOvertime"] = true; tick(18); tick(19); tick(20);
                Expect(seen == 2 && save != null && contexts == 5, "A private overtime reconnect failed");
                game["bHasWinner"] = true; frame["Players"] = new[] {self}; tick(20);
                tick(20); emit("PodiumStart"); tick(20);
                emit("MatchEnded"); tick(20);
                Expect(rows.Last().Contains("\"partial\":false") &&
                    rows[rows.Count - 2].Contains("\"bHasWinner\":true") && rows.Count(r => r.Contains("\"bHasWinner\":true")) == 1 &&
                    Directory.GetFiles(path).Length == 2,
                    "Lost the final scoreboard or reopened a finished match");
            }
            finally { capture.Finish("stopped", null); }
        }
    }
}
