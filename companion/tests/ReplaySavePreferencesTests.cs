using System;
using System.IO;
using System.Windows.Forms;

namespace NormCompanion
{
    internal static class ReplaySavePreferencesTests
    {
        private static void Expect(bool condition,string message)
        {
            if (!condition) throw new Exception(message);
        }

        internal static void Check(string fixture)
        {
            const string steam = "Steam|76561198012345678|0", epic = "Epic|00001111222233334444555566667777|0";
            string owner=steam, device="first", store=Path.Combine(fixture,"shortcut-profile"), game=Path.Combine(fixture,"shortcut-game");
            string redirected = Path.Combine(fixture,"shortcut-redirect");
            Func<ReplaySavePreferences> open = () => new ReplaySavePreferences(store,()=>owner,()=>device,new[] { redirected,game },TimeSpan.Zero);
            var prefs=open();
            var before=prefs.Current();
            Expect(before.Enabled && before.Override==Keys.None && prefs.ActiveSaveKey(steam,"first")==Keys.Back,
                "Missing input file did not start a new pairing on default Backspace.");
            Expect(!Directory.Exists(Path.Combine(store,"replay-import")),"Saving disturbed import upgrade preferences.");
            var ini=Path.Combine(Directory.CreateDirectory(Path.Combine(game,"Config")).FullName,"TAInput.ini");
            string pc="PCBindings=( Action=\"AutoSaveReplay\", Key=\"F3\", PressType=BPT_Hold )";
            string pad="GamepadBindings=(Action=\"AutoSaveReplay\",Key=\"XboxTypeS_Back\")";
            File.WriteAllText(ini,pad+"\n"+pc+"\n[Other preset]\n"+pc);
            Expect(prefs.ActiveSaveKey(steam,"first")==Keys.F3,"The watcher missed a newly created game binding.");
            string otherIni = Path.Combine(Directory.CreateDirectory(Path.Combine(redirected,"Config")).FullName,"TAInput.ini");
            File.WriteAllText(otherIni,pc.Replace("F3","F7"));
            Expect(prefs.ActiveSaveKey(steam,"first")==Keys.None,"Conflicting local and redirected bindings were silently guessed.");
            File.Delete(otherIni);
            Expect(prefs.ActiveSaveKey(steam,"first")==Keys.F3,"A binding vanished when the redirected Documents file was removed.");
            File.AppendAllText(ini,"\n"+pc.Replace("F3","F7"));
            Expect(prefs.ActiveSaveKey(steam,"first")==Keys.None,"Conflicting in-game bindings should require a key choice.");
            foreach (string invalid in new[]{"None","LeftControl","F4 + Alt","F10","Foo",""})
                Expect(ReplaySavePreferences.ReadBinding(new StringReader(pc.Replace("F3",invalid)))==Keys.None,
                    "An unbound, ambiguous or unsupported action enabled keypresses.");
            Expect(ReplaySavePreferences.ReadBinding(new StringReader(pad))==Keys.None,"Controller binding chosen for keyboard.");
            string remap = pc + "\n-" + pc + "\n+" + pc.Replace("F3","F7");
            Expect(ReplaySavePreferences.ReadBinding(new StringReader(remap))==Keys.F7 &&
                ReplaySavePreferences.ReadBinding(new StringReader(pc + "\n!PCBindings=ClearArray"))==Keys.None &&
                ReplaySavePreferences.ReadBinding(new StringReader(pc + "\n!PCBindings=ClearArray\n+" + pc.Replace("F3","M")))==Keys.M,
                "Unreal binding removals and clears must take effect in file order before remapped keys.");
            Expect(ReplaySavePreferences.ReadBinding(new StringReader(pc.Replace("F3","NumPadThree")))==Keys.NumPad3 &&
                ReplaySavePreferences.ReadBinding(new StringReader(pc.Replace("F3","One")))==Keys.D1,
                "Unreal numeric key names did not map to the correct keyboard keys.");
            foreach (string name in new[] { "Tilde", "Grave", "`", "~" })
                Expect(ReplaySavePreferences.ReadBinding(new StringReader(pc.Replace("F3",name)))==Keys.Oemtilde,
                    "Grave/Tilde configuration alias failed: " + name);
            Expect(ReplaySavePreferences.ReadBinding(new StringReader(pc.Replace("F3","LeftBracket")))==Keys.OemOpenBrackets &&
                ReplaySavePreferences.ReadBinding(new StringReader(pc.Replace("F3","Semicolon")))==Keys.OemSemicolon,
                "Rocket League punctuation names did not resolve.");
            Expect(new System.Collections.Generic.List<Keys>(ReplaySavePreferences.Choices()).Contains(Keys.Oemtilde) &&
                ReplaySavePreferences.Label(Keys.Oemtilde).Contains("Tilde"),
                "The picker did not expose a readable Grave/Tilde choice.");
            prefs.Change(prefs.Current(),true,Keys.Oemtilde);
            prefs=open();
            Expect(prefs.Current().Override==Keys.Oemtilde &&
                prefs.ActiveSaveKey(steam,"first")==Keys.Oemtilde,
                "Explicit Grave/Tilde choice did not persist.");
            prefs.Change(prefs.Current(),true,Keys.F7);
            Expect(prefs.ActiveSaveKey(steam,"first")==Keys.F7 && prefs.ActiveSaveKey(steam,"stale")==Keys.None,
                "Key override escaped its pairing or failed to activate.");
            prefs.Change(prefs.Current(),false,Keys.F7);
            prefs=open();
            var off=prefs.Current();
            Expect(!off.Enabled && off.Override==Keys.F7 && prefs.ActiveSaveKey(steam,"first")==Keys.None,
                "Explicit off or manual key did not survive a restart.");
            device="second"; owner=epic;
            var epicIni=Path.Combine(Directory.CreateDirectory(Path.Combine(game,"ConfigEpic")).FullName,"TAInput.ini");
            File.WriteAllText(epicIni,pc.Replace("F3","K"));
            Expect(prefs.Current().Enabled && prefs.ActiveSaveKey(epic,"second")==Keys.K && prefs.ActiveSaveKey(steam,"first")==Keys.None,
                "Switching pairing inherited another player's save options.");
            try { prefs.Change(off,true,Keys.F7); throw new Exception("Stale preference changed a new pairing."); }
            catch (InvalidOperationException) { }
            device=null;
            Expect(!prefs.Current().Enabled && prefs.ActiveSaveKey(epic,"second")==Keys.None,
                "Unpaired app had an active shortcut.");
            device="first"; owner=steam;
            Expect(!prefs.Current().Enabled && prefs.Current().Override==Keys.F7,"Old pairing lost its preference after reconnect.");
        }
    }
}
