# Local LAN play

[Practice home](../README.md)

## Play on LAN

1. Sign in to Steam. Choose **Play Rocket League** on **Play on LAN** or use [Play Rocket League with Norm.cmd](../../Play%20Rocket%20League%20with%20Norm.cmd). The launcher opens offline RLBot mode or reuses a compatible session.
2. In **LAN teams & driver settings**, choose a bot for each team or select **Norm vs Nexto**, then choose **Save for next match**.
3. Host LAN Soccar on this PC with built-in bots off. Pick a size both bots support. Join a team or spectate while guests play. Each team's selected bot fills every open slot up to 3v3. Bots make room for players and fill vacancies when they leave. For bot-only play, spectate with both teams empty for 30 seconds.
4. **Stop watcher** ends automatic joining and leaves the game and trainer running. The command launcher accepts `--stop` and a read-only `--check`.

**Latest league champion** is the default when published. To try the learner before it earns promotion, select **Latest league learner** under **Norm controls** and save. Every Norm loads the same checkpoint at kickoff and keeps it for the entire game. A rematch picks up the latest export. The active game and the saved lineup can therefore show different update numbers.

Each league option requires its own valid export. **Legacy match learner** uses the older match trainer. **Protected** and **Standard** remain available. LAN results never train the league learner or count toward promotion.

## Local diagnostics

Each Norm slot reports game packet gaps, input timing, speed and the latest 24 confirmed dodge or double-jump events even when Brain is closed. The local files `match/lan-diagnostics.json` and `match/lan-diagnostics.previous.json` cover the current and previous sessions. Entries include the driver update, requested controls, the game's last reported input and a half-second follow-up when available. A difference can reflect normal input delay. The direction comes from the reported command near the event and can be unknown. No player names or replay contents are required.

## Server and roster

1. The launcher starts the host watcher. To start just the watcher, use `npm run practice -- host`. If the local RLBot server exits while Rocket League is running in verified offline practice mode, the watcher can restart the pinned server. It waits for the game to reconnect and checks the current roster before considering a join. Repeated failures increase the retry interval up to 30 seconds. The watcher leaves the game, menus and other servers alone. A normal game session without an RLBot connection cannot accept Norm.
2. Host LAN Soccar on this PC with stock bots off. The watcher checks the local login, map, team capacity and LAN socket. If you join a team, the [RLBot spawn request](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/MatchStarter.cs#L431-L452) preserves your team. If you spectate, guests can still play against the selected bots.
3. The watcher fills each team up to the room size, with a maximum of three cars per side. In a 3v3 with **Norm vs Nexto**, joining Blue as the only person gives you two Norm teammates and three Nexto opponents. A guest joining Orange replaces one Nexto. When the guest leaves, Nexto takes that slot again.
4. Players take priority. When the host reports a new guest, bots can temporarily make space on both teams until the guest picks a side. The watcher rechecks the room and occupied slots before asking for **Continue and Spawn**. A simultaneous join is still possible. The watcher cannot admit a connection the game itself rejects.
5. To watch only bots, spectate and leave both teams empty for **30 continuous seconds**. Staying on the team picker that long has the same effect. The same wait applies after the last player leaves. The local Stats API must be available. A missing packet, replay or disconnected feed cannot establish that a room is empty.

Every Norm on LAN uses the neural driver. Each car maintains independent controls and movement history. Norms on the same team share frozen weights and report goals to the dashboard. A self-play goal counts once across the fleet. LAN play leaves the old tactical values and training counts unchanged.

Use `stop-host` to stop watching without changing the match. The [RLBot LAN guide](https://wiki.rlbot.org/v5/miscellaneous/lan-setup/) explains host requirements. Follow [Rocket League’s mod rules](https://www.rocketleague.com/code-of-conduct).

## Choosing teams in the study dashboard

In **Play on LAN**, expand **LAN teams & driver settings**. Select a bot for each side and choose **Save for next match**. **Norm vs Nexto** sets up Blue Norm and Orange Nexto. You can also compare two pack bots. The dashboard saves these choices separately in `match/lan-teams.json`. Only the legacy dashboard supports comparing two archived Norm generations. Saving leaves the current lineup unchanged, including when players join or leave. Choose a match size that both bots support. Use **Refresh bots** to see the current status.

For a new installation, run `practice\.local\test311\Scripts\python.exe practice\install_botpack.py` from the repository root to install the [Windows RLBot pack](https://github.com/RLBot/botpack/releases/tag/r-63) and its [shared Torch runtime](https://github.com/VirxEC/pytorch-archive/releases/tag/r-1). The installer verifies both archives. To add a trusted native v5 bot, place its complete folder in **LAN Bots** inside Norm's AI data folder, then refresh. The watcher reads `bot.toml` and `*.bot.toml` one folder deep. Use a relative Windows executable inside that folder with no shell arguments. Install its dependencies first. Bots run as local programs. Only use software you trust. The picker uses mode tags to filter choices for Soccar.

Open Rocket League in its [offline mods mode](https://www.epicgames.com/help/c-37599050/c-42869540/how-to-enable-easy-anti-cheat-for-rocket-league-a16737879) with RLBot connected to the local controller on port 23233, then host the LAN game yourself. The new desktop **Play Rocket League with Norm** launcher requires Phase 2. Its offline launch follows [RLBot's Windows Steam launch procedure](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/LaunchManager/Steam.Windows.cs). It leaves the normal Steam launch preferences alone. Replay and simulation training can continue while the game is closed.

The watcher checks the current game log for the offline mode and controller endpoint before subscribing and again before changing a lineup. A socket connection alone can be misleading. [RLBot can change a join into a match restart](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/MatchStarter.cs#L72-L100) if it cannot recognize the running game. When the launcher reports that the game is already open, finish the current game, exit and use the desktop launcher again.
