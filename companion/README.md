# Norm Companion App

Norm Companion App runs on Windows with .NET Framework 4.8. It listens to Rocket League on the player's PC. Players can keep their recordings locally or pair with a Discord server to share analytics. Norm retrieves synced data through an HTTPS relay. Official Six Mans results, tournament progress, and MMR use the existing manual buttons.

## For players

The companion follows your Windows app color mode and accent color. Changing the Windows theme updates the open dashboard and setup wizard immediately. Windows contrast themes use your system colors.

**Rocket League player** shows your selected platform and account ID. Once paired, it also shows your Discord username and ID, plus the platform username when available. A name shown as **In-game** comes from your matching player in Rocket League. You can check both accounts here whenever you open the companion.

1. Choose **Open or download Norm Companion App** on an active match in an enabled Discord server. Download `Norm Companion App.exe`, keep it in a stable folder, and run it once. **Allow browser links to open this app** is on by default. You can turn it off under **More options**. Your browser may ask for confirmation when you open a link.
2. On first launch, choose **Continue** if the wizard finds your game. If you have both Steam and Epic installed, choose **Set up the game later** and then **Sync with Discord** to pair first. The companion looks for the installation that matches your linked account. If you record locally and the wizard asks for a config, select the file from the launcher you use. Choose **Finish setup** to open the dashboard. You can also finish setup and choose the file later under **More options**. Once the game is configured, launch or restart it from that launcher. Players with an existing pairing open directly to the dashboard.
3. To link to Discord, use one of these commands in a participating server. If you previously turned browser links off, you can turn them back on during setup or under **More options**:
   - **Epic Account ID:** Run `/rl verify`, select the optional `epic_id` field, and paste your own 32-character Epic Account ID. Find it under **Account Information** in your Epic account settings. Norm records it as self-reported, and you can pair immediately without an Epic sign-in or admin approval. Open the private companion link on your gaming PC and confirm the account in the app. If that ID is already linked to someone else in this server, ask a Bot Admin to resolve it. [Find your Epic Account ID](https://www.epicgames.com/help/c-45487929/c-38854402/a26031496)
   - **Provider sign-in:** Run `/rl verify` without an ID. Open the sign-in and account confirmation links in the same browser. Sign in through Steam or, where configured, Epic. Use the companion link in Norm's private reply and accept it in the app. With either method the companion selects the matching primary player when Rocket League reports the account in a match.
4. For local-only recording, select yourself from the in-game roster in the companion. For manual pairing on a server, a Bot Admin can independently verify your full game ID, including the split-screen suffix, and use `/rl authorize`. Open **More options** → **Pair with Norm…** and paste the private code from `/rl pair`. Pairing starts sync with future recordings. Previous recordings stay local. The app retains your available scoreboard numbers, events and car metrics alongside anonymous game context. [Rocket League Stats API](https://www.rocketleague.com/developer/stats-api)
5. Anyone in the server you sync to can ask about your recorded play. Use `/rl stats` for your totals or select another member with `/rl stats player:@Alex`. In the bot’s chat channel, try asking `/norm` “How do Alex and I use boost differently?” and mention Alex as you type. Norm can bring player totals and summaries of recent boost, movement, or touches into that server’s OpenAI conversation. Anyone in the channel can read the replies and ask follow-up questions. Closing or minimizing the app window keeps recording. Right-click the Norm tray icon and choose **Close** to stop it.

Under **More options**, choose **Open capture folder** to find your local match recordings. Local-only recordings stay there until you delete them. With Discord sync, **Keep recordings after sync** is off by default. The companion removes a file once Norm confirms it has stored every part, including for games you left early. Enable the setting to keep local copies after confirmation. Files still awaiting confirmation stay on your PC.

**Start with Windows** is on by default after you first run the companion. At sign-in, open it from Norm’s tray icon whenever you want the dashboard. To turn this off, uncheck **Start with Windows** under **More options**.

### Explore server analytics

Choose **Open server analytics** under **Discord Sync with Norm** in the paired companion. Any member of a stats-enabled server can also run `/rl analytics` in Discord, including members who have never installed the app. The personal link opens that server's dashboard. To visit another server, run the command there.

Choose a player and compare them with a teammate or the rest of the server. Switch between the last 7, 30 or 90 UTC calendar days and the full history. Monthly trends cover the past year, and the recent-game chart shows up to 12 games. Recent games identify scoreboards from saved replays and games with both sources. Each rate shows how much usable data went into it.

Choose **Review matches** for the player selected on Overview. Open **Match walkthrough** directly to browse the server. Select **Find a match** to search by linked player, format and Eastern calendar date. Enter a page number and choose **Go** to skip ahead. The current game stays paused until you choose a result. **Reset** clears the search filters.

The picker groups recordings by when they were played. A replay uploaded today for an earlier game appears under that game's date. Older recordings may show their format only after you open them. Leave the format filter on **All formats** to include those games. If the evidence conflicts, the walkthrough shows **Format unknown** and skips role coaching.

Both fields follow the same clock. Select **Top-down** or **3D** to enlarge one map, then **Both maps** to return without losing your place. Drag the elapsed-time slider to seek. The 3D camera can orbit, pan and zoom. Older recordings can have gaps, missing height, or only a scoreboard.

**Compare with pros** shows up to six examples for the selected player. Norm looks at earlier professional games in the same format, with comparable roles, pressure, cover and movement. Each game contributes at most one vote per decision. A comparison needs at least 12 matches and a consistent choice in both the older and newer groups. Pick a timestamp to see your own play on the maps. A difference can be worth exploring even when your choice worked.

### Explore the training library

The **Training** tab counts unique imported matches, recorded hours, recent imports and matches by format. Duplicate perspectives, rejected files and skipped inputs add nothing. Select a mode and competition group to see how players handled the ball, defended, supported teammates and moved under pressure. The available labels are professional, Supersonic Legend and high-level play without a verified rank. The last group can include several ranks. Norm cannot infer a separate Grand Champion group from those summaries.

Choose **Most recent** for the latest 200 games by match date, or **Across the library** for up to 200 games sampled by their hashed match keys. Smaller groups use all their games. Trends compare older and newer halves by match date. Play counts can include several decisions from one game. A favorable team result does not establish which decision caused it. The library totals refresh with the analytics snapshot. Pattern samples can be cached for five minutes.

**Last walkthrough** shows the earlier games sampled, the split between learning and testing movement, the decisions in qualifying groups and how many comparisons appeared in coaching notes. These figures apply to the reviewed match, independently of the library filters. Select a pro comparison to return to the play.

A saved replay with a recorded start time and duration sets the walkthrough clock, including overtime. Norm uses the game's recording ID to match it to the original live session. Watching or seeking that replay later leaves the original match length and final scoreboard intact.

Syncing with Discord lets that server see your Discord name and coaching in games recorded by other members, even when your companion did not record the match. The recorder needs **Include other cars in match analysis** enabled. Norm checks the game account against players paired to the same server when the match started. Other cars stay anonymous. Older saves can gain names if the companion can reread the original replay. Norm can also identify players from their own matching recordings or a recognized Six Mans roster.

Event markers above the slider jump to plays such as goals and demolitions. Coaching markers below the slider open a linked player's decision or execution review. Select an alternative to preview how the car and ball might have moved over the next few seconds. The preview is a projection based on the observed play. The recorded sequence remains available for comparison.

On standard fields, the decision review can suggest a far-post rotation, a demolition attempt on a defender, a steal of the opposing corner boost on the way out, or an aerial challenge. Each requires the relevant positions and a reachable alternative. The boost-steal review looks for a recorded opponent boost gain at the pad. The aerial review considers ball height and flight, available boost, teammates covering behind, and the race to the intercept.

In **Match Walkthrough**, choose a linked player under **Coaching for**. Use the arrows to step through decisions or filter by role and skill. The coaching panel follows the maps. A measured decision explains what gave you room or put you under pressure, what to try and what to check on the recording. If there is a comparable earlier decision, you can jump back to it. Expand the coaching summary for the player’s longer-term practice focus, role workups and other measured plays.

Pause or scrub to a play between markers. **What I’d do now** follows the selected player in standard 1v1, 2v2 and 3v3. It explains the move, why it fits and what would make you change it. Norm checks how the other cars are moving, who can reach the ball, and who stays back. Repeated choices by a particular teammate or opponent can change the advice. Norm skips gaps, resets and moments without enough tracking.

Choose **Show on maps** to explore a forecast. At a decision marker the same controls appear in the decision review. **Untouched ball** estimates where the ball will go if nobody hits it. A second path can show a reachable move, including when to jump or make contact and where that touch could send the ball. Scrub the simulation to compare both maps. Times start at the selected moment and the recording stays paused. Estimates use up to three seconds of flight. Older recordings may have only positions, which give shorter forecasts. Another player changing course can break the prediction.

Use **Build-up** to play into the decision and stop there. Select the timestamp to freeze the decision or **Afterward** to watch the consequences. The top-down map keeps the whole field in view. The 3D map can zoom in on a projected route. Your car and the ball leave short trails of their recorded movement.

Choose an alternative to compare the projected car (dashed green) and ball (dotted purple) with the recording. A diamond marks a possible contact. When two ground touches are plausible, compare how far the ball gets from you after a second. Other cars follow the recording during playback. A defender could react differently to a different play. A position marker without a path is a reference for spacing. **Play recorded** clears the preview.

For last-back reviews Norm needs a known 2v2, 3v3 or 4v4 roster, continuous positions and an opponent in range of the ball. It counts step-outs, goal-side holds and unclear reactions separately. The five-match practice tally counts only matches you explicitly select in the current browser tab.

Rotation roles depend on the number of players per side.

- **1v1** focuses on solo pressure and recovery. There is no teammate to cover a missed challenge.
- **2v2** has a first player and a second player. The second player supports the attack and protects against a counter until their partner recovers.
- **3v3** separates those jobs. The first player pressures the ball, the second reads the next touch, and the third covers the counter.
- **4v4** groups the two middle players as support. The fourth player is the last defender.

Open **Evidence and comparisons** for the measured play, similar earlier games and supporting estimates. **Closer look** adds timing, positioning and recovery details. The walkthrough uses the recorded play without guessing your rank. A recorded save rules out a suggestion to jump earlier on that play.

For tracked decisions, open the key play and select **Build-up**, **Decision** or **Afterward** steps. Norm can look back up to 15 seconds and follow the next 15 seconds separately. Watch who leaves cover, whether pressure lasts and whether a defender is already turning away when you get the ball. If they turn away later, that belongs in the follow-up. An early shot does not cut the review short.

Norm bases tactical advice on what was visible through the decision. Ground previews project current movement. Execution reviews use recorded movement to check a jump, interception or other route. A later goal can show what happened without proving who caused it.

### Ask Norm about a play

In the server’s bot chat channel, ask `/norm` “What should I work on?” or “Was I too far forward at 0:36 in my last doubles game?” Use the time since the start of the walkthrough. For Six Mans, try “What could I have done differently in game two of our last series?” Game numbers follow recording order, so a missing recording can change the numbering.

Norm uses your latest personal match by default. When the recording supports it, Norm can explain how a teammate’s push or an opponent turning away changed your options. Earlier matches in the same format help identify habits. Norm checks for similar high-level plays automatically. A single decision cannot establish a player’s rank.

Anyone in the server can ask about a linked player. The coaching summary becomes part of that server’s OpenAI conversation and replies are visible in the channel. Norm keeps replay files, raw car tracks and individual training records out of the chat lookup.

### How the coach learns

**Earlier matches** compares the selected player with their own earlier games of the same format on this server. Norm updates this history automatically as recordings arrive. Recent outcomes have more influence on practice suggestions. The coach keeps the tactical rules for each play and uses repeated patterns to choose a practice focus. Similar players' results can help refine that focus when enough comparable evidence exists. No match data goes to an external AI service.

- Live tracking can teach Norm about touches, shots, saves, goals and boost even when the game supplies no coordinates. With stable counters, Norm checks which team made the next clear touch within three seconds. A clear that reaches an opponent may still be the right play.
- Position tracking lets Norm compare decisions in the same role and situation. With at least three seconds of continuous play, it summarizes the buildup using time, relative access to the ball, your own access, central cover, movement upfield and pressure in your end. Norm can distinguish a breakout under pressure from an uncontested carry even if they end in the same position. A saved replay can add positions, timed touches and shot evidence to a live game. Norm updates the game once and keeps useful live observations if the replay is incomplete.
- Unclear plays stay neutral. A favorable follow-up describes what happened to the team. It cannot establish that a different decision would have worked better. Without enough evidence the coach skips the comparison. Historical data never supplies missing car positions or a guessed rotation.

Role labels estimate positioning across continuous samples. Handoff time measures the interval between clear observations. Changing a moment's role in the review changes the advice for that moment in the current tab. The automatic rotation measurements stay intact. Match-wide workups count continuous episodes and show the observed action and short follow-up separately. A later result does not establish what caused it.

**Key plays** appear in **Jump to a moment**. Pick a play and select a step to see how spacing, the nearest player and defensive cover changed. Norm scans continuous play across the match and highlights up to six sequences per linked player. It keeps the immediate three-second result separate from later pressure, shots and goals up to 15 seconds after a decision. A goal ends the play. Missing cars, a pause, a demolition or a gap in tracking interrupt the analysis. Recorded touches help establish who played the ball and what happened next. Walkthroughs no longer display touch grades.

**Movement estimates** use earlier games of the same format on this server. Norm learns how cars tend to move over the next second using their speed, heading, position relative to the ball, pressure and cover. It checks accuracy on newer games kept out of training. If a movement estimate is available, compare it with the recorded follow-up. **How coaching adapts** shows the results of these checks. A predicted turn can be wrong.

When the updated bot starts, it refreshes the learning summaries for eligible server recordings in the background. New training imports use the same buildup measurements. Older training summaries remain usable with their original measurements. Norm cannot reconstruct a missing buildup from a summary alone.

**High-level comparisons** use a separate library shared by the coach across eligible servers. A comparison needs at least 12 earlier games of the same format and source with a similar role, pressure and cover. Norm uses one comparable play per game. The tendency must hold up in both older and newer matches. Movement predictions have their own accuracy checks. Norm prefers ranked SSL examples for individual decisions. For rotations it can also show how a professional team kept cover. A tactic that relies on coordinated teammates may be risky in a solo queue.

**Compare options** shows how a different touch weight or a choice to close space could change the next second on the ground. These projections assume specific routes and stop being useful when a player changes direction or makes contact. When enough comparable decisions exist, Norm can also estimate team outcomes for each option. It withholds percentages unless the model predicts held-out games better than the typical results for those choices. The comparison is observational. Your practice focus follows your own repeated decisions and how their outcomes change over time.

Distances on the dashboard use meters, with smaller distances shown in centimeters or millimeters and distances over 1,000 meters shown in kilometers. Car and ball speeds use km/h. Observation time scales from milliseconds to days. Replay review keeps game clocks and replay timestamps in clock notation so you can find the play.

The **Play style** tab uses one active car sample per recorded second. Rocket League can omit car states such as boosting or supersonic. The dashboard shows confirmed active seconds and missing coverage for those recordings. Boost and contact cards describe the selected player’s measurements. A pad-routing drill requires at least two minutes of boost readings on each side covering at least 80% of observed time, with the player below 25 boost for at least a quarter of their readings and ten percentage points more often than the comparison. The **What if?** tab lets you vary shot volume, conversion or low-boost time over a fixed amount of play.

Choose **Open replay review** on the overview to see up to three examples of a finding. The mini-pitches show the player and ball moving toward the right-hand attacking goal. Use the game clock when available, or the displayed replay offset to find a play in your saved replay. Choose a time range and team size to compare defensive returns, clearances, boost routes, kickoffs, or shots across up to 12 recent games. Each percentage shows how many observations had a known outcome. New companion versions can enrich previously imported replays that are still available locally.

**Replay review → Replay teammates** shows the combined goals, assists, shots, saves and score of the other players on your team. Choose a replay to see how many teammates reported each counter. Norm uses the final scoreboard when the replay includes it and otherwise uses the best-covered observation for that counter. Choose **All recorded time** for older saves. **Chemistry with linked teammates** uses overlapping same-team recordings from players who sync to the same Discord server.

**Play style → Spacing and rotation** uses available car and ball positions in regular matches as well as series. Compare a linked player's average teammate distance, nearest opponent, distance to the ball and time as the deepest or furthest-forward teammate. Each metric shows its own observation time. For walkthroughs, the companion sends a recording-specific value that lets Norm match an eligible paired account. Norm discards unmatched values and keeps other cars anonymous.

**Series Gameplay** shows both teams across recognized games. One rostered player can pair with `/rl verify` and sync a saved private-match replay. Norm checks the series window, team sizes and team assignments of the linked accounts. Unlinked cars contribute to team totals and to spacing and rotation measurements for the linked players. Their names and account identifiers stay out of the upload. The dashboard and Norm show individual breakdowns only for linked accounts.

When everyone is linked, a paired companion running before kickoff can also capture both teams live. Multiple uploads of the same game contribute to one series game. A replay that syncs later can add coverage if the game was played during the series. Players report the official series winner with the existing Discord buttons.

Full-roster telemetry samples the teams about once per second. Choose a game to compare the last observed scoreboards, shot pressure, boost and positioning. A supported replay can also supply pickup and mechanics counts. The tab identifies partial games and shows how much play contributed to each measure. The dashboard includes the latest 30 eligible series. The relay can recognize newly imported replays from a series that closed within the last 30 days.

Norm builds reports from PostgreSQL when someone opens the dashboard. The relay shares each report for up to five minutes. Click **Refresh** to request a fresh report once the current one is a minute old. Viewers on the same server share the update. If a browser session expires, open a new link from the app or Discord. Local-only recordings stay on the player's PC.

**Disconnect** stops future uploads and clears pending uploads on the device. Use `/rl unlink` to revoke the server grant and delete the stored stats for that member in that guild. Switching players clears the previous device pairing. One companion can be paired with one guild at a time.

The default capture rate is **120 Hz**. To change it, open **More options** → **Game settings** → **Capture rate** and choose **120, 90, 60, 45, or 30 Hz**. Launch or restart Rocket League to apply the change. The companion remembers your selection in the game's config. It uses `TAStatsAPI.ini` when available and otherwise uses `DefaultStatsAPI.ini` in the installation's `TAGame\Config` directory. It keeps a backup before modifying a file.

The companion waits for your selected player to be on a team with an opponent and for the game to signal a match start or a running match clock. It skips training, free play, saved replay playback and the replays after goals. A goal replay keeps the original match open. Joining a live game partway through can take a clock tick to detect.

If the companion doesn’t start recording while you’re in a match, check its status. If it reports a stats port error, close Rocket League and choose its config again. The companion checks for available ports and remembers the file you chose. Start Rocket League again and look for your player in the roster. For local-only recording, choose **Use selected player**.

Leaving before the game ends saves a partial recording. Totals use the latest live scoreboard per game. A matched saved replay fills missing counters, including when the live recording has no scoreboard. A counter already measured live keeps its observed value, so an early exit can leave it below the final total. When the exporter provides a match ID, an installation-specific, player-specific key joins recordings across reconnects. When live and replay captures have no shared game ID, they can appear as separate games. Timestamps alone cannot reliably identify a match. Client-provided stats are suitable for personal history. The feed and the selected identity are not signed by Epic.

New local recordings are gzip-compressed JSON Lines files (`.jsonl.gz`). Full-rate capture preserves eligible match updates and supported events for the selected player. Some measurements, including car speed and boost, depend on which fields the game exposes. Paired apps group new records across games into roughly five-minute uploads. Recent play can take about six minutes to appear in Discord on a healthy connection. Sync can take longer while recovering from an outage.

## Offline replay comparison

From a source checkout with project dependencies and Rust installed, run

```sh
npm run review:compare -- --replay "match.replay" --out "match-review" --local-player
```

The command uses the Companion's selected player on this Windows computer. Alternatively, replace `--local-player` with `--player-file "player-id.txt"` to supply that player's local ID file. The offline reader needs an unambiguous match for a single player. Use a new output directory and open **Comparison.html** alongside **comparison-data.js**. The report stays local. It contains anonymous tracks and observed control flags. Treat those as private match data.

This comparison uses the walkthrough rules on a saved standard Soccar replay, without guild history or a training import. The reader targets eight observations per second, using the actual observation times. The top-down map compares the proposed play with what followed. Known touches and tracking gaps limit the ball tests. The contact test distinguishes the selected car, a teammate and an opponent. A control change between two samples only means the recorded state changed. Timing the offline analysis cannot reveal another player's reaction time or an automated system's decision rate.

Use the mechanics list to jump to a flight, recovery, carry, wall play or turn. The car view shows measured orientation when available. Compare the advice at that instant with the touches and movement that followed. Short inputs between observations can be missed. A dodge signal alone cannot establish which technique the player attempted.

### Studying successive matches on one Windows PC

After [setting up practice](../practice/README.md#after-a-restart), double-click **Start Norm Practice.cmd** in the project folder to resume the study, Neural Norm training, replay sampling and the LAN watcher. **Practice AI** opens when the report is ready. During self-play, the dashboard shows the neural generation driving the cars. All copies use the same controller with independent observations.

Use [the quality checks](../practice/README.md#checking-progress) to compare the same simulated starts across measured generations. Review [qualification results](../practice/README.md#qualifying-for-approval) for independent tests against reference opponents and the incumbent in each mode. A LAN preview can be newer than the last approved model.

The **Practice AI** tab shows how [Neural Norm](../practice/README.md#neural-training) uses replays and simulations. It reports training progress, post-touch outcomes, joint passing and difficulty by mode. It checks `practice-data.js` every second by default and respects an explicit opt-out. The local study can run independently of the practice car.

The [**Watch Norm** tab](../practice/README.md#watch-norm-attempt-a-drill) runs individual drills with a saved neural controller. Choose **Preview here** for a field view, or **Watch in Rocket League** to request ten simulated attempts in a private offline exhibition. Only the game button can request that exhibition. Return to the offline main menu first if a match is in progress.

From the same source checkout, run `npm run review:study -- --watch` while playing to study the selected Companion account. The study reads Companion files and saved replays on this PC. It runs separately from the game and Companion. It cannot tell who is driving or read another program's internal predictions. Normal recordings, stats, sync and personal learning keep working. The study adds no Windows startup entry.

Open `%LOCALAPPDATA%\Norm Replay Study\Study.html` and choose **Refresh** or enable automatic updates. Overview and Coaching readiness check every 30 seconds when enabled. The dashboard remembers this choice when the browser allows local storage. Refreshing reads the latest saved results and keeps your tab, filters and expanded rows. Use `npm run review:study -- --status` to check the process and `npm run review:study -- --stop` to stop it. Run the watch command again after signing out or rebooting. The study starts at local midnight on its first day, remembers that date and stops if you change the selected account. Keep the folder private.

**Coaching readiness** shows progress toward eligibility for each movement and tactical choice by mode. The percentage reflects the furthest any matching situation or role has progressed. Open a row to see the evidence and remaining checks. The first examples earn 5%, training coverage brings the score up to 40% and testing on newer games brings it up to 80%. A tactical choice that passes alone reaches 90%. At 100%, a movement prediction or both tactical alternatives have passed for at least one situation. Walkthroughs still need a matching play. These percentages do not measure player skill or prediction accuracy. **Measurements for review** lists sample counts for observations without their own coaching eligibility checks.

- **Live observations** give a local summary even if Rocket League never saves a replay. The follow-up check compares changes of at least 15% in ball speed with incoming speed at least 10 km/h. It requires 1.5 seconds of uninterrupted observations and counts another hit by this player 0.12–1.5 seconds later. A different car may have touched in between. Unfinished captures remain partial. Companion can remove synced files while the watcher is stopped.
- **Saved replays** supply the cars, ball and timing for the deeper analysis. Accept any save prompt shown by Rocket League. The reader measures the selected car's control flags and spin on usable replay frames. The map uses about eight observations per second. Only supported Soccar files with a recorded start time and a unique player match can qualify. The study groups repeat saves by start time for the selected account. Six detailed maps rotate as new games arrive. Summaries remain available. Original replays stay in their game folders.
- **Learning** uses up to 240 recent replay summaries per format for 1v1, 2v2 and 3v3. Movement examples cover the field. Tactical examples track the selected car and separate the next three seconds from the following twelve. The updated bot under the same Windows profile reads `model.json` for walkthroughs. Only games ending before the reviewed game can contribute. Movement and outcome estimates must pass separate tests on newer games and only supplement missing coaching evidence. The study never counts as professional or SSL reference data. 4v4 has car measurements only.

For a single scan, use `npm run review:study -- --once` while the watcher is stopped. On the bot host you can add `--history-home "<bot folder>"` to this one-time command for a read-only lookup of earlier synced live summaries for the selected account using that folder's existing database configuration. The watcher needs no connection to the database. Replay and Companion rows may cover the same game. Only replay evidence enters the separate model.

## Saved replays and field maps

Live stats record automatically during a match. A full replay also requires Rocket League to save a file. The [Stats API](https://www.rocketleague.com/developer/stats-api) has no command to accept a save prompt. Once the file appears, automatic import can read it without you opening or watching the replay.

The replay-save shortcut and automatic import both start on when you pair a Steam or Epic player. Use **More options → Saved replays** to change either setting independently. The shortcut holds the configured **Save Replay** key once during live play while Rocket League is in focus. Bind **Save Replay** to a keyboard key in Rocket League (Backspace is recommended if it is free), even if you play on a controller. If you use a different key, choose Change under Saved replays, pick the same key, and select Confirm. Cancel keeps the active key. The dashboard reminder clears when automatic import finds a new replay for a match after the companion sent that shortcut. If automatic import is off, it cannot verify the binding. Rocket League shows a message when it queues the save. Finish any save prompt the game displays. [Rocket League replay controls](https://www.rocketleague.com/news/patch-notes-v1-17)

The **Saved replays** panel shows whether the companion saw your match, completed the shortcut hold, or queued a matching file. If a hold fails, the panel records what happened, such as Rocket League losing focus or Windows rejecting the input. Training leaves the last match’s status visible. If you see **Shortcut sent** without a replay-save message in game chat, hold the same key on your keyboard during play to check the in-game binding.

The companion watches the Steam and Epic replay folders in both Windows Documents and the local profile’s Documents folder when Documents is redirected. It catches up after a restart using the time automatic import was enabled. The **Saved replays** status shows the latest new replay file found or reports when no file has appeared. Use **Choose replay files…** to import an older save or a file in a different folder. The original replay stays on the PC.

**Include other cars in match analysis** is on by default and requires both **Automatically mark matches to save** and **Import new saved replays**. Disabling either prerequisite pauses collection and discards pending uploads of other cars. Re-enabling both restores your choice. Switching off the match analysis checkbox itself keeps it off until you select it again. You can still record and import your own stats.

After a companion update, previously imported saves still in the watched folders are checked for newly supported data, including mechanics. For a save you imported from elsewhere, select it again. A file over 32 MiB or one with unreadable movement data can still supply a scoreboard if its intact header identifies your account and contains stats. **Saved replays** shows which data was queued and identifies a file that could not be imported.

In Rocket League, use **Save Replay** during the game or save an available replay later from **Profile → Match History**. Match History covers the latest 20 matches within the past 30 days. [Rocket League’s Match History guide](https://www.rocketleague.com/news/introducing-rocket-league-match-history-and-player-profiles)

The companion reads the linked primary Steam or Epic player and uploads movement at up to four samples per second, with available car and ball physics, steering, throttle, jump and dodge data. Some replay versions omit individual fields. Legacy saves use their local save date to approximate the match time. Opening a replay again on the same pairing does not add another copy. Replay imports use the normal sync budget and wait for a replay-capable Norm host. When the replay identifies the linked player, Norm can also recover their score, goals, shots, saves and assists. A shared game key combines matching live and replay scoreboards into one game. Missing counters stay unknown. A replay alone leaves the finish unconfirmed. Verified finishes and official match reporting still come from their usual sources.

Open **Field map** in server analytics for credited ball contacts, located boost pickups, time on the pitch and player paths. **Typical travel paths** ranks repeated three-zone sequences and can isolate advances or rotations back toward the player's own goal. A zone visit needs two consecutive position samples. Overlapping sequences within each continuous minute of play count separately. The arrows connect the zones in order. **Recorded rotation paths** shows the actual coordinates for up to three recent stretches. Time and paths require car coordinates. Each player attacks toward the same end of the displayed pitch.

**Boost pickups** includes pads attributed to the paired player in a saved replay. The map shows how many recorded pickups had a usable location and team side on a supported pitch. When a live recording and replay share a game key, the map uses the source with the most located pickups for that game. A measured zero is labeled with its replay coverage. An older recording without pickup evidence shows coverage as unavailable.

Under **Play style → Replay mechanics**, compare air dribbles, backboard double touches, flicks, flip resets, wavedashes, half flips, speed flips, likely whiffs and possible own goals. The companion analyzes full replay frames locally and sends counts for the paired player. Each metric shows how many games provided usable evidence. Whiffs and own goals are estimates, so a deliberate fake or a difficult defensive play can be ambiguous. You can also ask `/norm` about a player's detected mechanics.

## Bot host and database

The bot needs a dedicated PostgreSQL database named `NormPlayerStats`. The supplied Docker Compose project creates a container of that name with its own named volume, `NormPlayerStats_data`, and a loopback-only port. The default is `127.0.0.1:55432`. Initialization creates the `norm_stats` schema and a limited `norm_stats_app` login. Keep the existing guild databases on their current containers and volumes.

For a new installation, generate separate random passwords for `NORM_STATS_ADMIN_PASSWORD` and `NORM_STATS_PASSWORD`. Put them in a private environment file readable by the operator. From the repository root, the startup command is:

```powershell
docker compose --env-file data/rocket-stats/database.env -f companion/database/compose.yaml up -d --wait
```

The init scripts run on first boot with an empty stats volume. For an existing stats database already using profile names, apply the analytics and replay migrations in order before starting the updated Norm. Each script supports repeat runs.

```powershell
Get-Content -Raw companion/database/07-analytics.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/08-field-analytics.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/09-replay-scoreboards.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/10-coaching.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/11-coach-series.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/12-series-gameplay.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/13-anonymous-series.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/14-player-context-days.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/15-player-context-evidence.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/16-replay-teammate-review.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/17-capture-finish-time.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/18-walkthrough.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/19-companion-version.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/20-companion-settings.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/21-walkthrough-learning.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/22-pro-replay-training.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/23-training-sources.sql | docker exec -i NormPlayerStats psql -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
```

Norm counts a finished capture from its confirmed game-end timestamp. Migration 17 keeps previously confirmed finishes. For an older summary with no indexed end time, the upgrade time is the earliest historical snapshot that can confirm its finish.

Norm indexes existing uploads and legacy records in the background and picks up future recordings as they arrive. The source captures stay in place. Container restarts retain the data. Back up `NormPlayerStats` using PostgreSQL's normal backup tools and keep the database credentials private. The bot uses the following settings in its own `.env`. Percent-encode special characters in database URL passwords.

The walkthrough reuses the movement index. After migration, Norm revisits existing archives and legacy rows in batches to recover recorded heights. It builds the requested match on demand and the relay caches the compressed result for up to five minutes.

Migration 21 adds the durable learning index in the player stats database. Norm processes old and new games in small batches and checks for changed recordings and pairing grants. The index stores derived observations by game and linked member without player names or raw position tracks. Removing or replacing a pairing invalidates affected rows. Norm can recompute them from the remaining authorized recordings. Earlier matches may show as pending during backfill. Before migration 21 the host keeps this index in memory and rebuilds it after a restart. The Windows host and analytics web assets both need the walkthrough update.

The second learning revision uses the existing JSON column from migration 21. Starting the updated host triggers a gradual rebuild. Each eligible game receives one pooled movement summary, coarse decision features and follow-up outcomes where supported. A revised game replaces its old index entry in one write. The original recordings stay intact. No new desktop Companion or SQL migration is needed for this revision.

```dotenv
NORM_STATS_DATABASE_URL=postgresql://norm_stats_app:<writer-password>@127.0.0.1:55432/NormPlayerStats
NORM_RELAY_URL=https://stats.example.org
NORM_RELAY_KEY=<shared-random-relay-admin-key>
NORM_COMPANION_DOWNLOAD_URL=https://stats.example.org/companion
```

### Replay Training

Run migrations 22 and 23 on the stats database. Start the updated Windows bot. When at least one enabled Discord server that Norm belongs to has `/setup set rocket_league_stats:True`, Norm creates a **Replay Training** folder beside `Norm.exe`. The desktop Companion and relay need no update. If the last eligible server turns stats off or removes Norm, processing pauses. Files and previously learned examples stay intact.

1. Put completed ZIP or ZIP64 archives, folders or individual `.replay` files directly in **Replay Training**, or list their existing folders in **Replay Training/Sources.txt**. Keep the [high-level dataset](https://github.com/Rolv-Arild/rl-high-level-dataset) together with its per-mode `metadata.json` files. Leave ZIP archives compressed.
2. Norm checks that new files are stable across two scans, roughly 20 seconds apart. A background worker reads one match at a time. The bot console reports progress and totals by source. The original files stay in place. If interrupted, Norm resumes automatically using a local checkpoint under `.norm-internal/training`. It can safely retry an unconfirmed batch.
3. Open a later Match Walkthrough. Comparisons appear only when enough similar examples are available. A cached review can take up to five minutes to refresh.

Keep the existing `.norm-internal/training/progress.sqlite` file when replacing the bot. The first scan after this update revisits earlier rejections and unfinished entries. It reuses compatible checkpoints for unchanged imports and confirmed duplicates from the previous Windows reader. It reads the ZIP indexes again, so a large library can take time to finish this pass.

The console reports accepted recordings without a verified finish, rejection reasons and temporary failures separately. Norm remembers a rejected replay and its reason locally. A changed file, source label, matching metadata, database target, decoder or analysis version can trigger another check. Temporary failures such as unreadable files and reader timeouts retry automatically. Norm records an archive as complete once it has accounted for every member and confirmed all database writes.

Later starts skip finished ZIP contents and unchanged loose replays. Norm checks subfolders independently. Windows file notifications flag in-place changes. A six-hour check catches missed loose-file changes while the bot or drive was offline.

**Using another drive**. Edit the generated `Sources.txt` in a text editor. Each active line should contain the full path of one dedicated training folder. The examples in the file start with `#` so they are inactive. Replace them with your own paths and remove the leading `#` on the lines you want to use.

```text
D:\Rocket League\Training Replays
E:\Datasets\SSL Replays
F:\RLCS Replays
```

Save as UTF-8. Norm checks for edits about every 20 seconds. It reads these folders and their subfolders in place alongside **Replay Training**, without copying or extracting the archives. A disconnected drive is skipped until it returns. Comment out or remove a line to stop scanning that source. Previously imported summaries stay available. Shortcuts, junctions, symbolic links and nested copies of `Sources.txt` are ignored.

Use these folders only for high-level training games. In automatic mode, matching dataset metadata can establish a professional event on an RLCS server or an SSL ranked lobby with all players reporting that rank. A dataset selection score alone cannot establish rank. Missing or ambiguous evidence goes into the broader high-level group. To label a separately verified collection, create a subfolder named `Pro` or `SSL` directly inside **Replay Training** or a listed folder. Files in those subfolders must match the corresponding unranked or ranked game type. Keep mixed ZIPs at the top level.

Norm requires standard Soccar, an advancing match clock, two balanced human teams and at least 30 seconds of usable play. It can recover missing scoreboard information from the players and teams recorded during play. Explicit spectators in tournament broadcasts do not count toward team size. Conflicting identities or teams, bots, split-screen players and unsupported modes still disqualify the recording.

A recording can contribute even if it ends early. Norm analyzes both teams locally and uses only measured stretches of play. Gaps, freezes, restarts and missing players break the sequence. A decision needs an observed consequence. Norm never infers a final result from a cutoff.

Norm sends hashes, timing, format, source, anonymous decision outcomes and pooled movement statistics to `norm_stats.pro_replay_training`. Replay bytes, player identifiers, names and position tracks stay out of the table. A file hash and the shared match ID when available prevent duplicates. The first accepted recording supplies the observations. Another perspective can improve the source label without replacing the observations or counting the game twice. Older recordings without a shared ID should have just one perspective per game.

Imported games never enter a server's replay catalog, match totals, peer comparisons or personal history. Each review uses only games that ended earlier. The coach samples up to 144 games across the eligible history and adds up to 24 recent games per source in the same format. The historical sample rotates by the reviewed month. Keep the original archives for future reanalysis. These summaries cannot reproduce the original match.

Before each batch of up to 32 games, Norm checks database space and allows room for the incoming write. Imports pause near 2 GiB for the training table including indexes, or 14 GiB for `NormPlayerStats`. These checks exclude other databases on the same cluster. If space is low or a database write fails, the bot keeps the last confirmed checkpoint and retries in five minutes. No existing records or source files are deleted.

### Inspect stored player stats

From a configured, enabled server, a **Bot Admin** can run `/rl inspect password:<value>` with the host's existing `PRISMA_STUDIO_PASSWORD`. Norm opens Prisma Studio on the machine running the bot. The database is shared across guilds. The Discord reply is private and contains no player data.

In the `norm_stats` schema, find a player in `members` by `guild_id`, `discord_username`, or `discord_id`. For a linked Steam account, `steam_name` is the last available Steam profile name and `player_id` contains the Steam ID. Names can change. Use the member row's stable `id` to filter `capture_summaries` by `member_id` for the last live scoreboard, sample time, and completion flag. The replay-derived scoreboard and replay start time are in `replay_summaries` under the same member ID. `telemetry_batches` holds record counts and compressed telemetry archives. `records` contains individual entries from older uploads.

For a series, filter `gameplay_series` by guild and the original Active Match post ID (`series_id`). The same keys identify its roster in `gameplay_roster` and its observed games in `gameplay_games`. Use a game’s `game_key` and a player’s roster `slot` to find their counters in `gameplay_player_summaries` or their sampled telemetry in `gameplay_player_frames`.

`player_context_frames` stores measured distances and rotation roles for the linked member by game and observed second. `player_context_evidence` keeps compressed match observations, including available car positions, boost and scoreboard counters, using slots scoped to that recording. In recognized series, `gameplay_anonymous_frames` and `gameplay_anonymous_summaries` use game-local slots for unlinked cars. These slots contribute to team totals and linked-player positioning.

Norm gets Discord usernames from Discord and looks up Steam names using the linked primary Steam ID. The paired companion shows its Discord ID immediately and picks up available names on Norm's next sync. The relay refreshes those names when that companion checks again after 15 minutes. The host can optionally set `STEAM_WEB_API_KEY` to use Valve's player summaries API. Without a key, Norm checks the public Steam Community profile.

## Companion updates

The version appears beside **Norm Companion App**. Hover over it for the exact build. The companion checks for updates shortly after startup and every six hours while running, including in the tray. To check now, click **Check for updates** beside **Setup guide**. **Game capture** shows the result. A verified update waits for Rocket League to close and the companion to finish its work. If the dashboard was hidden, the updated app returns silently to the tray. For automatic updates, launch the app as a regular Windows user and keep the executable in a folder that user can write to.

Players upgrading from a version released before automatic updates need to close the game, choose **Close** from the companion's tray menu, replace the old executable with the current download, and open it once.

The companion’s release version is set in `companion/VERSION`. Each signed build has a separate increasing build number. The first release build creates a publisher key under `data/rocket-stats/companion-signing`. Back up that directory privately. Restoring it on a replacement build machine lets existing installations verify future releases. Distribute the executable and its matching `update.json` from the same build. Changing the executable after the manifest is signed invalidates the update.

Paired Companion installations report their current Companion settings to Norm administrators when Rocket League launches. The latest snapshot replaces the previous one and includes replay autosave verification. The snapshot does not include credentials, file paths, or match data. Unpaired installations do not report settings.

## Set up the Cloudflare Free relay

Building the companion from source on 64-bit Windows requires .NET Framework 4.8, a Rust MSVC toolchain (tested with 1.95), and the Visual Studio C++ build tools with a Windows SDK. Cargo builds the locked replay reader and includes it in the signed executable. Players only install the companion.

1. Sign in to a free Cloudflare account. A public `workers.dev` hostname can serve both the API and the player download. The permanent database stays on the Norm host. [Cloudflare account](https://dash.cloudflare.com/sign-up) · [workers.dev hostnames](https://developers.cloudflare.com/workers/configuration/routing/workers-dev/)
2. On the Windows bot host, from the repository root, install the project's dependencies with `npm ci` on the Node.js version pinned in the root `.node-version` file. Run `npm run cloudflare:setup`. Wrangler opens a browser if it needs authorization. If this account has never published a Worker, register its `workers.dev` subdomain when prompted or under **Workers & Pages** in the dashboard. Use `npm run cloudflare:setup -- --dry-run` for a local bundle check.
3. Setup builds the companion, creates a dedicated D1 queue, applies its schema, and deploys the Worker and download. It checks the public release and authenticated relay before saving `NORM_RELAY_URL`, `NORM_RELAY_KEY`, and `NORM_COMPANION_DOWNLOAD_URL` in the project `.env`. If the new hostname is still waiting for HTTPS activation, run `npm run cloudflare:setup -- --verify-only` to finish verification using the same build. Keep the installation state under `data/rocket-stats/cloudflare` private and backed up. Rerunning setup without arguments publishes an updated release.
4. Run the updated Norm with those three settings and the existing `NORM_STATS_DATABASE_URL` in the environment used by the running bot. In Discord, a Bot Admin enables `/setup set rocket_league_stats:true`. Steam sign-in and self-reported Epic Account IDs work without any Epic developer setup. The manual pairing commands remain available for other accounts and split-screen guests.

On an existing `NormPlayerStats` installation, apply the additive migrations before restarting Norm. They add compressed batches, capture summaries, temporary verification requests, a flag for self-reported accounts, and optional profile names. Fresh installations run them during initialization.

```powershell
Get-Content -Raw companion/database/03-batches.sql | docker exec -i NormPlayerStats psql -X -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/04-verification.sql | docker exec -i NormPlayerStats psql -X -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/05-self-reported.sql | docker exec -i NormPlayerStats psql -X -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
Get-Content -Raw companion/database/06-profile-names.sql | docker exec -i NormPlayerStats psql -X -v ON_ERROR_STOP=1 -U postgres -d NormPlayerStats
```

Thirty continuously active devices produce 8,640 five-minute live uploads in a day when each interval fits in a single batch. Live recordings and replays share a limit of 800 new batches per device and 20,000 across the installation per UTC day. One replay can use several batches. When the relay reaches a daily upload limit, the companion keeps the remaining batches, shows the reset time in your local time zone, and resumes automatically at midnight UTC. It continues checking for confirmation of earlier uploads during the wait.

At 20,000 batches, the relay budgets up to 180,000 D1 row writes for uploads and receipts. Workers Free allows 100,000 D1 row writes per day across the account. If that allowance runs out, D1 queries, including uploads and receipt checks, can fail until midnight UTC. [Cloudflare D1 pricing](https://developers.cloudflare.com/d1/platform/pricing/)

A companion with a backlog can send a batch every eight seconds while space is available. It reserves room for live play and shows how many batches are waiting for Norm to confirm. Norm checks the relay once a minute and drains additional pages when a backlog exists. Monitor **Workers & Pages** for request/CPU metrics and **D1** for actual rows read, rows written, and storage. [Workers limits](https://developers.cloudflare.com/workers/platform/limits/) · [D1 pricing](https://developers.cloudflare.com/d1/platform/pricing/)

### Optional Epic sign-in

Register an Epic Account Services application for Norm in the Epic Developer Portal, link a web client and request the Basic Profile permission. Set the client's redirect URI to the public relay origin followed by `/verify/callback/epic`. Epic requires brand review to open the application to users outside your developer organization. [Epic web authentication](https://dev.epicgames.com/docs/web-api-ref/authentication) · [Epic brand review](https://dev.epicgames.com/docs/epic-online-services/accounts-and-social/eos-epic-account-services/brand-review/brand-review-process)

Save `EPIC_CLIENT_ID` and `EPIC_CLIENT_SECRET` as two dotenv entries in the host's private `data/rocket-stats/cloudflare/epic.env`. If your Epic configuration requires a deployment ID, add `EPIC_DEPLOYMENT_ID`. Rerun `npm run cloudflare:setup` to install them as Cloudflare Worker secrets. Players can also use the self-reported `epic_id` field independently of this configuration.

## Self-hosted Docker relay

Use a separate public host with Docker and a DNS hostname pointing to it. Allow inbound TCP 80 and 443 there. The relay holds a temporary SQLite queue and hashed device credentials. Keep database passwords, the Discord token, and the OpenAI key on the bot host. The relay needs none of them.

1. On Windows, set `NORM_COMPANION_RELAY_ORIGIN` to the public HTTPS origin of this relay and run `npm run package:companion`. Copy `Norm Companion App.exe` and `update.json` from `release/companion` to a release directory on the relay host. Publish both files together on subsequent updates.
2. Place the repository's relay build sources on that host and set `NORM_RELAY_DOMAIN` to its DNS hostname, `NORM_COMPANION_FILE` to the host release directory, and `NORM_RELAY_KEY` to a cryptographically random secret. Existing single-executable mounts still serve manual downloads. For example, `openssl rand -hex 32` generates a suitable relay key. Use the same key in the bot's private configuration.
3. From the repository root run `docker compose -f companion/relay/compose.yaml up -d --build`. Caddy terminates HTTPS, and only the reverse proxy publishes ports. Visit `https://<hostname>/companion` to check the download and the explicit open button.
4. Launch the updated Norm executable with the bot settings above. A Bot Admin can now run `/setup set rocket_league_stats:true`. The next active match embed includes the link. Verify a consenting member's platform ID independently, then use `/rl authorize member:<member> player_id:<full ID>`. The member can then run `/rl pair`. Admin verification is a human check. The companion cannot prove ownership of an Epic account.

Turning the feature off revokes active grants and keeps existing database history. Re-enabling requires fresh authorization and pairing. `/rl revoke member:<member>` removes that member's grant and stored history. Users can use `/rl unlink` even with the feature disabled.

The companion filters telemetry before it reaches disk or the network. The relay authenticates devices and temporarily queues bounded compressed uploads. Norm checks the actual decompressed size and validates the fields on every record, then saves a compressed archive and updates the player's summary in one PostgreSQL transaction. The device keeps its upload until it receives confirmation of that commit. The same batch ID can be retried safely. Unlinking clears the pairing and its queued files. Device tokens are protected with Windows DPAPI. The database and relay operator can read queued stats, and PostgreSQL backups follow the operator's retention schedule.

## Verification

`npm run test:companion` exercises the Windows client, including all five capture rates and offline delivery. `node companion/cloudflare/test.mjs` tests the Worker in local Cloudflare emulation. `node companion/tests/relay-postgres.mjs` starts an isolated PostgreSQL 16 container and tests the Docker relay, the emulated Worker, 30 simultaneous player histories, acknowledgments, retries, and account isolation. It uses a generated database password and test port.

Run `node companion/cloudflare/capacity-test.mjs` to simulate a full day of five-minute uploads from 30 devices locally. After deployment, `node companion/tests/live-relay.mjs --live` sends one synthetic 120 Hz game to the configured Worker, verifies private stats using a disposable PostgreSQL container, and revokes the test device. Add `--epic-id` to exercise the self-reported Epic ID and one-time companion link.
