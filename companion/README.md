# Norm Companion App

Norm Companion App runs on Windows with .NET Framework 4.8. It listens to Rocket League on the player's PC. Norm can receive private copies through an HTTPS relay. The bot host initiates the connection to the relay, so remote players never need a port on the bot machine. Official Six Mans results, tournament progress, and MMR use the existing manual buttons.

## For players

1. Choose **Open or download Norm Companion App** on an active match in an enabled Discord server. Download `Norm Companion App.exe`, keep it in a stable folder, and run it. On subsequent visits, **Open Norm Companion App** works if you checked **Allow browser links to open this app**. Your browser may ask for confirmation.
2. Let the app enable the game's local exporter, then launch or restart Rocket League. If it cannot find your installation, use **Choose Rocket League config**. It prefers `TAStatsAPI.ini` and otherwise uses `DefaultStatsAPI.ini` in the installation's `TAGame\Config` directory. It keeps a backup before modifying a file. Running the companion requires ordinary Windows user permissions and write access to the chosen settings file.
3. During a game, select **yourself** from the live roster once. The game supplies platform IDs for the roster. The companion remembers your selection, and records whenever it sees that player, including games outside Six Mans. Other players' names and IDs appear only in the local picker. The capture contains the selected player's available scoreboard numbers, supported events and car metrics, plus anonymous game context such as time and team scores. The game controls which fields are available. [Rocket League Stats API](https://www.rocketleague.com/developer/stats-api)
4. To sync, ask a Bot Admin to verify your full platform ID, including the split-screen suffix. Run `/rl pair`, then paste the private pairing string into **Pair with Norm**. It expires after ten minutes and works once for that approved player. Sync begins with the next new recording. Captures from before pairing stay local.
5. Use `/rl stats` for your own private totals. In the configured chat channel, `/norm private_stats:true` sends your question and your own aggregate to OpenAI and replies privately. Closing or minimizing the app window keeps recording. Right-click the Norm tray icon and choose **Close** to stop it.

**Disconnect** stops future uploads and clears pending uploads on the device. Use `/rl unlink` to revoke the server grant and delete the stored stats for that member in that guild. Local captures stay in the folder opened by **Open capture folder** until the player removes them. Switching players clears the previous device pairing. One companion can be paired with one guild at a time.

Leaving before the game ends saves a partial recording. Totals use the latest observed scoreboard per game, so an early exit may miss later events. When the exporter provides a match ID, an installation-specific, player-specific key joins recordings across reconnects. When the game omits that ID, each recording counts separately. Client-provided stats are suitable for personal history. The feed and the selected identity are not signed by Epic.

## Bot host and database

The bot needs a dedicated PostgreSQL database named `NormPlayerStats`. The supplied Docker Compose project creates a container of that name with its own named volume, `NormPlayerStats_data`, and a loopback-only port. The default is `127.0.0.1:55432`. Initialization creates the `norm_stats` schema and a limited `norm_stats_app` login. Keep the existing guild databases on their current containers and volumes.

For a new installation, generate separate random passwords for `NORM_STATS_ADMIN_PASSWORD` and `NORM_STATS_PASSWORD`. Put them in a private environment file readable by the operator. From the repository root, the startup command is:

```powershell
docker compose --env-file data/rocket-stats/database.env -f companion/database/compose.yaml up -d --wait
```

The init scripts run on first boot with an empty stats volume. Container restarts retain the data. Back up `NormPlayerStats` using PostgreSQL's normal backup tools and keep the database credentials private. The bot uses the following settings in its own `.env`. Percent-encode special characters in database URL passwords.

```dotenv
NORM_STATS_DATABASE_URL=postgresql://norm_stats_app:<writer-password>@127.0.0.1:55432/NormPlayerStats
NORM_RELAY_URL=https://stats.example.org
NORM_RELAY_KEY=<shared-random-relay-admin-key>
NORM_COMPANION_DOWNLOAD_URL=https://stats.example.org/companion
```

## Public relay

Use a separate public host with Docker and a DNS hostname pointing to it. Allow inbound TCP 80 and 443 there. The relay holds a temporary SQLite queue and hashed device credentials. Keep database passwords, the Discord token, and the OpenAI key on the bot host. The relay needs none of them.

1. On Windows, run `npm run package:companion` in this project. Copy `release/companion/Norm Companion App.exe` to the relay host. The build produces an unsigned executable by default. Apply your Authenticode signature before distributing it if you have a signing certificate.
2. Place the repository's relay build sources on that host and set `NORM_RELAY_DOMAIN` to its DNS hostname, `NORM_COMPANION_FILE` to the host file containing the release executable, and `NORM_RELAY_KEY` to a cryptographically random secret. For example, `openssl rand -hex 32` generates a suitable key. Use the same key in the bot's private configuration.
3. From the repository root run `docker compose -f companion/relay/compose.yaml up -d --build`. Caddy terminates HTTPS, and only the reverse proxy publishes ports. Visit `https://<hostname>/companion` to check the download and the explicit open button.
4. Launch the updated Norm executable with the bot settings above. A Bot Admin can now run `/setup set rocket_league_stats:true`. The next active match embed includes the link. Verify a consenting member's platform ID independently, then use `/rl authorize member:<member> player_id:<full ID>`. The member can then run `/rl pair`. Admin verification is a human check. The companion cannot prove ownership of an Epic account.

Turning the feature off revokes active grants and keeps existing database history. Re-enabling requires fresh authorization and pairing. `/rl revoke member:<member>` removes that member's grant and stored history. Users can use `/rl unlink` even with the feature disabled.

Both sides validate the permitted telemetry fields. Device tokens are held under Windows DPAPI for the current Windows user. The client retries temporary network failures. Both queues expire entries after seven days and have capacity limits. Stats already committed to PostgreSQL survive a relay restart and repeated uploads with the same capture and sequence are idempotent. The device retains its local recordings separately. The database and relay operator can read accepted stats, and PostgreSQL backups follow the operator's retention schedule.

## Verification

`npm run test:companion` exercises the Windows client. `node companion/tests/relay-postgres.mjs` starts and removes its own isolated PostgreSQL 16 container and checks private pairing, upload validation, reconnects, duplicate uploads, revocation, and account isolation. These tests require Windows and Docker respectively. The end-to-end test uses a generated database password and test port and never uses the bot's configured database.
