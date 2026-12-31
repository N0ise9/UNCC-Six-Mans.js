# NormJS

NormJS is a single-process Discord bot for organizing in-house Six Mans matches across multiple guilds at once.

Its primary job is to keep the whole in-house flow moving: players join a queue, Norm helps turn that queue into matches, match results are recorded, and each guild keeps an internal leaderboard with wins, losses, and MMR.

Each guild is isolated from the others:
- its own PostgreSQL database URL
- its own queue, match, leaderboard, and API status state
- its own tracked Discord messages
- its own OpenAI conversation state

The bot uses one shared Discord client and one shared outbound work scheduler so post-ack message edits, follow-up replies, and status updates stay coordinated across guilds.

## Norm training and LAN play

Start [Autonomous League](practice/README.md) with **Start Norm Practice.cmd**. Norm learns from replays and simulated matches on the training PC. **Play Rocket League with Norm.cmd** starts the separate LAN session. The Discord bot and Companion run independently.

## Norm Companion App

Norm Companion App is an optional Windows tray app that records the selected player's Rocket League stats across games. Players can pair it with a server and post their synced totals in a channel with `/rl stats`. Early departures produce partial recordings. Six Mans results and MMR still come from the manual reporting buttons.

Run `/rl analytics` in a stats-enabled Discord server or choose **Open server analytics** in a paired companion. The dashboard compares players and server benchmarks, charts scoring trends, and uses recorded boost, movement and contact data to suggest what to practice. Players can model changes in shot volume, finishing and boost use over the same amount of play.

Choose **Review matches** on Overview for the selected player, or open **Match walkthrough** for the server. **Find a match** can jump to a date in Eastern time, a player, a format or a results page. Select a linked player under **Coaching for**. Step through decisions with the arrows or choose a marker below the timeline. Each measured review brings together the situation, an adjustment to try, what the player did and a question to check on the replay.

The overhead and 3D maps share a playhead. Select **Top-down** or **3D** to enlarge one view. Choose **Both maps** to return. Select a suggested route to compare it with the recording. A dashed green path shows the projected car, a purple path shows the projected ball and a diamond marks a possible touch. **Play recorded** returns to the original movement.

**Compare with pros** links decisions in that recording to choices in similar situations from at least 12 earlier professional games. **Training** shows the shared library, patterns by format and competition group, and the sample used for your last walkthrough in this session. Only accepted training summaries count. Imported matches stay out of server records.

For a coaching marker, Norm can review up to 15 seconds before the decision and another 15 seconds afterward. A teammate moving up or a defender turning away can change your options. The later steps show what happened next. A goal against you does not prove the decision was wrong. You can also ask `/norm` about the elapsed time shown in the walkthrough.

Syncing a companion with Discord lets that server see your name and coaching in games other members record from then on. A player who has never synced to that server appears anonymously. Older recordings can gain names when the original replay is still available for the companion to read again.

Open **Play style → Spacing and rotation** to see a linked player's teammate spacing, distance to the nearest opponent, and time as the deepest defender across their matches. **Include other cars in match analysis** is on by default and requires both automatic replay saving and automatic import. Unlinked players contribute match context and stay anonymous.

In **Series Gameplay**, one paired player can sync a private Six Mans replay for both teams. Norm checks the series window, team sizes and linked accounts. The tab shows team totals and individual breakdowns for linked players. Fully linked rosters also support live team capture.

In **Teams**, compare hypothetical 2v2, 3v3 and 4v4 lineups for your server or selected players. Each lineup explains its scoring, setup and save coverage using the selected period’s per-player records. **Field map** plots credited touches and uses saved replays to show time in each third and rotation paths. After pairing, the companion uses Rocket League’s **Save Replay** shortcut during live play and imports new replay files. Players can turn either feature off under **More options → Saved replays**.

In a server with Rocket League stats enabled, Epic players can enter their own Epic Account ID in the optional `epic_id` field of `/rl verify`. Norm treats that ID as self-reported. Running the command without the field opens the provider sign-in flow.

Run `npm run cloudflare:setup` on the Windows bot host to build the companion and publish its download and HTTPS relay on your Cloudflare account. The companion checks for signed updates while running and installs them after Rocket League closes. Capture defaults to 120 Hz. Players can also choose 90, 60, 45, or 30 Hz. Paired companions upload compressed batches about every five minutes, and Norm stores them in the dedicated PostgreSQL database. [Norm Companion App setup](companion/README.md)

## What Norm Is

Norm boots once and reads per-guild setup from `.guild-instance-config.json`.

Bot-wide configuration lives in `.env`. Per-guild configuration does not.

In practice, Norm is meant to run a private competitive ecosystem inside each server. Players queue for in-house matches, Norm manages the queue and match flow, and completed matches feed a persistent leaderboard. Wins and losses provide standing and match history, while MMR gives each guild a skill-based ranking signal for its own internal competition.

Guilds can also decide which match tiers Norm is allowed to create, from `1v1` through `12v12`. By default, Norm keeps the familiar `2v2` and `3v3` flow enabled. The highest enabled tier auto-pops when the queue fills, while lower enabled tiers only become available as unanimous exact-size votes. A passed `1v1` vote starts immediately with random blue/orange sides.

Important runtime behavior:
- slash commands are registered per guild on startup
- any old global application commands are pruned on startup
- newly joined guilds get the current command set automatically
- `/norm` is slash-command-only and only works when a `chat_channel` is configured
- one bad guild database URL should not block the rest of the process
- stale queued button/select interactions are ignored when the authoritative state has already changed
- queue timers refresh every minute so displayed wait times stay current

## Requirements / Install

- Node.js `26.14.0` LTS, pinned in `.node-version` for CI and Windows packaging
- npm
- a Discord bot application and token
- an OpenAI API key for `/norm`
- one reachable PostgreSQL database per guild

Docker is recommended for local Postgres hosting, but Norm does not create or manage containers for you.

Install and prepare the repo:

```powershell
npm install
npm run generate
```

Start the bot in source mode:

```powershell
npm start
```

The current `start` script runs `tsx watch src/index.ts`.

## Configuration

Only bot-wide values belong in `.env`.

Example:

```env
token=YOUR_DISCORD_BOT_TOKEN
openai=YOUR_OPENAI_API_KEY
CONFIG_ENCRYPTION_KEY=replace-this-with-a-long-random-secret
NORM_HOME=
ENVIRONMENT=dev
PRISMA_STUDIO_PASSWORD=replace-this-with-a-host-only-password
conversation_budget_usd=50
conversation_token_limit=
```

What these do:
- `token`: Discord bot token
- `openai`: OpenAI API key
- `CONFIG_ENCRYPTION_KEY`: encrypts and decrypts stored per-guild database URLs
- `NORM_HOME`: optional runtime-root override for `.env`, `.guild-instance-config.json`, generated media, and packaged extracted assets
- `ENVIRONMENT`: optional runtime mode; `dev` enables development-only behavior in a few helper paths
- `PRISMA_STUDIO_PASSWORD`: required by `/prisma` and `/rl inspect` in addition to the `Bot Admin` role
- `conversation_budget_usd` sets the estimated spend per OpenAI conversation. The default is $50.
- `conversation_token_limit` optionally sets an earlier raw token ceiling. Existing values now apply to cumulative usage across turns, including output. Leave it blank to use the dollar threshold alone.

Important notes:
- `.env` is bot-wide only
- `.guild-instance-config.json` stores guild config
- Back up its sibling `.guild-instance-config.json.match-messages.json` with it. This file connects active matches to their Discord reporting buttons across restarts.
- each stored guild `databaseUrl` is encrypted at rest with `CONFIG_ENCRYPTION_KEY`
- do not rotate `CONFIG_ENCRYPTION_KEY` casually or old stored guild DB URLs will stop decrypting
- legacy `.env` values like `queue_channel_id`, `leaderboard_channel_id`, `guild_id`, `conversation_id`, and per-guild `DATABASE_URL` are not part of the active runtime anymore
- `DATABASE_URL` is only for one-off Prisma CLI commands such as `npx prisma db push`

## Database Setup

Each guild needs its own PostgreSQL endpoint. That can be:
- one Docker container per guild
- separate databases on one server
- any other reachable Postgres layout

Example Docker command for one guild database:

```powershell
docker run --name norm-guild-a-db `
  -e POSTGRES_USER=Norm `
  -e POSTGRES_PASSWORD=NormTheNiner `
  -e POSTGRES_DB=SixMansGuildA `
  -p 5432:5432 `
  -d postgres:latest
```

Example connection string:

```text
postgresql://Norm:NormTheNiner@localhost:5432/SixMansGuildA
```

Before using that URL in `/setup set`, push the Prisma schema to that database:

```powershell
$env:DATABASE_URL="postgresql://Norm:NormTheNiner@localhost:5432/SixMansGuildA"
npx prisma db push
```

When a guild database is loaded for the first time, Norm auto-creates a default active event if none exists yet. You do not need to seed the `Event` table manually for a fresh guild.

## Guild Setup

After the bot is online in a guild, configure that server with `/setup set`.

Setup commands only work inside a server. Access depends on the subcommand:

- `/setup set`: requires a role named exactly `Bot Admin` (case-sensitive). **Manage Server** or **Administrator** alone does not grant access.
- `/setup show` and `/setup disable`: require **Manage Server** permission (including **Administrator**). The `Bot Admin` role alone does not grant access to these subcommands.

Discord applies command permissions to `/setup` as a whole, so the command picker may show all setup subcommands even when a member cannot run them. Norm checks access for each subcommand when it runs. Existing restrictions under **Server Settings > Integrations** can still prevent access. Restart the bot after updating it so `/setup` is registered again with the current permissions.

Current `/setup set` shape:

```text
/setup set
queue_channel:<text channel>
leaderboard_channel:<text channel>
database_url:<postgres connection string>
[chat_channel:<text channel>]
[api_status_channel:<text channel>]
[conversation_id:<existing OpenAI conversation id>]
[enable_role_ping:true|false]
[enable_1v1:true|false] ... [enable_12v12:true|false]
```

Required fields for first-time setup:
- `queue_channel`
- `leaderboard_channel`
- `database_url`

For later updates, provide only the options you want to change; omitted options keep their stored values.

Updating other settings, such as `chat_channel`, preserves active API status monitoring when `api_status_channel` stays the same. Existing status messages stay in place and regular service checks continue on their current schedule. Changing `api_status_channel` initializes monitoring in the new channel; `/setup disable` stops monitoring for that guild. A failed runtime reload also stops that guild's monitoring until the runtime can load successfully.

The status channel automatically includes gaming, streaming, education, shopping, smart home, and developer services.
The summary shows one row per service. Healthy services show a green check. Other rows show a short label
for an advisory, degraded performance, an outage, maintenance, or an unavailable status check. Incident cards show
the provider's updates and a link to the status page.
Rocket League tracks its own matchmaking, login, and game services on Epic's status page. Xbox and PlayStation show
US service status. League of Legends and VALORANT show North American incidents and maintenance. Entries such as
Bluesky and Cisco Webex use the provider's incident feed.

Optional fields:
- `chat_channel`
- `api_status_channel`
- `conversation_id`
- `enable_role_ping` (disabled by default)
- `enable_1v1` through `enable_12v12`

Match tier defaults and behavior:
- new and legacy guilds default to `2v2, 3v3`
- the highest enabled tier auto-pops with no size vote
- lower enabled tiers only appear as unanimous votes when the queue reaches that exact size
- `1v1` skips captains/random and starts immediately with random sides once both queued players vote for it

Example:

```text
/setup set
queue_channel: #six-mans-queue
leaderboard_channel: #leaderboard
chat_channel: #norm-chat
api_status_channel: #api-status
database_url: postgresql://Norm:NormTheNiner@localhost:5432/SixMansGuildA
conversation_id: conv_1234567890abcdef
enable_4v4: true
enable_5v5: true
```

Other setup commands:
- `/setup show`
- `/setup disable`

`/setup show` displays the stored guild config with secrets masked.

## Optional Queue Role Notifications

Role notifications and `/6mans` are disabled by default for both new and existing guilds. A member with the `Bot Admin` role can enable them with `/setup set enable_role_ping:true`, or disable them with `/setup set enable_role_ping:false`. Omitted options preserve the current setting, and `/setup show` displays it.

Create a server role named exactly `6 Mans` before enabling this feature; Norm does not create the role. The bot needs **Manage Roles**, and the `6 Mans` role must be below the bot's highest role and editable by the bot. To send a notification, the role must be mentionable or the bot must have **Mention Everyone** in the queue channel. The ping explicitly allows only the selected role mention.

When enabled, anyone in the server can run `/6mans` to give themselves the `6 Mans` role. Running it again removes the role. Each response is ephemeral and confirms whether the member will receive queue notifications.

When a player successfully joins an empty queue, Norm sends a separate message mentioning `6 Mans` after adding the player to the queue. Later joins and queue timer refreshes do not send notifications. Each guild can send at most one notification every 15 minutes; leaving and rejoining, restarting the bot, or toggling the setting does not reset the stored cooldown.

The bot schedules deletion of its notification as low-priority work through the shared Discord work scheduler. Cleanup waits behind more urgent work and respects rate-limit pauses and retries. Disabling the setting stops future notifications and disables `/6mans`; cleanup of an already sent notification can still finish.

## Commands

Queue/admin commands:
- `/setup show`
- `/setup set`
- `/setup disable`
- `/kick`
- `/clear`
- `/recover-match match_id:<id>` lets a Bot Admin restore a live match’s reporting buttons in its queue channel. Existing reports carry over. A player from the opposing side confirms the same winner to apply the result. If both sides already reported the same winner, either side can confirm.
- `/6mans` (when role notifications are enabled)
- `/prisma password:<value>`
- `/rl inspect password:<value>` opens the shared `NormPlayerStats` database on the bot host

OpenAI commands:
- `/norm`

Current command behavior:
- commands are registered per guild, not globally
- `/norm` uses a stored conversation per guild for channel chat
- `/norm` supports up to three optional image or file attachments
- In servers with Rocket League stats enabled, ask `/norm` about anyone who syncs to that server. Try “How do Alex and I use boost differently?” and mention Alex as you type. Norm can look up the players’ totals or a summary of recent recorded play when the conversation calls for it. Those summaries and follow-up answers are part of that server’s OpenAI conversation. Use `/rl stats` for your own totals, or select another member with `/rl stats player:@Alex`.
- Ask `/norm` “What should I practice?” or “What could I have done at 0:36 in my last 2v2?” Norm can use Match Walkthrough coaching, earlier patterns in that format and examples from similar high-level plays. It can also review a recorded Six Mans game. Use elapsed walkthrough time for a specific play. The server’s OpenAI conversation receives a short coaching summary. Raw replay files, position tracks and individual training records stay out of the conversation.
- In **Match Walkthrough**, pause on a tracked play to see **What I’d do now**. Choose **Show on maps** to compare estimated ball flight with a possible move. Reads use the play leading up to the selected time, earlier eligible matches and the current positions of both teams. Later events are used to review the outcome. See the [walkthrough controls](companion/README.md) for details.
- To evaluate one saved replay locally with a higher sampling rate, see [offline replay comparison](companion/README.md#offline-replay-comparison).
- To follow new captures and evaluate patterns across games on the bot PC, see [studying successive matches](companion/README.md#studying-successive-matches-on-one-windows-pc).
- `/norm` is an optional feature and only works when a `chat_channel` is configured
- `/norm` uses `gpt-6.2-astra` through the Responses API for text, attachment analysis, and web search
- image generation and editing use `gpt-image-2.6-sunburst` through the Responses image generation tool
- generated images are saved under `data/generated-media`
- `/prisma` is not `chat_channel`-gated

**Conversation budgets**

Norm records usage by OpenAI conversation ID after each response, including requests that use tools.
Saved totals survive restarts. For pre-existing conversations, metering starts with the first request made by this build.
Norm requests the standard processing tier. Its estimate covers model input, cached input, cache writes, output,
image generation, and billable web searches. When image usage is missing, Norm estimates output from size and quality.
For example, 3.125 million short-context Astra tokens split 75% uncached input and
25% output cost about $50 before tools. [OpenAI pricing](https://developers.openai.com/api/docs/pricing)

The response that crosses the limit is delivered normally and can take the estimate over the threshold.
Norm tells the channel that it started a fresh conversation, and the new conversation receives its own budget.
If OpenAI omits enough usage data to prevent an estimate, Norm also starts fresh.
Norm can only account for responses it receives. If a connection drops after OpenAI accepts a prompt, the
provider's bill may include a charge Norm never sees. Norm leaves that prompt for the user to retry.

Text requests use Astra's default reasoning effort. The image tool returns PNG with automatic size and quality
and uses `moderation: "low"`. [Astra model documentation](https://developers.openai.com/api/docs/models/gpt-6.2-astra)
and [image generation guide](https://developers.openai.com/api/docs/guides/tools-image-generation).

`/prisma` and `/rl inspect` behavior:
- requires the `Bot Admin` role
- requires `PRISMA_STUDIO_PASSWORD` from the host `.env`
- launches Prisma Studio on the machine running Norm
- does not open anything on the Discord user's machine
- reuses one managed Studio process at a time
- applies a 60-second global cooldown after a successful launch
- locks globally for 15 minutes after 3 failed password attempts within 10 minutes
- uses Discord's normal TLS transport, but it is not end-to-end encrypted from the user directly to Norm because Discord processes slash command options

For hosted Rocket League stats on Windows, see [DigitalOcean PostgreSQL setup](companion/database/DIGITALOCEAN.md).

Use `/prisma` for the invoking guild's Six Mans database. Use `/rl inspect` to browse Rocket League records across the host's guilds. It opens the `norm_stats` schema in the host's browser and sends a private confirmation in Discord. The inspector uses the existing `NORM_STATS_DATABASE_URL` and starts its database sessions with read-only transactions by default.

## Windows EXE / Packaging

Norm can be packaged into a Windows single-EXE distribution using Node SEA.

Bump the Norm JS version for each release. Use a minor or patch increment within `3.x.x` until the project owner explicitly approves a move to `4.x.x`. Run `npm version minor --no-git-tag-version` or `npm version patch --no-git-tag-version` to update the package and lockfile together. The Windows executable and runtime use the package version. The companion has its own release number in `companion/VERSION`.

Build it with:

```powershell
npm run package:windows
```

That produces `release/windows-portable` with:
- `Norm.exe`
- `.env.sample`
- `README.md`
- The companion guide in `companion/README.md` and stats database migrations 18 through 23 in `companion/database`, including walkthrough learning and replay training

The packaged build does not require the source repo beside it.

Packaged runtime behavior:
- `Norm.exe` can be run directly on first launch
- if companion files are missing, it auto-creates `.env.sample`, `README.md`, and `.env`
- each release ships and embeds the project's `.env.sample`, including the four optional Rocket League sync settings
- on an EXE-only upgrade, Norm adds any missing settings and their instructions to the local `.env.sample`. It preserves existing sample entries and comments
- enter your credentials in `.env`. Norm creates this file from the release template on first launch and preserves it on upgrades
- runtime files live beside the EXE by default unless `NORM_HOME` is set
- `.guild-instance-config.json` is written beside the EXE by default
- generated media is written under `data/generated-media`
- embedded Prisma Studio assets are extracted on demand under `.norm-internal/sea-assets/<version>/`

Use `Norm.exe` as the only supported launcher. The EXE uses the Norm icon and keeps its console window open on interactive Windows startup/runtime failures so you can read the error. If Explorer keeps showing an old Node.js icon after replacing an existing local package, refresh Explorer or rebuild into a fresh folder because Windows can cache EXE icons by path. If Norm is launched under Windows Terminal, the taskbar may show the Terminal icon because Terminal owns the visible console window.

Packaging notes:
- build the EXE on Windows with the same Node version you want to ship
- `npm run package:windows` is the supported packaging path
- GitHub Actions keeps normal lint/build/test checks on push and PR
- the Windows package artifact is produced from the build workflow through manual `workflow_dispatch`

## Tests / CI

Useful local commands:

```powershell
npm run lint
npm run build
npm run generate
npm run test
```

Integration tests use `TEST_DATABASE_URL`. The value can come from:
- a shell environment variable
- or a local `.env.test.local` file

Recommended local setup:

```powershell
Copy-Item .env.test.sample .env.test.local
```

Default sample file:

```env
TEST_DATABASE_URL=postgresql://Norm:NormTheNiner@localhost:5432/SixMansTesting
```

If your local test database uses a different name or host, change only `TEST_DATABASE_URL` in `.env.test.local`.

Push the Prisma schema to the integration database:

```powershell
npm run integration:db:push
```

Then run the integration suite:

```powershell
npm run integration
```

Current test contract:
- unit tests do not load the runtime `.env`
- unit tests are offline by default and must mock `fetch` explicitly
- integration tests use `TEST_DATABASE_URL` from the shell first, then `.env.test.local`
- integration tests reset the database they point at, so `TEST_DATABASE_URL` must be a dedicated test database and must not match any live guild/runtime database
- `npm run integration` and `npm run integration:db:push` fail fast if `TEST_DATABASE_URL` is missing or unsafe

GitHub Actions behavior:
- lint, build, unit tests, and integration tests run on branch pushes and pull requests
- GitHub integration tests use the workflow's own Postgres service container
- GitHub does not connect to your host machine Docker or Postgres setup
- the Windows portable package workflow is manual-only

## Troubleshooting

When Norm saves new Rocket League telemetry, the console and packaged log show a `Data Sync` entry for each
affected server with an Eastern timestamp (EST or EDT). Each person appears on one line with their Discord ID and
their username when available. Steam players also show their linked Steam ID and last available Steam profile name. Batched
uploads also show the number of batches and the total compressed bytes received. Empty polls and repeated
deliveries produce no sync entry.

Recurring failures to edit Discord messages, publish status updates, or reach a guild database have Eastern timestamps.
Norm logs each distinct cause once per operation and guild in a five-minute window. A successful attempt logs
the failure count and elapsed time. For example, `ENOTFOUND` means the
host could not resolve a name, while `UND_ERR_CONNECT_TIMEOUT` means it could not establish a connection in time.

Queue and match message edits retry after two seconds, doubling the delay up to one minute. Pending edits use the
latest state. A failed API status publication retries for the affected guild after two minutes, even when the monitored
services have no updates. A queue join can therefore reach the database before the roster displayed in Discord updates.

If a guild fails to initialize:
- verify the `database_url` from `/setup set`
- verify the Postgres endpoint is reachable from the machine running Norm
- verify the Prisma schema has been pushed to that database
- verify the configured Discord channels still exist
- verify `CONFIG_ENCRYPTION_KEY` has not changed since the guild config was saved

If `/norm` refuses to run:
- make sure the guild has a `chat_channel` configured if you want to use OpenAI features
- make sure you are running the command in the configured `chat_channel`
- rerun `/setup set` if the stored `chat_channel` is missing or points to the wrong channel

When an OpenAI file download fails because a Discord attachment expired, `/norm` checks the file links and retries.
A successful recovery logs how many current attachments were skipped and how many stored messages were removed.
Attach a fresh copy if the bot needs that file to answer.

If `/prisma` fails:
- make sure the guild has already been configured with `/setup set`
- make sure the user running `/prisma` has the `Bot Admin` role
- make sure `PRISMA_STUDIO_PASSWORD` is set in the host `.env`
- check the bot console for Prisma Studio startup errors

If the packaged EXE starts and exits immediately:
- open the generated `.env`
- fill in the required bot-wide values like `token`, `openai`, and `CONFIG_ENCRYPTION_KEY`
- run `Norm.exe` again
