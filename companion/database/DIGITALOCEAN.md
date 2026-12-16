# Use DigitalOcean for NormPlayerStats

This changes only the Rocket League stats and telemetry database. Leave `Norm.exe` on Windows, keep the Cloudflare relay settings, and leave the separate Six Mans guild database URLs alone.

## Set up and test

1. Create a **DigitalOcean Managed PostgreSQL Standard Edition** cluster near the PC. Choose a PostgreSQL major version at least as new as the source (the Docker setup uses 16). In Trusted Sources, allow the PC's public IP. Use the direct public hostname and port, not a transaction pooler or private VPC address.
2. Create an empty database with the exact case-sensitive name `"NormPlayerStats"`, e.g. `CREATE DATABASE "NormPlayerStats";` from the admin connection to `defaultdb`. Download the cluster CA from Connection Details and store it on the bot host, not in Git.
3. Create a non-admin login for the bot. Create the `norm_stats_writer` role and grant it to that login before restore. Make a custom-format `pg_dump` of the local database and restore into the empty target as the owner using `pg_restore --no-owner --exit-on-error`. Preserve ACLs so the existing writer grants are restored, and check for other named grantees beforehand. Use a dump client at least as new as the source. For a new setup without historical data, apply the SQL files in the order listed in `compose.yaml`, replacing Docker-only `02-login.sql` with creating a password-protected non-admin login and granting it the writer role.
4. Validate row counts (members, telemetry batches and analytics tables) and writer access on a test restore. Before final cutover, stop writes, take a fresh dump and restore to a clean target. Keep the original database and a verified backup. Don't use the admin connection URL in the bot.

## Upgrade an existing walkthrough database

Back up `NormPlayerStats` and verify the restore before applying `21-walkthrough-learning.sql` as the schema owner. Migration 21 reuses `norm_stats_writer` when present. On managed clusters with direct grants, it recognizes `norm_stats_app` if that login can already insert into `norm_stats.walkthrough_players`. Check the application login's read and write access to `norm_stats.walkthrough_learning` after the upgrade.

For [Replay Training](../README.md#replay-training), apply `22-pro-replay-training.sql` and then `23-training-sources.sql` to `NormPlayerStats` as the schema owner after migration 21. The application role needs `SELECT`, `INSERT` and permission to update only the training source on `norm_stats.pro_replay_training`. The bot checks storage before each batch. Monitor cluster usage separately if other databases share the same plan. Walkthroughs continue without imported examples until migrations are installed.

## Configure the bot

In the runtime `.env` (under `NORM_HOME` if set), edit only these fields:

```dotenv
NORM_STATS_DATABASE_URL=postgresql://norm_stats_app:URL_ENCODED_PASSWORD@YOUR_CLUSTER.db.ondigitalocean.com:25060/NormPlayerStats?sslmode=verify-full
NORM_STATS_CA_FILE=certs/digitalocean-pg-ca.crt
```

Use the actual hostname, port, and URL-encoded credentials. The CA filename can be absolute or relative to the runtime directory. A URL-encoded `sslrootcert` path also works; the separate CA setting takes precedence. Norm verifies the certificate and hostname even when the copied URL says `sslmode=require`. For psql and pg_restore, use libpq's own `PGSSLMODE=verify-full` and `PGSSLROOTCERT` settings.

Run only one bot against the live relay. Test an upload, a fresh analytics snapshot, a walkthrough, and `/rl inspect`. Check refresh latency and ingest backlog under concurrent use. To roll back before any cloud writes, restore the original URL and unset the CA setting. If the cloud database has accepted writes, reconcile them before switching back.

[DigitalOcean connection and certificate instructions](https://docs.digitalocean.com/products/databases/postgresql/how-to/connect/)

For a disposable local TLS smoke test (Docker and OpenSSL required), run `node companion/tests/digitalocean-postgres.mjs`.

## Guild databases and integration tests

You can put each Six Mans guild in a separate database on the same cluster. Give each guild its own non-admin login, grant access only to its database, and remove default PUBLIC connection privileges on these application databases. Keep the bot's existing encrypted per-guild settings. Guild URLs on DigitalOcean also use verified TLS and support local Prisma Studio; they can use NORM_STATS_CA_FILE for the same cluster or their own sslrootcert.

Keep TEST_DATABASE_URL pointed at a dedicated database such as SixMansTesting, with a test-only role that cannot connect to any live database. Set NORM_STATS_CA_FILE in the test shell or include the URL-encoded absolute CA path as sslrootcert in TEST_DATABASE_URL. Run npm test for the unit suite (no database connection is needed) and npm run integration for the PostgreSQL suite. The integration runner deletes fixture tables' rows. To verify a restored test database without changing it, run the suite on a disposable copy. The runner allows up to 30 seconds per test on DigitalOcean to account for network latency.
