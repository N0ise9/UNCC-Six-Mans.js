FROM node:24.23.0-alpine
WORKDIR /app
COPY src/services/companionProtocol.ts src/services/companionSettings.ts ./src/services/
COPY companion/relay/server.mjs ./companion/relay/
COPY companion/relay/batches.mjs companion/relay/batch-formats.mjs companion/relay/analytics.mjs ./companion/relay/
COPY companion/relay/device-pairing.sql ./companion/relay/
COPY companion/cloudflare/analytics.mjs companion/cloudflare/series-scopes.mjs companion/cloudflare/relay-http.mjs ./companion/cloudflare/
COPY companion/cloudflare/device-profile.mjs companion/cloudflare/companion-settings.mjs ./companion/cloudflare/
COPY companion/cloudflare/walkthrough.mjs ./companion/cloudflare/
COPY companion/cloudflare/migrations/0004_analytics.sql companion/cloudflare/migrations/0009_series_scopes.sql companion/cloudflare/migrations/0010_anonymous_series.sql companion/cloudflare/migrations/0011_analytics_refresh.sql ./companion/cloudflare/migrations/
COPY companion/cloudflare/migrations/0012_device_profiles.sql ./companion/cloudflare/migrations/
COPY companion/cloudflare/migrations/0013_walkthrough.sql ./companion/cloudflare/migrations/
COPY companion/cloudflare/migrations/0015_companion_versions.sql companion/cloudflare/migrations/0016_companion_settings.sql ./companion/cloudflare/migrations/
COPY companion/cloudflare/public ./companion/cloudflare/public
RUN mkdir /queue && chown node:node /queue
USER node
ENV NORM_RELAY_BIND=0.0.0.0 NORM_RELAY_DB=/queue/relay.sqlite
CMD ["node", "companion/relay/server.mjs"]
