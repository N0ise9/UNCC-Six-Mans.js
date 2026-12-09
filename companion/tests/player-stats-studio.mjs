import assert from 'node:assert/strict';
import { createStudioBFFClient } from '@prisma/studio-core/data/bff';
import { createPostgresAdapter } from '@prisma/studio-core/data/postgres-core';

// The caller supplies only the writer URL for its disposable database and the member it just enrolled.
export async function testPlayerStatsStudio(StudioManager, database, discordId, discordUsername) {
  const previous = process.env.NORM_STATS_DATABASE_URL;
  let opened;
  const studio = new StudioManager({packaged: false, browserOpener: async url => { opened = new URL(url); }});
  process.env.NORM_STATS_DATABASE_URL = database;
  try {
    await studio.launchForPlayerStats();
    assert.equal(opened.hostname, '127.0.0.1');
    const selection = new URLSearchParams(opened.hash.slice(1));
    assert.equal(selection.get('schema'), 'norm_stats');
    assert.equal(selection.get('table'), 'members');
    const adapter = createPostgresAdapter({executor: createStudioBFFClient({url: new URL('/bff', opened).href})});
    const [introspectionError, data] = await adapter.introspect({});
    assert.ifError(introspectionError);
    const tables = data.schemas.norm_stats.tables;
    for (const name of ['members', 'capture_summaries', 'telemetry_batches', 'records', 'revocations', 'verifications']) {
      assert.ok(tables[name], 'Studio introspected ' + name);
    }
    const options = {abortSignal: AbortSignal.timeout(10000)};
    const grid = {pageIndex: 0, pageSize: 25, sortOrder: [], table: tables.members};
    const [readError, page] = await adapter.query(grid, options);
    assert.ifError(readError);
    const member = page.rows.find(row => row.discord_id === discordId);
    assert.ok(member, 'The members grid displays the synced Discord account');
    assert.equal(member.discord_username, discordUsername, 'The members grid displays the username alongside its Discord ID');
    const [modeError, mode] = await adapter.raw({sql: 'SHOW transaction_read_only'}, options);
    assert.ifError(modeError);
    assert.equal(mode.rows[0].transaction_read_only, 'on');
    const [editError] = await adapter.update({row: member, changes: {self_reported: !member.self_reported}, table: tables.members}, {});
    assert.ok(editError, 'Studio must reject edits in the stats viewer');
    const [reloadError, reloaded] = await adapter.query(grid, options);
    assert.ifError(reloadError);
    assert.equal(reloaded.rows.find(row => row.id === member.id)?.self_reported, member.self_reported);
    console.info('Player stats Studio introspected the stats tables, displayed the paired member, and blocked a grid edit.');
  } finally {
    if (previous === undefined) delete process.env.NORM_STATS_DATABASE_URL;
    else process.env.NORM_STATS_DATABASE_URL = previous;
    await studio.dispose();
  }
}
