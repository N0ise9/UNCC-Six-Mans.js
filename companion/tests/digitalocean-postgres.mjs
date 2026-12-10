import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {randomBytes} from 'node:crypto';
import {mkdtemp, rm, writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {rootCertificates} from 'node:tls';
import {setTimeout as wait} from 'node:timers/promises';
import {createStudioBFFClient} from '@prisma/studio-core/data/bff';
import {createPostgresAdapter} from '@prisma/studio-core/data/postgres-core';

const require = createRequire(import.meta.url);
require('tsx/cjs');
const {RocketStats} = require('../../src/runtime/RocketStats.ts');
const {PrismaStudioManager} = require('../../src/runtime/PrismaStudioManager.ts');
const dir = await mkdtemp(path.join(os.tmpdir(), 'norm-stats-tls-'));
const docker = (...args) => execFileSync('docker', args, {encoding: 'utf8'}).trim();
const password = randomBytes(24).toString('hex');
const database = 'NormPlayerStats';
let container, rocket, wrongCa, wrongHost, studio;
try {
  const cert = path.join(dir, 'server certificate.crt');
  const key = path.join(dir, 'server.key');
  execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes',
    '-keyout', key, '-out', cert, '-days', '1', '-subj', '/CN=localhost',
    '-addext', 'subjectAltName=DNS:localhost'], {stdio: 'ignore'});
  const unrelated = path.join(dir, 'unrelated.crt');
  await writeFile(unrelated, rootCertificates[0]);
  container = docker('run', '-d', '--rm', '--label', 'norm.test=verified-stats-tls',
    '-p', '127.0.0.1::5432', '-e', 'POSTGRES_PASSWORD=' + password, '-e', 'POSTGRES_DB=' + database, 'postgres:16');
  assert.match(container, /^[a-f0-9]{64}$/);
  let ready = false;
  for (let i = 0; i < 80 && !ready; i++) {
    try {
      const version = docker('exec', container, 'psql', '-h', '127.0.0.1', '-U', 'postgres', '-d', database, '-Atc', 'SELECT 1');
      ready = version === '1';
    } catch { await wait(250); }
  }
  assert.ok(ready, 'Disposable Postgres started');
  docker('cp', cert, container + ':/tmp/norm-server.crt');
  docker('cp', key, container + ':/tmp/norm-server.key');
  docker('exec', '-u', 'root', container, 'chown', 'postgres:postgres', '/tmp/norm-server.crt', '/tmp/norm-server.key');
  docker('exec', '-u', 'root', container, 'chmod', '600', '/tmp/norm-server.key');
  const sql = (...commands) => docker('exec', container, 'psql', '-v', 'ON_ERROR_STOP=1',
    '-U', 'postgres', '-d', database, ...commands.flatMap(command => ['-c', command]));
  sql("ALTER SYSTEM SET ssl_cert_file='/tmp/norm-server.crt'", "ALTER SYSTEM SET ssl_key_file='/tmp/norm-server.key'",
    "ALTER SYSTEM SET ssl='on'", 'SELECT pg_reload_conf()');

  const port = docker('port', container, '5432/tcp').split(':').at(-1);
  const url = (host, ca) => {
    const result = new URL('postgresql://postgres:' + password + '@' + host + ':' + port + '/' + database);
    result.searchParams.set('sslmode', 'require');
    result.searchParams.set('sslrootcert', ca);
    return result.href;
  };
  const stats = (database) => new RocketStats({}, {database, key: randomBytes(32).toString('hex'), origin: 'http://localhost'});
  delete process.env.NORM_STATS_CA_FILE;
  const verifiedUrl = url('localhost', cert);
  rocket = stats(verifiedUrl);
  assert.ok(rocket.configured, 'Stats runtime created its pool');
  const connection = (await rocket.pool.query('SELECT ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid()')).rows[0];
  assert.equal(connection.ssl, true, 'Stats runtime used TLS');
  wrongCa = stats(url('localhost', unrelated));
  await assert.rejects(wrongCa.pool.query('SELECT 1'), /certificate/i);
  wrongHost = stats(url('127.0.0.1', cert));
  await assert.rejects(wrongHost.pool.query('SELECT 1'), /hostname|altname|cert/i);

  let studioUrl;
  studio = new PrismaStudioManager({packaged: false, browserOpener: async (url) => { studioUrl = url; }});
  process.env.NORM_STATS_DATABASE_URL = verifiedUrl;
  await studio.launchForPlayerStats();
  const adapter = createPostgresAdapter({executor: createStudioBFFClient({url: new URL('/bff', studioUrl).href})});
  const [error, result] = await adapter.raw({
    sql: "SELECT current_setting('transaction_read_only') AS read_only, ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid()"
  }, {abortSignal: AbortSignal.timeout(10000)});
  assert.ifError(error);
  assert.deepEqual(result.rows, [{read_only: 'on', ssl: true}]);
  console.info('Stats pool and Studio connected over TLS; wrong CA and hostname were rejected, and Studio stayed read-only.');
} finally {
  await Promise.allSettled([rocket?.pool?.end(), wrongCa?.pool?.end(), wrongHost?.pool?.end(), studio?.dispose()]);
  if (container && /^[a-f0-9]{64}$/.test(container)) docker('rm', '-f', container);
  await rm(dir, {recursive: true, force: true});
}