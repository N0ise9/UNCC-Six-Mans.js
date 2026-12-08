import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { generateKeyPairSync } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { modulus, signRelease } from '../../scripts/companion-update-release.mjs';

const source = fileURLToPath(new URL('../', import.meta.url));
const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'norm-update-process-'));
try {
  const compiler = ['Framework64', 'Framework'].map(name =>
    path.join(process.env.SystemRoot, 'Microsoft.NET', name, 'v4.0.30319', 'csc.exe')).find(fs.existsSync);
  const {privateKey} = generateKeyPairSync('rsa', {modulusLength: 3072});
  for (const build of [1, 2]) {
    const metadata = path.join(scratch, 'Metadata.cs');
    fs.writeFileSync(metadata, [
      'using System.Reflection;',
      '[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]',
      '[assembly: AssemblyMetadata("NormRelayOrigin", "https://updates.invalid")]',
      `[assembly: AssemblyMetadata("NormUpdateKey", "${modulus(privateKey)}")]`,
      `[assembly: AssemblyMetadata("NormUpdateBuild", "${build}")]`
    ].join('\n'));
    execFileSync(compiler, ['/nologo', '/langversion:5', '/warnaserror+', '/target:exe',
      '/reference:System.Net.Http.dll,System.Web.Extensions.dll', '/main:NormCompanion.UpdateProcessFixture',
      '/out:' + path.join(scratch, build + '.exe'), metadata, path.join(source, 'BrowserLaunch.cs'),
      path.join(source, 'CompanionUpdater.cs'), path.join(source, 'tests', 'UpdateProcessFixture.cs')], {stdio: 'inherit'});
  }
  const previous = fs.readFileSync(path.join(scratch, '1.exe'));
  const next = fs.readFileSync(path.join(scratch, '2.exe'));
  const manifest = signRelease(next, 2, privateKey);
  for (const scenario of ['upgrade', 'rollback', 'cancel']) {
    const folder = path.join(scratch, scenario);
    fs.mkdirSync(folder);
    const app = path.join(folder, 'My Companion (1).exe');
    fs.writeFileSync(app, previous);
    fs.writeFileSync(path.join(folder, 'release.exe'), next);
    fs.writeFileSync(path.join(folder, 'update.json'), JSON.stringify(manifest));
    if (scenario === 'rollback') fs.writeFileSync(path.join(folder, 'simulate-crash'), '');
    execFileSync(app, [scenario === 'cancel' ? '--cancel-update' : '--exercise-update'], {windowsHide: true, stdio: 'ignore', timeout: 30000,
      env: {...process.env, NORM_UPDATE_PROCESS_FIXTURE: folder}});
    const receipt = path.join(folder, 'reopened');
    const deadline = Date.now() + 45000;
    while (((scenario !== 'cancel' && (!fs.existsSync(receipt) || !fs.statSync(receipt).size)) ||
        fs.readdirSync(folder).some(name => name.startsWith('.norm-update-'))) && Date.now() < deadline) await delay(100);
    if (scenario === 'cancel') assert.equal(fs.existsSync(receipt), false);
    else assert.equal(fs.readFileSync(receipt, 'utf8'), (scenario === 'upgrade' ? 2 : 1) + '\n' + app);
    assert.deepEqual(fs.readFileSync(app), scenario === 'upgrade' ? next : previous);
    assert.ok(!fs.readdirSync(folder).some(name => name.startsWith('.norm-update-')));
  }
  console.info('Signed two-release Windows upgrade, same-path tray relaunch, failed-start rollback and cancellation passed.');
} finally {
  fs.rmSync(scratch, {recursive: true, force: true, maxRetries: 15, retryDelay: 100});
}
