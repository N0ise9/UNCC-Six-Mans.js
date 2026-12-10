import assert from "node:assert/strict";
import { generateKeyPairSync, randomBytes, randomUUID } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { Miniflare, convertV4MiniflareOptions } from "miniflare";
import { setup } from "../../scripts/setup-cloudflare.mjs";
import { exeName, loadReleaseSigner, manifestName, modulus, publicKeyName, signRelease, verifyRelease } from "../../scripts/companion-update-release.mjs";

test("setup resumes a first deploy, verifies the binary, and preserves independent bot credentials", async () => {
  const project = fileURLToPath(new URL("../..", import.meta.url));
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "norm-install-test-"));
  const exe = Buffer.from("fixture-windows-release");
  const { privateKey } = generateKeyPairSync("rsa", { modulusLength: 3072 });
  const keyText = modulus(privateKey);
  const manifest = signRelease(exe, 101, privateKey);
  const manifestFile = path.join(root, "release/companion", manifestName);
  let wrongManifest = false;
  const id = process.env.CLOUDFLARE_ACCOUNT_ID || randomBytes(16).toString("hex");
  let logged = false, wrongDownload = true, signedIn = 0, created = 0, updated = 0, key, tag, origin, db, databaseName;
  let wronglyTagged = false;
  let epicConfigured = false;
  const before = "# keep this file\r\nexport token='a test discord token'\r\nopenai='test key'\r\nNORM_RELAY_KEY=\r\n";
  const env = path.join(root, ".env");
  const cli = (where, dir, args, opts) => {
    assert.equal(where, root);
    const cfg = JSON.parse(fs.readFileSync(path.join(dir, "wrangler.json")));
    const result = (v = {}, ok = true) => ({ ok, stdout: JSON.stringify(v), stderr: "" });
    if (args.includes("--dry-run")) {
      assert.ok(cfg.assets.run_worker_first.includes("/v7/*"));
      assert.ok(cfg.assets.run_worker_first.includes("/v8/*"));
      assert.ok(cfg.assets.run_worker_first.includes("/v9/*"));
      assert.ok(cfg.assets.run_worker_first.includes("/v10/*"));
      assert.ok(cfg.assets.run_worker_first.includes("/v11/*"));
      assert.deepEqual(fs.readdirSync(cfg.assets.directory).sort(), ["_headers", "_redirects", "companion.html", "analytics.html", "companion-assets", "download"].sort());
      assert.deepEqual(fs.readdirSync(path.join(cfg.assets.directory, "download")).sort(), [exeName, manifestName].sort());
      assert.deepEqual(JSON.parse(fs.readFileSync(path.join(cfg.assets.directory, "download", manifestName))), manifest);
      assert.equal(fs.readFileSync(path.join(cfg.assets.directory, "download/Norm Companion App.exe")).compare(exe), 0);
      return result();
    }
    if (args[0] === "whoami") return result({ loggedIn: logged, accounts: [{ id, name: "Test account" }] }, logged);
    if (args[0] === "login") { assert.equal(opts.interactive, true); signedIn++; logged = true; return result(); }
    assert.equal(opts.selected, id);
    assert.equal(cfg.account_id, id);
    if (args[0] === "d1") {
      if (args[1] === "create") { assert.equal(db, undefined); created++; databaseName = args[2]; db = randomUUID(); }
      if (args[1] === "list") return result(db ? [{name: databaseName, uuid: db}] : []);
      if (args[1] === "migrations") assert.equal(cfg.d1_databases[0].database_id, db);
      return result();
    }
    if (args[0] === "versions") return tag ? result([{ annotations: { "workers/tag": wronglyTagged ? "foreign" : tag } }]) :
      { ok: false, stdout: "", stderr: "Worker not found [code: 10007]" };
    assert.equal(args[0], "deploy");
    const secrets = JSON.parse(fs.readFileSync(args[args.indexOf("--secrets-file") + 1]));
    assert.deepEqual(Object.keys(secrets).sort(), (epicConfigured ? ["NORM_RELAY_KEY", "EPIC_CLIENT_ID", "EPIC_CLIENT_SECRET"] : ["NORM_RELAY_KEY"]).sort());
    if (epicConfigured) assert.equal(secrets.EPIC_CLIENT_SECRET, "synthetic-epic-test-secret");
    if (key) assert.equal(secrets.NORM_RELAY_KEY, key);
    key = secrets.NORM_RELAY_KEY;
    tag = args[args.indexOf("--tag") + 1];
    assert.match(key, /^[A-Za-z0-9_-]{43}$/);
    origin = "https://" + cfg.name + ".fixture.workers.dev";
    fs.writeFileSync(opts.report, JSON.stringify({type: "deploy", worker_name: cfg.name, targets: [new URL(origin).hostname]}));
    updated++;
    return result();
  };
  const fetchImpl = async (input, opts) => {
    assert.equal(new URL(input).origin, origin);
    assert.equal(opts.redirect, "error");
    assert.equal(opts.headers["User-Agent"], "NormRelaySetup/1.0 (Norm Companion App deployment verification)");
    if (input.endsWith("/health")) {
      assert.equal(opts.headers.Authorization, "Bearer " + key);
      return Response.json({protocol: 2});
    }
    assert.deepEqual(Object.keys(opts.headers), ["User-Agent"]);
    if (input.endsWith("/companion")) return new Response("<title>Norm Companion App</title>");
    if (input.endsWith("/download/" + manifestName)) return new Response(wrongManifest ? "{}" : JSON.stringify(manifest));
    assert.ok(input.endsWith("/download/Norm%20Companion%20App.exe"));
    return new Response(wrongDownload ? Buffer.from("incorrect binary") : exe);
  };
  const options = { root, cli, fetchImpl, build: false, wait: async () => {} };
  const verifyOnly = { ...options, verifyOnly: true, build: true, cli: () => assert.fail("Verification ran Wrangler") };
  const stateFile = path.join(root, "data/rocket-stats/cloudflare/installation.json");
  try {
    fs.cpSync(path.join(project, "companion/cloudflare"), path.join(root, "companion/cloudflare"), {recursive: true,
      filter: name => !name.split(path.sep).includes(".wrangler")});
    fs.mkdirSync(path.join(root, "release/companion"), {recursive: true});
    fs.writeFileSync(path.join(root, "release/companion/Norm Companion App.exe"), exe);
    fs.writeFileSync(manifestFile, JSON.stringify(manifest));
    fs.writeFileSync(path.join(root, "release/companion", publicKeyName), keyText);
    fs.writeFileSync(env, before);
    await setup({...options, dryRun: true});
    assert.equal(logged, false);
    assert.equal(fs.existsSync(path.join(root, "data")), false);
    await assert.rejects(setup(verifyOnly), /No saved deployment/);
    const builtFor = [];
    const operatorBuild = process.platform === "win32";
    await assert.rejects(setup({...options, build: operatorBuild, buildRelease: (_root, pin) => builtFor.push(pin)}), /could not be verified/);
    if (operatorBuild) assert.deepEqual(builtFor, [undefined, origin]);
    assert.equal(fs.readFileSync(env, "utf8"), before);
    await assert.rejects(setup(verifyOnly), /could not be verified/);
    assert.equal(fs.readFileSync(env, "utf8"), before);
    const saved = fs.readFileSync(stateFile, "utf8");
    const altered = JSON.parse(saved);
    assert.equal(altered.updateKey, keyText);
    assert.equal(altered.updateBuild, manifest.build);
    assert.equal(altered.updateDigest, manifest.sha256);
    altered.origin = "https://norm-relay-foreign.fixture.workers.dev";
    fs.writeFileSync(stateFile, JSON.stringify(altered));
    let fetches = 0;
    await assert.rejects(setup({...verifyOnly, fetchImpl: () => { fetches++; throw Error(); }}), /address/);
    assert.equal(fetches, 0);
    fs.writeFileSync(stateFile, saved);
    wrongDownload = false;
    wrongManifest = true;
    await assert.rejects(setup(verifyOnly), /could not be verified/);
    assert.equal(fs.readFileSync(env, "utf8"), before);
    wrongManifest = false;
    await setup(verifyOnly);
    const after = fs.readFileSync(env, "utf8");
    assert.ok(after.startsWith(before.slice(0, -2) + key + "\r\n"));
    assert.ok(after.includes("NORM_RELAY_URL=" + origin + "\r\n") && after.includes("NORM_COMPANION_DOWNLOAD_URL=" + origin + "/companion\r\n"));
    fs.writeFileSync(path.join(path.dirname(stateFile), "epic.env"), "EPIC_CLIENT_ID=test-client\nEPIC_CLIENT_SECRET=synthetic-epic-test-secret\nunrelated=omit");
    epicConfigured = true;
    await setup(options);
    assert.equal(fs.readFileSync(env, "utf8"), after);
    const expectedDeploys = operatorBuild ? 3 : 2;
    assert.equal(signedIn, 1); assert.equal(created, 1); assert.equal(updated, expectedDeploys);
    wronglyTagged = true;
    await assert.rejects(setup(options), /already exists/);
    assert.equal(updated, expectedDeploys);
    fs.writeFileSync(manifestFile, JSON.stringify(signRelease(exe, 100, privateKey)));
    await assert.rejects(setup(options), /older or conflicting/);
    fs.writeFileSync(manifestFile, JSON.stringify(manifest));
    fs.appendFileSync(env, "NORM_RELAY_URL=https://unrelated.example\r\n");
    await assert.rejects(setup(options), /another relay/);
    await assert.rejects(setup(verifyOnly), /another relay/);
    assert.equal(updated, expectedDeploys);
  } finally { fs.rmSync(root, {recursive: true, force: true}); }
});

test("update signing retains the publisher and authenticates the build, size, and exact executable", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "norm-signing-test-"));
  try {
    const { privateKey, publicModulus } = loadReleaseSigner(root, {});
    const state = { updateKey: publicModulus };
    assert.equal(loadReleaseSigner(root, state).publicModulus, publicModulus);
    const bytes = Buffer.from("signed release fixture");
    const manifest = signRelease(bytes, 11, privateKey);
    verifyRelease(bytes, manifest, publicModulus);
    assert.throws(() => verifyRelease(bytes, { ...manifest, build: 12 }, publicModulus), /do not match/);
    assert.throws(() => verifyRelease(Buffer.from("tampered release fixture"), manifest, publicModulus), /do not match/);
    assert.throws(() => verifyRelease(bytes, { ...manifest, size: 0 }, publicModulus), /Invalid/);
    assert.throws(() => verifyRelease(bytes, manifest, publicModulus, { updateKey: "different" }), /pinned key/);
    assert.throws(() => verifyRelease(bytes, manifest, publicModulus, { ...state, updateBuild: 11, updateDigest: "different" }), /conflicting/);
    fs.unlinkSync(path.join(root, "data/rocket-stats/companion-signing/publisher.pem"));
    assert.throws(() => loadReleaseSigner(root, state), /Restore the original/);
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});

test("Cloudflare serves update checks as revalidated JSON and the executable as an attachment", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "norm-static-test-"));
  const download = path.join(dir, "download");
  fs.mkdirSync(download);
  fs.writeFileSync(path.join(download, exeName), "fixture executable");
  fs.writeFileSync(path.join(download, manifestName), "{}");
  fs.writeFileSync(path.join(dir, "analytics.html"), "<title>Analytics</title>");
  fs.writeFileSync(path.join(dir, "companion.html"), "<title>Companion</title>");
  fs.copyFileSync(new URL("../cloudflare/public/_headers", import.meta.url), path.join(dir, "_headers"));
  const mf = new Miniflare(convertV4MiniflareOptions({ host: "127.0.0.1", port: 0, workers: [{
    name: "test-download", modules: true, compatibilityDate: "2026-01-01", assets: { directory: dir },
    script: 'export default {fetch() { return new Response("Unexpected Worker invocation", {status: 500}); }}'
  }] }));
  try {
    const url = "https://fixture.test/download/";
    const manifest = await mf.dispatchFetch(url + manifestName);
    assert.equal(manifest.status, 200);
    assert.match(manifest.headers.get("content-type"), /^application\/json/);
    assert.match(manifest.headers.get("cache-control"), /no-cache/);
    assert.equal(manifest.headers.get("content-disposition"), null);
    const binary = await mf.dispatchFetch(url + encodeURIComponent(exeName));
    assert.equal(binary.status, 200);
    assert.equal(binary.headers.get("content-type"), "application/octet-stream");
    assert.equal(binary.headers.get("content-disposition"), 'attachment; filename="Norm Companion App.exe"');
    const page = await mf.dispatchFetch("https://fixture.test/analytics");
    assert.equal(page.status, 200);
    const csp = page.headers.get("content-security-policy");
    assert.match(csp, /script-src 'self'/);
    assert.match(csp, /connect-src 'self'/);
    assert.equal(csp.split("default-src").length, 2);
    assert.equal(page.headers.get("referrer-policy"), "no-referrer");
    const guide = await mf.dispatchFetch("https://fixture.test/companion");
    assert.equal(guide.status, 200);
    const guidePolicy = guide.headers.get("content-security-policy");
    assert.match(guidePolicy, /script-src 'self'/);
    assert.equal(guidePolicy.split("default-src").length, 2);
  } finally {
    await mf.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
