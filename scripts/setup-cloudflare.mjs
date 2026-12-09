import { spawnSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parse } from "dotenv";
import { exeName, manifestName, publicKeyName, verifyRelease } from "./companion-update-release.mjs";
import { privateDirectory, writeAtomic } from "./private-files.mjs";

const project = fileURLToPath(new URL("../", import.meta.url));
const adminKey = "NORM_RELAY_KEY";
const accountId = /^[0-9a-f]{32}$/i;
const uuid = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;

function wrangler(root, cwd, args, { interactive = false, selected, report } = {}) {
  // Wrangler runs outside the bot project. Its upload config and one-key JSON secret are explicit.
  const env = Object.fromEntries(Object.entries(process.env).filter(([key]) =>
    /^(path|pathext|systemroot|windir|comspec|temp|tmp|home|homedrive|homepath|userprofile|username|appdata|localappdata|xdg_config_home|programfiles(?:\(x86\))?|systemdrive|lang|lc_all|term|browser|https?_proxy|no_proxy|node_extra_ca_certs|cloudflare_api_token|cloudflare_api_key|cloudflare_email)$/i.test(key)));
  Object.assign(env, { WRANGLER_SEND_METRICS: "false", CLOUDFLARE_LOAD_DEV_VARS_FROM_DOT_ENV: "false" });
  if (selected) env.CLOUDFLARE_ACCOUNT_ID = selected;
  if (report) env.WRANGLER_OUTPUT_FILE_PATH = report;
  const result = spawnSync(process.execPath, [path.join(root, "node_modules/wrangler/bin/wrangler.js"), ...args], {
    cwd, env, encoding: "utf8", stdio: interactive ? "inherit" : "pipe", maxBuffer: 8 << 20, windowsHide: !interactive
  });
  if (result.error) throw result.error;
  return { ok: result.status === 0, stdout: result.stdout || "", stderr: result.stderr || "" };
}

function selectAccount(identity, saved) {
  const accounts = identity.accounts ?? [];
  const chosen = saved || process.env.CLOUDFLARE_ACCOUNT_ID || (accounts.length === 1 ? accounts[0].id : "");
  if (saved && process.env.CLOUDFLARE_ACCOUNT_ID && saved !== process.env.CLOUDFLARE_ACCOUNT_ID) {
    throw new Error("The selected Cloudflare account differs from this installation's saved account.");
  }
  if (!accountId.test(chosen) || !accounts.some(a => a.id === chosen)) {
    throw new Error("Set CLOUDFLARE_ACCOUNT_ID to the account ID shown in your Cloudflare dashboard and rerun setup.");
  }
  return chosen;
}

function readRelease(root, state, destination) {
  const source = path.join(root, "release/companion");
  if (![exeName, manifestName, publicKeyName].every(name => fs.existsSync(path.join(source, name)))) {
    throw new Error("Build the signed companion release on Windows with npm run package:companion first.");
  }
  const bytes = fs.readFileSync(path.join(source, exeName));
  const manifestText = fs.readFileSync(path.join(source, manifestName), "utf8");
  const manifest = JSON.parse(manifestText);
  const key = fs.readFileSync(path.join(source, publicKeyName), "utf8").trim();
  verifyRelease(bytes, manifest, key, state);
  if (destination) {
    fs.mkdirSync(destination, { recursive: true });
    fs.writeFileSync(path.join(destination, exeName), bytes);
    fs.writeFileSync(path.join(destination, manifestName), manifestText);
  }
  return { key, manifest, manifestText };
}

function stage(root, dir, state) {
  const source = path.join(root, "companion/cloudflare");
  const assets = path.join(dir, "public");
  for (const file of ["companion.html", "analytics.html", "_headers", "_redirects"]) {
    fs.copyFileSync(path.join(source, "public", file), path.join(assets, file));
  }
  fs.cpSync(path.join(source, "public/companion-assets"), path.join(assets, "companion-assets"), { recursive: true });
  const cfg = JSON.parse(fs.readFileSync(path.join(source, "wrangler.jsonc"), "utf8"));
  delete cfg.$schema;
  cfg.name = "norm-relay-" + state.id;
  cfg.main = path.join(source, "worker.mjs");
  cfg.assets.directory = assets;
  cfg.d1_databases[0].database_name = "norm-queue-" + state.id;
  cfg.d1_databases[0].migrations_dir = path.join(source, "migrations");
  // Isolate the account-wide rate limit namespace from other installations.
  cfg.ratelimits[0].namespace_id = String(1 + parseInt(state.id.slice(0, 8), 16) % 2147483646);
  if (state.account) cfg.account_id = state.account;
  if (state.db) cfg.d1_databases[0].database_id = state.db;
  return cfg;
}

function relayOrigin(targets, worker) {
  for (const value of targets ?? []) {
    if (typeof value !== "string") continue;
    let url;
    try { url = new URL(value.includes("://") ? value : "https://" + value); } catch { continue; }
    const name = url.hostname.split(".");
    if (url.protocol === "https:" && url.href === url.origin + "/" && !url.port && name.length === 4 &&
        name[0] === worker && /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/.test(name[1]) &&
        name.slice(2).join(".") === "workers.dev") return url.origin;
  }
  throw new Error("Wrangler did not report this Worker's HTTPS workers.dev address. Enable workers.dev and rerun setup.");
}

async function verify(origin, secret, release, fetchImpl) {
  const options = {
    headers: { "User-Agent": "NormRelaySetup/1.0 (Norm Companion App deployment verification)" },
    redirect: "error", signal: AbortSignal.timeout(12000)
  };
  const health = await fetchImpl(origin + "/v2/admin/health", { ...options, method: "POST",
    headers: { ...options.headers, Authorization: "Bearer " + secret, "Content-Type": "application/json" }, body: "{}" });
  if (!health.ok || (await health.json()).protocol !== 2) throw new Error("Health check failed.");
  const landing = await fetchImpl(origin + "/companion", options);
  if (!landing.ok || !(await landing.text()).includes("<title>Norm Companion App</title>")) {
    throw new Error("Companion landing page unavailable.");
  }
  const advertised = await fetchImpl(origin + "/download/" + manifestName, options);
  if (!advertised.ok || (await advertised.text()) !== release.manifestText) throw new Error("Published update manifest mismatch.");
  const exe = await fetchImpl(origin + "/download/" + encodeURIComponent(exeName), options);
  const digest = createHash("sha256");
  let length = 0;
  if (!exe.ok || !exe.body) throw new Error("Download unavailable.");
  for await (const chunk of exe.body) {
    length += chunk.byteLength;
    if (length > release.manifest.size) throw new Error("Download size mismatch.");
    digest.update(chunk);
  }
  if (length !== release.manifest.size || digest.digest("hex") !== release.manifest.sha256) throw new Error("Download hash mismatch.");
}

function writeBotEnv(file, before, values, stageDir) {
  const newline = before.includes("\r\n") ? "\r\n" : "\n";
  let text = before;
  for (const [key, value] of Object.entries(values)) {
    const line = new RegExp("^([\\t ]*(?:export[\\t ]+)?" + key + "[\\t ]*=)[^\\r\\n]*", "gm");
    if (line.test(text)) text = text.replace(line, (_, prefix) => prefix + value);
    else text += (text.length && !text.endsWith("\n") ? newline : "") + key + "=" + value + newline;
  }
  const original = parse(before), actual = parse(text);
  const expected = { ...original, ...values };
  if (Object.keys(actual).length !== Object.keys(expected).length ||
      Object.keys(expected).some(k => actual[k] !== expected[k])) throw new Error("Could not safely update the bot .env.");
  if (text === before) return false;
  const temp = path.join(stageDir, ".bot-env.tmp");
  const current = fs.existsSync(file) ? fs.readFileSync(file, "utf8") : "";
  if (current !== before) throw new Error("The bot .env was edited during setup. Rerun setup to merge those edits.");
  fs.writeFileSync(temp, text, { flag: "wx", mode: 0o600 });
  if (process.platform === "win32" && fs.existsSync(file)) {
    // ReplaceFile retains the target file's Windows access controls. Credentials never enter the command line.
    const result = spawnSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command",
      "[IO.File]::Replace($env:NORM_SETUP_SRC,$env:NORM_SETUP_DST,[System.Management.Automation.Language.NullString]::Value)"], {
      env: { ...process.env, NORM_SETUP_SRC: temp, NORM_SETUP_DST: file }, windowsHide: true
    });
    if (result.status !== 0) throw new Error("Windows could not atomically replace the bot .env. Check its permissions and retry.");
  } else fs.renameSync(temp, file);
  return Object.keys(values).some(key => original[key] !== actual[key]);
}

async function verifyAndConfigure(state, release, envFile, before, dir, fetchImpl, wait) {
  if (!accountId.test(state.account) || !uuid.test(state.db) || !state.origin ||
      relayOrigin([state.origin], "norm-relay-" + state.id) !== state.origin) {
    throw new Error("The saved installation has no verified deployment address. Run npm run cloudflare:setup.");
  }
  const deadline = Date.now() + 120000;
  for (let attempt = 0;; attempt++) {
    try { await verify(state.origin, state.key, release, fetchImpl); break; }
    catch {
      const remaining = deadline - Date.now();
      if (remaining <= 0 || attempt >= 12) throw new Error("The deployed relay or download could not be verified. Run npm run cloudflare:setup -- --verify-only after DNS and TLS become ready. The project's .env was not updated.");
      if (attempt === 0) console.info("Waiting up to two minutes for the relay certificate and verified download.");
      await wait(Math.min(10000, remaining));
    }
  }
  const changed = writeBotEnv(envFile, before, { [adminKey]: state.key, NORM_RELAY_URL: state.origin, NORM_COMPANION_DOWNLOAD_URL: state.origin + "/companion" }, dir);
  console.info("Verified the relay and companion release." + (changed ? " Restart Norm to load the updated relay settings." : "") +
    " Player download: " + state.origin + "/companion");
}

function buildWindows(root, origin) {
  const result = spawnSync(process.execPath, [path.join(root, "scripts/build-companion.mjs")], {
    cwd: root, stdio: "inherit", env: { ...process.env, NORM_COMPANION_RELAY_ORIGIN: origin || "" }
  });
  if (result.status !== 0) throw new Error("The companion build failed.");
}

function deploymentSecrets(base, key) {
  const file = path.join(base, "epic.env");
  const secrets = { [adminKey]: key };
  if (!fs.existsSync(file)) return secrets;
  const settings = parse(fs.readFileSync(file, "utf8"));
  if (!settings.EPIC_CLIENT_ID || !settings.EPIC_CLIENT_SECRET) {
    throw new Error("The private epic.env needs both EPIC_CLIENT_ID and EPIC_CLIENT_SECRET.");
  }
  for (const name of ["EPIC_CLIENT_ID", "EPIC_CLIENT_SECRET", "EPIC_DEPLOYMENT_ID"]) {
    if (settings[name]) secrets[name] = settings[name];
  }
  return secrets;
}

export async function setup({ root = project, dryRun = false, verifyOnly = false, cli = wrangler, fetchImpl = fetch, wait = delay, build = true, buildRelease = buildWindows } = {}) {
  if (dryRun && verifyOnly) throw new Error("Choose one setup mode.");
  const base = dryRun ? os.tmpdir() : path.join(root, "data/rocket-stats/cloudflare");
  const stateFile = path.join(base, "installation.json");
  if (verifyOnly && !fs.existsSync(stateFile)) throw new Error("No saved deployment exists. Run npm run cloudflare:setup first.");
  if (!dryRun) privateDirectory(base);
  const dir = fs.mkdtempSync(path.join(base, "norm-setup-"));
  try {
    let state;
    if (!dryRun && fs.existsSync(stateFile)) {
      state = JSON.parse(fs.readFileSync(stateFile, "utf8"));
      if (!/^[0-9a-f]{24}$/.test(state.id) || !/^[a-zA-Z0-9_-]{43}$/.test(state.key) ||
          (state.account && !accountId.test(state.account)) || (state.db && !uuid.test(state.db)) ||
          (["updateKey", "updateBuild", "updateDigest"].some(field => Object.hasOwn(state, field)) &&
            (!/^[A-Za-z0-9+/]{512}$/.test(state.updateKey) || !Number.isSafeInteger(state.updateBuild) ||
              state.updateBuild < 1 || !/^[0-9a-f]{64}$/.test(state.updateDigest)))) {
        throw new Error("The saved Cloudflare installation is invalid. Restore its private configuration before rerunning.");
      }
    } else state = { id: randomBytes(12).toString("hex"), key: randomBytes(32).toString("base64url") };
    const envFile = path.join(root, ".env");
    const before = !dryRun && fs.existsSync(envFile) ? fs.readFileSync(envFile, "utf8") : "";
    const active = parse(before).NORM_RELAY_URL;
    if (active && active !== state.origin) throw new Error("The project .env points to another relay. Resolve that setting before configuring this installation.");
    if (verifyOnly) {
      if (state.needsBoundBuild) throw new Error("Run setup to finish publishing the companion for this hostname.");
      await verifyAndConfigure(state, readRelease(root, state), envFile, before, dir, fetchImpl, wait);
      return;
    }
    const onWindows = process.platform === "win32";
    if (build && !dryRun && !onWindows) throw new Error("Run setup on Windows to build a companion for this relay.");
    if (state.origin && relayOrigin([state.origin], "norm-relay-" + state.id) !== state.origin) {
      throw new Error("The saved relay origin is invalid.");
    }
    // A dry run uses the existing release when available so verification still matches the live download.
    const releaseDir = path.join(root, "release/companion");
    if (build && onWindows && (!dryRun || ![exeName, manifestName, publicKeyName].every(name => fs.existsSync(path.join(releaseDir, name))))) {
      buildRelease(root, state.origin);
    }
    const save = () => writeAtomic(stateFile, JSON.stringify(state, null, 2));
    const configFile = path.join(dir, "wrangler.json");
    const downloadDir = path.join(dir, "public/download");
    let release = readRelease(root, state, downloadDir);
    const cfg = stage(root, dir, state);
    const db = cfg.d1_databases[0];
    const call = (args, opts = {}) => cli(root, dir, args, { selected: state.account, ...opts });
    const checked = (args, message, opts) => {
      const result = call(args, opts);
      if (!result.ok) throw new Error(message);
      return result.stdout;
    };
    fs.writeFileSync(configFile, JSON.stringify(cfg));
    checked(["deploy", "--dry-run", "--outdir", path.join(dir, "bundle"), "--config", configFile],
      "Wrangler could not bundle the relay. Run npm ci and check the Worker sources.");
    console.info("Verified the Worker bundle and staged Norm Companion App.exe.");
    if (dryRun) return;
    let who = call(["whoami", "--json"]);
    if (!who.ok) {
      if (!/"loggedIn"\s*:\s*false/.test(who.stdout + who.stderr)) throw new Error("Cloudflare authentication check failed. Run npx wrangler whoami and retry.");
      console.info("Sign in to Cloudflare in your browser and authorize Wrangler.");
      checked(["login", "--scopes", "account:read", "user:read", "workers_scripts:write", "d1:write"],
        "Cloudflare login was not completed.", { interactive: true });
      who = call(["whoami", "--json"]);
    }
    if (!who.ok) throw new Error("Cloudflare authentication failed.");
    const identity = JSON.parse(who.stdout);
    state.account = selectAccount(identity, state.account);
    console.info("Using Cloudflare account ending in " + state.account.slice(-4) + ".");
    cfg.account_id = state.account;
    if (!fs.existsSync(stateFile)) fs.writeFileSync(stateFile, JSON.stringify(state), { flag: "wx", mode: 0o600 });
    else save();
    fs.writeFileSync(configFile, JSON.stringify(cfg));
    const list = () => JSON.parse(checked(["d1", "list", "--json", "--config", configFile], "Could not list your Cloudflare D1 databases."));
    const findDb = () => list().find(x => x.name === db.database_name);
    let remote = findDb();
    if (state.db && state.db !== remote?.uuid) throw new Error("The saved D1 database no longer matches this Cloudflare account.");
    if (!state.db) {
      if (remote && !state.creatingDb) throw new Error("The generated D1 name is already used by another database.");
      if (!remote) {
        state.creatingDb = true; save();
        checked(["d1", "create", db.database_name, "--no-update-config", "--config", configFile], "D1 creation failed. Check the Workers Free account's D1 quota, then rerun.");
        remote = findDb();
      }
      if (!uuid.test(remote?.uuid)) throw new Error("Could not verify the newly created D1 database.");
      state.db = remote.uuid; delete state.creatingDb; save();
    }
    db.database_id = state.db;
    fs.writeFileSync(configFile, JSON.stringify(cfg));
    const tag = "norm-install-" + state.id;
    const existing = call(["versions", "list", "--json", "--config", configFile]);
    if (existing.ok) {
      const versions = JSON.parse(existing.stdout);
      if (!Array.isArray(versions) || !versions.some(v => v.annotations?.["workers/tag"] === tag)) {
        throw new Error("A Worker already exists at this name and has no version from this installation.");
      }
    } else if (!/(?:\b10007\b|workers? (?:script )?not found|could not find (?:the |that )?(?:worker|script))/i.test(existing.stdout + existing.stderr)) {
      throw new Error("Could not check the generated Worker name. Verify the account's Workers permissions.");
    }
    checked(["d1", "migrations", "apply", "DB", "--remote", "--config", configFile], "D1 migrations failed. Rerun setup after checking D1 availability.");
    const secrets = path.join(dir, "secret.json");
    const report = path.join(dir, "deployment.ndjson");
    fs.writeFileSync(secrets, JSON.stringify(deploymentSecrets(base, state.key)), { flag: "wx", mode: 0o600 });
    const publish = () => {
      // Reserve the release before deployment so a crash after upload cannot lose the publisher pin or build floor.
      state.updateKey = release.key;
      state.updateBuild = release.manifest.build;
      state.updateDigest = release.manifest.sha256;
      save();
      console.info("Deploying " + cfg.name + " and its companion download.");
      const deployed = call(["deploy", "--config", configFile, "--tag", tag, "--secrets-file", secrets], {
        report, interactive: !!(process.stdin.isTTY && process.stdout.isTTY)
      });
      if (!deployed.ok) throw new Error("Worker deployment failed. Check Workers & Pages in the Cloudflare dashboard and rerun setup.");
      const entry = fs.readFileSync(report, "utf8").trim().split("\n").map(line => JSON.parse(line))
        .findLast(x => x.type === "deploy" && x.worker_name === cfg.name);
      return relayOrigin(entry?.targets, cfg.name);
    };
    const previous = state.origin;
    state.origin = publish();
    if (build && state.origin !== previous) {
      state.needsBoundBuild = true;
      save();
      // Wrangler learns a new account's chosen workers.dev suffix during the first deploy.
      buildRelease(root, state.origin);
      release = readRelease(root, state, downloadDir);
      if (publish() !== state.origin) throw new Error("The public hostname changed during deployment. Rerun setup.");
    }
    delete state.needsBoundBuild;
    save();
    fs.unlinkSync(secrets);
    await verifyAndConfigure(state, release, envFile, before, dir, fetchImpl, wait);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  const args = process.argv.slice(2);
  if (!(args.length === 0 || (args.length === 1 && ["--dry-run", "--verify-only"].includes(args[0])))) {
    console.error("Usage: npm run cloudflare:setup -- [--dry-run | --verify-only]"); process.exitCode = 1;
  } else try { await setup({ dryRun: args.includes("--dry-run"), verifyOnly: args.includes("--verify-only") }); }
  catch (error) { console.error(error.message); process.exitCode = 1; }
}
