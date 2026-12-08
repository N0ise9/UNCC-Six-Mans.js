import { Buffer } from "node:buffer";
import { fail } from "./relay-http.mjs";

const steamEndpoint = "https://steamcommunity.com/openid/login";
const namespace = "http://specs.openid.net/auth/2.0";
const identifier = namespace + "/identifier_select";
const epicToken = "https://api.epicgames.dev/epic/oauth/v2/token";

export function epicEnabled(env) {
  return Boolean(env.EPIC_CLIENT_ID && env.EPIC_CLIENT_SECRET);
}
export function unique(params, name) {
  const values = params.getAll(name);
  if (values.length !== 1 || !values[0]) fail(400);
  return values[0];
}
function callback(origin, provider) { return origin + "/verify/callback/" + provider; }

export function authorizeURL(provider, origin, state, env) {
  if (provider === "steam") {
    const url = new URL(steamEndpoint);
    url.search = new URLSearchParams({
      "openid.ns": namespace, "openid.mode": "checkid_setup", "openid.realm": origin + "/",
      "openid.return_to": callback(origin, "steam") + "?state=" + state,
      "openid.claimed_id": identifier, "openid.identity": identifier
    });
    return url.href;
  }
  if (provider !== "epic" || !epicEnabled(env)) fail(400);
  const url = new URL("https://www.epicgames.com/id/authorize");
  url.search = new URLSearchParams({client_id: env.EPIC_CLIENT_ID, redirect_uri: callback(origin, "epic"),
    response_type: "code", scope: "basic_profile", state});
  return url.href;
}
async function post(url, body, headers = {}) {
  return fetch(url, {method: "POST", body, redirect: "manual", signal: AbortSignal.timeout(10000),
    headers: { "Content-Type": "application/x-www-form-urlencoded", "User-Agent": "NormRelayVerification", ...headers }});
}
async function verifySteam(url, state) {
  const params = url.searchParams;
  const field = key => unique(params, "openid." + key);
  if (field("ns") !== namespace || field("mode") !== "id_res" || field("op_endpoint") !== steamEndpoint ||
      field("return_to") !== callback(url.origin, "steam") + "?state=" + state) fail(403);
  const signed = new Set(field("signed").split(","));
  if (!["op_endpoint", "return_to", "response_nonce", "assoc_handle", "claimed_id", "identity"].every(k => signed.has(k))) fail(403);
  const claimed = field("claimed_id");
  const match = /^https:\/\/steamcommunity\.com\/openid\/id\/([0-9]{17})$/.exec(claimed);
  if (!match || claimed !== field("identity") || !field("assoc_handle") || !field("sig")) fail(403);
  const nonce = field("response_nonce");
  const date = /^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\S{1,235}$/.exec(nonce);
  const age = date ? Date.now() - Date.parse(date[1]) : NaN;
  if (!Number.isFinite(age) || age > 10 * 60000 || age < -60000) fail(403);
  const assertion = new URLSearchParams();
  for (const [key] of params) if (key.startsWith("openid.")) assertion.set(key, unique(params, key));
  assertion.set("openid.mode", "check_authentication");
  const checked = await post(steamEndpoint, assertion);
  if (!checked.ok || !(await checked.text()).split(/\r?\n/).includes("is_valid:true")) fail(403);
  return "Steam|" + match[1] + "|0";
}
async function verifyEpic(url, env) {
  if (!epicEnabled(env)) fail(403);
  const code = unique(url.searchParams, "code");
  if (code.length > 2048) fail(400);
  const form = new URLSearchParams({ grant_type: "authorization_code", code, redirect_uri: callback(url.origin, "epic") });
  if (env.EPIC_DEPLOYMENT_ID) form.set("deployment_id", env.EPIC_DEPLOYMENT_ID);
  const auth = Buffer.from(env.EPIC_CLIENT_ID + ":" + env.EPIC_CLIENT_SECRET).toString("base64");
  // Identity comes directly from Epic's authenticated token exchange, never from a browser token or roster.
  const response = await post(epicToken, form, { Authorization: "Basic " + auth });
  if (!response.ok) fail(403);
  const token = await response.json();
  if (token.client_id !== env.EPIC_CLIENT_ID || !/^[0-9a-f]{32}$/i.test(token.account_id ?? "") ||
      String(token.token_type).toLowerCase() !== "bearer" || !(token.expires_in > 0) ||
      typeof token.access_token !== "string" || !token.access_token) fail(403);
  return "Epic|" + token.account_id.toLowerCase() + "|0";
}
export function verifyProvider(provider, url, state, env) {
  return provider === "steam" ? verifySteam(url, state) : verifyEpic(url, env);
}
