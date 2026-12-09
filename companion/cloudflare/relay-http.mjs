import { Buffer } from 'node:buffer';
import { object } from '../../src/services/companionProtocol.ts';

export const secret = () => Buffer.from(crypto.getRandomValues(new Uint8Array(32))).toString("base64url");
export const digest = async bytes => Buffer.from(await crypto.subtle.digest("SHA-256", bytes));
export const hashText = async text => (await digest(new TextEncoder().encode(text))).toString("hex");

export class HttpError extends Error {
  constructor(status, retry) { super("Request could not be accepted."); this.status = status; this.retry = retry; }
}
export class DeviceError extends HttpError { constructor() { super(401); } }
export function fail(status, retry) { throw new HttpError(status, retry); }
export function json(value, status = 200, retry) {
  const headers = { "cache-control": "no-store", "content-type": "application/json", "x-content-type-options": "nosniff" };
  if (retry) headers["retry-after"] = String(retry);
  return new Response(JSON.stringify(value), { status, headers });
}
export async function bytes(req, max) {
  if (Number(req.headers.get("Content-Length")) > max) fail(413);
  if (!req.body) fail(400);
  const reader = req.body.getReader(), chunks = [];
  let total = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > max) { await reader.cancel(); fail(413); }
    chunks.push(value);
  }
  return Buffer.concat(chunks, total);
}
export async function jsonBody(req, maxBytes = 16 * 1024) {
  if (req.headers.get("Content-Type")?.split(";")[0].trim() !== "application/json") fail(415);
  const body = await bytes(req, maxBytes);
  let value;
  try { value = JSON.parse(body.toString("utf8")); } catch { fail(400); }
  if (!object(value)) fail(400);
  return value;
}
export async function limit(env, key) {
  if (!(await env.EDGE_LIMIT.limit({ key })).success) fail(429, 60);
}
