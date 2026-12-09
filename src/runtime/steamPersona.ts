import { XMLParser } from "fast-xml-parser";
import { object } from "../services/companionProtocol";

export function steamIdFromPlayerId(value: unknown): string | undefined {
  return typeof value === "string" ? /^Steam\|(\d{17})\|0$/.exec(value)?.[1] : undefined;
}

const maxProfileBytes = 64 * 1024;
const profileParser = new XMLParser({ htmlEntities: true, ignoreAttributes: true, parseTagValue: false });

async function readProfile(response: Response): Promise<string | null> {
  if (!response.ok || !response.body || Number(response.headers.get("content-length")) > maxProfileBytes) {
    await response.body?.cancel();
    return null;
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxProfileBytes) {
        await reader.cancel();
        return null;
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  return new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(chunks, size));
}

function publicPersona(steamId: string, body: string, useApi: boolean): unknown {
  if (useApi) {
    const data: unknown = JSON.parse(body);
    if (!object(data) || !object(data.response) || !Array.isArray(data.response.players)) return null;
    const player = data.response.players.find((p: unknown) => object(p) && p.steamid === steamId);
    return object(player) && player.communityvisibilitystate === 3 ? player.personaname : null;
  }
  // Profile XML contains ordinary text and CDATA. Steam never needs custom document type declarations here.
  if (/<!DOCTYPE\s/i.test(body)) return null;
  const data: unknown = profileParser.parse(body, true);
  if (!object(data) || !object(data.profile)) return null;
  const profile = data.profile;
  return profile.steamID64 === steamId && profile.privacyState === "public" && profile.visibilityState === "3"
    ? profile.steamID
    : null;
}

/** Fetch a public profile label only. The calling code has already linked the numeric Steam account. */
export async function lookupSteamPersona(steamId: string, signal?: AbortSignal): Promise<string | null> {
  if (typeof steamId !== "string" || !/^\d{17}$/.test(steamId) || signal?.aborted) return null;
  try {
    const key = process.env.STEAM_WEB_API_KEY?.trim();
    const timeout = AbortSignal.timeout(4500);
    const url = key
      ? `https://api.steampowered.com/ISteamUser/GetPlayerSummaries/v2/?steamids=${steamId}`
      : `https://steamcommunity.com/profiles/${steamId}/?xml=1`;
    const response = await fetch(url, {
      headers: key ? { "x-webapi-key": key } : undefined,
      redirect: "error",
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    });
    const body = await readProfile(response);
    if (!body) return null;
    const name = publicPersona(steamId, body, Boolean(key));
    if (typeof name !== "string") return null;
    const label = name.replace(/[\p{Cc}\p{Zl}\p{Zp}\u202a-\u202e\u2066-\u2069]+/gu, " ").trim();
    return label && Array.from(label).length <= 128 ? label : null;
  } catch {
    // A missing, private or temporarily unavailable label never prevents verification or telemetry sync.
    return null;
  }
}
