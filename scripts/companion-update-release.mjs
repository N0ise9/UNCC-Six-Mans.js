import { constants, createHash, createPrivateKey, createPublicKey, generateKeyPairSync, sign, verify } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { privateDirectory } from "./private-files.mjs";

export const exeName = "Norm Companion App.exe";
export const manifestName = "update.json";
export const publicKeyName = "update-public-key.txt"; // Local release sidecar. The client trusts only its embedded key.
const maxSize = 25 * 1024 * 1024;

export function modulus(privateKey) {
  const pub = createPublicKey(privateKey).export({ format: "jwk" });
  if (pub.kty !== "RSA" || pub.e !== "AQAB" || Buffer.from(pub.n, "base64url").length !== 384) {
    throw new Error("Companion signing requires a 3072-bit RSA key with exponent 65537.");
  }
  return Buffer.from(pub.n, "base64url").toString("base64");
}

export function loadReleaseSigner(root, state) {
  const dir = path.join(root, "data/rocket-stats/companion-signing");
  const file = path.join(dir, "publisher.pem");
  const sidecar = path.join(root, "release/companion", publicKeyName);
  const priorKeys = [state?.updateKey];
  if (fs.existsSync(sidecar)) priorKeys.push(fs.readFileSync(sidecar, "utf8").trim());
  privateDirectory(dir);
  if (!fs.existsSync(file)) {
    if (priorKeys.some(Boolean)) throw new Error("Restore the original companion signing key before building another release.");
    const { privateKey } = generateKeyPairSync("rsa", { modulusLength: 3072 });
    fs.writeFileSync(file, privateKey.export({ format: "pem", type: "pkcs8" }), { mode: 0o600, flag: "wx" });
  }
  const privateKey = createPrivateKey(fs.readFileSync(file));
  const publicModulus = modulus(privateKey);
  if (priorKeys.some(key => key && key !== publicModulus)) {
    throw new Error("The companion publisher key differs from the previous release. Restore the original key.");
  }
  return { privateKey, publicModulus };
}

function payload({ build, size, sha256 }) {
  if (!Number.isSafeInteger(build) || build < 1 || !Number.isSafeInteger(size) || size < 1 || size > maxSize ||
      typeof sha256 !== "string" || !/^[0-9a-f]{64}$/.test(sha256)) throw new Error("Invalid companion update manifest.");
  return Buffer.from(`Norm Companion App update v1\n${build}\n${size}\n${sha256}\n`, "ascii");
}

export function signRelease(bytes, build, privateKey) {
  const manifest = { build, size: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") };
  manifest.signature = sign("sha256", payload(manifest), { key: privateKey, padding: constants.RSA_PKCS1_PADDING }).toString("base64");
  return manifest;
}

export function verifyRelease(bytes, manifest, publicModulus, state = {}) {
  if (!/^[A-Za-z0-9+/]{512}$/.test(publicModulus) || !manifest ||
      Object.keys(manifest).sort().join() !== "build,sha256,signature,size" || !/^[A-Za-z0-9+/]{512}$/.test(manifest.signature)) {
    throw new Error("Invalid companion publisher key or update manifest.");
  }
  const key = createPublicKey({ format: "jwk", key: {
    kty: "RSA", n: Buffer.from(publicModulus, "base64").toString("base64url"), e: "AQAB"
  } });
  if (!verify("sha256", payload(manifest), { key, padding: constants.RSA_PKCS1_PADDING }, Buffer.from(manifest.signature, "base64")) ||
      bytes.length !== manifest.size || createHash("sha256").update(bytes).digest("hex") !== manifest.sha256) {
    throw new Error("The companion binary and signed update manifest do not match.");
  }
  if (state.updateKey && state.updateKey !== publicModulus) throw new Error("The update publisher differs from this installation's pinned key.");
  if (state.updateBuild > manifest.build || (state.updateBuild === manifest.build && state.updateDigest !== manifest.sha256)) {
    throw new Error("Cannot publish an older or conflicting companion build. Build a new release.");
  }
}
