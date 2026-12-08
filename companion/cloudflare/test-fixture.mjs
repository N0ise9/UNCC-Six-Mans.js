import { readFile, readdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { Miniflare, convertV4MiniflareOptions } from "miniflare";
import { unstable_splitSqlQuery } from "wrangler";

const here = new URL("./", import.meta.url);
export async function startTestRelay(admin, { requestLimit, providers = {}, outboundService } = {}) {
  const config = JSON.parse(await readFile(new URL("wrangler.jsonc", here)));
  const built = await build({ entryPoints: [fileURLToPath(new URL(config.main, here))], bundle: true,
    write: false, format: "esm", platform: "neutral", target: "es2022", external: ["node:buffer", "node:crypto"] });
  const rate = config.ratelimits[0];
  const mf = new Miniflare(convertV4MiniflareOptions({
    host: "127.0.0.1", port: 0,
    workers: [{
      name: config.name, modules: true, script: built.outputFiles[0].text, compatibilityDate: config.compatibility_date,
      compatibilityFlags: config.compatibility_flags, bindings: { NORM_RELAY_KEY: admin, ...providers }, d1Databases: ["DB"],
      ...(outboundService ? { outboundService } : {}),
      ratelimits: { [rate.name]: { namespace_id: rate.namespace_id, simple: { ...rate.simple,
        limit: requestLimit ?? rate.simple.limit } } },
    }],
  }));
  try {
    const db = await mf.getD1Database("DB");
    for (const file of (await readdir(new URL("migrations/", here))).filter(f => f.endsWith(".sql")).sort()) {
      const sql = await readFile(new URL("migrations/" + file, here), "utf8");
      await db.batch(unstable_splitSqlQuery(sql).map(s => db.prepare(s)));
    }
    return mf;
  } catch (error) {
    await mf.dispose();
    throw error;
  }
}
