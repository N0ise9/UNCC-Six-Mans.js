import { PrismaPg } from "@prisma/adapter-pg";
import { getEnvVariable } from "../utils";
import { PrismaClient } from "../generated/prisma/client";
import { digitalOceanGuildDatabase } from "../runtime/playerStatsDatabase";

export * from "../generated/prisma/client";

export function resolveDatabaseUrl(envVariableName = "DATABASE_URL"): string {
  return getEnvVariable(envVariableName);
}

export function createPrismaClient(databaseUrl: string): PrismaClient {
  const hosted = digitalOceanGuildDatabase(databaseUrl);
  const adapter = new PrismaPg(hosted?.tls ? {
    connectionString: hosted.url.href,
    connectionTimeoutMillis: 7000,
    keepAlive: true,
    max: 4,
    ssl: { ca: hosted.tls.ca, rejectUnauthorized: true },
  } : { connectionString: databaseUrl, connectionTimeoutMillis: 7000, keepAlive: true });

  return new PrismaClient({ adapter });
}

export function createPrismaClientFromEnv(envVariableName = "DATABASE_URL"): PrismaClient {
  return createPrismaClient(resolveDatabaseUrl(envVariableName));
}
