import type { Client } from "discord.js";
import type { DiscordWorkScheduler } from "./DiscordWorkScheduler";
import type { OperationalErrorReporter } from "./OperationalErrorReporter";
import type { RocketStats } from "./RocketStats";

const PAGE_SIZE = 25;
const NEXT_PAGE_MS = 30_000;
const NEXT_SCAN_MS = 6 * 60 * 60_000;
const RETRY_MS = 5 * 60_000;

type MemberStore = Pick<RocketStats, "configured" | "missingDiscordUsernameIds" | "updateDiscordUsername">;

export class RocketDiscordUsernames {
  private timer?: NodeJS.Timeout;
  private afterId?: string;
  private stopped = false;

  constructor(
    private readonly stats: MemberStore,
    private readonly client: Client,
    private readonly scheduler: DiscordWorkScheduler,
    private readonly errors: OperationalErrorReporter
  ) {}

  start(): void {
    if (this.stats.configured && !this.timer) this.schedule(0);
  }

  stop(): void {
    this.stopped = true;
    clearTimeout(this.timer);
  }

  async refresh(id: string, username: string): Promise<void> {
    if (!this.stats.configured || this.stopped) return;
    try {
      await this.stats.updateDiscordUsername(id, username);
      if (!this.stopped) this.errors.recovered("rocket-username-update");
    } catch (error) {
      if (!this.stopped) this.errors.failure("rocket-username-update", "Rocket League Discord username update", error);
    }
  }

  private schedule(ms: number): void {
    if (!this.stopped) this.timer = setTimeout(() => void this.backfill(), ms).unref();
  }

  private async backfill(): Promise<void> {
    try {
      const ids = await this.stats.missingDiscordUsernameIds(this.afterId, PAGE_SIZE);
      for (const id of ids) {
        if (this.stopped) return;
        let user = this.client.users.cache.get(id);
        if (!user) {
          // Deleted and temporarily unavailable accounts stay eligible for the next scan.
          user = await this.scheduler
            .enqueue(() => this.client.users.fetch(id, { cache: false }), {
              label: "Rocket League Discord username lookup",
              priority: "low",
              rateLimitKey: "rocket-username-lookup",
              shouldRun: () => !this.stopped,
            })
            .catch(() => undefined);
        }
        if (this.stopped) return;
        if (user?.id === id) {
          // A command or a Discord rename may have supplied a newer name during the lookup.
          await this.stats.updateDiscordUsername(id, user.username, true);
        }
        this.afterId = id;
      }
      if (this.stopped) return;
      this.errors.recovered("rocket-username-backfill");
      if (ids.length < PAGE_SIZE) this.afterId = undefined;
      this.schedule(this.afterId ? NEXT_PAGE_MS : NEXT_SCAN_MS);
    } catch (error) {
      if (!this.stopped) {
        this.errors.failure("rocket-username-backfill", "Rocket League Discord username backfill", error);
        this.schedule(RETRY_MS);
      }
    }
  }
}
