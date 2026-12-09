import type { OperationalErrorReporter } from "./OperationalErrorReporter";
import type { RocketStats } from "./RocketStats";
import { lookupSteamPersona, steamIdFromPlayerId } from "./steamPersona";

const PAGE_SIZE = 10;
const PAGE_DELAY_MS = 60_000;
const DAY_MS = 24 * 60 * 60_000;
const LOOKUP_SPACING_MS = 3_000;

// Profile names can change independently of Discord events. Scan the linked Steam accounts daily;
// newly verified accounts can also request an earlier lookup from the same paced queue.
export class RocketSteamNames {
  private timer?: NodeJS.Timeout;
  private busy = false;
  private afterId?: string;
  private nextPage = 0;
  private nextLookup = 0;
  private readonly stopSignal = new AbortController();
  private readonly pending = new Map<string, string>();
  private readonly recent = new Map<string, number>();

  constructor(
    private readonly stats: Pick<RocketStats, "configured" | "steamPlayerIds" | "updateSteamName">,
    private readonly errors: OperationalErrorReporter,
    private readonly lookup = lookupSteamPersona
  ) {}

  start(): void {
    if (this.stats.configured && !this.timer) this.schedule();
  }

  stop(): void {
    this.stopSignal.abort();
    clearTimeout(this.timer);
    this.pending.clear();
  }

  refresh(playerId: string): void {
    if (!this.timer || this.stopSignal.signal.aborted || this.pending.size >= 100) return;
    if (this.queue(playerId)) this.schedule();
  }

  private queue(playerId: string): boolean {
    const steamId = steamIdFromPlayerId(playerId);
    if (!steamId || this.pending.has(playerId) || (this.recent.get(playerId) ?? 0) > Date.now()) return false;
    this.pending.set(playerId, steamId);
    return true;
  }

  private schedule(): void {
    if (this.busy || this.stopSignal.signal.aborted) return;
    clearTimeout(this.timer);
    const due = this.pending.size ? this.nextLookup : this.nextPage;
    this.timer = setTimeout(() => void this.run(), Math.max(0, due - Date.now())).unref();
  }

  private async run(): Promise<void> {
    this.busy = true;
    const signal = this.stopSignal.signal;
    try {
      if (Date.now() >= this.nextPage && this.pending.size < PAGE_SIZE) {
        const ids = await this.stats.steamPlayerIds(this.afterId, PAGE_SIZE);
        if (signal.aborted) return;
        for (const id of ids) this.queue(id);
        this.afterId = ids.length === PAGE_SIZE ? ids[ids.length - 1] : undefined;
        this.nextPage = Date.now() + (this.afterId ? PAGE_DELAY_MS : DAY_MS);
      }
      const entry = this.pending.entries().next().value;
      if (entry && Date.now() >= this.nextLookup) {
        const [playerId, steamId] = entry;
        this.pending.delete(playerId);
        this.nextLookup = Date.now() + LOOKUP_SPACING_MS;
        this.recent.delete(playerId);
        this.recent.set(playerId, Date.now() + 60 * 60_000);
        if (this.recent.size > 512) this.recent.delete(this.recent.keys().next().value!);
        const name = await this.lookup(steamId, signal);
        if (name && !signal.aborted) await this.stats.updateSteamName(playerId, name);
      }
      if (!signal.aborted) this.errors.recovered("rocket-steam-name");
    } catch (error) {
      this.nextPage = Date.now() + 5 * 60_000;
      if (!signal.aborted) this.errors.failure("rocket-steam-name", "Rocket League Steam name refresh", error);
    } finally {
      this.busy = false;
      this.schedule();
    }
  }
}
