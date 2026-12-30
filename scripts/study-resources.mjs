// Host-wide counters for the file dashboard, independent of any trainer.
import { spawn } from "node:child_process";
import os from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";

const mib = 1024 ** 2;
const emptyGpu = { gpuPercent: null, vramUsedBytes: null, vramTotalBytes: null };

function counters() {
  let idle = 0, total = 0;
  const cores = os.cpus();
  for (const { times: t } of cores) {
    idle += t.idle;
    // Windows includes interrupt time in kernel time already.
    total += t.user + t.nice + t.sys + t.idle + (process.platform === "win32" ? 0 : t.irq);
  }
  return { total, idle, cores: cores.length };
}

function startGPU() {
  // Query the local training adapter without loading a CUDA context.
  const file = process.platform === "win32"
    ? path.join(process.env.SystemRoot, "System32", "nvidia-smi.exe")
    : "nvidia-smi";
  return spawn(file, [
    "--id=0", "--query-gpu=utilization.gpu,memory.used,memory.total",
    "--format=csv,noheader,nounits", "--loop-ms=1000",
  ], { windowsHide: true, shell: false, stdio: ["ignore", "pipe", "ignore"] });
}

function parseGPU(line) {
  const fields = line.split(",").map(s => s.trim());
  if (fields.length !== 3) return;
  const [load, used, total] = fields.map(s => /^\d+$/.test(s) ? Number(s) : NaN);
  const valid = used <= total && total > 0 && Number.isSafeInteger(total * mib);
  return {
    gpuPercent: load <= 100 ? load : null,
    vramUsedBytes: valid ? used * mib : null,
    vramTotalBytes: valid ? total * mib : null,
  };
}

// One shared sampler per watcher, regardless of how many tabs are open.
// Start only on an authenticated read and stop when the dashboard goes idle.
export function resourceReader({ now = Date.now, cpu = counters, launch = startGPU } = {}) {
  let child, idle, last, percent = null, gpu = emptyGpu, received = 0, retry = 0;

  function stop() {
    clearTimeout(idle);
    const running = child;
    child = null;
    gpu = emptyGpu;
    last = null;
    percent = null;
    running?.kill();
  }

  function start(t) {
    let current;
    try {
      current = launch();
    } catch {
      retry = t + 30000;
      return;
    }
    child = current;
    received = t;
    const lines = createInterface({ input: current.stdout });
    lines.on("line", line => {
      if (current !== child) return;
      const reading = parseGPU(line);
      if (reading) {
        gpu = reading;
        received = now();
      }
    });
    function unavailable() {
      if (current !== child) return;
      child = null;
      gpu = emptyGpu;
      retry = now() + 30000;
      lines.close();
      if (current.exitCode == null) current.kill();
    }
    lines.once("error", unavailable);
    current.once("error", unavailable);
    current.once("close", unavailable);
  }

  function read() {
    const t = now();
    if (child && t - received > 5000) {
      // A stalled GPU driver must never block the controls or show stale load.
      stop();
      retry = t + 30000;
    }
    if (!child && t >= retry) start(t);
    clearTimeout(idle);
    idle = setTimeout(stop, 12000);
    idle.unref();
    if (!last || t - last.t >= 500) {
      const current = cpu();
      const total = current.total - last?.total, idleTime = current.idle - last?.idle;
      percent = last && last.cores === current.cores && t - last.t <= 5000 &&
        total > 0 && idleTime >= 0 && idleTime <= total
        ? Math.round(1000 * (total - idleTime) / total) / 10 : null;
      last = { ...current, t };
    }
    const ramTotalBytes = os.totalmem();
    return { sampledAt: t, cpuPercent: percent, ramTotalBytes,
      ramUsedBytes: ramTotalBytes - os.freemem(), ...gpu };
  }

  read.close = stop;
  return read;
}
