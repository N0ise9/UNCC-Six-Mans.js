import { spawn } from "node:child_process";
import os from "node:os";
import { maxReplay } from "./training-zip.mjs";

const maxOutput = 64 * 1024 ** 2;

export function readerCount(available = os.availableParallelism(), free = os.freemem()) {
  // Leave room for the game, the CPU simulation workers and the evaluator.
  const limit = available >= 12 && free >= 8 * 1024 ** 3 ? 2 : 1;
  return process.env.NORM_REPLAY_WORKERS === "1" ? 1 : limit;
}

// One in-flight recording per process. Pipe failures leave the recording
// unacknowledged. An explicit empty response rejects only that recording.
export class ReplayDecoder {
  constructor(exe, timeout = 30000, launch = spawn) {
    this.timeout = timeout;
    this.child = launch(exe, [], { windowsHide: true, stdio: ["pipe", "pipe", "ignore"] });
    const fail = () => this.close();
    this.child.on("error", fail);
    this.child.on("exit", fail);
    this.child.stdin.on("error", fail);
    this.child.stdout.on("error", fail);
    this.child.stdout.on("end", fail);
    this.child.stdout.on("data", chunk => this.receive(chunk));
  }

  read(bytes) {
    if (!this.child || this.pending || !Buffer.isBuffer(bytes) || !bytes.length || bytes.length > maxReplay)
      return Promise.reject(Object.assign(Error("Unusable replay decoder request"), { code: "EDECODER" }));
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => this.close(), this.timeout);
      this.pending = { resolve, reject, timer, buffer: Buffer.alloc(4), offset: 0, header: true };
      const length = Buffer.alloc(4);
      length.writeUInt32LE(bytes.length);
      this.child.stdin.write(length);
      this.child.stdin.write(bytes);
    });
  }

  receive(chunk) {
    const job = this.pending;
    if (!job) return this.close();
    let pos = 0;
    if (job.header) {
      pos = chunk.copy(job.buffer, job.offset);
      job.offset += pos;
      if (job.offset !== 4) return;
      const size = job.buffer.readUInt32LE();
      if (size > maxOutput) return this.close();
      job.buffer = Buffer.allocUnsafe(size);
      job.header = false;
      job.offset = 0;
    }
    if (job.offset + chunk.length - pos > job.buffer.length) return this.close();
    job.offset += chunk.copy(job.buffer, job.offset, pos);
    if (job.offset !== job.buffer.length) return;
    let result;
    try {
      if (job.offset) result = JSON.parse(job.buffer.toString("utf8"));
    } catch { return this.close(); }
    this.pending = null;
    clearTimeout(job.timer);
    job.resolve(result);
  }

  close() {
    const job = this.pending;
    if (job) {
      this.pending = null;
      clearTimeout(job.timer);
      job.reject(Object.assign(Error("Replay reader interrupted"), { code: "EDECODER" }));
    }
    const child = this.child;
    if (child) {
      this.child = null;
      child.stdin.destroy();
      child.stdout.destroy();
      if (child.exitCode === null && !child.killed) child.kill();
    }
  }
}
