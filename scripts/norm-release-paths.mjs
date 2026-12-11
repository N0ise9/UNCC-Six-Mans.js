import path from "node:path";
import { fileURLToPath } from "node:url";

// Anchor every NormJS packaging output to the checkout containing the build scripts,
// not to the shell's current directory. No separate executable staging folder.
export const rootDirectory = path.resolve(fileURLToPath(new URL("../", import.meta.url)));
export const releaseDirectory = path.join(rootDirectory, "release");
export const seaDirectory = path.join(releaseDirectory, "sea");
export const packageDirectory = path.join(releaseDirectory, "windows-portable");
