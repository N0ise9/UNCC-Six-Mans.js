"""Build the optional Windows trainer without changing the machine's CUDA install."""
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT.parent / ".local"
SOURCE = LOCAL / "rocketgpu-src"
REVISION = "506bb8ab02909beedaab4cf6e510e1b59254e197"  # RocketGPU v1.4.1
# NVIDIA redistrib_12.8.1.json, windows-x86_64, matching the cu128 environment.
ARCHIVES = {
    "cuda_nvcc": ("12.8.93", "9fdc70b4271ed9aad4d64cd7076a7d96ec36512d074b9995fe638de669197391"),
    "cuda_cccl": ("12.8.90", "bd8548fa1ae82f92910bebc3079e14bd58c5a92aa64596d46bd610a478cb39d7"),
    "cuda_cudart": ("12.8.90", "4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b"),
}


def unpack(package, version, expected):
    name = f"{package}-windows-x86_64-{version}-archive"
    dest = LOCAL / "cuda128"
    archive = LOCAL / (package + ".zip")
    if not archive.exists():
        url = f"https://developer.download.nvidia.com/compute/cuda/redist/{package}/windows-x86_64/{name}.zip"
        with urllib.request.urlopen(url, timeout=90) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
    with archive.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch. Remove {archive} before retrying.")
    with ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            target = (dest / Path(member.filename).relative_to(name)).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise ValueError(member.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != member.file_size:
                with z.open(member) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def main():
    import torch
    if os.name != "nt" or torch.version.cuda != "12.8" or not torch.cuda.is_available():
        raise SystemExit("Use the Windows cu128 neural environment on an NVIDIA GPU")
    arch = "%d%d" % torch.cuda.get_device_capability()
    installer = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = output(installer, "-products", "*", "-version", "[17,18)", "-latest", "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "Microsoft.VisualStudio.Component.VC.CMake.Project", "-property", "installationPath")
    if not vs:
        raise SystemExit("Install Visual Studio 2022 C++ tools including CMake and Ninja")
    LOCAL.mkdir(exist_ok=True)
    if not SOURCE.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", "v1.4.1",
                        "https://github.com/thecosmicskye/RocketGPU.git", SOURCE], check=True)
    if (output("git", "-C", SOURCE, "rev-parse", "HEAD") != REVISION
            or output("git", "-C", SOURCE, "status", "--porcelain")):
        raise SystemExit("Expected an unmodified RocketGPU v1.4.1 source tree")
    for key, params in ARCHIVES.items():
        unpack(key, *params)
    subprocess.run([str(ROOT / "build.cmd"), vs, arch], check=True)


if __name__ == "__main__":
    main()
