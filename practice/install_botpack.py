"""Install the optional Windows RLBot v5 botpack and its shared CPU Torch runtime."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PureWindowsPath
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen


LOCAL = Path(__file__).resolve().parent / ".local"
RECEIPT = ".norm-archive-sha256"


@dataclass(frozen=True)
class Release:
    repo: str
    tag: str
    root: str
    directory: str
    size: int
    digest: str
    required: tuple[str, ...]


# Match the two repositories installed together by the official v5 GUI.
# Nexto and Necto resolve ../../torch-archive from their bot directories.
TORCH = Release(
    "VirxEC/pytorch-archive", "r-1", "torch-archive", "torch-archive", 104955608,
    "ac228f5b25bb0caa4c8c378aeaa7ee5d9073c5d65945ac4c6f2ead6deae2aa05",
    ("torch/__init__.py", "torch/_C.cp312-win_amd64.pyd", "torch/lib/torch_cpu.dll"),
)
PACK = Release(
    "RLBot/botpack", "r-63", "bob_build_x86_64-windows", "botpack-r63", 938388508,
    "9748581cf8737e95b8ff10675c171e7ab34d3eb87a66264899ae8e2ebac4d0ed",
    ("buildinfo.toml", "Nexto/bot.toml", "Nexto/x86_64-pc-windows-msvc/nexto.exe"),
)


def download(release, archive):
    url = (f"https://github.com/{release.repo}/releases/download/{release.tag}/"
           "botpack_x86_64-windows.tar.xz")
    digest = sha256()
    remaining = release.size
    with urlopen(url, timeout=90) as source, archive.open("xb") as target:
        while chunk := source.read(1024 * 1024):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("Download exceeds the pinned release size.")
            digest.update(chunk)
            target.write(chunk)
    if remaining or digest.hexdigest() != release.digest:
        raise ValueError(f"{release.repo} failed release verification.")


def extract(release, archive, stage):
    """Copy regular files into a fresh directory. Never follow archive links."""
    stage.mkdir()
    with tarfile.open(archive, "r:xz") as package:
        for member in package:
            parts = member.name.rstrip("/").split("/")
            if (parts[0] != release.root or "\\" in member.name or ":" in member.name
                    or any(not p or p.endswith((" ", ".")) or PureWindowsPath(p).is_reserved()
                           for p in parts)
                    or not (member.isfile() or member.isdir())):
                raise ValueError(f"Unexpected archive member {member.name!r}")
            dest = stage.joinpath(*parts[1:])
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with package.extractfile(member) as source, dest.open("xb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
    if not all((stage / name).is_file() for name in release.required):
        raise ValueError(f"{release.repo} is missing required files.")
    with (stage / RECEIPT).open("x", encoding="ascii") as receipt:
        receipt.write(release.digest)


def install(release, local=LOCAL):
    local.mkdir(parents=True, exist_ok=True)
    destination = local / release.directory
    if destination.exists():
        receipt = destination / RECEIPT
        if (receipt.is_file() and receipt.read_text(encoding="ascii") == release.digest
                and all((destination / name).is_file() for name in release.required)):
            print(f"{release.repo} {release.tag} already installed.")
            return
        raise FileExistsError(f"Cannot verify the existing {destination}. Move it aside before retrying.")
    print(f"Installing {release.repo} {release.tag} ({release.size // 1000000} MB)...", flush=True)
    with TemporaryDirectory(dir=local) as tmp:
        archive, stage = Path(tmp) / "download.tar.xz", Path(tmp) / "unpacked"
        download(release, archive)
        extract(release, archive, stage)
        stage.rename(destination)


if __name__ == "__main__":
    try:
        install(TORCH)
        install(PACK)
        print("Botpack ready. No game or agents were started.")
    except (OSError, ValueError, tarfile.TarError) as error:
        raise SystemExit(f"Botpack installation failed. {error}")
