"""Where the HIVEX environment players come from.

Each environment's Unity project (private) builds its player with a GitHub workflow when a
version tag ``v<major>.<minor>.<patch>`` is pushed, and publishes it as a release on the
public repository https://github.com/hivex-research/hivex-environments:

    release ``<Name>-v<version>``, assets ``Hivex_<Name>_win.zip`` and ``Hivex_<Name>_linux.zip``

Each zip holds one folder, ``Hivex_<Name>_<os>/``, with the player inside (``Hivex_<Name>.exe``
or ``Hivex_<Name>.x86_64``). :func:`environment_path` returns that folder for this machine,
downloading and unpacking it into the cache on first use. ML-Agents accepts the folder as
``env_path`` and finds the executable in it.

Cache: ``~/.hivex/environments/Hivex_<Name>/<version>/Hivex_<Name>_<os>`` (``HIVEX_ENVIRONMENTS_CACHE``
moves it). A player built locally wins over the download when ``HIVEX_ENVIRONMENTS_DIR`` holds a
``Hivex_<Name>_<os>`` folder; a training config can also name a player directly with ``env_path``.

Command line: ``python -m hivex.environments <Name> <version>`` prints the folder (and fetches it).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

RELEASES_URL = "https://github.com/hivex-research/hivex-environments/releases/download"

ENVIRONMENT_NAMES = (
    "AerialWildfireSuppression",
    "DroneBasedReforestation",
    "OceanPlasticCollection",
    "WildfireResourceManagement",
    "WindFarmControl",
)


# The players whose agents can observe through cameras. Every other player, and these with
# `visual_observations` 0, needs no graphics device: it should run with -nographics, because a
# player that renders in batch mode draws every frame for nobody and grows with every frame it
# draws (the wildfire player's 160k tree particles: +25 MB per step, 20 GB in an hour).
CAMERA_ENVIRONMENTS = ("AerialWildfireSuppression", "DroneBasedReforestation")


def needs_graphics(env_path: str, env_parameters: Optional[dict] = None) -> bool:
    """Whether the player at ``env_path`` must render: a camera environment whose
    ``visual_observations`` parameter is not 0 (a list counts if any value is not 0)."""
    if not any(name in str(env_path) for name in CAMERA_ENVIRONMENTS):
        return False
    visual = (env_parameters or {}).get("visual_observations", 1)
    values = visual if isinstance(visual, (list, tuple)) else [visual]
    return any(float(v) != 0 for v in values)


def platform_suffix() -> str:
    """``win`` or ``linux``: the player flavour published for this machine."""
    if sys.platform.startswith("win"):
        return "win"
    if sys.platform.startswith("linux"):
        return "linux"
    raise RuntimeError(
        f"no HIVEX player is published for {sys.platform}; players exist for Windows and Linux"
    )


def release_tag(name: str, version: str) -> str:
    return f"{name}-v{version}"


def asset_url(name: str, version: str, suffix: Optional[str] = None) -> str:
    suffix = suffix or platform_suffix()
    return f"{RELEASES_URL}/{release_tag(name, version)}/Hivex_{name}_{suffix}.zip"


def cache_dir() -> Path:
    return Path(os.environ.get("HIVEX_ENVIRONMENTS_CACHE", Path.home() / ".hivex" / "environments"))


def player_executable(folder: Path) -> Optional[Path]:
    """The player inside ``folder`` (``*.exe`` on Windows, ``*.x86_64`` on Linux), or None."""
    pattern = "*.exe" if platform_suffix() == "win" else "*.x86_64"
    found = [p for p in folder.glob(pattern) if "UnityCrashHandler" not in p.name]
    return found[0] if found else None


def environment_path(name: str, version: str, quiet: bool = False) -> Path:
    """Folder holding the ``name`` player at ``version`` for this machine, fetched on first use."""
    if name not in ENVIRONMENT_NAMES:
        raise ValueError(f"unknown environment {name!r}; known: {', '.join(ENVIRONMENT_NAMES)}")
    suffix = platform_suffix()
    folder_name = f"Hivex_{name}_{suffix}"

    local_root = os.environ.get("HIVEX_ENVIRONMENTS_DIR")
    if local_root:
        local = Path(local_root) / folder_name
        if player_executable(local) is not None:
            if not quiet:
                print(f"[hivex] {name}: local player {local} (HIVEX_ENVIRONMENTS_DIR)")
            return local

    folder = cache_dir() / f"Hivex_{name}" / version / folder_name
    if player_executable(folder) is None:
        _fetch(name, version, suffix, folder, quiet)
    exe = player_executable(folder)
    if exe is None:
        raise RuntimeError(f"no player found in {folder} after unpacking {asset_url(name, version, suffix)}")
    if suffix == "linux":
        exe.chmod(exe.stat().st_mode | 0o111)
    return folder


def _fetch(name: str, version: str, suffix: str, folder: Path, quiet: bool) -> None:
    url = asset_url(name, version, suffix)
    folder.parent.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"[hivex] {name} v{version}: downloading {url}")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        zip_path = Path(tmp) / "player.zip"
        try:
            with urllib.request.urlopen(url) as response, open(zip_path, "wb") as out:
                shutil.copyfileobj(response, out)
        except urllib.error.HTTPError as e:
            raise RuntimeError(
                f"could not download {url} ({e.code}): is {release_tag(name, version)} a published release?"
            ) from e
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        unpacked = Path(tmp) / folder.name
        if player_executable(unpacked) is None:
            raise RuntimeError(f"{url} does not contain {folder.name}/ with a player")
        if folder.exists():
            shutil.rmtree(folder)
        shutil.move(str(unpacked), str(folder))
    if not quiet:
        print(f"[hivex] {name} v{version}: ready at {folder}")


def resolve_env_path(config: dict, root: Optional[Path] = None) -> str:
    """The ``env_path`` for a training config.

    ``env_path`` in the config (absolute, or relative to ``root``) names a player directly;
    otherwise ``environment: {name, version}`` is resolved with :func:`environment_path`.
    """
    env_path = config.get("env_path")
    if env_path:
        path = Path(env_path)
        if not path.is_absolute() and root is not None:
            path = Path(root) / env_path.lstrip("/\\")
        return str(path)
    env = config.get("environment")
    if not env or "name" not in env or "version" not in env:
        raise ValueError(
            "the config needs either env_path or environment: {name: <Name>, version: <x.y.z>}"
        )
    return str(environment_path(env["name"], str(env["version"])))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(f"usage: python -m hivex.environments <{'|'.join(ENVIRONMENT_NAMES)}> <version>")
    print(environment_path(sys.argv[1], sys.argv[2]))
