"""Load the two published LeWM modules from a verified stable-worldmodel 0.1.1 wheel."""
import hashlib
import importlib.util
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


WHEEL = "https://files.pythonhosted.org/packages/85/77/933c8d5f3b2e0f31966aa02eacef39bc90b548aa2e816f81e7a394624c83/stable_worldmodel-0.1.1-py3-none-any.whl"
WHEEL_SHA = "00eaabd9e046e6364b3d1db47e5b365a0f628aea3a9376d6a407f75cbbbd2ef5"
SOURCES = {
    "lewm.py": "eb259214252af0b01d309044e632cd95ada06e0bb5ef0383102f03699b64a5cb",
    "module.py": "3a6209baf30c11f77a5f6637282a1821fc62cea827438a97b23933caab51d8c7",
}


def verified(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Published LeWM file SHA-256 mismatch.")
    return data


@lru_cache(maxsize=1)
def load_official_modules():
    folder = "stable_worldmodel/wm/lewm/"
    try:
        package = distribution("stable-worldmodel")
    except PackageNotFoundError:
        package = None
    if package is not None and package.version == "0.1.1":
        sources = {name: package.locate_file(folder + name).read_bytes() for name in SOURCES}
    else:
        # The V1.0 recovery archive can supply the exact upstream wheel offline.
        cache = Path(__file__).resolve().parents[1] / "local_inputs/reacher" / WHEEL.rsplit("/", 1)[1]
        if not cache.is_file():
            cache = Path.home() / ".cache/lewm-stage1" / f"{WHEEL_SHA}.whl"
        if not cache.exists():
            with urlopen(WHEEL, timeout=90) as response:
                downloaded = verified(response.read(), WHEEL_SHA)
            cache.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=cache.parent) as staging:
                tmp = Path(staging) / "wheel"
                tmp.write_bytes(downloaded)
                tmp.replace(cache)
        with ZipFile(BytesIO(verified(cache.read_bytes(), WHEEL_SHA))) as wheel:
            sources = {name: wheel.read(folder + name) for name in SOURCES}
    modules = []
    with TemporaryDirectory() as temp:
        for name, data in sources.items():
            path = Path(temp) / name
            path.write_bytes(verified(data.replace(b"\r\n", b"\n"), SOURCES[name]))
            spec = importlib.util.spec_from_file_location("stage1_official_" + path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
    return tuple(modules)
