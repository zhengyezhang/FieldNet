import hashlib
import shutil
import time
import zipfile
from pathlib import Path

import requests

FILES = {
    "IA": (
        "Reconstructed%203D%20microstructure%20-%20IA%20alloy.zip",
        3286221579,
        "da7ec736ea2a26a83c8c867a942d4681",
    ),
    "NoIA": (
        "Reconstructed%203D%20microstructure%20-%20No%20IA%20alloy.zip",
        3644168287,
        "743867243e89407bad4c342bf44a7f73",
    ),
}


def retrieve(url, target, length, checksum):
    partial = target.with_suffix(".part")
    if not target.exists():
        for trial in range(6):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == length:
                break
            try:
                with requests.get(
                    url,
                    stream=True,
                    timeout=(25, 150),
                    headers={
                        "Range": f"bytes={offset}-",
                        "Accept-Encoding": "identity",
                    },
                ) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        if not response.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        ):
                            raise ValueError("Range mismatch")
                    else:
                        offset = 0
                    with partial.open("ab" if offset else "wb") as handle:
                        for chunk in response.iter_content(2**20):
                            handle.write(chunk)
                if partial.stat().st_size == length:
                    break
            except requests.RequestException:
                if trial == 5:
                    raise
                time.sleep(5 * (trial + 1))
        if partial.stat().st_size != length:
            raise OSError(f"Incomplete download of {target.name}")
        source = partial
    else:
        source = target
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "md5").hexdigest()
    if digest != checksum:
        raise ValueError(f"Checksum failed for {source}")
    if source != target:
        source.replace(target)


def fetch(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for name, (file, size, checksum) in FILES.items():
        path = folder / f"{name}.dream3d"
        if path.exists():
            continue
        archive = folder / f"{name}.zip"
        print(f"Obtaining {name} from Zenodo", flush=True)
        retrieve(
            "https://zenodo.org/api/records/19226606/files/" + file + "/content",
            archive,
            size,
            checksum,
        )
        with zipfile.ZipFile(archive) as z:
            (item,) = [x for x in z.namelist() if x.endswith(".dream3d")]
            with z.open(item) as stream, path.with_suffix(".tmp").open("wb") as out:
                shutil.copyfileobj(stream, out, 2**20)
            path.with_suffix(".tmp").replace(path)
