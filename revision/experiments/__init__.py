import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


@contextmanager
def local_data(source=None):
    source = source or os.environ.get("FIELDNET_REVISION_DATA")
    path = Path(source or Path(__file__).resolve().parents[1]).expanduser().resolve()
    if path.is_dir():
        yield path
        return
    with TemporaryDirectory() as folder:
        with ZipFile(path) as archive:
            for item in archive.infolist():
                name = Path(item.filename)
                if name == Path("sha256.txt") or name.parent in (
                    Path("inputs"), Path("reference")
                ):
                    archive.extract(item, folder)
        yield Path(folder)
