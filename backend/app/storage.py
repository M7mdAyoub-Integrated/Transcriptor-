import os
import re
import shutil
import stat
import unicodedata
import uuid
from pathlib import Path

RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.I)


def safe_name(name: str) -> str:
    """Display-safe base name; never used as a storage path."""
    name = re.split(r"[\\/]", name or "")[-1]
    name = "".join(c for c in unicodedata.normalize("NFC", name)
                   if unicodedata.category(c) not in ("Cc", "Cf", "Cs", "Co", "Cn"))
    name = re.sub(r'[<>:"|?*]', "_", name).strip(" .")
    if len(name) > 150:
        stem, dot, ext = name.rpartition(".")
        name = (stem[:140] + dot + ext[:9]) if dot else name[:150]
    return name or "recording"


def result_stem(name: str) -> str:
    stem = (name.rsplit(".", 1)[0].strip(" .") or "transcript")[:140]
    return "_" + stem if RESERVED.match(stem) else stem


def result_name(name: str, kind: str = "txt") -> str:
    return f"{result_stem(name)}.{kind}"


def is_link(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def remove_job_dir(root: Path, job_id: str) -> bool:
    """Delete exactly one app-owned UUID directory; never follows links."""
    uuid.UUID(job_id)
    path = root / job_id
    if is_link(root) or is_link(path) or not path.is_dir():
        return not path.exists()
    shutil.rmtree(path, ignore_errors=True)  # rmtree itself refuses junctions/symlinks
    return not path.exists()


def clean_stale(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    if is_link(root):
        raise RuntimeError("Job storage must not be a link")
    for child in root.iterdir():
        try:
            remove_job_dir(root, child.name)
        except ValueError:
            pass
