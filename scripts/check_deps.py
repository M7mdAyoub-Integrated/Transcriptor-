import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

for line in (Path(__file__).parents[1] / "backend" / "requirements.txt").read_text().split():
    name, _, want = line.partition("==")
    try:
        if version(name) != want:
            sys.exit(1)
    except PackageNotFoundError:
        sys.exit(1)
