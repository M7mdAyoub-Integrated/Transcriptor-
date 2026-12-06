"""Save a restore point of the app: its code, settings, built page and scripts in one zip under backups\\.

  python scripts\\snapshot.py <label>      ->  backups\\app-<date>-<label>.zip      (go back with scripts\\restore.ps1)

Not included, because they are large and a restore point does not change them: the speech models, the Python
environment (its exact package versions are in backend\\requirements.txt, which is included), recordings,
transcripts and test data. The zip also lists the models the settings point to, with sizes, so a restore can tell
whether they are still there."""
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = ["backend", "frontend", "scripts", "NETLIFY_READY", "README.md", "BENCHMARK.md", "FINAL_PLAN.md", "Setup.bat",
        "Start.bat", "Stop.bat", "BuildFrontend.bat", ".gitignore"]
SKIP = {"__pycache__", "node_modules", ".pytest_cache"}


def files():
    for name in KEEP:
        top = ROOT / name
        if top.is_file():
            yield top
        elif top.is_dir():
            for p in sorted(top.rglob("*")):
                if p.is_file() and not SKIP & set(p.relative_to(ROOT).parts):
                    yield p


def main(label):
    cfg = json.loads((ROOT / "backend" / "config.json").read_text(encoding="utf-8"))
    models = [cfg["model_path"], *(cfg.get("language_models") or {}).values(),
              *[v for k, v in (cfg.get("speakers") or {}).items() if k in ("segmentation", "embedding")]]
    listing = {m: sorted((p.name, p.stat().st_size) for p in (ROOT / m).iterdir()) if (ROOT / m).is_dir()
               else (ROOT / m).stat().st_size for m in models}
    out = ROOT / "backups" / f"app-{time.strftime('%Y-%m-%d')}-{label}.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        n = 0
        for p in files():
            z.write(p, p.relative_to(ROOT).as_posix())
            n += 1
        z.writestr("backups/MODELS.json", json.dumps(listing, indent=1))
    print(out, n, "files", round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "manual")
