"""Create the source-only, sub-10MB reproducibility distribution."""

import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent
WORKSPACE = Path("/home/ziyang/workspace-whk-new")
PACKAGE_NAME = "PJ7_REPRO_SOURCE_20261111"
OUTPUT_ZIP = WORKSPACE / f"{PACKAGE_NAME}.zip"

SOURCE_PATTERNS = ["*.py", "*.sh", "*.md", "*.txt", "*.cjs", "*.template.html"]
EXCLUDE_NAMES = {
    "PJ7_PROGRESS_PRESENTATION.html",
    "PJ7_VIDEO_SHOWCASE.html",
}

REFERENCE_FILES = {
    "baseline/config.json": "outputs/act-push-t-50/config.json",
    "baseline/metrics.jsonl": "outputs/act-push-t-50/metrics.jsonl",
    "baseline/results.json": "outputs/act-push-t-50/eval-final-rerun/results.json",
    "baseline/data-preparation.json": "outputs/push_t/data-preparation.json",
    "baseline/expert-evaluation.json": "outputs/push_t/expert-rerun.json",
    "shapemix/config.json": "outputs/act-shape-mix-90/config.json",
    "shapemix/metrics.jsonl": "outputs/act-shape-mix-90/metrics.jsonl",
    "shapemix/results.json": "outputs/act-shape-mix-90/eval-final/results.json",
    "shapemix/data-preparation.json": "outputs/shape_mix/data-preparation.json",
    "randomized/config.json": "outputs/act-push-t-random-120/config.json",
    "randomized/metrics.jsonl": "outputs/act-push-t-random-120/metrics.jsonl",
    "randomized/results.json": "outputs/act-push-t-random-120/eval/results.json",
    "randomized/data-preparation.json": "outputs/push_t_random/data-preparation.json",
}


def copy_sources(destination):
    seen = set()
    for pattern in SOURCE_PATTERNS:
        for source in ROOT.glob(pattern):
            if source.name in EXCLUDE_NAMES or source.name in seen or not source.is_file():
                continue
            shutil.copy2(source, destination / source.name)
            seen.add(source.name)
    shutil.copytree(ROOT / "patches", destination / "patches")


def copy_references(destination):
    for relative, source_name in REFERENCE_FILES.items():
        source = ROOT / source_name
        if not source.is_file():
            raise FileNotFoundError(source)
        target = destination / "reference_results" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def write_manifest(destination):
    lines = []
    for path in sorted(destination.rglob("*")):
        if path.is_file() and path.name != "MANIFEST_SHA256.txt":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.relative_to(destination).as_posix()}")
    (destination / "MANIFEST_SHA256.txt").write_text("\n".join(lines) + "\n")


def main():
    if OUTPUT_ZIP.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {OUTPUT_ZIP}")
    with tempfile.TemporaryDirectory(prefix="pj7-repro-", dir=WORKSPACE) as temporary:
        package = Path(temporary) / PACKAGE_NAME
        package.mkdir()
        copy_sources(package)
        copy_references(package)
        write_manifest(package)
        with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    archive.write(path, (Path(PACKAGE_NAME) / path.relative_to(package)).as_posix())
    size = OUTPUT_ZIP.stat().st_size
    if size >= 10 * 1024 * 1024:
        raise RuntimeError(f"Archive exceeds 10 MiB: {size}")
    print(f"Built {OUTPUT_ZIP} ({size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
