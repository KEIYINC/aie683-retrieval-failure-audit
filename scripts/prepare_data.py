"""Reuse local SciFact, or download canonical BEIR archives; never overwrite data."""
import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import sha256_file, load_dataset

BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--scifact-local", type=Path)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in ["scifact", "nfcorpus"]:
        target = args.data_dir / name
        url = BASE + name + ".zip"
        if not target.exists():
            if name == "scifact" and args.scifact_local:
                shutil.copytree(args.scifact_local, target)
            else:
                archive = args.data_dir / (name + ".zip")
                if not archive.exists():
                    urllib.request.urlretrieve(url, archive)
                with zipfile.ZipFile(archive) as z:
                    for member in z.infolist():
                        dest = (args.data_dir / member.filename).resolve()
                        if not dest.is_relative_to(args.data_dir.resolve()):
                            raise ValueError("Unsafe archive path")
                    z.extractall(args.data_dir)
        *_, audit = load_dataset(target)
        manifest[name] = {"source_url": url, "checksums": audit["checksums"]}
        print(name, json.dumps(audit), flush=True)
    Path("outputs/results").mkdir(parents=True, exist_ok=True)
    Path("outputs/results/data_sources.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
