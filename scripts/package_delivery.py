"""Package the progress PDF, repository instructions and original tracking evidence."""
import csv
import hashlib
import json
import shutil
import sqlite3
import subprocess
import tempfile
import zipfile
from pathlib import Path


REPOSITORY = "https://github.com/KEIYINC/aie683-retrieval-failure-audit"
PDF_NAME = "AIE683_Progress_Report_Umut_Eren_Keiyinci.pdf"
ZIP_NAME = "AIE683_Progress_Report_Keiyinci_2026-12-03.zip"
PRIVATE_NOTES = {
    "independent_paper_qa.md", "interface_check.json", "proposal_provenance.md",
    "publication_verification.json", "compact_report_verification.json",
    "source_verification.md",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root, check=True)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    with (root / "outputs/results/run_registry.csv").open() as f:
        registry = list(csv.DictReader(f))
    run_ids = {row["run_id"] for row in registry}
    assert len(run_ids) == len(registry), "Duplicate evaluation run IDs"
    out = root / "deliverables/2026-12-03"
    out.mkdir(parents=True, exist_ok=True)
    members = [PDF_NAME, "README.txt", "mlflow_tracking.zip"]
    unexpected = set(p.name for p in out.iterdir()) - set(members + [ZIP_NAME])
    assert not unexpected, f"Archive previous delivery files before packaging: {unexpected}"
    shutil.copy2(root / "paper/progress_report.pdf", out / PDF_NAME)
    (out / "README.txt").write_text(f"""AIE683 Machine Learning - Research Project Progress Report
Umut Eren Keiyinci | Instructor: Dr. Hakan Emekci

Report: {PDF_NAME}
Code, environment lock, tests, query splits and checked result tables:
{REPOSITORY}
Source commit: {commit}

The repository README gives the complete reproduction and PDF build commands.
The report is a progress draft; experiments proposed for the final paper are
identified as unfinished.

Original experiment records: mlflow_tracking.zip
This contains the MLflow SQLite database, parameters, metrics, per-query run
evidence and scientific report artifacts. The registry contains {len(run_ids)}
model-condition evaluations. Raw benchmark corpora are downloaded separately
using the repository's data preparation script.

To inspect the saved MLflow records, clone the repository, check out the source
commit above, and extract mlflow_tracking.zip into the repository root. Then run:

uv sync --frozen --python 3.12.14
uv run python scripts/relocate_tracking.py
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

Open http://127.0.0.1:5000 locally. Relocation changes artifact path prefixes
only; original run IDs, parameters and metrics remain intact.
""", encoding="utf-8")
    with tempfile.TemporaryDirectory() as temporary:
        backup = Path(temporary) / "mlflow.db"
        with sqlite3.connect(
            f"file:{root / 'mlflow.db'}?mode=ro", uri=True
        ) as source, sqlite3.connect(backup) as destination:
            source.backup(destination)
            finished = {r[0] for r in destination.execute(
                "SELECT run_uuid FROM runs WHERE status='FINISHED'"
            )}
        assert run_ids <= finished, "Missing or unfinished original evaluations"
        artifacts = root / "outputs/mlartifacts"
        for run_id in run_ids:
            for name in ("run_evidence.json", "dataset_audit.json"):
                assert (artifacts / run_id / "artifacts" / name).is_file(), (run_id, name)
        with zipfile.ZipFile(out / "mlflow_tracking.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.write(backup, "mlflow.db")
            for p in sorted(artifacts.rglob("*")):
                if (p.is_file() and p.name not in PRIVATE_NOTES
                        and not any(part.startswith(".") for part in p.relative_to(artifacts).parts)):
                    z.write(p, p.relative_to(root))
        with zipfile.ZipFile(out / "mlflow_tracking.zip") as z:
            assert z.testzip() is None
            tracking_members = len(z.namelist())
    with zipfile.ZipFile(out / ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as z:
        for name in members:
            z.write(out / name, name)
    with zipfile.ZipFile(out / ZIP_NAME) as z:
        assert z.testzip() is None
        assert z.namelist() == members
        assert hashlib.sha256(z.read(PDF_NAME)).hexdigest() == sha(root / "paper/progress_report.pdf")
    assert (out / ZIP_NAME).stat().st_size < 100_000_000
    verification = {
        "git_commit": commit, "repository_url": REPOSITORY,
        "pdf_sha256": sha(out / PDF_NAME), "zip_sha256": sha(out / ZIP_NAME),
        "zip_bytes": (out / ZIP_NAME).stat().st_size, "zip_members": members,
        "tracking_members": tracking_members, "finished_tracking_runs": len(finished),
        "evaluation_runs": len(run_ids), "zip_crc_check_passed": True,
        "under_portal_100MB_limit": True, "contains_raw_datasets": False,
    }
    checks = root / "outputs/local_checks"
    checks.mkdir(parents=True, exist_ok=True)
    (checks / "delivery_verification.json").write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
