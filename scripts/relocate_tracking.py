"""Relocate this project's MLflow artifact URIs without modifying experiment data."""
import sqlite3
from pathlib import Path


def main():
    root = Path.cwd().resolve()
    db = root / "mlflow.db"
    if not db.exists() or not (root / "outputs/mlartifacts").exists():
        raise FileNotFoundError("Extract the tracking archive into the repository root first")
    new_prefix = (root / "outputs/mlartifacts").as_uri()
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT experiment_id, artifact_location FROM experiments").fetchall()
        for eid, location in rows:
            marker = "/outputs/mlartifacts"
            if marker not in location:
                continue
            old_prefix = location[:location.index(marker) + len(marker)]
            con.execute("UPDATE experiments SET artifact_location=replace(artifact_location,?,?) WHERE experiment_id=?",
                        (old_prefix, new_prefix, eid))
            con.execute("UPDATE runs SET artifact_uri=replace(artifact_uri,?,?) WHERE experiment_id=?",
                        (old_prefix, new_prefix, eid))
    print("Artifact URIs now point to", new_prefix)


if __name__ == "__main__":
    main()
