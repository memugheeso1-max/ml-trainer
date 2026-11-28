from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_") or "project"


def list_projects(root: Path) -> list[dict]:
    if not root.exists():
        return []
    items = []
    for folder in root.iterdir():
        path = folder / "metadata.json"
        if path.exists():
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                items.append({"slug": folder.name, "name": meta.get("name", folder.name), "trained": bool(meta.get("model_summary")), "created_at": meta.get("created_at", "")})
            except (OSError, json.JSONDecodeError):
                continue
    return sorted(items, key=lambda item: item.get("created_at", ""), reverse=True)


def create_project(root: Path, name: str, description: str) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    slug = slugify(name)
    folder, i = root / slug, 2
    while folder.exists():
        folder, i = root / f"{slug}_{i}", i + 1
    folder.mkdir()
    project = {"name": name, "slug": folder.name, "description": description, "created_at": datetime.now(timezone.utc).isoformat(), "target": None, "dataset": None, "trained": None}
    save_project(root, project)
    return project


def save_project(root: Path, project: dict) -> None:
    folder = root / project["slug"]
    folder.mkdir(parents=True, exist_ok=True)
    dataset = project.get("dataset")
    if dataset is not None:
        dataset.to_csv(folder / "dataset.csv", index=False)
    trained = project.get("trained")
    if trained:
        joblib.dump(trained["pipeline"], folder / "model.joblib")
        project["metrics"] = trained.get("metrics", [])
        project["model_summary"] = {k: v for k, v in trained.items() if k not in {"pipeline", "metrics"}}
        (folder / "metrics.json").write_text(json.dumps(trained.get("metrics", []), indent=2, default=str), encoding="utf-8")
    meta = {k: v for k, v in project.items() if k not in {"dataset", "trained"}}
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def load_project(root: Path, slug: str) -> dict:
    folder = root / slug
    project = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    project["slug"] = slug
    dataset_path = folder / "dataset.csv"
    project["dataset"] = pd.read_csv(dataset_path) if dataset_path.exists() else None
    summary = project.get("model_summary")
    model_path = folder / "model.joblib"
    project["trained"] = ({**summary, "pipeline": joblib.load(model_path), "metrics": project.get("metrics", [])} if summary and model_path.exists() else None)
    return project


def _project_folder(root: Path, slug: str) -> Path:
    base = root.resolve()
    folder = (base / slug).resolve()
    if folder == base or folder.parent != base:
        raise ValueError("Invalid project folder.")
    return folder


def rename_project(root: Path, slug: str, name: str) -> None:
    folder = _project_folder(root, slug)
    metadata_path = folder / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["name"] = name.strip()
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def delete_trained_model(root: Path, slug: str) -> None:
    folder = _project_folder(root, slug)
    metadata_path = folder / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    (folder / "model.joblib").unlink(missing_ok=True)
    (folder / "metrics.json").unlink(missing_ok=True)
    metadata.pop("model_summary", None)
    metadata.pop("metrics", None)
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def delete_project(root: Path, slug: str) -> None:
    folder = _project_folder(root, slug)
    if folder.exists():
        shutil.rmtree(folder)
