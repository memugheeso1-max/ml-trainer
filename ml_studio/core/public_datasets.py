from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd

HUB_API = "https://huggingface.co/api"
MAX_DATASET_BYTES = 100 * 1024 * 1024
SUPPORTED_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl", ".ndjson"}


def _read_json(url: str) -> object:
    request = Request(url, headers={"User-Agent": "ML-Studio-Dataset-Search/1.0"})
    with urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def search_public_datasets(query: str, limit: int = 20) -> list[dict]:
    """Search public dataset repositories on the Hugging Face Hub."""
    query = query.strip()
    if not query:
        return []
    params = urlencode({"search": query, "limit": min(max(limit, 1), 50), "sort": "downloads", "direction": "-1"})
    response = _read_json(f"{HUB_API}/datasets?{params}")
    if not isinstance(response, list):
        raise ValueError("The dataset catalog returned an unexpected response.")
    return [item for item in response if isinstance(item, dict) and item.get("id") and not item.get("private")]


def list_public_dataset_files(dataset_id: str) -> list[dict]:
    """List supported tabular files in a public dataset repository."""
    repo_id = quote(dataset_id.strip(), safe="/")
    if repo_id.count("/") != 1 or any(part in {"", ".", ".."} for part in repo_id.split("/")):
        raise ValueError("The dataset identifier is not valid.")
    url = f"{HUB_API}/datasets/{repo_id}/tree/main?recursive=true&expand=false"
    response = _read_json(url)
    if not isinstance(response, list):
        raise ValueError("The dataset file list was not returned in the expected format.")
    files = []
    for item in response:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        path = item.get("path", "")
        suffix = Path(path).suffix.casefold()
        if suffix in SUPPORTED_SUFFIXES:
            files.append({"path": path, "size": item.get("size")})
    return sorted(files, key=lambda item: item["path"].casefold())


def load_public_table(dataset_id: str, path: str) -> pd.DataFrame:
    """Download a small public CSV/TSV/JSON file and parse it as a DataFrame."""
    suffix = Path(path).suffix.casefold()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("This file type is not supported. Choose CSV, TSV, or JSON data.")
    if path.startswith("/") or ".." in Path(path).parts:
        raise ValueError("The dataset file path is not valid.")

    repo_id = quote(dataset_id.strip(), safe="/")
    file_path = quote(path, safe="/")
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{file_path}?download=true"
    request = Request(url, headers={"User-Agent": "ML-Studio-Dataset-Search/1.0"})
    try:
        with urlopen(request, timeout=60) as response:
            declared_size = response.headers.get("Content-Length")
            if declared_size and int(declared_size) > MAX_DATASET_BYTES:
                raise ValueError("This file is larger than the 100 MB in-app import limit. Download it from the dataset page and upload it instead.")
            content = response.read(MAX_DATASET_BYTES + 1)
    except HTTPError as exc:
        if exc.code in {401, 403}:
            raise ValueError("This dataset is gated or requires sign-in. Choose a public dataset or download it yourself and upload the file.") from exc
        raise ValueError(f"The dataset host returned HTTP {exc.code}.") from exc
    except URLError as exc:
        raise ValueError(f"Could not connect to the dataset host: {exc.reason}") from exc

    if len(content) > MAX_DATASET_BYTES:
        raise ValueError("This file is larger than the 100 MB in-app import limit. Download it from the dataset page and upload it instead.")
    from io import BytesIO

    buffer = BytesIO(content)
    if suffix == ".csv":
        frame = pd.read_csv(buffer)
    elif suffix == ".tsv":
        frame = pd.read_csv(buffer, sep="\t")
    elif suffix in {".jsonl", ".ndjson"}:
        frame = pd.read_json(buffer, lines=True)
    else:
        frame = pd.read_json(buffer)
    if frame.empty or not len(frame.columns):
        raise ValueError("The selected file did not contain any tabular rows and columns.")
    return frame
