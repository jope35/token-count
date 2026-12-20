import hashlib
import json
import os
import subprocess
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from scripts.fetch_tokenizers import KIMI_TOKENIZERS, TOKENIZERS
from tokencount.corpus import Sample
from tokencount.json_prefix import is_json_record_prefix
from tokencount.models import Model

RUNS_DIR = "results/runs"
_RECORD_KEYS = {
    "timestamp",
    "file",
    "sha256",
    "file_type",
    "chars",
    "count",
    "output",
    "error",
}
_TOKENIZER_REVISIONS = {
    row[0]: row[2] for row in TOKENIZERS + KIMI_TOKENIZERS
}


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


def _run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{timestamp}-{uuid.uuid4().hex}"


def _write_metadata(run_dir: str, metadata: dict) -> None:
    path = Path(run_dir) / "run.json"
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_metadata(run_dir: str) -> dict:
    return json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))


def _tokenizer_metadata(model: Model) -> dict:
    file = model.tokenizer_file
    digest = None
    revision = None
    if file is not None:
        path = Path(file)
        if path.is_dir():
            files = sorted(
                (item for item in path.rglob("*") if item.is_file()),
                key=lambda item: item.relative_to(path).as_posix(),
            )
            hashes = {
                item.relative_to(path).as_posix(): hashlib.sha256(
                    item.read_bytes()
                ).hexdigest()
                for item in files
            }
            serialized = json.dumps(hashes, sort_keys=True, separators=(",", ":"))
            digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            local_name = path.name
        else:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            local_name = path.stem
        revision = _TOKENIZER_REVISIONS.get(local_name)
    return {
        "provider": model.provider,
        "model": model.model,
        "strategy": model.strategy,
        "file": file,
        "hash": digest,
        "revision": revision,
    }


def create_run(
    samples: list[Sample],
    models: list[Model],
    command_line: list[str],
    runs_dir: str | None = None,
) -> str:
    root = RUNS_DIR if runs_dir is None else runs_dir
    while True:
        run_id = _run_id()
        run_dir = os.path.join(root, run_id)
        metadata = {
            "run_id": run_id,
            "started_at": utc_timestamp(),
            "ended_at": None,
            "status": "running",
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "command_line": command_line,
            "inputs": [
                {"file": sample.path, "sha256": sample.sha256} for sample in samples
            ],
            "tokenizers": [_tokenizer_metadata(model) for model in models],
        }
        os.makedirs(root, exist_ok=True)
        try:
            os.mkdir(run_dir)
            break
        except FileExistsError:
            continue

    _write_metadata(run_dir, metadata)
    return run_dir


def finish_run(run_dir: str, status: str) -> None:
    metadata = read_metadata(run_dir)
    if metadata["status"] != "running":
        raise ValueError(f"run is not running: {run_dir}")
    if status not in {"complete", "failed"}:
        raise ValueError(f"invalid run status: {status}")
    metadata["status"] = status
    metadata["ended_at"] = utc_timestamp()
    _write_metadata(run_dir, metadata)


def result_filename(provider: str, model: str, strategy: str) -> str:
    parts = (provider, model, strategy)
    return "__".join(quote(part, safe="") for part in parts) + ".jsonl"


def append_record(run_dir: str, result_file: str, record: dict) -> None:
    metadata = read_metadata(run_dir)
    if metadata["status"] != "running":
        raise ValueError(f"run is not running: {run_dir}")
    missing = _RECORD_KEYS - record.keys()
    if missing:
        raise ValueError(f"record missing required keys: {sorted(missing)}")
    timestamp = record["timestamp"]
    if not isinstance(timestamp, str):
        raise ValueError("record timestamp must be an aware UTC datetime")
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    offset = parsed.utcoffset()
    if offset is None or offset != timedelta(0):
        raise ValueError("record timestamp must be an aware UTC datetime")
    path = Path(run_dir) / result_file
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _has_valid_metadata_shape(metadata) -> bool:
    if not isinstance(metadata, dict):
        return False
    required = {
        "run_id",
        "started_at",
        "ended_at",
        "status",
        "git_commit",
        "command_line",
        "inputs",
        "tokenizers",
    }
    if not required <= metadata.keys():
        return False
    for key in ("run_id", "started_at", "status", "git_commit"):
        if not isinstance(metadata[key], str):
            return False
    if metadata["ended_at"] is not None and not isinstance(
        metadata["ended_at"], str
    ):
        return False
    if metadata["status"] not in {"running", "complete", "failed"}:
        return False
    if not isinstance(metadata["command_line"], list) or not all(
        isinstance(item, str) for item in metadata["command_line"]
    ):
        return False
    if not isinstance(metadata["inputs"], list) or not isinstance(
        metadata["tokenizers"], list
    ):
        return False
    for entry in metadata["inputs"]:
        if not isinstance(entry, dict) or not {"file", "sha256"} <= entry.keys():
            return False
        if not all(isinstance(entry[key], str) for key in ("file", "sha256")):
            return False
    tokenizer_keys = {"provider", "model", "strategy", "file", "hash", "revision"}
    for entry in metadata["tokenizers"]:
        if not isinstance(entry, dict) or not tokenizer_keys <= entry.keys():
            return False
        if not all(
            isinstance(entry[key], str) for key in ("provider", "model", "strategy")
        ):
            return False
        if any(
            entry[key] is not None and not isinstance(entry[key], str)
            for key in ("file", "hash", "revision")
        ):
            return False
    return True


def load_records(run_dir: str) -> list[dict]:
    metadata = read_metadata(run_dir)
    tokenizers = {
        result_filename(entry["provider"], entry["model"], entry["strategy"]): entry
        for entry in metadata["tokenizers"]
    }
    records = []
    for path in sorted(Path(run_dir).glob("*.jsonl")):
        entry = tokenizers[path.name]
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    if (
                        metadata["status"] == "failed"
                        and not line.endswith("\n")
                        and is_json_record_prefix(line)
                    ):
                        break
                    raise
                for key in ("provider", "model", "strategy"):
                    record[key] = entry[key]
                records.append(record)
    return records


def latest_run_dir(runs_dir: str | None = None) -> str:
    root = Path(RUNS_DIR if runs_dir is None else runs_dir)
    finished = []
    for path in root.iterdir():
        if not path.is_dir() or not (path / "run.json").is_file():
            continue
        try:
            metadata = read_metadata(str(path))
        except json.JSONDecodeError:
            continue
        if not _has_valid_metadata_shape(metadata):
            continue
        if metadata["ended_at"] is None:
            continue
        started_at = datetime.fromisoformat(
            metadata["started_at"].replace("Z", "+00:00")
        )
        if started_at.utcoffset() is None:
            raise ValueError(
                f"started_at must be timezone-aware: {metadata['started_at']}"
            )
        finished.append(((started_at, metadata["run_id"]), path))
    if not finished:
        raise FileNotFoundError(f"no finished run found in {root}")
    return str(max(finished, key=lambda item: item[0])[1])


def load_samples(run_dir: str) -> list[Sample]:
    samples = []
    for entry in read_metadata(run_dir)["inputs"]:
        path = entry["file"]
        data = Path(path).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"input hash mismatch: {path}")
        text = data.decode("utf-8")
        samples.append(
            Sample(
                path=path,
                file_type=Path(path).parent.name,
                name=Path(path).name,
                sha256=entry["sha256"],
                chars=len(text),
                text=text,
            )
        )
    return samples
