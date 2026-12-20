import csv
import json
import os
from pathlib import Path

from tokencount import storage
from tokencount.corpus import load_entries
from tokencount.models import REGISTRY

CSV_COLUMNS = [
    "timestamp",
    "provider",
    "model",
    "strategy",
    "file",
    "file_type",
    "sha256",
    "chars",
    "tokens",
    "note",
]


def dedup_key(row: dict) -> tuple:
    return (row["model"], row["strategy"], row["file"], row["sha256"])


def _note_rank(note: str) -> int:
    if note.startswith("error:"):
        return 0
    if note.startswith("missing key"):
        return 1
    return 2


def _latest_rows(rows: list) -> list:
    # For a given (model, strategy, file), only the newest record counts.
    # A repeated input replaces its stale-sha row instead of stacking counts.
    latest = {}
    for row in rows:
        key = (row["model"], row["strategy"], row["file"])
        if key not in latest or row["timestamp"] >= latest[key]["timestamp"]:
            latest[key] = row
    return list(latest.values())


def derived_rows(run_dir: str) -> list[dict]:
    rows = []
    for record in storage.load_records(run_dir):
        error = record["error"]
        note = ""
        if error is not None:
            if error["kind"] == "missing_key":
                note = error["message"]
            elif error["kind"] == "unsupported_model":
                note = "n/a"
            else:
                note = f"error: {error['message']}"
        count = record["count"]
        rows.append(
            {
                "timestamp": record["timestamp"],
                "provider": record["provider"],
                "model": record["model"],
                "strategy": record["strategy"],
                "file": record["file"],
                "file_type": record["file_type"],
                "sha256": record["sha256"],
                "chars": str(record["chars"]),
                "tokens": "" if count is None else str(count),
                "note": note,
            }
        )
    return rows


def pivot(rows: list, models: list = None, file_types: list = None) -> tuple:
    if models is None:
        models = [m.model for m in REGISTRY]
    if file_types is None:
        file_types = []
        for entry in load_entries():
            if entry.file_type not in file_types:
                file_types.append(entry.file_type)
    sums = {m: {} for m in models}
    notes = {m: {} for m in models}
    for row in _latest_rows(rows):
        model, file_type = row["model"], row["file_type"]
        if model not in sums or file_type not in file_types:
            continue
        try:
            sums[model][file_type] = sums[model].get(file_type, 0) + int(row["tokens"])
        except (ValueError, TypeError):
            pass
        if row["note"]:
            cell_notes = notes[model].setdefault(file_type, [])
            cell_notes.append(row["note"])
    cells = {m: {} for m in models}
    for m in models:
        for file_type in file_types:
            if notes[m].get(file_type):
                cells[m][file_type] = min(notes[m][file_type], key=_note_rank)
            elif file_type in sums[m]:
                cells[m][file_type] = sums[m][file_type]
    return file_types, cells


def _render_note(note: str) -> str:
    if note.startswith("error:"):
        return "error"
    if note.startswith("missing key"):
        return "key"
    return "n/a"


def render_table_rows(pivot_result: tuple) -> tuple[list[str], list[dict]]:
    file_types, cells = pivot_result
    columns = ["model", *file_types, "Total"]
    rows = []
    for model, model_cells in cells.items():
        row = {"model": model}
        total = 0
        for file_type in file_types:
            value = model_cells.get(file_type, "n/a")
            if isinstance(value, int):
                total += value
            else:
                value = _render_note(value)
            row[file_type] = value
        row["Total"] = total
        rows.append(row)
    return columns, rows


def _render_markdown(columns: list[str], rows: list[dict]) -> str:
    lines = [
        "| model | " + " | ".join(columns[1:-1]) + " | Total |",
        "|" + "---|" * len(columns),
    ]
    for row in rows:
        values = [str(row[column]) for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def render_markdown(pivot_result: tuple) -> str:
    columns, rows = render_table_rows(pivot_result)
    return _render_markdown(columns, rows)


def write_derived_views(
    csv_path: str = "results/results.csv",
    markdown_path: str = "results/table.md",
    json_path: str = "results/table.json",
    runs_dir: str | None = None,
) -> dict:
    runs_root = Path(storage.RUNS_DIR if runs_dir is None else runs_dir).resolve()
    output_paths = [
        (path, Path(path).resolve())
        for path in (csv_path, markdown_path, json_path)
    ]
    resolved_paths = [resolved for _, resolved in output_paths]
    if len(set(resolved_paths)) != len(resolved_paths):
        raise ValueError("derived output paths must be distinct")
    for path, resolved_path in output_paths:
        if resolved_path.is_relative_to(runs_root):
            raise ValueError(f"derived output path is inside the runs root: {path}")
    run_dirs = [path.resolve() for path in runs_root.iterdir() if path.is_dir()]
    for path, resolved_path in output_paths:
        if any(resolved_path.is_relative_to(run_path) for run_path in run_dirs):
            raise ValueError(f"derived output path is inside a run directory: {path}")
    run_dir = storage.latest_run_dir(runs_dir)
    csv_rows = derived_rows(run_dir)
    columns, rows = render_table_rows(pivot(csv_rows))
    markdown = _render_markdown(columns, rows)
    website_json = {
        "run_id": storage.read_metadata(run_dir)["run_id"],
        "columns": columns,
        "rows": rows,
    }
    for path in (csv_path, markdown_path, json_path):
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)
    with open(markdown_path, "w", encoding="utf-8") as stream:
        stream.write(markdown)
    with open(json_path, "w", encoding="utf-8") as stream:
        json.dump(website_json, stream, indent=2)
        stream.write("\n")
    return website_json
