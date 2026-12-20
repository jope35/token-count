import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tokencount import storage, table
from tokencount.models import Model


def make_row(
    model="m",
    strategy="s",
    file="samples/python/public-apis",
    file_type="python",
    sha256="abc",
    tokens="",
    note="",
    timestamp="2026-11-24T00:00:00+00:00",
):
    return {
        "timestamp": timestamp,
        "provider": "p",
        "model": model,
        "strategy": strategy,
        "file": file,
        "file_type": file_type,
        "sha256": sha256,
        "chars": "5",
        "tokens": tokens,
        "note": note,
    }


def sample_rows():
    return [
        make_row(file="samples/python/a", tokens="10"),
        make_row(file="samples/python/b", tokens="5"),
        make_row(file="samples/json/x", file_type="json", note="error: boom"),
        make_row(file="samples/html/y", file_type="html", note="n/a"),
        make_row(
            file="samples/text/France",
            file_type="text",
            note="missing key OPENAI_API_KEY",
        ),
    ]


FILE_TYPES = ["python", "json", "html", "text"]


class TestPivot(unittest.TestCase):
    def test_pivot_sums_numeric_and_carries_notes(self):
        file_types, cells = table.pivot(sample_rows(), models=["m"], file_types=FILE_TYPES)
        self.assertEqual(file_types, FILE_TYPES)
        self.assertEqual(cells["m"]["python"], 15)
        self.assertEqual(cells["m"]["json"], "error: boom")
        self.assertEqual(cells["m"]["html"], "n/a")
        self.assertEqual(cells["m"]["text"], "missing key OPENAI_API_KEY")
        self.assertNotIn("rust", cells["m"])

    def test_mixed_numeric_and_note_cell_precedence(self):
        rows = [
            make_row(file="samples/python/a", tokens="10"),
            make_row(file="samples/python/b", tokens="5"),
            make_row(file="samples/python/old", sha256="stale", note="error: boom"),
            make_row(file="samples/json/x", file_type="json", note="n/a"),
            make_row(
                file="samples/json/y",
                file_type="json",
                note="missing key OPENAI_API_KEY",
            ),
        ]
        _, cells = table.pivot(rows, models=["m"], file_types=FILE_TYPES)
        # error beats missing key beats n/a; a stale error is not averaged away
        self.assertEqual(cells["m"]["python"], "error: boom")
        self.assertEqual(cells["m"]["json"], "missing key OPENAI_API_KEY")

    def test_default_file_types_follow_load_entries_order(self):
        file_types, _ = table.pivot([])
        self.assertEqual(
            file_types, ["text", "python", "javascript", "shell", "rust", "go"]
        )

    def test_only_latest_run_per_file_counts(self):
        rows = [
            make_row(
                file="samples/python/a",
                sha256="old-sha",
                tokens="10",
                timestamp="2026-11-24T00:00:00+00:00",
            ),
            make_row(
                file="samples/python/a",
                sha256="new-sha",
                tokens="7",
                timestamp="2026-11-25T00:00:00+00:00",
            ),
            make_row(file="samples/python/b", tokens="5"),
        ]
        _, cells = table.pivot(rows, models=["m"], file_types=FILE_TYPES)
        # 7 + 5, not 10 + 7 + 5: the stale-sha row is replaced, not stacked
        self.assertEqual(cells["m"]["python"], 12)

    def test_latest_row_wins_even_when_it_is_an_error(self):
        rows = [
            make_row(
                file="samples/python/a",
                sha256="old-sha",
                tokens="10",
                timestamp="2026-11-24T00:00:00+00:00",
            ),
            make_row(
                file="samples/python/a",
                sha256="new-sha",
                note="error: boom",
                timestamp="2026-11-25T00:00:00+00:00",
            ),
        ]
        _, cells = table.pivot(rows, models=["m"], file_types=FILE_TYPES)
        self.assertEqual(cells["m"]["python"], "error: boom")


class TestRenderMarkdown(unittest.TestCase):
    def test_shape_notes_and_total(self):
        pivot = table.pivot(sample_rows(), models=["m", "m2"], file_types=FILE_TYPES)
        md = table.render_markdown(pivot)
        lines = md.splitlines()
        self.assertEqual(lines[0], "| model | python | json | html | text | Total |")
        self.assertEqual(lines[1], "|---|---|---|---|---|---|")
        self.assertEqual(len(lines), 2 + 2)
        self.assertEqual(lines[2], "| m | 15 | error | n/a | key | 15 |")
        # a model with no rows renders n/a cells and Total 0
        self.assertEqual(lines[3], "| m2 | n/a | n/a | n/a | n/a | 0 |")

    def test_empty_file_types_keep_legacy_header(self):
        pivot = table.pivot([], models=["m"], file_types=[])
        self.assertEqual(
            table.render_markdown(pivot),
            "| model |  | Total |\n|---|---|\n| m | 0 |\n",
        )


class TestDedupKey(unittest.TestCase):
    def test_same_key_ignoring_timestamp_and_tokens(self):
        a = make_row(file="samples/text/France", tokens="10")
        b = make_row(file="samples/text/France", tokens="99")
        b["timestamp"] = "2026-11-25T00:00:00+00:00"
        self.assertEqual(table.dedup_key(a), table.dedup_key(b))
        c = make_row(file="samples/python/public-apis")
        self.assertNotEqual(table.dedup_key(a), table.dedup_key(c))
        d = make_row(file="samples/text/France", sha256="other")
        self.assertNotEqual(table.dedup_key(a), table.dedup_key(d))


def make_record(count, error=None, file="samples/text/France", output=None):
    return {
        "timestamp": "2026-12-20T10:00:00.000000Z",
        "file": file,
        "sha256": "abc",
        "file_type": "text",
        "chars": 5,
        "count": count,
        "output": {"token_ids": [1, 2, 3]} if output is None else output,
        "error": error,
    }


def snapshot(run_dir):
    root = Path(run_dir)
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


class TestDerivedViews(unittest.TestCase):
    model = Model(
        provider="deepseek",
        model="deepseek-flash",
        family="deepseek",
        strategy="hf_local",
        key_env=None,
    )

    def create_run(self, runs_dir, run_id, started_at, records, finished=True):
        with mock.patch(
            "tokencount.storage.subprocess.check_output",
            return_value="mocked-commit\n",
        ), mock.patch(
            "tokencount.storage._run_id", return_value=run_id
        ), mock.patch(
            "tokencount.storage.utc_timestamp", return_value=started_at
        ):
            run_dir = storage.create_run(
                [], [self.model], [], runs_dir=runs_dir
            )
        result_file = storage.result_filename(
            self.model.provider, self.model.model, self.model.strategy
        )
        for record in records:
            storage.append_record(run_dir, result_file, record)
        if finished:
            with mock.patch(
                "tokencount.storage.utc_timestamp", return_value=started_at
            ):
                storage.finish_run(run_dir, "complete")
        return run_dir

    def test_all_views_use_only_latest_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = str(root / "runs")
            older = self.create_run(
                runs_dir,
                "older",
                "2026-12-20T10:00:00Z",
                [make_record(count=1)],
            )
            newer_run_id = "newer"
            newer = self.create_run(
                runs_dir,
                newer_run_id,
                "2026-12-20T10:00:01Z",
                [make_record(count=9)],
            )
            self.create_run(
                runs_dir,
                "running",
                "2026-12-20T10:00:02Z",
                [make_record(count=100)],
                finished=False,
            )
            before_snapshots = {path: snapshot(path) for path in (older, newer)}
            csv_path = root / "derived" / "results.csv"
            markdown_path = root / "derived" / "table.md"
            json_path = root / "derived" / "table.json"

            result = table.write_derived_views(
                csv_path=str(csv_path),
                markdown_path=str(markdown_path),
                json_path=str(json_path),
                runs_dir=runs_dir,
            )

            with csv_path.open(newline="", encoding="utf-8") as stream:
                csv_rows = list(csv.DictReader(stream))
            markdown = markdown_path.read_text(encoding="utf-8")
            website_json = json.loads(json_path.read_text(encoding="utf-8"))
            after_snapshots = {path: snapshot(path) for path in (older, newer)}

        self.assertEqual([row["tokens"] for row in csv_rows], ["9"])
        self.assertIn("| deepseek-flash | 9 |", markdown)
        self.assertNotIn("100", markdown)
        self.assertEqual(website_json["run_id"], newer_run_id)
        self.assertEqual(before_snapshots, after_snapshots)
        self.assertEqual(result, website_json)
        deepseek_row = next(
            row for row in website_json["rows"] if row["model"] == "deepseek-flash"
        )
        self.assertEqual(deepseek_row["text"], 9)
        self.assertIsInstance(deepseek_row["text"], int)
        self.assertEqual(deepseek_row["Total"], 9)
        self.assertIsInstance(deepseek_row["Total"], int)
        self.assertEqual(
            [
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
            ],
            table.CSV_COLUMNS,
        )
        self.assertEqual(table.CSV_COLUMNS, list(csv_rows[0]))

        def cells(line):
            return [cell.strip() for cell in line.strip().strip("|").split("|")]

        lines = markdown.splitlines()
        self.assertEqual(website_json["columns"], cells(lines[0]))
        self.assertEqual(
            [
                [str(row[column]) for column in website_json["columns"]]
                for row in website_json["rows"]
            ],
            [cells(line) for line in lines[2:]],
        )

    def test_rejects_resolved_outputs_inside_any_run_directory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = str(root / "runs")
            older = self.create_run(
                runs_dir,
                "older",
                "2026-12-20T10:00:00Z",
                [make_record(count=1)],
            )
            newer = self.create_run(
                runs_dir,
                "newer",
                "2026-12-20T10:00:01Z",
                [make_record(count=9)],
            )
            running = self.create_run(
                runs_dir,
                "running",
                "2026-12-20T10:00:02Z",
                [make_record(count=100)],
                finished=False,
            )
            run_dirs = (older, newer, running)
            before_snapshots = {path: snapshot(path) for path in run_dirs}
            cases = (
                ("csv_path", older),
                ("markdown_path", newer),
                ("json_path", running),
            )
            for target, run_dir in cases:
                with self.subTest(target=target, run_dir=run_dir):
                    output_dir = Path(run_dir) / "new-output"
                    paths = {
                        "csv_path": str(root / f"{target}-results.csv"),
                        "markdown_path": str(root / f"{target}-table.md"),
                        "json_path": str(root / f"{target}-table.json"),
                    }
                    paths[target] = str(output_dir / ".." / f"{target}.derived")
                    with self.assertRaises(ValueError):
                        table.write_derived_views(**paths, runs_dir=runs_dir)
                    self.assertFalse(output_dir.exists())
                    self.assertFalse(
                        (Path(run_dir) / f"{target}.derived").exists()
                    )
                    for key, path in paths.items():
                        if key != target:
                            self.assertFalse(Path(path).exists(), key)
            after_snapshots = {path: snapshot(path) for path in run_dirs}

        self.assertEqual(before_snapshots, after_snapshots)

    def test_rejects_outputs_inside_runs_root(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            older = self.create_run(
                str(runs_dir),
                "older",
                "2026-12-20T10:00:00Z",
                [make_record(count=1)],
            )
            before = snapshot(older)
            derived_root = runs_dir / "derived"
            for target in ("csv_path", "markdown_path", "json_path"):
                with self.subTest(target=target):
                    paths = {
                        "csv_path": str(root / "results.csv"),
                        "markdown_path": str(root / "table.md"),
                        "json_path": str(root / "table.json"),
                    }
                    paths[target] = str(derived_root / f"{target}.out")
                    with self.assertRaises(ValueError):
                        table.write_derived_views(**paths, runs_dir=str(runs_dir))
                    self.assertFalse(derived_root.exists())
                    for key, path in paths.items():
                        if key != target:
                            self.assertFalse(Path(path).exists(), key)
            self.assertEqual(snapshot(older), before)

    def test_rejects_duplicate_resolved_output_paths_before_writing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            self.create_run(
                str(runs_dir),
                "run",
                "2026-12-20T10:00:00Z",
                [make_record(count=1)],
            )
            views = root / "views"
            csv_path = views / "results.csv"
            markdown_path = views / "table.md"
            json_path = views / "table.json"
            table.write_derived_views(
                csv_path=str(csv_path),
                markdown_path=str(markdown_path),
                json_path=str(json_path),
                runs_dir=str(runs_dir),
            )
            before = {
                path: path.read_bytes()
                for path in (csv_path, markdown_path, json_path)
            }
            nested = views / "nested"
            nested.mkdir()
            for alias in (markdown_path, json_path):
                with self.subTest(alias=alias.name):
                    paths = {
                        "csv_path": str(nested / ".." / alias.name),
                        "markdown_path": str(markdown_path),
                        "json_path": str(json_path),
                    }
                    with self.assertRaises(ValueError):
                        table.write_derived_views(**paths, runs_dir=str(runs_dir))
                    self.assertEqual(
                        {path: path.read_bytes() for path in before}, before
                    )

    def test_error_kinds_keep_legacy_notes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = str(root / "runs")
            records = [
                make_record(
                    count=None,
                    error={"kind": "missing_key", "message": "missing key API_KEY"},
                    file="samples/text/missing",
                ),
                make_record(
                    count=None,
                    error={
                        "kind": "unsupported_model",
                        "message": "unsupported",
                        "detail": "raw detail",
                    },
                    file="samples/text/unsupported",
                ),
                make_record(
                    count=None,
                    error={"kind": "http_error", "message": "boom"},
                    file="samples/text/error",
                    output={"private": "raw-response"},
                ),
            ]
            self.create_run(
                runs_dir, "errors", "2026-12-20T10:00:00Z", records
            )
            csv_path = root / "results.csv"
            table.write_derived_views(
                csv_path=str(csv_path),
                markdown_path=str(root / "table.md"),
                json_path=str(root / "table.json"),
                runs_dir=runs_dir,
            )
            csv_text = csv_path.read_text(encoding="utf-8")
            with csv_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(
            [row["note"] for row in rows],
            ["missing key API_KEY", "n/a", "error: boom"],
        )
        self.assertEqual([row["tokens"] for row in rows], ["", "", ""])
        self.assertEqual([row["chars"] for row in rows], ["5", "5", "5"])
        self.assertNotIn("raw-response", csv_text)
        self.assertNotIn("raw detail", csv_text)


if __name__ == "__main__":
    unittest.main()
