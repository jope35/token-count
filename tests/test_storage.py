import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from scripts.fetch_tokenizers import KIMI_TOKENIZERS, TOKENIZERS
from tokencount import storage
from tokencount.corpus import Sample
from tokencount.json_prefix import is_json_record_prefix
from tokencount.models import Model


def _make_sample(root: Path) -> Sample:
    path = root / "samples" / "text" / "France"
    path.parent.mkdir(parents=True)
    text = "héllo"
    data = text.encode("utf-8")
    path.write_bytes(data)
    return Sample(
        path=str(path),
        file_type="text",
        name="France",
        sha256=hashlib.sha256(data).hexdigest(),
        chars=len(text),
        text=text,
    )


def _snapshot(run_dir: str) -> dict[str, bytes]:
    root = Path(run_dir)
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


class TestRunDirectories(unittest.TestCase):
    def test_identical_runs_are_distinct_and_immutable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample = _make_sample(root)
            runs_dir = str(root / "runs")
            command_line = ["tokencount", "--fresh"]
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ):
                first = storage.create_run(
                    [sample], [], command_line, runs_dir=runs_dir
                )
                before = _snapshot(first)
                second = storage.create_run(
                    [sample], [], command_line, runs_dir=runs_dir
                )

            self.assertNotEqual(first, second)
            self.assertEqual({"run.json"}, set(before))
            self.assertEqual(before, _snapshot(first))

    def test_run_id_collision_retries_with_fresh_id(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td) / "runs"
            existing = runs_dir / "existing"
            existing.mkdir(parents=True)
            sentinel = existing / "sentinel"
            sentinel.write_bytes(b"keep")
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ), mock.patch(
                "tokencount.storage._run_id", side_effect=["existing", "fresh"]
            ):
                created = storage.create_run([], [], [], runs_dir=str(runs_dir))

            self.assertEqual(created, str(runs_dir / "fresh"))
            self.assertEqual(sentinel.read_bytes(), b"keep")
            self.assertEqual(storage.read_metadata(created)["run_id"], "fresh")

    def test_git_failure_does_not_create_run_directory(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td) / "runs"
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                side_effect=RuntimeError("git failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "git failed"):
                    storage.create_run([], [], [], runs_dir=str(runs_dir))
            self.assertFalse(runs_dir.exists())

    def test_tokenizer_hash_failure_does_not_create_run_directory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            model = Model(
                provider="local",
                model="missing",
                family="local",
                strategy="hf_local",
                key_env=None,
                tokenizer_file=str(root / "missing.json"),
            )
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ):
                with self.assertRaises(FileNotFoundError):
                    storage.create_run([], [model], [], runs_dir=str(runs_dir))
            self.assertFalse(runs_dir.exists())


class TestRunMetadata(unittest.TestCase):
    def test_final_metadata_contains_required_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample = _make_sample(root)
            local = Model(
                provider="deepseek",
                model="deepseek-flash",
                family="deepseek",
                strategy="hf_local",
                key_env=None,
                tokenizer_file="tokenizers/deepseek-flash.json",
            )
            directory = Model(
                provider="kimi",
                model="kimi-k3-local",
                family="kimi_local",
                strategy="kimi_local",
                key_env=None,
                tokenizer_file="tokenizers/kimi-k3",
            )
            api = Model(
                provider="openai",
                model="gpt-6.2-astra",
                family="openai",
                strategy="openai_api",
                key_env="OPENAI_API_KEY",
            )
            command_line = ["tokencount", "--family", "deepseek", "--fresh"]
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ):
                run_dir = storage.create_run(
                    [sample],
                    [local, directory, api],
                    command_line,
                    runs_dir=str(root / "runs"),
                )
                initial = storage.read_metadata(run_dir)
                self.assertEqual("running", initial["status"])
                self.assertIsNone(initial["ended_at"])
                initial_bytes = (Path(run_dir) / "run.json").read_bytes()
                with self.assertRaises(ValueError):
                    storage.finish_run(run_dir, "invalid")
                self.assertEqual(
                    initial_bytes, (Path(run_dir) / "run.json").read_bytes()
                )
                storage.finish_run(run_dir, "complete")

            metadata = storage.read_metadata(run_dir)
            self.assertEqual(
                {
                    "run_id",
                    "started_at",
                    "ended_at",
                    "status",
                    "git_commit",
                    "command_line",
                    "inputs",
                    "tokenizers",
                },
                set(metadata),
            )
            self.assertEqual(Path(run_dir).name, metadata["run_id"])
            self.assertEqual("complete", metadata["status"])
            self.assertEqual("mocked-commit", metadata["git_commit"])
            self.assertEqual(command_line, metadata["command_line"])
            for key in ("started_at", "ended_at"):
                parsed = datetime.fromisoformat(metadata[key].replace("Z", "+00:00"))
                self.assertEqual(timedelta(0), parsed.utcoffset())

            expected_hash = hashlib.sha256(Path(sample.path).read_bytes()).hexdigest()
            self.assertEqual(
                [{"file": sample.path, "sha256": expected_hash}], metadata["inputs"]
            )

            tokenizers = {entry["model"]: entry for entry in metadata["tokenizers"]}
            self.assertEqual({local.model, directory.model, api.model}, set(tokenizers))
            local_revision = next(
                row[2] for row in TOKENIZERS if row[0] == local.model
            )
            self.assertEqual(
                {
                    "provider": local.provider,
                    "model": local.model,
                    "strategy": local.strategy,
                    "file": local.tokenizer_file,
                    "hash": hashlib.sha256(
                        Path(local.tokenizer_file).read_bytes()
                    ).hexdigest(),
                    "revision": local_revision,
                },
                tokenizers[local.model],
            )

            directory_path = Path(directory.tokenizer_file)
            directory_files = {
                path.relative_to(directory_path).as_posix(): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in sorted(directory_path.rglob("*"))
                if path.is_file()
            }
            serialized = json.dumps(
                directory_files, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            directory_revision = next(
                row[2]
                for row in KIMI_TOKENIZERS
                if row[0] == directory_path.name
            )
            self.assertEqual(
                {
                    "provider": directory.provider,
                    "model": directory.model,
                    "strategy": directory.strategy,
                    "file": directory.tokenizer_file,
                    "hash": hashlib.sha256(serialized).hexdigest(),
                    "revision": directory_revision,
                },
                tokenizers[directory.model],
            )
            self.assertEqual(
                {
                    "provider": api.provider,
                    "model": api.model,
                    "strategy": api.strategy,
                    "file": None,
                    "hash": None,
                    "revision": None,
                },
                tokenizers[api.model],
            )

            finished_bytes = (Path(run_dir) / "run.json").read_bytes()
            with self.assertRaises(ValueError):
                storage.finish_run(run_dir, "failed")
            self.assertEqual(
                finished_bytes, (Path(run_dir) / "run.json").read_bytes()
            )

    def test_finish_write_failure_preserves_running_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ):
                run_dir = storage.create_run(
                    [], [], [], runs_dir=str(Path(td) / "runs")
                )
            metadata_path = Path(run_dir) / "run.json"
            before = metadata_path.read_bytes()

            with mock.patch(
                "tokencount.storage.os.replace", side_effect=OSError("replace failed")
            ):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    storage.finish_run(run_dir, "complete")

            self.assertEqual(metadata_path.read_bytes(), before)
            self.assertEqual(storage.read_metadata(run_dir)["status"], "running")
            self.assertEqual(
                [path.name for path in Path(run_dir).iterdir()], ["run.json"]
            )

    def test_load_samples_recomputes_hashes_and_rejects_changed_input(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample = _make_sample(root)
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ):
                run_dir = storage.create_run(
                    [sample], [], [], runs_dir=str(root / "runs")
                )

            loaded = storage.load_samples(run_dir)
            self.assertEqual(1, len(loaded))
            self.assertEqual(sample.path, loaded[0].path)
            self.assertEqual("text", loaded[0].file_type)
            self.assertEqual("France", loaded[0].name)
            self.assertEqual("héllo", loaded[0].text)
            self.assertEqual(5, loaded[0].chars)
            self.assertEqual(
                hashlib.sha256("héllo".encode("utf-8")).hexdigest(),
                loaded[0].sha256,
            )

            Path(sample.path).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                storage.load_samples(run_dir)


class TestJsonlStorage(unittest.TestCase):
    def test_roundtrip_preserves_raw_output_and_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample = _make_sample(root)
            model = Model(
                provider="openai",
                model="gpt__6.2/astra",
                family="openai",
                strategy="openai_api",
                key_env="OPENAI_API_KEY",
            )
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ):
                run_dir = storage.create_run(
                    [sample], [model], [], runs_dir=str(root / "runs")
                )

            self.assertEqual(
                storage.result_filename("openai", "gpt-6.2-astra", "openai_api"),
                "openai__gpt-6.2-astra__openai_api.jsonl",
            )
            result_file = storage.result_filename(
                model.provider, model.model, model.strategy
            )
            self.assertEqual(
                "openai__gpt__6.2%2Fastra__openai_api.jsonl", result_file
            )
            raw_record = {
                "timestamp": "2026-12-20T10:00:00.000000Z",
                "file": sample.path,
                "sha256": sample.sha256,
                "file_type": sample.file_type,
                "chars": 5,
                "count": 123,
                "output": {
                    "choices": [
                        {"message": {"content": "héllo"}, "finish_reason": "stop"}
                    ],
                    "usage": {"total_tokens": 123},
                },
                "error": None,
            }
            error_record = {
                "timestamp": "2026-12-20T10:00:01.000000Z",
                "file": sample.path,
                "sha256": sample.sha256,
                "file_type": sample.file_type,
                "chars": 5,
                "count": None,
                "output": "NA",
                "error": {
                    "type": "rate_limit",
                    "message": "slow down",
                    "retryable": True,
                },
            }
            storage.append_record(run_dir, result_file, raw_record)
            storage.append_record(run_dir, result_file, error_record)

            result_path = Path(run_dir) / result_file
            lines = result_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(2, len(lines))
            self.assertEqual(
                [raw_record, error_record], [json.loads(line) for line in lines]
            )
            tokenizer_fields = {
                "provider": model.provider,
                "model": model.model,
                "strategy": model.strategy,
            }
            self.assertEqual(
                [
                    {**raw_record, **tokenizer_fields},
                    {**error_record, **tokenizer_fields},
                ],
                storage.load_records(run_dir),
            )

            storage.finish_run(run_dir, "complete")
            finished_bytes = result_path.read_bytes()
            with self.assertRaises(ValueError):
                storage.append_record(run_dir, result_file, raw_record)
            self.assertEqual(finished_bytes, result_path.read_bytes())

    def test_rejects_invalid_records_without_changing_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ):
                run_dir = storage.create_run(
                    [], [], [], runs_dir=str(Path(td) / "runs")
                )

            result_file = "result.jsonl"
            result_path = Path(run_dir) / result_file
            record = {
                "timestamp": "2026-12-20T10:00:00.000000Z",
                "file": "samples/text/France",
                "sha256": "abc123",
                "file_type": "text",
                "chars": 5,
                "count": 123,
                "output": [1, 2, 3],
                "error": None,
            }
            storage.append_record(run_dir, result_file, record)
            invalid_records = [("empty record", {})]
            for key in record:
                invalid = record.copy()
                del invalid[key]
                invalid_records.append((f"missing {key}", invalid))
            for label, timestamp in (
                ("naive timestamp", "2026-12-20T10:00:00"),
                ("non-UTC timestamp", "2026-12-20T05:00:00-05:00"),
                ("invalid timestamp", None),
            ):
                invalid_records.append((label, {**record, "timestamp": timestamp}))

            for label, invalid in invalid_records:
                with self.subTest(label):
                    before = result_path.read_bytes()
                    with self.assertRaises(ValueError):
                        storage.append_record(run_dir, result_file, invalid)
                    self.assertEqual(before, result_path.read_bytes())

    def test_failed_run_ignores_only_incomplete_trailing_record(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = str(Path(td) / "runs")
            model = Model(
                provider="openai",
                model="gpt-test",
                family="openai",
                strategy="openai_api",
                key_env="OPENAI_API_KEY",
            )
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ), mock.patch(
                "tokencount.storage._run_id", side_effect=["failed", "complete"]
            ):
                failed = storage.create_run([], [model], [], runs_dir=runs_dir)
                complete = storage.create_run([], [model], [], runs_dir=runs_dir)
            result_file = storage.result_filename(
                model.provider, model.model, model.strategy
            )
            record = {
                "timestamp": "2026-12-20T10:00:00.000000Z",
                "file": "samples/text/France",
                "sha256": "abc123",
                "file_type": "text",
                "chars": 5,
                "count": 123,
                "output": {"input_tokens": 123},
                "error": None,
            }
            for run_dir in (failed, complete):
                storage.append_record(run_dir, result_file, record)
                result_path = Path(run_dir) / result_file
                with result_path.open("a", encoding="utf-8") as stream:
                    stream.write('{"timestamp":')
            storage.finish_run(failed, "failed")
            storage.finish_run(complete, "complete")

            failed_path = Path(failed) / result_file
            torn_bytes = failed_path.read_bytes()
            records = storage.load_records(failed)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["count"], 123)
            self.assertEqual(failed_path.read_bytes(), torn_bytes)
            with self.assertRaises(json.JSONDecodeError):
                storage.load_records(complete)

            with failed_path.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaises(json.JSONDecodeError):
                storage.load_records(failed)

            valid_line = json.dumps(record) + "\n"
            complete_path = Path(complete) / result_file
            invalid_prefixes = (
                "not-json",
                "{not-json",
                '{"count": truX',
                '{"count": 01',
                '{"count": null0',
                '{"count": "x"0',
                '{"count": 1} trailing',
                r'{"count": "\u12X4',
            )
            for prefix in invalid_prefixes:
                with self.subTest(invalid_prefix=prefix):
                    failed_path.write_text(valid_line + prefix, encoding="utf-8")
                    with self.assertRaises(json.JSONDecodeError):
                        storage.load_records(failed)
                    complete_path.write_text(valid_line + prefix, encoding="utf-8")
                    with self.assertRaises(json.JSONDecodeError):
                        storage.load_records(complete)

            valid_prefixes = (
                '{"count": 1',
                '{"count": 1e',
                '{"count": tru',
                '{"count": "abc',
                '{"count": [1, 2',
                r'{"count": "\u12',
                r'{"count": "\u1234',
                r'{"count": "\u12345',
            )
            for prefix in valid_prefixes:
                with self.subTest(valid_prefix=prefix):
                    failed_path.write_text(valid_line + prefix, encoding="utf-8")
                    self.assertEqual(len(storage.load_records(failed)), 1)

    def test_json_prefix_parser_accepts_only_strict_object_prefixes(self):
        documents = (
            "{}",
            '{"count":null}',
            '{"count":true}',
            '{"count":false}',
            '{"count":-0.25e+2}',
            '{"count":"\\u1234"}',
            '{"count":"\\u12345"}',
            '{"count":"abc\\n\\t\\\"\\\\"}',
            '{"count":[1,{"x":"y"},[]]}',
        )
        for document in documents:
            with self.subTest(document=document, end=len(document)):
                self.assertFalse(is_json_record_prefix(document))
            for end in range(1, len(document)):
                with self.subTest(document=document, end=end):
                    self.assertTrue(is_json_record_prefix(document[:end]))

        invalid = (
            "not-json",
            '{"count": null0',
            '{"count": "x"0',
            '{"count": 01',
            '{"count": 1.e2',
            r'{"count": "\u12X4',
            '{"count": [1,]}',
            '{"count": 1} trailing',
        )
        for text in invalid:
            with self.subTest(invalid=text):
                self.assertFalse(is_json_record_prefix(text))


class TestLatestRun(unittest.TestCase):
    def test_started_at_then_run_id_and_unfinished_exclusion(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = str(Path(td) / "runs")
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ), mock.patch(
                "tokencount.storage._run_id",
                side_effect=["older", "newer", "newest", "tie-b", "tie-a"],
            ):
                runs = {
                    run_id: storage.create_run([], [], [], runs_dir=runs_dir)
                    for run_id in ("older", "newer", "newest", "tie-b", "tie-a")
                }

            started_at = {
                "older": "2026-12-20T10:00:00Z",
                "newer": "2026-12-20T10:00:01Z",
                "newest": "2026-12-20T10:00:04Z",
                "tie-a": "2026-12-20T10:00:03Z",
                "tie-b": "2026-12-20T05:00:03-05:00",
            }
            for run_id, run_dir in runs.items():
                metadata = storage.read_metadata(run_dir)
                metadata["started_at"] = started_at[run_id]
                (Path(run_dir) / "run.json").write_text(
                    json.dumps(metadata), encoding="utf-8"
                )

            with self.assertRaises(FileNotFoundError):
                storage.latest_run_dir(runs_dir)
            storage.finish_run(runs["newer"], "complete")
            storage.finish_run(runs["older"], "complete")
            self.assertEqual(runs["newer"], storage.latest_run_dir(runs_dir))

            storage.finish_run(runs["tie-b"], "complete")
            storage.finish_run(runs["tie-a"], "complete")
            self.assertEqual(runs["tie-b"], storage.latest_run_dir(runs_dir))

    def test_write_failure_leaves_non_run_that_latest_ignores(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td) / "runs"
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ), mock.patch(
                "tokencount.storage._run_id", return_value="incomplete"
            ), mock.patch.object(
                Path, "write_text", side_effect=OSError("write failed")
            ):
                with self.assertRaisesRegex(OSError, "write failed"):
                    storage.create_run([], [], [], runs_dir=str(runs_dir))

            self.assertTrue((runs_dir / "incomplete").is_dir())
            self.assertFalse((runs_dir / "incomplete" / "run.json").exists())
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ), mock.patch("tokencount.storage._run_id", return_value="valid"):
                valid = storage.create_run([], [], [], runs_dir=str(runs_dir))
                storage.finish_run(valid, "complete")

            self.assertEqual(storage.latest_run_dir(str(runs_dir)), valid)

    def test_invalid_metadata_is_a_non_run(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td) / "runs"
            invalid = runs_dir / "invalid"
            invalid.mkdir(parents=True)
            (invalid / "run.json").write_text('{"run_id":', encoding="utf-8")
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ), mock.patch("tokencount.storage._run_id", return_value="valid"):
                valid = storage.create_run([], [], [], runs_dir=str(runs_dir))
                storage.finish_run(valid, "complete")

            try:
                selected = storage.latest_run_dir(str(runs_dir))
            except json.JSONDecodeError as error:
                self.fail(f"invalid metadata blocked latest run: {error}")
            self.assertEqual(selected, valid)

    def test_invalid_metadata_shapes_are_non_runs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            sample = _make_sample(root)
            model = Model(
                provider="openai",
                model="gpt-test",
                family="openai",
                strategy="openai_api",
                key_env="OPENAI_API_KEY",
            )
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ), mock.patch("tokencount.storage._run_id", return_value="valid"):
                valid = storage.create_run(
                    [sample], [model], ["count"], runs_dir=str(runs_dir)
                )
                storage.finish_run(valid, "complete")

            template = storage.read_metadata(valid)
            template["run_id"] = "zz-invalid"
            template["started_at"] = "2999-01-01T00:00:00Z"
            cases = {"empty object": {}, "array": []}
            for key in template:
                invalid = template.copy()
                del invalid[key]
                cases[f"missing {key}"] = invalid

            def altered(key, value):
                invalid = json.loads(json.dumps(template))
                invalid[key] = value
                return invalid

            wrong_types = {
                "run_id": 1,
                "started_at": 1,
                "ended_at": 1,
                "status": 1,
                "git_commit": 1,
                "command_line": "count",
                "inputs": {},
                "tokenizers": {},
            }
            for key, value in wrong_types.items():
                cases[f"wrong type {key}"] = altered(key, value)
            cases["unknown status"] = altered("status", "unknown")
            cases["empty tokenizer"] = altered("tokenizers", [{}])
            cases["empty input"] = altered("inputs", [{}])
            cases["wrong command item"] = altered("command_line", [1])
            cases["wrong input file"] = altered(
                "inputs", [{"file": 1, "sha256": "abc"}]
            )
            invalid_tokenizer = json.loads(json.dumps(template))
            invalid_tokenizer["tokenizers"][0]["file"] = 1
            cases["wrong tokenizer file"] = invalid_tokenizer

            invalid = runs_dir / "invalid"
            invalid.mkdir()
            for label, metadata in cases.items():
                with self.subTest(label=label):
                    (invalid / "run.json").write_text(
                        json.dumps(metadata), encoding="utf-8"
                    )
                    self.assertEqual(storage.latest_run_dir(str(runs_dir)), valid)

    def test_rejects_naive_started_at_in_mixed_and_all_naive_runs(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = str(Path(td) / "runs")
            with mock.patch(
                "tokencount.storage.subprocess.check_output",
                return_value="mocked-commit\n",
            ), mock.patch(
                "tokencount.storage._run_id", side_effect=["naive", "aware"]
            ):
                runs = {
                    run_id: storage.create_run([], [], [], runs_dir=runs_dir)
                    for run_id in ("naive", "aware")
                }
            for run_dir in runs.values():
                storage.finish_run(run_dir, "complete")

            cases = (
                (
                    "mixed naive and aware",
                    {
                        "naive": "2026-12-20T10:00:00",
                        "aware": "2026-12-20T05:00:00-05:00",
                    },
                ),
                (
                    "all naive",
                    {
                        "naive": "2026-12-20T10:00:00",
                        "aware": "2026-12-20T11:00:00",
                    },
                ),
            )
            for label, started_at in cases:
                with self.subTest(label):
                    for run_id, value in started_at.items():
                        metadata = storage.read_metadata(runs[run_id])
                        metadata["started_at"] = value
                        (Path(runs[run_id]) / "run.json").write_text(
                            json.dumps(metadata), encoding="utf-8"
                        )
                    with self.assertRaises(ValueError):
                        storage.latest_run_dir(runs_dir)


if __name__ == "__main__":
    unittest.main()
