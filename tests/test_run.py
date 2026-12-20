import csv
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx

from tokencount import counters, run, storage
from tokencount.corpus import Sample
from tokencount.models import Model

N_OPENAI = 4

# Plan A contract shape: member names carry no extension and Sample.path is
# the relative string samples/<file_type>/<name>. sha256 is over the raw bytes
# while chars is len() of the decoded text, so the fixture is non-ASCII to
# pin the units (5 characters, 6 bytes).
SAMPLE = Sample(
    path="samples/text/France",
    file_type="text",
    name="France",
    sha256=hashlib.sha256("héllo".encode("utf-8")).hexdigest(),
    chars=5,
    text="héllo",
)


def fake_corpus(*args, **kwargs):
    return [SAMPLE]


FAMILY_KEY = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "glm": "Z_AI_API_KEY",
    "kimi": "MOONSHOT_API_KEY",
}
LOCAL_FAMILIES = {"deepseek", "mistral", "glm_local", "kimi_local"}
ALL_SECRETS = {k: k.lower() for k in FAMILY_KEY.values()}


class TestRouteEnv(unittest.TestCase):
    def test_all_families_route_to_single_venv(self):
        for family in list(FAMILY_KEY) + sorted(LOCAL_FAMILIES):
            self.assertEqual(run.route_env(family), ".venv")


class TestFamilyEnv(unittest.TestCase):
    def test_least_privilege(self):
        for family, key_env in FAMILY_KEY.items():
            env = run.family_env(family, ALL_SECRETS)
            self.assertEqual(env["PYTHONPATH"], "src")
            self.assertEqual(env[key_env], ALL_SECRETS[key_env])
            self.assertEqual(set(env) - {"PYTHONPATH", key_env}, set())

    def test_missing_key_omitted(self):
        self.assertEqual(run.family_env("glm", {}), {"PYTHONPATH": "src"})

    def test_local_family_gets_no_key(self):
        for family in LOCAL_FAMILIES:
            self.assertEqual(run.family_env(family, ALL_SECRETS), {"PYTHONPATH": "src"})

    def test_run_dir_is_passed_to_the_child(self):
        env = run.family_env("openai", ALL_SECRETS, run_dir="results/runs/one")
        self.assertEqual(env["TOKENCOUNT_RUN_DIR"], "results/runs/one")
        self.assertEqual(
            set(env), {"PYTHONPATH", "OPENAI_API_KEY", "TOKENCOUNT_RUN_DIR"}
        )


class TestRenderResults(unittest.TestCase):
    def test_default_paths(self):
        with mock.patch("tokencount.table.write_derived_views") as write:
            run.render_results()
        write.assert_called_once_with(
            csv_path="results/results.csv",
            markdown_path="results/table.md",
            json_path="results/table.json",
            runs_dir=run.RUNS_DIR,
        )

    def test_custom_csv_places_all_views_beside_it(self):
        with mock.patch("tokencount.table.write_derived_views") as write:
            run.render_results("custom/nested.csv")
        write.assert_called_once_with(
            csv_path="custom/nested.csv",
            markdown_path="custom/table.md",
            json_path="custom/table.json",
            runs_dir=run.RUNS_DIR,
        )


class TestJsonlWorker(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs_dir = self.root / "runs"
        self.csv_path = self.root / "derived" / "results.csv"
        patcher = mock.patch.object(run, "RUNS_DIR", str(self.runs_dir))
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_worker(
        self,
        family,
        fresh=False,
        env=None,
        models=None,
        real_counter=False,
        bar_position=0,
        use_main=False,
    ):
        family_models = run.models_for_family(family) if models is None else models
        real_count = counters.count_token_result
        counter = (
            mock.patch.object(counters, "count_token_result", wraps=real_count)
            if real_counter
            else mock.patch.object(
                counters,
                "count_token_result",
                return_value=counters.CountResult(7, {"request_id": "final"}),
            )
        )
        with (
            mock.patch.object(run, "load_entries", return_value=[]),
            mock.patch.object(run, "fetch_corpus", side_effect=fake_corpus) as fetch,
            mock.patch.object(run, "models_for_family", return_value=family_models),
            mock.patch.dict(os.environ, env or {}, clear=True),
            counter as count,
        ):
            if use_main:
                argv = [
                    "--family",
                    family,
                    "--results-csv",
                    str(self.csv_path),
                    "--bar-position",
                    str(bar_position),
                ]
                if fresh:
                    argv.append("--fresh")
                rc = run.main(argv)
            else:
                kwargs = {
                    "fresh": fresh,
                    "results_csv": str(self.csv_path),
                    "bar_position": bar_position,
                }
                rc = run.run_worker(family, **kwargs)
        return rc, count, fetch

    def only_run_dir(self):
        run_dirs = list(self.runs_dir.iterdir()) if self.runs_dir.exists() else []
        self.assertEqual(1, len(run_dirs))
        return run_dirs[0]

    def test_writes_one_fresh_run_with_one_jsonl_file_per_model(self):
        rc, count, fetch = self.run_worker(
            "openai", env={"OPENAI_API_KEY": "k"}, use_main=True
        )

        self.assertEqual(rc, 0)
        self.assertEqual(count.call_count, N_OPENAI)
        self.assertEqual(fetch.call_args.kwargs["show_progress"], False)
        run_dir = self.only_run_dir()
        metadata = storage.read_metadata(str(run_dir))
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(
            metadata["command_line"],
            [
                "--family",
                "openai",
                "--results-csv",
                str(self.csv_path),
                "--bar-position",
                "0",
            ],
        )
        self.assertEqual(
            {entry["model"] for entry in metadata["tokenizers"]},
            {model.model for model in run.models_for_family("openai")},
        )
        result_files = list(run_dir.glob("*.jsonl"))
        self.assertEqual(len(result_files), N_OPENAI)
        for path in result_files:
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)
        records = storage.load_records(str(run_dir))
        self.assertEqual(len(records), N_OPENAI)
        required = {
            "timestamp",
            "provider",
            "model",
            "strategy",
            "file",
            "file_type",
            "sha256",
            "chars",
            "count",
            "output",
            "error",
        }
        for record in records:
            self.assertEqual(required, set(record))
            self.assertEqual(record["file"], SAMPLE.path)
            self.assertEqual(record["sha256"], SAMPLE.sha256)
            self.assertEqual(record["file_type"], "text")
            self.assertEqual(record["chars"], 5)
            self.assertEqual(record["count"], 7)
            self.assertEqual(record["output"], {"request_id": "final"})
            self.assertIsNone(record["error"])
            parsed = datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00"))
            self.assertEqual(parsed.utcoffset(), timedelta(0))

    def test_api_record_stores_only_final_raw_response(self):
        model = Model(
            provider="anthropic",
            model="claude-test",
            family="anthropic",
            strategy="anthropic_api",
            key_env="ANTHROPIC_API_KEY",
        )
        responses = iter(
            [
                httpx.Response(
                    200, json={"input_tokens": 11, "request_id": "baseline"}
                ),
                httpx.Response(429, json={"error": "rate limited"}),
                httpx.Response(
                    200, json={"input_tokens": 15, "request_id": "final"}
                ),
            ]
        )
        seen_texts = []

        def handler(request):
            seen_texts.append(json.loads(request.content)["messages"][0]["content"])
            return next(responses)

        with (
            mock.patch.object(counters, "TRANSPORT", httpx.MockTransport(handler)),
            mock.patch.dict(counters._BASELINE_CACHE, clear=True),
            mock.patch.object(counters, "RETRY_WAIT_SECONDS", 0),
            mock.patch.object(counters, "CALL_DELAY_SECONDS", 0),
        ):
            rc, _, _ = self.run_worker(
                "anthropic",
                env={"ANTHROPIC_API_KEY": "k"},
                models=[model],
                real_counter=True,
            )

        self.assertEqual(rc, 0)
        self.assertEqual(seen_texts, ["x", SAMPLE.text, SAMPLE.text])
        record = storage.load_records(str(self.only_run_dir()))[0]
        self.assertEqual(record["count"], 5)
        self.assertEqual(
            record["output"], {"input_tokens": 15, "request_id": "final"}
        )
        self.assertIsNone(record["error"])

    def test_unavailable_api_writes_na_null_count_and_error(self):
        model = Model(
            provider="openai",
            model="gpt-test",
            family="openai",
            strategy="openai_api",
            key_env="OPENAI_API_KEY",
        )

        def handler(request):
            return httpx.Response(
                429, json={"error": {"message": "slow down", "retryable": True}}
            )

        with (
            mock.patch.object(counters, "TRANSPORT", httpx.MockTransport(handler)),
            mock.patch.dict(counters._BASELINE_CACHE, clear=True),
            mock.patch.object(counters, "RETRY_ATTEMPTS", 1),
            mock.patch.object(counters, "RETRY_WAIT_SECONDS", 0),
            mock.patch.object(counters, "CALL_DELAY_SECONDS", 0),
        ):
            rc, _, _ = self.run_worker(
                "openai",
                env={"OPENAI_API_KEY": "k"},
                models=[model],
                real_counter=True,
            )

        self.assertEqual(rc, 0)
        record = storage.load_records(str(self.only_run_dir()))[0]
        self.assertEqual(record["output"], "NA")
        self.assertIsNone(record["count"])
        self.assertEqual(record["error"]["kind"], "http_error")
        self.assertIn("429", record["error"]["message"])
        self.assertEqual(
            record["error"]["response"],
            {"error": {"message": "slow down", "retryable": True}},
        )

    def test_http_error_uses_text_when_response_is_not_json(self):
        model = run.models_for_family("openai")[0]
        request = httpx.Request("POST", "https://example.test/count")
        response = httpx.Response(503, text="unavailable", request=request)
        error = httpx.HTTPStatusError("boom", request=request, response=response)
        with mock.patch.object(counters, "count_token_result", side_effect=error):
            result = run.count_sample(model, SAMPLE, "k")
        self.assertIsInstance(result, dict)
        self.assertEqual(result["output"], "NA")
        self.assertIsNone(result["count"])
        self.assertEqual(result["error"]["kind"], "http_error")
        self.assertEqual(result["error"]["response"], "unavailable")

    def test_http_error_redacts_key_from_jsonl_and_csv(self):
        model = Model(
            provider="google",
            model="gemini-test",
            family="google",
            strategy="google_api",
            key_env="GOOGLE_API_KEY",
        )
        secret = "secret-key"

        def handler(request):
            return httpx.Response(503, text=f"failure for {secret}")

        with (
            mock.patch.object(counters, "TRANSPORT", httpx.MockTransport(handler)),
            mock.patch.object(counters, "RETRY_ATTEMPTS", 1),
            mock.patch.object(counters, "RETRY_WAIT_SECONDS", 0),
            mock.patch.object(counters, "CALL_DELAY_SECONDS", 0),
        ):
            rc, _, _ = self.run_worker(
                "google",
                env={"GOOGLE_API_KEY": secret},
                models=[model],
                real_counter=True,
            )

        self.assertEqual(rc, 0)
        run_dir = self.only_run_dir()
        result_path = next(run_dir.glob("*.jsonl"))
        jsonl_text = result_path.read_text(encoding="utf-8")
        csv_text = self.csv_path.read_text(encoding="utf-8")
        self.assertNotIn(secret, jsonl_text)
        self.assertNotIn(secret, csv_text)
        record = storage.load_records(str(run_dir))[0]
        self.assertEqual(record["error"]["message"], "HTTP 503")
        self.assertEqual(record["error"]["response"], "failure for [redacted]")

    def test_all_error_details_redact_api_key(self):
        model = run.models_for_family("openai")[0]
        errors = (
            counters.UnsupportedModelError(
                {"message": "bad secret key", "nested": ["secret key"]}
            ),
            RuntimeError("https://example.test/?key=secret%20key"),
            RuntimeError("https://example.test/?key=secret+key"),
        )
        for error in errors:
            with self.subTest(error=type(error).__name__, message=str(error)):
                with mock.patch.object(
                    counters, "count_token_result", side_effect=error
                ):
                    result = run.count_sample(model, SAMPLE, "secret key")
                stored = json.dumps(result["error"])
                self.assertNotIn("secret key", stored)
                self.assertNotIn("secret%20key", stored)
                self.assertNotIn("secret+key", stored)
                self.assertIn("[redacted]", stored)

    def test_http_error_removes_encoded_credentials_and_urls_from_artifacts(self):
        model = Model(
            provider="google",
            model="gemini-test",
            family="google",
            strategy="google_api",
            key_env="GOOGLE_API_KEY",
        )
        secret = "secret/key"

        def handler(request):
            return httpx.Response(
                503,
                text=(
                    f"failure for {secret} and secret%252Fkey at "
                    "https://example.test/?key=secret%2fkey"
                ),
            )

        with (
            mock.patch.object(counters, "TRANSPORT", httpx.MockTransport(handler)),
            mock.patch.object(counters, "RETRY_ATTEMPTS", 1),
            mock.patch.object(counters, "RETRY_WAIT_SECONDS", 0),
            mock.patch.object(counters, "CALL_DELAY_SECONDS", 0),
        ):
            rc, _, _ = self.run_worker(
                "google",
                env={"GOOGLE_API_KEY": secret},
                models=[model],
                real_counter=True,
            )

        self.assertEqual(rc, 0)
        run_dir = self.only_run_dir()
        artifacts = (
            next(run_dir.glob("*.jsonl")),
            self.csv_path,
            self.csv_path.parent / "table.md",
            self.csv_path.parent / "table.json",
        )
        for path in artifacts:
            with self.subTest(path=path.name):
                stored = path.read_text(encoding="utf-8").lower()
                self.assertNotIn(secret, stored)
                self.assertNotIn("secret%252fkey", stored)
                self.assertNotIn("secret%2fkey", stored)
                self.assertNotIn("https://", stored)
                self.assertNotIn("?key=", stored)
        jsonl_text = artifacts[0].read_text(encoding="utf-8")
        self.assertIn("[redacted]", jsonl_text)

    def test_error_details_remove_urls_and_sensitive_values(self):
        model = run.models_for_family("openai")[0]
        cases = (
            (
                "secret-key",
                RuntimeError("token=secret-key2"),
                ("secret-key", "token="),
            ),
            (
                "secret/key",
                RuntimeError("?key=secret%2fkey"),
                ("secret/key", "secret%2fkey", "?key="),
            ),
            (
                "secret/key",
                counters.UnsupportedModelError(
                    {"nested": ["https://example.test/?key=secret%2fkey"]}
                ),
                ("secret/key", "secret%2fkey", "https://", "?key="),
            ),
            (
                "secret-key",
                counters.UnsupportedModelError({"token": "secret-key2"}),
                ("secret-key", "secret-key2"),
            ),
            (
                "secret/key",
                RuntimeError("secret/key secret%252Fkey"),
                ("secret/key", "secret%252fkey", "secret%2fkey"),
            ),
        )
        for key, error, forbidden in cases:
            with self.subTest(error=type(error).__name__, key=key):
                with mock.patch.object(
                    counters, "count_token_result", side_effect=error
                ):
                    result = run.count_sample(model, SAMPLE, key)
                stored = json.dumps(result["error"]).lower()
                for value in forbidden:
                    self.assertNotIn(value.lower(), stored)
                self.assertIn("[redacted]", stored)

    def test_local_record_contains_count_and_token_ids(self):
        model = Model(
            provider="deepseek",
            model="deepseek-flash",
            family="deepseek",
            strategy="hf_local",
            key_env=None,
            tokenizer_file="tokenizers/deepseek-flash.json",
        )
        rc, _, _ = self.run_worker("deepseek", models=[model], real_counter=True)

        self.assertEqual(rc, 0)
        record = storage.load_records(str(self.only_run_dir()))[0]
        self.assertIsInstance(record["count"], int)
        self.assertEqual(record["count"], 2)
        self.assertEqual(record["output"]["token_ids"], [61538, 61547])
        self.assertIsNone(record["error"])

    def test_unsupported_and_unexpected_errors_have_structured_details(self):
        model = run.models_for_family("openai")[0]
        unsupported = counters.UnsupportedModelError({"error": "unknown model"})
        with mock.patch.object(counters, "count_token_result", side_effect=unsupported):
            result = run.count_sample(model, SAMPLE, "k")
        self.assertEqual(
            result,
            {
                "count": None,
                "output": "NA",
                "error": {
                    "kind": "unsupported_model",
                    "message": str(unsupported),
                    "detail": {"error": "unknown model"},
                },
            },
        )
        with mock.patch.object(
            counters, "count_token_result", side_effect=RuntimeError("boom")
        ):
            result = run.count_sample(model, SAMPLE, "k")
        self.assertEqual(
            result,
            {
                "count": None,
                "output": "NA",
                "error": {"kind": "error", "message": "boom"},
            },
        )

    def test_results_csv_option_remains_a_derived_output_path(self):
        self.csv_path = self.root / "custom" / "nested.csv"
        rc, count, _ = self.run_worker(
            "openai", env={"OPENAI_API_KEY": "k"}, use_main=True
        )

        self.assertEqual(rc, 0)
        self.assertEqual(count.call_count, N_OPENAI)
        run_dir = self.only_run_dir()
        self.assertEqual(len(list(run_dir.glob("*.jsonl"))), N_OPENAI)
        self.assertTrue(self.csv_path.is_file())
        self.assertTrue((self.csv_path.parent / "table.md").is_file())
        self.assertTrue((self.csv_path.parent / "table.json").is_file())
        with self.csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), N_OPENAI)
        self.assertEqual({row["tokens"] for row in rows}, {"7"})
        self.assertEqual(len(storage.load_records(str(run_dir))), N_OPENAI)

    def test_unexpected_direct_error_marks_failed_and_renders_partial_records(self):
        models = [
            Model("openai", "one", "openai", "openai_api", "OPENAI_API_KEY"),
            Model("openai", "two", "openai", "openai_api", "OPENAI_API_KEY"),
        ]
        real_append = storage.append_record
        writes = []

        def fail_second(run_dir, result_file, record):
            writes.append((run_dir, result_file, record))
            if len(writes) == 2:
                raise RuntimeError("write failed")
            real_append(run_dir, result_file, record)

        with mock.patch.object(storage, "append_record", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                self.run_worker(
                    "openai", env={"OPENAI_API_KEY": "k"}, models=models
                )

        run_dir = self.only_run_dir()
        metadata = storage.read_metadata(str(run_dir))
        self.assertEqual(metadata["status"], "failed")
        self.assertIsNotNone(metadata["ended_at"])
        self.assertEqual(len(storage.load_records(str(run_dir))), 1)
        with self.csv_path.open(newline="", encoding="utf-8") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_keyboard_interrupt_marks_failed_and_renders_partial_records(self):
        with mock.patch(
            "tokencount.storage._run_id", return_value="earlier"
        ), mock.patch(
            "tokencount.storage.utc_timestamp", return_value="2000-01-01T00:00:00Z"
        ):
            earlier = storage.create_run([], [], [], runs_dir=str(self.runs_dir))
            storage.finish_run(earlier, "complete")
        earlier_root = Path(earlier)
        before = {
            path.relative_to(earlier_root): path.read_bytes()
            for path in earlier_root.rglob("*")
            if path.is_file()
        }
        models = run.models_for_family("deepseek")
        real_append = storage.append_record
        writes = 0

        def interrupt_second(run_dir, result_file, record):
            nonlocal writes
            writes += 1
            if writes == 1:
                real_append(run_dir, result_file, record)
                return
            with (Path(run_dir) / result_file).open("a", encoding="utf-8") as stream:
                stream.write('{"timestamp":')
            raise KeyboardInterrupt

        with mock.patch.object(storage, "append_record", side_effect=interrupt_second):
            with self.assertRaises(KeyboardInterrupt):
                self.run_worker("deepseek", models=models)

        current = next(
            path for path in self.runs_dir.iterdir() if path != earlier_root
        )
        metadata = storage.read_metadata(str(current))
        self.assertEqual(metadata["status"], "failed")
        self.assertIsNotNone(metadata["ended_at"])
        self.assertEqual(len(storage.load_records(str(current))), 1)
        torn_paths = [
            path
            for path in current.glob("*.jsonl")
            if path.read_bytes().endswith(b'{"timestamp":')
        ]
        self.assertEqual(len(torn_paths), 1)
        with self.csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["tokens"], "7")
        markdown_path = self.csv_path.parent / "table.md"
        json_path = self.csv_path.parent / "table.json"
        self.assertIn("deepseek-flash", markdown_path.read_text(encoding="utf-8"))
        self.assertEqual(
            json.loads(json_path.read_text(encoding="utf-8"))["run_id"],
            metadata["run_id"],
        )
        after = {
            path.relative_to(earlier_root): path.read_bytes()
            for path in earlier_root.rglob("*")
            if path.is_file()
        }
        self.assertEqual(after, before)

    def test_unknown_family_is_usage_error_without_creating_or_replacing_outputs(self):
        model = run.models_for_family("deepseek")[0]
        with mock.patch("tokencount.storage._run_id", return_value="earlier"):
            earlier = storage.create_run(
                [SAMPLE], [model], [], runs_dir=str(self.runs_dir)
            )
        record = {
            "timestamp": storage.utc_timestamp(),
            "file": SAMPLE.path,
            "file_type": SAMPLE.file_type,
            "sha256": SAMPLE.sha256,
            "chars": SAMPLE.chars,
            "count": 7,
            "output": {"token_ids": [1, 2, 3]},
            "error": None,
        }
        storage.append_record(
            earlier,
            storage.result_filename(model.provider, model.model, model.strategy),
            record,
        )
        storage.finish_run(earlier, "complete")
        run.render_results(str(self.csv_path))
        earlier_root = Path(earlier)
        derived_paths = (
            self.csv_path,
            self.csv_path.parent / "table.md",
            self.csv_path.parent / "table.json",
        )
        before_run = {
            path.relative_to(earlier_root): path.read_bytes()
            for path in earlier_root.rglob("*")
            if path.is_file()
        }
        before_views = {path: path.read_bytes() for path in derived_paths}

        with (
            mock.patch.object(run, "load_entries", return_value=[]) as entries,
            mock.patch.object(run, "fetch_corpus", side_effect=fake_corpus) as fetch,
            mock.patch.object(run, "models_for_family", return_value=[]),
            mock.patch.object(
                storage, "create_run", wraps=storage.create_run
            ) as create,
            mock.patch.object(
                run, "render_results", wraps=run.render_results
            ) as render,
            mock.patch("sys.stderr"),
        ):
            with self.assertRaises(SystemExit) as cm:
                run.main(
                    ["--family", "unknown", "--results-csv", str(self.csv_path)]
                )

        self.assertEqual(cm.exception.code, 2)
        entries.assert_not_called()
        fetch.assert_not_called()
        create.assert_not_called()
        render.assert_not_called()
        self.assertEqual(list(self.runs_dir.iterdir()), [earlier_root])
        after_run = {
            path.relative_to(earlier_root): path.read_bytes()
            for path in earlier_root.rglob("*")
            if path.is_file()
        }
        self.assertEqual(after_run, before_run)
        self.assertEqual(
            {path: path.read_bytes() for path in derived_paths}, before_views
        )

    def test_unknown_family_direct_worker_rejects_before_fetch_or_creation(self):
        with (
            mock.patch.object(run, "models_for_family", return_value=[]),
            mock.patch.object(run, "fetch_corpus") as fetch,
            mock.patch.object(storage, "create_run") as create,
        ):
            with self.assertRaisesRegex(ValueError, "unknown family: unknown"):
                run.run_worker("unknown")
        fetch.assert_not_called()
        create.assert_not_called()
        self.assertFalse(self.runs_dir.exists())

    def test_local_family_worker_runs_sequentially(self):
        with mock.patch.object(run, "ThreadPoolExecutor") as pool:
            rc, count, _ = self.run_worker("deepseek")
        self.assertEqual(rc, 0)
        self.assertEqual(count.call_count, 2)
        pool.assert_not_called()
        records = storage.load_records(str(self.only_run_dir()))
        self.assertEqual(
            {record["model"] for record in records},
            {"deepseek-flash", "deepseek-v4-pro"},
        )

    def test_worker_bar_kwargs(self):
        with mock.patch.object(run, "tqdm", side_effect=lambda it, **kw: it) as progress:
            rc, _, _ = self.run_worker(
                "openai", env={"OPENAI_API_KEY": "k"}, bar_position=3
            )
        self.assertEqual(rc, 0)
        progress.assert_called_once()
        kwargs = progress.call_args.kwargs
        self.assertEqual(
            (
                kwargs["desc"],
                kwargs["unit"],
                kwargs["position"],
                kwargs["leave"],
                kwargs["disable"],
            ),
            ("openai", "pair", 3, True, None),
        )


class TestSplitFamilies(unittest.TestCase):
    def test_split_families_from_registry(self):
        families = sorted({m.family for m in run.REGISTRY})
        api, local = run.split_families(families)
        self.assertEqual(set(api), {"openai", "anthropic", "google", "glm", "kimi"})
        self.assertEqual(
            set(local), {"deepseek", "mistral", "glm_local", "kimi_local"}
        )


class TestOrchestrator(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs_dir = self.root / "runs"
        self.csv_path = self.root / "derived" / "results.csv"
        patcher = mock.patch.object(run, "RUNS_DIR", str(self.runs_dir))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run_main(
        self,
        argv=None,
        popen_rcs=(0,) * 5,
        run_rcs=(0,) * 4,
        interrupt=False,
        reap_interrupts=0,
        popen_interrupt_at=None,
        popen_error=None,
        expect_error=False,
        on_popen=None,
        real_render=False,
    ):
        popens = []
        runs = []
        created = []
        calls = []
        render_statuses = []
        real_create = storage.create_run
        real_render_results = run.render_results

        def create_run(*args, **kwargs):
            run_dir = real_create(*args, **kwargs)
            created.append(run_dir)
            return run_dir

        def fake_popen(cmd, env=None):
            index = len(popens)
            if index == popen_interrupt_at:
                raise KeyboardInterrupt
            if popen_error is not None and index == popen_error[0]:
                raise popen_error[1]
            proc = mock.Mock()
            if interrupt:
                proc.poll.return_value = None
                if index == 0:
                    effects = [KeyboardInterrupt()]
                    effects.extend(
                        KeyboardInterrupt() for _ in range(reap_interrupts)
                    )
                    effects.append(0)
                else:
                    effects = [0]
                proc.wait.side_effect = effects
            elif popen_interrupt_at is not None or popen_error is not None:
                proc.poll.return_value = None
                proc.wait.return_value = 0
            else:
                proc.wait.return_value = popen_rcs[index]
                proc.poll.return_value = 0
            popens.append((proc, cmd, env))
            if on_popen is not None:
                on_popen(cmd, created[-1] if created else None)
            return proc

        def fake_run(cmd, env=None, check=False):
            runs.append((cmd, env))
            return subprocess.CompletedProcess(
                args=cmd, returncode=run_rcs[len(runs) - 1]
            )

        def render(results_csv=None):
            calls.append("render")
            render_statuses.append(
                storage.read_metadata(created[-1])["status"] if created else None
            )
            if real_render:
                real_render_results(results_csv)

        with (
            mock.patch.object(run, "resolve_secrets", return_value=ALL_SECRETS),
            mock.patch.object(run, "load_entries", return_value=[]),
            mock.patch.object(run, "fetch_corpus", side_effect=fake_corpus) as fetch,
            mock.patch.object(run, "subprocess") as sp,
            mock.patch.object(storage, "create_run", side_effect=create_run) as create,
            mock.patch.object(run, "render_results", side_effect=render),
        ):
            sp.Popen.side_effect = fake_popen
            sp.run.side_effect = fake_run
            rc = None
            error = None
            try:
                rc = run.main(list(argv or []))
            except BaseException as exc:
                if not expect_error:
                    raise
                error = exc
        return SimpleNamespace(
            rc=rc,
            error=error,
            popens=popens,
            runs=runs,
            created=created,
            calls=calls,
            render_statuses=render_statuses,
            create=create,
            fetch=fetch,
        )

    def test_one_run_directory_is_shared_by_all_workers(self):
        result = self._run_main()

        self.assertEqual(result.rc, 0)
        result.create.assert_called_once()
        self.assertEqual(len(result.created), 1)
        create_args = result.create.call_args
        self.assertEqual(create_args.args[0], [SAMPLE])
        self.assertEqual(create_args.args[1], run.REGISTRY)
        self.assertEqual(create_args.args[2], [])
        self.assertEqual(create_args.kwargs["runs_dir"], str(self.runs_dir))
        run_dir = result.created[0]
        metadata = storage.read_metadata(run_dir)
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(metadata["command_line"], [])
        self.assertEqual(len(metadata["tokenizers"]), len(run.REGISTRY))
        self.assertEqual(result.calls, ["render"])
        self.assertEqual(result.render_statuses, ["complete"])
        self.assertEqual(result.fetch.call_args.kwargs["fresh"], False)

        self.assertEqual(len(result.popens), 5)
        self.assertEqual(len(result.runs), 4)
        api_families = []
        positions = set()
        for proc, cmd, env in result.popens:
            self.assertEqual(cmd[:3], [".venv/bin/python", "-m", "tokencount"])
            family = cmd[cmd.index("--family") + 1]
            api_families.append(family)
            positions.add(cmd[cmd.index("--bar-position") + 1])
            self.assertNotIn("--results-csv", cmd)
            self.assertEqual(env["TOKENCOUNT_RUN_DIR"], run_dir)
            self.assertEqual(
                set(env), {"PYTHONPATH", FAMILY_KEY[family], "TOKENCOUNT_RUN_DIR"}
            )
            self.assertEqual(env[FAMILY_KEY[family]], ALL_SECRETS[FAMILY_KEY[family]])
        self.assertEqual(api_families, sorted(FAMILY_KEY))
        self.assertEqual(positions, {"0", "1", "2", "3", "4"})

        local_families = []
        for cmd, env in result.runs:
            family = cmd[cmd.index("--family") + 1]
            local_families.append(family)
            self.assertEqual(cmd[cmd.index("--bar-position") + 1], "0")
            self.assertNotIn("--results-csv", cmd)
            self.assertEqual(env["TOKENCOUNT_RUN_DIR"], run_dir)
            self.assertEqual(set(env), {"PYTHONPATH", "TOKENCOUNT_RUN_DIR"})
        self.assertEqual(local_families, sorted(LOCAL_FAMILIES))

    def test_shared_worker_loads_manifest_without_fetch_or_finalization(self):
        sample_path = self.root / "samples" / "text" / "France"
        sample_path.parent.mkdir(parents=True)
        data = "héllo".encode("utf-8")
        sample_path.write_bytes(data)
        sample = Sample(
            path=str(sample_path),
            file_type="text",
            name="France",
            sha256=hashlib.sha256(data).hexdigest(),
            chars=5,
            text="héllo",
        )
        model = Model(
            provider="openai",
            model="gpt-test",
            family="openai",
            strategy="openai_api",
            key_env="OPENAI_API_KEY",
        )
        run_dir = storage.create_run(
            [sample], [model], ["parent"], runs_dir=str(self.runs_dir)
        )
        real_load_samples = storage.load_samples
        with (
            mock.patch.object(run, "models_for_family", return_value=[model]),
            mock.patch.object(run, "fetch_corpus", side_effect=fake_corpus) as fetch,
            mock.patch.object(run, "render_results") as render,
            mock.patch.object(
                storage, "load_samples", wraps=real_load_samples
            ) as load_samples,
            mock.patch.object(
                counters,
                "count_token_result",
                return_value=counters.CountResult(7, {"request_id": "final"}),
            ),
            mock.patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "k", "TOKENCOUNT_RUN_DIR": run_dir},
                clear=True,
            ),
        ):
            rc = run.main(
                ["--family", "openai", "--results-csv", str(self.csv_path)]
            )

        self.assertEqual(rc, 0)
        load_samples.assert_called_once_with(run_dir)
        fetch.assert_not_called()
        render.assert_not_called()
        self.assertEqual(len(list(self.runs_dir.iterdir())), 1)
        metadata = storage.read_metadata(run_dir)
        self.assertEqual(metadata["status"], "running")
        self.assertIsNone(metadata["ended_at"])
        records = storage.load_records(run_dir)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["output"], {"request_id": "final"})

    def test_failed_worker_marks_run_failed_before_render(self):
        result = self._run_main(popen_rcs=(0, 1, 0, 0, 0))

        self.assertEqual(result.rc, 1)
        self.assertEqual(len(result.created), 1)
        metadata = storage.read_metadata(result.created[0])
        self.assertEqual(metadata["status"], "failed")
        ended_at = datetime.fromisoformat(metadata["ended_at"].replace("Z", "+00:00"))
        self.assertEqual(ended_at.utcoffset(), timedelta(0))
        self.assertEqual(result.calls, ["render"])
        self.assertEqual(result.render_statuses, ["failed"])

    def test_fresh_flag_propagates_to_children_and_parent_fetch(self):
        result = self._run_main(["--fresh"])

        self.assertEqual(result.rc, 0)
        self.assertEqual(result.fetch.call_args.kwargs["fresh"], True)
        for _, cmd, _ in result.popens:
            self.assertIn("--fresh", cmd)
        for cmd, _ in result.runs:
            self.assertIn("--fresh", cmd)
        self.assertEqual(len(result.created), 1)
        metadata = storage.read_metadata(result.created[0])
        self.assertEqual(metadata["command_line"], ["--fresh"])

    def test_interrupt_during_later_popen_cleans_up_launched_children(self):
        result = self._run_main(popen_interrupt_at=2, expect_error=True)

        self.assertIsNone(result.error)
        self.assertEqual(result.rc, 1)
        self.assertEqual(len(result.created), 1)
        self.assertEqual(len(result.popens), 2)
        self.assertEqual(result.runs, [])
        for proc, _, _ in result.popens:
            proc.terminate.assert_called_once_with()
            proc.wait.assert_called_once_with(timeout=5)
        metadata = storage.read_metadata(result.created[0])
        self.assertEqual(metadata["status"], "failed")
        self.assertIsNotNone(metadata["ended_at"])
        self.assertEqual(result.calls, ["render"])
        self.assertEqual(result.render_statuses, ["failed"])

    def test_popen_error_marks_run_failed_and_cleans_up_launched_children(self):
        result = self._run_main(
            popen_error=(2, RuntimeError("launch failed")), expect_error=True
        )

        self.assertIsInstance(result.error, RuntimeError)
        self.assertEqual(str(result.error), "launch failed")
        self.assertEqual(len(result.created), 1)
        self.assertEqual(len(result.popens), 2)
        for proc, _, _ in result.popens:
            proc.terminate.assert_called_once_with()
            proc.wait.assert_called_once_with(timeout=5)
        metadata = storage.read_metadata(result.created[0])
        self.assertEqual(metadata["status"], "failed")
        self.assertIsNotNone(metadata["ended_at"])
        self.assertEqual(result.calls, ["render"])
        self.assertEqual(result.render_statuses, ["failed"])

    def test_repeated_interrupt_kills_and_reaps_child(self):
        result = self._run_main(interrupt=True, reap_interrupts=1)

        self.assertIsNone(result.error)
        self.assertEqual(result.rc, 1)
        first = result.popens[0][0]
        first.terminate.assert_called_once_with()
        first.kill.assert_called_once_with()
        self.assertEqual(first.wait.call_count, 3)
        metadata = storage.read_metadata(result.created[0])
        self.assertEqual(metadata["status"], "failed")
        self.assertIsNotNone(metadata["ended_at"])
        self.assertEqual(result.calls, ["render"])
        self.assertEqual(result.render_statuses, ["failed"])

    def test_keyboard_interrupt_marks_current_run_failed_and_renders_partial(self):
        with (
            mock.patch.object(storage, "_run_id", return_value="earlier"),
            mock.patch.object(
                storage, "utc_timestamp", return_value="2000-01-01T00:00:00Z"
            ),
        ):
            earlier = storage.create_run(
                [], [], [], runs_dir=str(self.runs_dir)
            )
            storage.finish_run(earlier, "complete")
        earlier_root = Path(earlier)
        before = {
            path.relative_to(earlier_root): path.read_bytes()
            for path in earlier_root.rglob("*")
            if path.is_file()
        }
        written = False

        def write_partial(cmd, run_dir):
            nonlocal written
            if written or run_dir is None:
                return
            written = True
            family = cmd[cmd.index("--family") + 1]
            model = run.models_for_family(family)[0]
            record = {
                "timestamp": storage.utc_timestamp(),
                "file": SAMPLE.path,
                "file_type": SAMPLE.file_type,
                "sha256": SAMPLE.sha256,
                "chars": SAMPLE.chars,
                "count": 7,
                "output": {"request_id": "partial"},
                "error": None,
            }
            storage.append_record(
                run_dir,
                storage.result_filename(
                    model.provider, model.model, model.strategy
                ),
                record,
            )

        result = self._run_main(
            ["--results-csv", str(self.csv_path)],
            interrupt=True,
            on_popen=write_partial,
            real_render=True,
        )

        self.assertEqual(result.rc, 1)
        self.assertEqual(len(result.created), 1)
        self.assertEqual(len(result.popens), 5)
        self.assertEqual(result.runs, [])
        for proc, _, _ in result.popens:
            proc.terminate.assert_called_once_with()
            proc.wait.assert_called()
        metadata = storage.read_metadata(result.created[0])
        self.assertEqual(metadata["status"], "failed")
        ended_at = datetime.fromisoformat(metadata["ended_at"].replace("Z", "+00:00"))
        self.assertEqual(ended_at.utcoffset(), timedelta(0))
        self.assertEqual(result.calls, ["render"])
        self.assertEqual(result.render_statuses, ["failed"])
        with self.csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["tokens"], "7")
        self.assertTrue((self.csv_path.parent / "table.md").is_file())
        self.assertTrue((self.csv_path.parent / "table.json").is_file())
        after = {
            path.relative_to(earlier_root): path.read_bytes()
            for path in earlier_root.rglob("*")
            if path.is_file()
        }
        self.assertEqual(after, before)


class TestSecretsGuard(unittest.TestCase):
    def test_dotenv_loaded_and_process_env_wins(self):
        import os as _os, tempfile as _tf

        with _tf.NamedTemporaryFile("w", suffix=".env", delete=False) as f:
            f.write("OPENAI_API_KEY=from-dotenv\n# comment\n")
            path = f.name
        try:
            with mock.patch.dict(_os.environ, {"OPENAI_API_KEY": "from-env"}):
                self.assertEqual(
                    run.resolve_secrets(dotenv_path=path)["OPENAI_API_KEY"], "from-env"
                )
            with mock.patch.dict(_os.environ, {}, clear=True):
                self.assertEqual(
                    run.resolve_secrets(dotenv_path=path)["OPENAI_API_KEY"],
                    "from-dotenv",
                )
        finally:
            _os.unlink(path)

    def test_missing_dotenv_and_keys_yield_empty_dict(self):
        import os as _os

        with mock.patch.dict(_os.environ, {}, clear=True):
            self.assertEqual(run.resolve_secrets(dotenv_path="/nonexistent/.env"), {})


class TestOfflinePartialRun(unittest.TestCase):
    def test_missing_key_rows_and_exit_zero(self):
        def no_network(request):
            raise AssertionError("no HTTP call expected")

        counters.TRANSPORT = httpx.MockTransport(no_network)
        try:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                runs_dir = root / "runs"
                csv_path = root / "derived" / "results.csv"
                with (
                    mock.patch.object(run, "RUNS_DIR", str(runs_dir)),
                    mock.patch.object(run, "load_entries", return_value=[]),
                    mock.patch.object(run, "fetch_corpus", fake_corpus),
                    mock.patch.dict(os.environ, {}, clear=True),
                ):
                    rc = run.main(
                        ["--family", "glm", "--results-csv", str(csv_path)]
                    )
                self.assertEqual(rc, 0)
                run_dirs = list(runs_dir.iterdir()) if runs_dir.exists() else []
                self.assertEqual(len(run_dirs), 1)
                records = storage.load_records(str(run_dirs[0]))
                self.assertEqual(len(records), 1)
                for record in records:
                    self.assertEqual(record["output"], "NA")
                    self.assertIsNone(record["count"])
                    self.assertEqual(
                        record["error"],
                        {
                            "kind": "missing_key",
                            "message": "missing key Z_AI_API_KEY",
                        },
                    )
        finally:
            counters.TRANSPORT = None


class TestIndependentRunVerification(unittest.TestCase):
    def test_two_identical_executions_preserve_first_run(self):
        model = Model(
            provider="openai",
            model="gpt-test",
            family="openai",
            strategy="openai_api",
            key_env="OPENAI_API_KEY",
        )
        detailed_result = counters.CountResult(
            7,
            {
                "input_tokens": 7,
                "request_id": "final",
                "usage": {"input_tokens": 7, "cached_tokens": 0},
            },
        )
        derived_run_dirs = []
        real_derived_rows = run.table.derived_rows

        def record_derivation(run_dir):
            derived_run_dirs.append(Path(run_dir))
            return real_derived_rows(run_dir)

        def snapshot(run_dir):
            root = Path(run_dir)
            return {
                path.relative_to(root).as_posix(): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
            }

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            csv_path = root / "derived" / "results.csv"
            markdown_path = root / "derived" / "table.md"
            json_path = root / "derived" / "table.json"
            argv = ["--family", "openai", "--results-csv", str(csv_path)]
            with (
                mock.patch.object(run, "RUNS_DIR", str(runs_dir)),
                mock.patch.object(run, "models_for_family", return_value=[model]),
                mock.patch.object(run, "load_entries", return_value=[]),
                mock.patch.object(run, "fetch_corpus", side_effect=fake_corpus),
                mock.patch.object(
                    counters, "count_token_result", return_value=detailed_result
                ),
                mock.patch.object(
                    run.table, "derived_rows", side_effect=record_derivation
                ),
                mock.patch.object(
                    storage,
                    "utc_timestamp",
                    side_effect=[
                        "2026-12-20T10:00:00.000000Z",
                        "2026-12-20T10:00:01.000000Z",
                        "2026-12-20T10:00:02.000000Z",
                        "2026-12-20T10:00:10.000000Z",
                        "2026-12-20T10:00:11.000000Z",
                        "2026-12-20T10:00:12.000000Z",
                    ],
                ),
                mock.patch("tokencount.table.REGISTRY", [model]),
                mock.patch(
                    "tokencount.table.load_entries",
                    return_value=[SimpleNamespace(file_type="text")],
                ),
                mock.patch.dict(os.environ, {"OPENAI_API_KEY": "k"}, clear=True),
            ):
                self.assertEqual(run.main(argv), 0)
                first_dir = next(runs_dir.iterdir())
                first_id = storage.read_metadata(str(first_dir))["run_id"]
                first_snapshot = snapshot(first_dir)

                self.assertEqual(run.main(argv), 0)

                run_dirs = list(runs_dir.iterdir())
                self.assertEqual(len(run_dirs), 2)
                second_dir = next(path for path in run_dirs if path != first_dir)
                second_id = storage.read_metadata(str(second_dir))["run_id"]
                self.assertNotEqual(first_id, second_id)
                self.assertEqual(derived_run_dirs, [first_dir, second_dir])
                self.assertEqual(snapshot(first_dir), first_snapshot)

            with csv_path.open(newline="", encoding="utf-8") as stream:
                csv_rows = list(csv.DictReader(stream))
            markdown = markdown_path.read_text(encoding="utf-8")
            json_text = json_path.read_text(encoding="utf-8")
            website_json = json.loads(json_text)
            second_records = storage.load_records(str(second_dir))

        self.assertEqual(
            csv_rows,
            [
                {
                    "timestamp": "2026-12-20T10:00:11.000000Z",
                    "provider": "openai",
                    "model": "gpt-test",
                    "strategy": "openai_api",
                    "file": SAMPLE.path,
                    "file_type": "text",
                    "sha256": SAMPLE.sha256,
                    "chars": "5",
                    "tokens": "7",
                    "note": "",
                }
            ],
        )
        self.assertEqual(
            markdown,
            "| model | text | Total |\n"
            "|---|---|---|\n"
            "| gpt-test | 7 | 7 |\n",
        )
        self.assertEqual(
            website_json,
            {
                "run_id": second_id,
                "columns": ["model", "text", "Total"],
                "rows": [{"model": "gpt-test", "text": 7, "Total": 7}],
            },
        )
        self.assertNotIn(first_id, json_text)
        self.assertEqual(len(second_records), 1)
        self.assertEqual(second_records[0]["output"], detailed_result.output)
