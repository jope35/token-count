import argparse
import os
import re
import subprocess
import sys
from subprocess import TimeoutExpired
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from urllib.parse import unquote_plus

import httpx
from tqdm import tqdm

from tokencount import counters, storage, table
from tokencount.corpus import fetch_corpus, load_entries
from tokencount.models import REGISTRY, models_for_family

CSV_COLUMNS = table.CSV_COLUMNS
RESULTS_CSV = "results/results.csv"
RUNS_DIR = storage.RUNS_DIR
API_CONCURRENCY = 4

SECRET_KEYS = sorted({m.key_env for m in REGISTRY if m.key_env})


def route_env(family: str) -> str:
    return ".venv"


def family_env(family: str, secrets: dict, run_dir: str | None = None) -> dict:
    env = {"PYTHONPATH": "src"}
    key_env = models_for_family(family)[0].key_env
    if key_env in secrets:
        env[key_env] = secrets[key_env]
    if run_dir is not None:
        env["TOKENCOUNT_RUN_DIR"] = run_dir
    return env


def _parse_dotenv(path: str) -> dict:
    values = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise ValueError(f"malformed line in {path}: {line!r}")
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            values[key] = value
    return values


def resolve_secrets(dotenv_path: str = ".env") -> dict:
    dotenv = _parse_dotenv(dotenv_path) if os.path.exists(dotenv_path) else {}
    secrets = {}
    for key in SECRET_KEYS:
        value = os.environ.get(key, dotenv.get(key))
        if value is not None:
            secrets[key] = value
    return secrets


_URL_RE = re.compile(
    r"https?://[^\s\"'<>]+|/[^\s\"'<>]*\?[^\s\"'<>]*", re.IGNORECASE
)
_QUERY_RE = re.compile(r"[?&][A-Za-z_][A-Za-z0-9_-]*=[^\s\"'<>]*")
_SENSITIVE_ASSIGNMENT_RE = re.compile(
    r"\b(?:api[-_]?key|key|token|access[-_]?token|auth(?:orization)?|"
    r"secret|password|credential)\s*=\s*[^\s&;,\"'<>]+",
    re.IGNORECASE,
)
_SENSITIVE_KEYS = {
    "api_key",
    "api-key",
    "key",
    "token",
    "access_token",
    "access-token",
    "auth",
    "authorization",
    "secret",
    "password",
    "credential",
}


def _redact_error(value, key):
    def clean(text):
        text = _URL_RE.sub("[redacted]", text)
        text = _QUERY_RE.sub("[redacted]", text)
        text = _SENSITIVE_ASSIGNMENT_RE.sub("[redacted]", text)
        if not key:
            return text
        if len(key) == 1:
            pattern = rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])"
            return re.sub(pattern, "[redacted]", text)
        return text.replace(key, "[redacted]")

    def walk(item):
        if isinstance(item, str):
            candidate = item
            redacted = False
            while True:
                cleaned = clean(candidate)
                if cleaned != candidate:
                    redacted = True
                decoded = unquote_plus(cleaned)
                if decoded == cleaned:
                    return cleaned if redacted else item
                candidate = decoded
        if isinstance(item, list):
            return [walk(entry) for entry in item]
        if isinstance(item, tuple):
            return tuple(walk(entry) for entry in item)
        if isinstance(item, dict):
            cleaned = {}
            for entry_key, entry in item.items():
                clean_key = walk(entry_key) if isinstance(entry_key, str) else entry_key
                if isinstance(entry_key, str) and entry_key.lower() in _SENSITIVE_KEYS:
                    cleaned[clean_key] = "[redacted]"
                else:
                    cleaned[clean_key] = walk(entry)
            return cleaned
        return item

    return walk(value)


def count_sample(model, sample, key) -> dict:
    try:
        result = counters.count_token_result(
            model.strategy,
            model.model,
            sample.text,
            key=key,
            tokenizer_file=model.tokenizer_file,
        )
        return {"count": result.count, "output": result.output, "error": None}
    except counters.MissingKeyError as error:
        return {
            "count": None,
            "output": "NA",
            "error": {
                "kind": "missing_key",
                "message": _redact_error(f"missing key {error.env}", key),
            },
        }
    except counters.UnsupportedModelError as error:
        return {
            "count": None,
            "output": "NA",
            "error": {
                "kind": "unsupported_model",
                "message": _redact_error(str(error), key),
                "detail": _redact_error(error.args[0], key),
            },
        }
    except httpx.HTTPStatusError as error:
        try:
            response_detail = error.response.json()
        except ValueError:
            response_detail = error.response.text
        return {
            "count": None,
            "output": "NA",
            "error": {
                "kind": "http_error",
                "message": _redact_error(
                    f"HTTP {error.response.status_code}", key
                ),
                "response": _redact_error(response_detail, key),
            },
        }
    except Exception as error:
        return {
            "count": None,
            "output": "NA",
            "error": {
                "kind": "error",
                "message": _redact_error(str(error), key),
            },
        }


def _count_one(item, key) -> dict:
    model, sample = item
    return {
        "timestamp": storage.utc_timestamp(),
        "file": sample.path,
        "file_type": sample.file_type,
        "sha256": sample.sha256,
        "chars": sample.chars,
        **count_sample(model, sample, key),
    }


def run_worker(
    family: str,
    fresh: bool = False,
    results_csv: str | None = None,
    bar_position: int = 0,
    run_dir: str | None = None,
    command_line: list[str] | None = None,
) -> int:
    owning_worker = run_dir is None
    models = models_for_family(family)
    if not models:
        raise ValueError(f"unknown family: {family}")
    if owning_worker:
        samples = fetch_corpus(load_entries(), fresh=fresh, show_progress=False)
        run_dir = storage.create_run(
            samples, models, command_line or [], runs_dir=RUNS_DIR
        )
    else:
        samples = storage.load_samples(run_dir)
    try:
        key = os.environ.get(models[0].key_env) if models[0].key_env else None
        items = [(model, sample) for model in models for sample in samples]
        bar = dict(
            desc=family, unit="pair", position=bar_position, leave=True, disable=None
        )

        def write_record(item, record):
            model = item[0]
            result_file = storage.result_filename(
                model.provider, model.model, model.strategy
            )
            storage.append_record(run_dir, result_file, record)

        if models[0].strategy in counters.LOCAL_STRATEGIES:
            for item in tqdm(items, **bar):
                write_record(item, _count_one(item, key))
        else:
            with ThreadPoolExecutor(max_workers=API_CONCURRENCY) as pool:
                records = tqdm(pool.map(partial(_count_one, key=key), items), **bar)
                for item, record in zip(items, records):
                    write_record(item, record)
    except BaseException:
        if owning_worker:
            storage.finish_run(run_dir, "failed")
            render_results(results_csv)
        raise
    if owning_worker:
        storage.finish_run(run_dir, "complete")
        render_results(results_csv)
    return 0


def split_families(families) -> tuple[list, list]:
    api_families = []
    local_families = []
    for family in families:
        # all models of a family share a strategy
        if models_for_family(family)[0].strategy in counters.LOCAL_STRATEGIES:
            local_families.append(family)
        else:
            api_families.append(family)
    return api_families, local_families


def render_results(results_csv: str | None = None) -> None:
    if results_csv is None:
        csv_path = RESULTS_CSV
        markdown_path = "results/table.md"
        json_path = "results/table.json"
    else:
        csv_path = results_csv
        dirname = os.path.dirname(results_csv)
        markdown_path = os.path.join(dirname, "table.md")
        json_path = os.path.join(dirname, "table.json")
    table.write_derived_views(
        csv_path=csv_path,
        markdown_path=markdown_path,
        json_path=json_path,
        runs_dir=RUNS_DIR,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tokencount")
    parser.add_argument("--family")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--results-csv", default=None)
    parser.add_argument("--bar-position", type=int, default=0)
    command_line = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(command_line)

    if args.family:
        if not models_for_family(args.family):
            parser.error(f"unknown family: {args.family}")
        return run_worker(
            args.family,
            fresh=args.fresh,
            results_csv=args.results_csv,
            bar_position=args.bar_position,
            run_dir=os.environ.get("TOKENCOUNT_RUN_DIR"),
            command_line=command_line,
        )

    secrets = resolve_secrets()
    samples = fetch_corpus(load_entries(), fresh=args.fresh)
    run_dir = storage.create_run(
        samples, REGISTRY, command_line, runs_dir=RUNS_DIR
    )
    families = sorted({m.family for m in REGISTRY})
    api_families, local_families = split_families(families)
    returncodes = []
    procs = []
    try:
        for i, family in enumerate(api_families):
            cmd = [
                f"{route_env(family)}/bin/python",
                "-m",
                "tokencount",
                "--family",
                family,
                "--bar-position",
                str(i),
            ]
            if args.fresh:
                cmd.append("--fresh")
            procs.append(
                subprocess.Popen(cmd, env=family_env(family, secrets, run_dir=run_dir))
            )
        for proc in procs:
            returncodes.append(proc.wait())
        for family in local_families:
            cmd = [
                f"{route_env(family)}/bin/python",
                "-m",
                "tokencount",
                "--family",
                family,
                "--bar-position",
                "0",
            ]
            if args.fresh:
                cmd.append("--fresh")
            proc = subprocess.run(
                cmd, env=family_env(family, secrets, run_dir=run_dir), check=False
            )
            returncodes.append(proc.returncode)
    except BaseException as error:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            timeout = 5
            while True:
                try:
                    if timeout is None:
                        proc.wait()
                    else:
                        proc.wait(timeout=timeout)
                    break
                except TimeoutExpired:
                    proc.kill()
                    timeout = None
                except KeyboardInterrupt:
                    proc.kill()
                    timeout = None
        storage.finish_run(run_dir, "failed")
        render_results(args.results_csv)
        if isinstance(error, KeyboardInterrupt):
            return 1
        raise
    status = "complete" if all(rc == 0 for rc in returncodes) else "failed"
    storage.finish_run(run_dir, status)
    render_results(args.results_csv)
    return 0 if status == "complete" else 1
