# Independent Run Results Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Store every token-count invocation as a unique run with independent model JSON files, input hashes, metadata, and a run-local table.

**Architecture:** A new `results.py` module owns run directories and atomic JSON storage. The existing family subprocesses call one `run_model` function per model and write directly into the current run. The orchestrator and table reader use the run manifest instead of a shared CSV.

**Tech Stack:** Python 3.14, standard-library `json`, `hashlib`, `uuid`, `pathlib`, existing `tqdm` and counting libraries, `unittest`, uv.

**Spec:** `docs/superpowers/specs/2026-12-19-independent-run-results-design.md`

## Global Constraints

- Use Python's standard library for JSON, hashes, unique ids, and atomic file replacement.
- Keep the existing `unittest` style and uv workflow.
- Keep one subprocess per family and the current secret scoping.
- Keep at most four concurrent requests per API family. Local models stay sequential.
- Keep the existing note values and table cell behavior.
- The normal command stays `PYTHONPATH=src .venv/bin/python -m tokencount`.
- Earlier runs remain byte-for-byte unchanged.
- Every invocation counts every selected model and input again.
- No secret or API key may enter a manifest or result file.

## Review Focus

- Input bytes change after the manifest is written. `test_load_samples_from_manifest_rejects_hash_mismatch` in Task 2 pins the failure.
- A model fails while its family peer succeeds. `test_worker_continues_after_model_failure` in Task 3 pins independent output.
- A rerun has identical inputs. `test_two_local_runs_preserve_first_run` in Task 6 pins a second run and unchanged first-run bytes.
- A fetch, worker, table, or interrupt fails. Task 4 pins `failed`, `partial`, and `interrupted` states without a stuck `running` state.
- A secret enters result serialization. `test_result_files_do_not_contain_api_keys` in Task 3 and the manifest assertions in Task 1 pin secret exclusion.

### Task 1: Add run and model result storage

**Files:**
- Create: `src/tokencount/results.py`
- Create: `tests/test_results.py`

**Interfaces:**
- Consumes: `CorpusEntry` and `Sample` from `tokencount.corpus`.
- Produces: `create_run(results_root: str | None = None, fresh: bool = False) -> tuple[str, dict]`.
- Produces: `load_manifest(run_dir: str) -> dict` and `save_manifest(run_dir: str, manifest: dict) -> None`.
- Produces: `build_input_manifest(entries: list, samples: list) -> list[dict]`.
- Produces: `hash_input_set(inputs: list[dict]) -> str`.
- Produces: `hash_tokenizer_files(tokenizer_file: str | None) -> list[dict]`.
- Produces: `model_result_path(run_dir: str, model_id: str) -> str`.
- Produces: `save_model_result(run_dir: str, result: dict) -> None` and `load_model_results(run_dir: str) -> list[dict]`.

- [ ] **Step 1: Write failing storage tests**

Create `tests/test_results.py` with these tests:

- `test_create_run_makes_unique_directories_without_touching_previous_run`: call `create_run` twice with one temporary root. Assert different run ids and directories. Assert the first `run.json` bytes remain unchanged. Assert initial `status == "running"`, `finished_at is None`, `inputs == []`, and the supplied `fresh` value.
- `test_create_run_collision_never_overwrites`: patch internal `_new_run_id` to return `fixed`. Call `create_run` twice. Assert `FileExistsError` on the second call and unchanged first-manifest bytes.
- `test_input_manifest_and_hash_include_source_and_content`: build one entry and sample. Assert `path`, `file_type`, `name`, `url`, `sha256`, and `chars`. For `inputs == [{"path": "samples/text/A", "sha256": "abc"}]`, assert `hash_input_set(inputs) == hashlib.sha256(b'[{"path":"samples/text/A","sha256":"abc"}]').hexdigest()`.
- `test_input_manifest_rejects_mismatched_entry_and_sample`: pair different names or different list lengths. Assert `ValueError`.
- `test_hash_tokenizer_files_covers_file_and_directory`: patch `results.REPO_ROOT` to the temporary root. Assert `None` returns `[]`. Assert one file returns one path and SHA-256 pair. Assert a directory returns every regular file in sorted relative-path order.
- `test_model_result_roundtrip_rejects_unsafe_model_id`: save and load a result. Assert equal data. Assert model ids outside `^[A-Za-z0-9._-]+$` raise `ValueError`.

- [ ] **Step 2: Run the storage tests and confirm the expected failure**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_results -v`
Expected: FAIL with `ModuleNotFoundError: tokencount.results`.

- [ ] **Step 3: Implement `src/tokencount/results.py`**

Define `RESULTS_ROOT = "results/runs"`, `SCHEMA_VERSION = 1`, and `REPO_ROOT = Path(__file__).resolve().parents[2]`. Resolve a `None` results root from `RESULTS_ROOT` at call time. Define internal `_new_run_id()` with a UTC timestamp plus eight random UUID hex characters. Create the run and `models/` directories with `exist_ok=False`.

Write the initial manifest with `schema_version`, `run_id`, `started_at`, `finished_at`, `status`, `fresh`, `inputs`, and `input_set_sha256`. Use `None` for unfinished timestamps and the input set hash.

Build input dictionaries by pairing `entries` and `samples` in order. Reject different list lengths or mismatched `(file_type, name)` pairs. Hash the canonical JSON list of `path` and `sha256` pairs sorted by `path`. Use sorted keys, `ensure_ascii=False`, UTF-8, and separators `(",", ":")`.

Hash one tokenizer file or every regular file below a tokenizer directory. Store repository-relative paths. Centralize safe model paths in `model_result_path`. Write JSON through a temporary file in the same directory followed by `os.replace`.

- [ ] **Step 4: Run the storage tests**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_results -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- src/tokencount/results.py tests/test_results.py
git commit -m "feat: add independent run result storage"
```

### Task 2: Load and authenticate manifest inputs

**Files:**
- Modify: `src/tokencount/corpus.py`
- Modify: `tests/test_corpus.py`

**Interfaces:**
- Consumes: input dictionaries produced by `build_input_manifest`.
- Produces: `class InputMismatchError(ValueError)`.
- Produces: `load_samples_from_manifest(inputs: list[dict]) -> list[Sample]`.

- [ ] **Step 1: Write failing manifest loading tests**

Add `TestLoadSamplesFromManifest` with:

- `test_load_samples_from_manifest_roundtrip`: write `héllo` bytes. Assert the returned `Sample` has the manifest path, type, name, text, SHA-256, and five characters.
- `test_load_samples_from_manifest_rejects_hash_mismatch`: change the bytes after building the input dictionary. Assert `InputMismatchError` and that the error names the path.
- `test_load_samples_from_manifest_rejects_char_mismatch`: keep the bytes unchanged but increment `chars`. Assert `InputMismatchError`.

- [ ] **Step 2: Run the corpus tests and confirm the expected failure**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_corpus -v`
Expected: FAIL because `InputMismatchError` and `load_samples_from_manifest` do not exist.

- [ ] **Step 3: Implement manifest loading in `src/tokencount/corpus.py`**

Read each listed path as bytes. Decode UTF-8. Recompute SHA-256 and character count. Raise `InputMismatchError` on either mismatch. Construct `Sample` only after both values match the manifest.

- [ ] **Step 4: Run the corpus tests**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_corpus -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- src/tokencount/corpus.py tests/test_corpus.py
git commit -m "feat: load samples from run manifests"
```

### Task 3: Calculate and store each model independently

**Files:**
- Modify: `src/tokencount/run.py`
- Modify: `tests/test_run.py`

**Interfaces:**
- Consumes: Task 1 storage functions and Task 2 `load_samples_from_manifest`.
- Produces: `count_sample(model, sample, key) -> tuple[int | None, str]`.
- Produces: `run_model(model, samples: list[Sample], key: str | None, run_dir: str, input_set_sha256: str, bar_position: int = 0) -> dict`.
- Produces: `run_worker(family: str, run_dir: str, bar_position: int = 0) -> int`.

- [ ] **Step 1: Replace CSV worker tests with model result tests**

Remove tests for `CSV_COLUMNS`, `read_dedup_keys`, `append_row`, torn CSV rows, pending files, and `aggregate_results`. Add:

- `test_run_model_writes_independent_json_with_metadata`: mock `count_tokens` to return `7`. Assert one model JSON contains the model identity, strategy, input set hash, non-null start and end times, `status == "complete"`, `error is None`, tokenizer hashes, and a numeric token result with the sample SHA-256.
- `test_worker_continues_after_model_failure`: wrap `run_model` so the first DeepSeek model raises and the second calls the real function. Assert return code `1`, first status `failed` with a non-null error, and second status `complete` with numeric results.
- `test_worker_hash_mismatch_marks_models_failed`: alter a manifest hash. Assert return code `1`, failed model files, and zero calls to `count_tokens`.
- `test_missing_key_is_complete_result`: unset the family key. Assert `tokens is None`, the existing `missing key <ENV>` note, `status == "complete"`, and worker return code `0`.
- `test_result_files_do_not_contain_api_keys`: set a known secret value and make `count_tokens` raise an error containing that value. Serialize the manifest and model result. Assert the secret value and any `key_env` field are absent, and assert a redaction marker is present. Keep the existing `missing key <ENV>` note behavior unchanged.
- `test_local_model_is_sequential_and_api_model_uses_pool_of_four`: pin the existing execution bounds and per-model progress description.

- [ ] **Step 2: Run the worker tests and confirm the expected failure**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_run.TestRunModel tests.test_run.TestWorker -v`
Expected: FAIL because the new signatures and JSON behavior do not exist.

- [ ] **Step 3: Implement per-model calculation and storage**

Change `_count_one` to return only `file`, `file_type`, `sha256`, `chars`, `tokens`, and `note`. Use an integer for successful counts and `None` for failures. Redact the active key value from exception notes and model-level `error` fields before serialization.

Implement `run_model` with one metadata dictionary and one results list. Hash tokenizer files through Task 1. Use a sequential loop for local strategies and `ThreadPoolExecutor(max_workers=API_CONCURRENCY)` for API strategies. Save through `save_model_result` and return the result dictionary.

Implement `run_worker` to read `run.json`, load manifest samples, and call `run_model` once per family model in registry order. If sample loading fails, write a `failed` result for every family model and return `1` without counting. Catch later model-level exceptions, write a `failed` result with `error` set, and continue. Return `1` if any model fails, otherwise `0`.

Remove cross-run dedup and all shared CSV write paths from this task.

- [ ] **Step 4: Run the worker tests**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_run.TestRunModel tests.test_run.TestWorker -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- src/tokencount/run.py tests/test_run.py
git commit -m "feat: calculate models into independent result files"
```

### Task 4: Create and finish a unique run in the orchestrator

**Files:**
- Modify: `src/tokencount/run.py`
- Modify: `tests/test_run.py`

**Interfaces:**
- Consumes: Task 1 `create_run`, `build_input_manifest`, `hash_input_set`, `load_manifest`, `save_manifest`, and `model_result_path`.
- Consumes: Task 3 `run_worker`.
- Produces: `render_results(run_dir: str) -> None`.
- Produces: `main(argv=None) -> int` with public `--family` and `--fresh`, plus internal `--worker-family`, `--run-dir`, and `--bar-position`.

- [ ] **Step 1: Replace orchestrator tests**

Add or update:

- `test_main_creates_manifest_and_dispatches_worker_run_dir`: assert one fetch, one created run, and worker commands containing `--worker-family` and the same `--run-dir`.
- `test_worker_mode_does_not_create_another_run`: call `main` with `--worker-family` and `--run-dir`. Assert direct `run_worker` execution and no `create_run` call.
- `test_family_filters_selected_workers`: assert `--family deepseek` starts no API process and runs only the DeepSeek worker.
- `test_fresh_applies_only_to_orchestrator_fetch`: assert `fetch_corpus(..., fresh=True)` and no `--fresh` in worker commands.
- `test_fetch_failure_marks_run_failed`: make `fetch_corpus` raise. Assert return code `1`, `status == "failed"`, non-null `finished_at`, and no worker launch.
- `test_worker_failure_marks_run_partial_and_renders`: assert return code `1`, table rendering, and `status == "partial"`.
- `test_keyboard_interrupt_marks_only_current_run_interrupted`: create an earlier run with sentinel bytes. Interrupt a child wait. Assert child termination, no table, current status `interrupted`, and identical earlier-run bytes.
- `test_table_failure_does_not_leave_run_running`: make `render_results` raise. Assert return code `1` and `status == "partial"`.
- `test_success_requires_all_selected_model_files`: omit one expected model file. Assert return code `1` and `status == "partial"`.

Retain the existing route, family environment, secret resolution, and family split tests.

- [ ] **Step 2: Run the orchestrator tests and confirm the expected failure**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_run.TestOrchestrator -v`
Expected: FAIL because the current orchestrator writes pending CSV files and has no run manifest states.

- [ ] **Step 3: Implement run orchestration**

Call storage through the `results` module so a patched `RESULTS_ROOT` applies. Return `run_worker` directly when `--worker-family` is present. Otherwise, create the run before fetching. On fetch success, save `inputs` and `input_set_sha256`. Select families from the optional public `--family` filter. Launch API families with `Popen` and run local families sequentially with the existing environment scoping.

Pass `--worker-family`, `--run-dir`, and `--bar-position` to children. Do not pass `--fresh`. Remove `PENDING_DIR`, pending cleanup, and aggregation.

After children finish, call `render_results(run_dir)`. Use `model_result_path` for the expected-file check. Mark the run `complete` only when every return code is zero and every selected model file exists. Otherwise mark it `partial`. Set `finished_at` on every exit path. Return zero only for a complete run.

On fetch failure, mark `failed` and return `1`. On interruption, terminate live children, mark `interrupted`, skip the table, and return `1`. On table failure, mark `partial` and return `1`.

- [ ] **Step 4: Run the orchestrator tests**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_run.TestOrchestrator -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- src/tokencount/run.py tests/test_run.py
git commit -m "feat: orchestrate immutable token count runs"
```

### Task 5: Render a table from one run directory

**Files:**
- Modify: `src/tokencount/table.py`
- Modify: `tests/test_table.py`

**Interfaces:**
- Consumes: Task 1 `load_manifest` and `load_model_results`.
- Produces: `write_table(run_dir: str) -> str`.
- Retains: `pivot(rows: list, models: list = None, file_types: list = None) -> tuple` and `render_markdown(pivot_result: tuple) -> str`.

- [ ] **Step 1: Replace CSV table tests with run directory tests**

Keep the numeric, note precedence, and Markdown rendering tests. Remove `dedup_key`, latest-row, and torn-CSV tests. Add:

- `test_write_table_reads_run_directory`: create a manifest and one model result through Task 1. Assert the table is written to `<run_dir>/table.md` and contains the expected counts.
- `test_table_uses_manifest_file_type_order`: use manifest order `go`, then `text`. Patch `load_entries` to raise if called. Assert that header order.
- `test_missing_model_file_renders_na`: omit a registry model file. Assert its cells are `n/a` and Total is `0`.
- `test_tokens_null_and_notes_keep_existing_cells`: assert `error`, `key`, and `n/a` rendering plus numeric-only Total behavior.

- [ ] **Step 2: Run the table tests and confirm the expected failure**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_table -v`
Expected: FAIL because `write_table` still expects a CSV path.

- [ ] **Step 3: Implement run-based table loading**

Read file types from manifest input order. Read model results and flatten each result entry with its model identity. Keep models in `REGISTRY` order, including missing files as `n/a` rows.

Remove `_latest_rows` and `dedup_key`. Each run already has at most one result per model and input. Write only `<run_dir>/table.md` and print the Markdown.

- [ ] **Step 4: Run the table tests**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_table -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- src/tokencount/table.py tests/test_table.py
git commit -m "feat: render tables from independent run results"
```

### Task 6: Update documentation and prove repeat-run safety

**Files:**
- Modify: `README.md`
- Modify: `.gitignore`
- Modify: `tests/test_scaffolding.py`
- Create: `tests/test_smoke.py`

**Interfaces:**
- Consumes: all interfaces from Tasks 1 through 5.
- Produces: an offline integration test that runs the orchestrator and local DeepSeek workers against one temporary sample.

- [ ] **Step 1: Add the repeat-run smoke test**

Create `test_two_local_runs_preserve_first_run`:

- Patch `results.RESULTS_ROOT` to a temporary directory.
- Patch `load_entries` and `fetch_corpus` to return one small local sample.
- Replace local `subprocess.run` with a side effect that parses `--worker-family` and `--run-dir`, calls `run_worker` in process, and returns its return code.
- Run `main(["--family", "deepseek"])` once with the real local tokenizer counter. Hash every relative path and file byte in the first run.
- Run the same command again. Assert two run directories exist. Assert each has `run.json`, two model JSON files, and `table.md`.
- Assert the first-run tree hash is unchanged. Assert both runs have equal token counts and different run ids.

- [ ] **Step 2: Run the smoke test**

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_smoke -v`
Expected: PASS with no network access and no live API calls.

- [ ] **Step 3: Update user documentation and scaffolding tests**

Replace README sections about shared CSV append, dedup, pending files, and the overwritten table. Document `results/runs/<run_id>/`, `run.json`, `models/<model_id>.json`, `table.md`, input hashes, timestamps, tokenizer hashes, and the new `--fresh` meaning. Label `results/results.csv` and `results/table.md` as a legacy snapshot.

Remove `results/pending/` from `.gitignore`. Extend `TestReadme` to require `results/runs/`, `run.json`, and `input_set_sha256`.

Run: `PYTHONPATH=src .venv/bin/python -m unittest tests.test_scaffolding -v`
Expected: PASS.

- [ ] **Step 4: Run the full verification suite**

Run: `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests`
Expected: PASS.

Run: `git diff --check`
Expected: no output.

- [ ] **Step 5: Commit**

```bash
git add -- README.md .gitignore tests/test_scaffolding.py tests/test_smoke.py
git commit -m "docs: describe independent run results"
```
