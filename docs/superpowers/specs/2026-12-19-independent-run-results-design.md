# Design: independent run results (2026-12-19)

## Intent

The current run couples all models through one CSV file. It also skips unchanged inputs and overwrites one Markdown table. The user wants independent model results, a full run history, input hashes, and timestamps.

One model means one entry in `REGISTRY`. Its tokenizer strategy defines how the tool counts tokens.

## Goals

- Each invocation creates a new run directory under `results/runs/`.
- Each model has a separate calculation path and a separate JSON result file.
- A run manifest records the source and content hash of every input file.
- Each model result records its run id, strategy, start time, end time, status, and tokenizer file hashes.
- Each run has its own Markdown table.
- Earlier runs remain byte-for-byte unchanged.
- Every invocation counts every selected model and input again.

## Non-goals

- No migration of `results/results.csv` or `results/table.md`.
- No copies of the input text in the run directory.
- No new models, counting strategies, or dependencies.
- No automatic commit of generated results.
- No `latest` pointer or other shared mutable result file.

## Anti-goals

- A run must not overwrite an earlier run.
- One model result must not depend on another model result.
- A secret or API key must not enter a manifest or result file.

## Constraints

- Use Python's standard library for JSON, hashes, unique ids, and atomic file replacement.
- Keep the existing `unittest` style and uv workflow.
- Keep one subprocess per family and the current secret scoping.
- Keep at most four concurrent requests per API family. Local models stay sequential.
- Keep the existing note values and table cell behavior.
- The normal command stays `PYTHONPATH=src .venv/bin/python -m tokencount`.

## Approaches

1. Run folders store a manifest, model files, and a table in one unique directory. This gives the best run reproduction, but creates more files. The user picked this approach.
2. Model history folders give each model one file per run. This helps model history, but spreads one run across directories.
3. Per-model JSON Lines files append each run to one file per model. This creates fewer files, but each run is less self-contained.

## Result layout

```text
results/runs/<run_id>/
  run.json
  table.md
  models/
    <model_id>.json
```

The run id contains a UTC timestamp and a random suffix. Directory creation uses `exist_ok=False`. A collision stops the run instead of overwriting data.

## Run manifest

`run.json` contains:

- `schema_version`, `run_id`, `started_at`, `finished_at`, and `status`.
- `fresh`, which records whether the run downloaded fresh corpus files.
- `inputs`, with `path`, `file_type`, `name`, `url`, `sha256`, and `chars` for each input.
- `input_set_sha256`, which identifies the exact input set.

The input set hash covers canonical JSON. The JSON contains `path` and `sha256` pairs sorted by `path`. Canonical JSON uses sorted keys and no extra whitespace.

The run status is `running`, `complete`, `partial`, `failed`, or `interrupted`. The orchestrator writes the initial manifest before the corpus fetch. It adds the input list after the fetch. A fetch error marks the run as `failed` and stops the run. Later updates affect only the current run.

## Model result

`models/<model_id>.json` contains:

- `schema_version`, `run_id`, `provider`, `model`, `family`, and `strategy`.
- `started_at`, `finished_at`, `status`, and `error`. The error is `null` or a model-level error message.
- `input_set_sha256`, which links the result to the run manifest.
- `tokenizer_files`, a list of `path` and `sha256` pairs. API strategies use an empty list.
- `results`, with one entry per input. Each entry contains `file`, `file_type`, `sha256`, `chars`, `tokens`, and `note`.

For a local tokenizer directory, the hash list covers every regular file in sorted order. Paths stay relative to the repository root. `tokens` is a number or `null`.

The model status is `complete` when the worker attempts every input. It is `failed` when a model-level error stops the calculation. Per-input errors stay in `note` and do not stop other models.

## Execution

1. The orchestrator creates the unique run directory and initial manifest.
2. It fetches the corpus once and writes the input manifest.
3. It starts the selected API family subprocesses. It then runs local family subprocesses one at a time.
4. Each worker reads the manifest and loads the listed sample files. It recomputes each content hash and character count before counting.
5. Each worker calls a separate `run_model` function for each model in its family. Models within one family run one at a time.
6. An API model uses the existing pool of four for its input files. A local model uses a sequential loop.
7. Each model writes only its own JSON file. No pending CSV files or aggregation step exist.
8. The orchestrator renders the table from the model files in the current run. It then marks the run `complete` or `partial`.

A hash mismatch marks the affected model as `failed`. An unexpected model error is recorded in that model file. The worker then continues with the next model. A model-level failure gives the worker a nonzero exit code. Per-input errors do not change the worker exit code.

The orchestrator returns zero only when every worker succeeds and every selected model file exists. It still renders the table after a worker failure.

The `--fresh` flag applies only to the orchestrator's corpus fetch. Workers read the same cached bytes that the manifest describes. This prevents models in one run from using different input versions.

The existing `--family` option becomes a run filter. New internal options identify the worker family and run directory. The `--results-csv` option is removed because workers no longer write CSV files.

## Writing and interruption

JSON files use a temporary file in the same directory followed by `os.replace`. This prevents partial JSON files. A model file is written when that model finishes.

On `KeyboardInterrupt`, the orchestrator terminates live children and marks only the current run as `interrupted`. It does not render a table. Earlier run directories remain untouched.

## Table

The table reader starts with `run.json` and the model JSON files in that run. The manifest supplies file type order. Registry order supplies model order.

Each model has at most one result for each input in a run. The old latest-row and cross-run dedup logic is removed. A missing model file produces `n/a` cells. Existing note precedence and Total behavior stay unchanged.

The table is written to `<run_dir>/table.md` and printed to stdout. The legacy `results/table.md` is not updated.

## Legacy results and dedup

`results/results.csv` and `results/table.md` remain as a legacy snapshot. The code removes the CSV append, dedup, pending-file, and aggregation paths.

Cross-run dedup is removed. Every invocation creates new measurements and metadata. The `--fresh` flag controls only corpus download behavior.

## Tests

- Run storage tests cover unique directories, manifest contents, input set hashes, model metadata, and tokenizer file hashes.
- Two identical invocations produce two run directories and two complete model results.
- Model tests prove that one model failure does not prevent another model from writing its result.
- Worker tests cover hash mismatches, per-input errors, local sequential counting, and API pool counting.
- Orchestrator tests cover family filters, secret scoping, exit codes, and interruption.
- Table tests read one run directory and preserve note and Total behavior.
- Tests make sure that manifests and model results contain no API keys.
- Existing CSV dedup and aggregation tests are replaced rather than retained.

## Documentation

README describes the run directory layout, metadata, input hashes, and new rerun behavior. It states that the two old result files are a legacy snapshot.

## Verification

- `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests` passes.
- A local smoke run in a temporary results root creates one manifest, one file per selected model, and one table.
- A second smoke run creates a second directory and leaves the first directory byte-for-byte unchanged.
- No live API call is needed for verification.

## What is left to the builder

- Exact helper placement and JSON indentation.
- The internal CLI option names.
- The model filename sanitization helper, provided current model ids remain readable and unique.
