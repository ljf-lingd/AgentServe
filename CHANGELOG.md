# Changelog

## V10.1

- Added an opt-in workbench profile for validated retail source recovery and metric changes. The UI displays the source turn, country and month.
- Recorded the rejected first holdout and the independent follow-up trial. The accepted trial improved workflow success from 68/75 to 72/75 with zero new regressions.

## V9

- Added task-level token accounting and memory timing, including explicit incomplete-usage handling.
- Added opt-in projected history and bounded memory reads. Published fixed-load quality and token comparisons.

See [reproduction and demo](docs/v9-v10-reproduction.md) for both versions.

## V8

- Integrated native cross-request Suffix as the workbench default, with optional acceptance feedback and the Session-SAM baseline.
- Fixed country inheritance for supported retail month-only sales follow-ups and added a Task API regression.
- Added the workbench architecture and linked the archived serving experiments and query replay.

## V7.1

- Added indexed date-range execution for validated UCI retail date filters.
- Kept existing session history compatible with the V7.1 SQL execution change.
- Added portable setup, synthetic data generation, configuration examples, and CI for source distribution.

## V7

- Added the two-dataset workbench and UCI retail importer.
- Added independent retail gold queries and model, RAG, scale, and speculative decoding comparisons.

## V1–V6

- Built the bounded SQL agent, durable task queue, and recoverable execution.
- Added multi-turn memory, versioned knowledge, governed metrics, monthly reports, model-serving metrics, and the browser workbench.
