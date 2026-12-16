# Changelog

All notable changes to KILN are listed in this file.

## Unreleased

- Split documentation into `docs/colab-compute.md`, `docs/lora-pipeline.md`, `docs/reference.md`, and a concise `README.md`.
- Applied the Diataxis, Google developer style, STE, Global English, and unslop rules across all repository docs.
- Clarified in `README.md`, `index.html`, and **How KILN works** that standalone Google Colab compute works for any workload without the LoRA pipeline.
- Added `skills/kiln/SKILL.md`, `scripts/check-unicode.py`, `.github/workflows/agent-security.yml`, and a **Set up with a coding agent** section in `README.md`.

## v0.2.1, 2026-12-16

- Changed the Colab GPU attempt log to newest-first order with a round progress bar, tier index, and HTTP 503 and 429 reasons. Refreshes now show the active attempt without scrolling.
- Changed **Stop VM when finished** in Step 4 to default to unchecked via `auto_stop: false`. Multi-student runs can reuse one VM while the 10-minute idle timer stops forgotten VMs.
- Added a bordered **GitHub** button to the 30px bottom console footer bar.
- Added walkthrough screenshots to `README.md` covering Colab compute, Find bugs, Record, and Train setup.

## v0.2.0, 2026-12-16

- Added standalone Colab hardware requests and compatible model serving through ColabLLM with no training dataset required. Persisted idle shutdown settings and the last training summary across restarts.
- Added the **Model SKUs** catalog dialog to search and compare hardware and model configurations before requesting a VM.
- Updated Step 2 to read each teacher ID from worker `stdout.jsonl` assistant events. Each card shows current phase, and traces stay separate across teachers on the same bug.
- Updated Step 1 with GitHub pull request links, language and repository filter bars, and harvest instructions noting local CPU, memory, and disk usage.
- Kept Step 4 training parameters and automatic shutdown open by default with inline explanations, a live decimal learning-rate readout, and a **Reset defaults** button.
- Added startup and inline checks for missing external tools, same-origin JSON guards on control routes, and confirmation dialogs for billable and destructive actions.
- Synchronized the public replay in `docs/` with `demo.py`, deep-link hash routes, and shareable comparison images.

## v0.1.0, 2026-12-15

- Added `server.py` and `index.html` as a local Python stdlib console for bug harvesting, trace recording, dataset packing, LoRA training, and `swe26` exam comparison.
- Added BF16 LoRA training for `Qwen/Qwen4-35B-A3B` across 250 modules with a CPU-pinned 41 GB embedding table and 16,384-token overlapping windows.
- Added BF16 LoRA training for `thinkingmachines/Inkling-2-Mini` across 96 attention modules in GPU memory.
- Added waterfall GPU provisioning across G4, H100, and A100 High-RAM, live GPU telemetry, clickable `MICRO` trace dialogs, a 10-minute idle watchdog, and confirmation modals.
- Added the zero-backend GitHub Pages replay in `docs/` and GitHub Actions CI and release workflows.
