# Changelog

All notable changes to KILN are listed in this file.

## v0.3.0, 2026-12-17

- Added full **RunPod Pods** compute support (`runpod_gpu.py`, pure Python stdlib over RunPod REST API v2) with Secure and Community Cloud provisioning, PyTorch 2.12.1 and CUDA 12.8.1 default image, server-side `stopAt` failsafes, direct SSH, `kernels` uninstall and `use_kernels=False` during LoRA training, one-click pod termination, and a four-layer RunPod idle watchdog.
- Renamed **00 Colab compute** to **00 GPU compute** with compact **RunPod** and **Colab** tabs, separate billing lines in the top telemetry strip, balance runway next to training ETA, honest idle-shutdown status, and **Colab model SKUs** scoped to the Colab tab.
- Rebuilt the **00 GPU compute** inspector around active jobs: pod or VM cards sit at the top, pod IDs and direct SSH commands stay masked behind **Reveal** with one-click **Copy SSH**, **Stop training** and named **Terminate pod** actions remain distinct, and account and idle controls collapse into one-line rows with **Edit** toggles.
- Added inline live training logs (newest-first), Stage 2 DPO and SimPO telemetry, external CLI run detection (`logs/g4-train.log` and `logs/runpod*-train.log`), and a three-frame **Lesson filmstrip** (failing test, teacher patch, passing test) on **04 Train**, while replacing duplicated training logs on **00 GPU compute** with a compact pod workload summary.
- Added live VM provisioning, Hugging Face fetch, weight-loading percentage, and sanitized ColabLLM status logs on **00 GPU compute**.
- Added a **RunPod · Live** preset to the public interactive demo (`docs/index.html` and `docs/demo-shim.js`) and refreshed all README screenshots.
- Split documentation into `docs/runpod-compute.md`, `docs/colab-compute.md`, `docs/lora-pipeline.md`, `docs/reference.md`, and a concise `README.md`, and added `skills/kiln/SKILL.md`, `scripts/check-unicode.py`, and `.github/workflows/agent-security.yml`.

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
