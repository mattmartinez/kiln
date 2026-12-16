# Changelog

All notable changes to **KILN** are documented in this file.

## [Unreleased]

- Clarified in `README.md`, `index.html`, and the How KILN Works guide that standalone Google Colab GPU/TPU provisioning and management is a first-class workflow usable for any workload without the optional LoRA pipeline.

## [v0.2.1] — 2026-12-16

- Requesting Colab hardware now renders the attempt log newest-first with a round progress bar, tier index (`1/3`), and explicit HTTP `503`/`429` reasons so refreshes immediately show the active attempt without scrolling.
- **Stop VM when finished** in Step 4 defaults to unchecked (`auto_stop: false`) so multi-student runs can reuse the same VM while the 10-minute idle shutdown timer guards against forgotten VMs.
- Added an Azimuth-styled bordered **GitHub ↗** button to the bottom console footer bar.
- Updated `README.md` with walkthrough screenshots covering Colab compute, Find Bugs, Record Teacher Traces, and Train Setup.

## [v0.2.0] — 2026-12-16

- Request standalone Colab hardware or serve a compatible model without a training dataset. Compare memory and hourly rates, follow active requests in a two-column console with live tier/attempt telemetry and an always-open idle shutdown panel, and release individual VMs. Idle settings and the last training result survive a restart.
- Browse all model SKUs before selecting hardware, then choose a compatible model and device together.
- Record identifies each teacher from worker messages, shows current activity and keeps traces for different teachers on the same bug separate.
- Find bugs links to original GitHub PRs, filters by language and repository, and explains local resource use and harvest settings.
- Train keeps its parameter and automatic shutdown section open and explains the student model, epochs, gradient accumulation, overlapping training windows, scientific-notation learning rate and automatic VM shutdown beside the controls, with a reset-to-defaults action.
- Follow a run from the five-stage workspace. Inspect a lesson, zoom in on loss readings or change settings without losing your place during updates.
- Replay teacher work, GPU requests and both training runs without billing. Link to a stage or trace and share a result image.
- See missing local tools before starting a job. Local actions require a same-origin JSON request and explicit confirmation for billing and VM termination.

## [v0.1.0] — 2026-12-15

### Added
- **5-Step Plain-English Factory UI (`index.html`):** Guided pipeline covering Bug Harvesting, Parallel Teacher Trace Collection, Dataset Packing & Loss-Mask Inspection, Google Colab GPU LoRA Training, and Local Patch & Locked Eval (`swe26`).
- **Multi-Model Colab GPU LoRA Foundry (`server.py` + Step 4):**
  - Supports **Qwen/Qwen4-35B-A3B** (BF16 backbone on GPU + `41 GB` PLE word-table pinned in host RAM, `250` LoRA modules / `500` BF16 tensors, `16,384` overlapping sliding windows) and **thinkingmachines/Inkling-2-Mini** (`96` attention modules / `192` BF16 tensors, all-GPU BF16 with `final_logit_softcapping=30.0`).
  - **Auto Waterfall GPU Grabber:** Automatically cycles `G4 (96 GB)` → `H100 (80 GB)` → `A100 High-RAM (80 GB)` and adopts any allocated assignment into session `kiln-g4` without spawning duplicate VMs.
  - **Live GPU Telemetry Strip:** Real-time active lesson, `tok/s`, VRAM (`GB / 95 GB`), GPU utilization `%`, GPU temp `°C`, learning rate, gradient norm, ETA, and live SVG loss curve.
  - **Clickable Lesson Trace Modals & Inline Metric Guide:** Click any `MICRO` lesson row to read the teacher's exact `<think>` blocks and tool calls, or toggle the plain-English `Epoch / Loss / Grad` explainer.
  - **10-Minute Idle Auto-Stop Watchdog:** Automatically terminates idle Colab VMs to prevent unintended Compute Unit burn, plus optional auto-stop at training completion.
  - **Universal Action Confirmations:** Every executable or billing action displays a plain-English confirmation modal before running.
- **Interactive Browser Live Demo (`docs/`):** Zero-backend GitHub Pages demo (`https://mattmartinez.github.io/kiln/`) replaying real Qwen4-35B-A3B (`95` steps), Inkling-2-Mini (`81` steps), and GPU waterfall logs directly in the browser.
- **CI & Automated GitHub Releases (`.github/workflows/`):** Automated Python + JS syntax validation, privacy leak check on `docs/`, and tagged release packaging (`tar.gz`, `zip`, `SHA256SUMS.txt`).
