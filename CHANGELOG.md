# Changelog

All notable changes to KILN are listed in this file.

## v0.5.0, 2026-12-28

**Before you update.** Idle shutdown for RunPod now works. Until now it never deleted a pod. KILN now deletes a pod that stays idle past your limit, with its volume and every file on it. Check **Idle stop** on the RunPod row of **00 GPU compute** first.

### Console

- **00 GPU compute** lists every GPU, rented or local, with its job, finish time, and cost. This replaces the RunPod and Colab tabs. Pick a row to open its log, pace, and controls next to the list.
- The title of **00 GPU compute** says whether something needs you, such as a rented GPU whose job is missing or still queued, or a stop time that comes before the job is done.
- **Stop job** ends a recorded job on your own GPU, with everything it started. `POST /api/runs/stop` does the same.
- KILN reads counts such as `[52/82]` from the log of a run and estimates when the run finishes. That includes a script that reports 0 at the start and nothing after that.
- Tables and logs scroll within the workspace on desktop screens.

### Runs

- **Runs** lists every job that KILN starts, with live status, results, time, cost, and logs. Finished runs stay in the list.
- The new `kiln` command (`runs.py`) records your own scripts. Put `kiln run --` in front of a command. [Record runs and compare exams](docs/runs.md) explains it.
- A run that waits for its turn shows **Queued** when its note starts with `Queued:`. It doesn't count as a run in progress, and its time starts when the wait ends.
- A job and the runs it starts, such as an exam and its workers, count as one run in progress. The row of each worker names its job.
- `bench/swe26/run.sh` records itself when the `kiln` command is installed. Its result rows now name the thinking level, context size, time limit, extra prompt, end time, and work folder.
- The cost of a RunPod pod goes to the run that uses it. A pod that no run uses gets a row of its own.

### Compare

- **05 Compare** shows every model against every task in one grid. The title gives the verdict, and the pane next to the grid lists the tasks that changed, with their traces. Click a row to make it the baseline.
- The **Exam** menu lists every exam you record. Live exams open on the current worker.
- Repeated runs of one model share a row that shows their average.
- KILN works out how often chance alone gives a gap this big, from how often repeats change a result. It calls a gap a difference only below 1 time in 20.
- Runs that stopped early are hidden, with their count and a button that lists them.
- The live exam panel shows tokens per second and lets you pick the baseline.
- When several exams run at once, the live panel shows one and names the others. Before, it could mix the progress of one with the log of another.

### Colab billing

- A `kiln run` job on a Colab VM holds that VM, so idle shutdown leaves it alone. The job names the VM in its command, by session or endpoint.
- A run that writes nothing for an hour stops holding its VM, so a hung job can't bill forever.

### RunPod billing

- A stopped pod shows what its volume costs until you delete it. Before, KILN said that nothing was billing.
- KILN warns when your balance runs out before the stop time, and launches only after you check **Launch anyway**. `POST /api/runpod/request` refuses such a launch with `"needs": "allow_low_balance"`.
- One failed check no longer restarts the idle timer. KILN keeps the last reading and shows its time.

### Reliability

- One bad result row no longer blanks the page. KILN names the part it can't read and keeps showing the last good data.
- The header says **Recording** only while a recording runs. Before, it also said so for an exam that runs its tasks with `run_train.sh`, and for any command that only named that file. **Finding bugs** and the validation exam now check the same way.
- Unit tests cover billing, idle shutdown, run records, `run.sh`, the GPU list, and the comparison math. They run in CI and need no API key.

## v0.4.0, 2026-12-20

- Rebuilt the console around one decision per workspace:
  - Moved RunPod and Colab billing states into the header (`RunPod $2.69/hr`, `Colab not billing`), removed the six-cell telemetry strip, grouped the rail into **Workspace**, **Training**, and **Benchmarks**, and replaced the footer's duplicate counts with the last refresh time.
  - Added a decision panel to **01 Find bugs**, **02 Record**, **03 Pack**, and **04 Train**. During a run, **04 Train** states the finish margin against the pod stop time or balance runway and the estimated remaining compute cost, with a **Show calculation** breakdown. It withholds **On track** when a stop time or balance is unknown and warns when a limit lands before the estimated finish.
  - Counted completed updates the same way on **00 GPU compute**, **04 Train**, the rail, and the progress bar, and labelled the in-flight step and microbatch separately.
  - Split **04 Train** evidence into **Loss**, **Current lesson**, **Metrics**, and **Event log** tabs. Added a pinned **Selected update** readout, a **Full run** chart toggle, a dotted raw-loss line, and labelled caption windows. Folded parameter explanations behind **Explain** while keeping the shutdown choice visible.
  - Added cost per verified lesson, verification rate, and a **Failed check** column to **02 Record**, and laid workers out one per row on wide screens.
  - Replaced the constant `eval_lock_ok` with an `eval_overlap` check in `server.py` that compares packed lessons with the `swe26` manifest by repository and PR number. **03 Pack** shows the result, its scope, and a token-mask legend.
  - Added a **Track packed lesson** bar on **03 Pack** (and across **01**–**04** when actively following a lesson, hidden on **05 Compare**) displaying dataset context, `repo #PR · lang · PR title` labels, `01`–`04` stage chips, **Open trace**, **Clear**, `follow=` deep links, and a `/api/lesson/steps` route reading training steps from the full log.
  - Led **05 Compare** with losses: tie verdicts name gained and lost fixes, a per-task table lists lost tasks first, a third run under the same model label is offered as a check, API cost reads **Local** or **Not reported** instead of `$0.00`, redundant `<model>-` prefixes are stripped from run titles, the live worker panel omits duplicated thinking excerpts and wraps long bash commands cleanly, and `duration()` rounds seconds before dividing into minutes.
  - Kept one filled orange action per workspace, moved **Launch RunPod pod** below its settings and price, kept the desktop top bar single-line at 1280px, and removed repeated rates from titles, provider tabs, and the terminate label.
- Added first-class **SREGym** benchmark support on **05 Compare** alongside `swe26` and `swe26-val`:
  - Bundled [`bench/sregym/`](bench/sregym/README.md) with the 17-problem `sregym-lite` `manifest.json`, an isolated Kind + Calico `run.sh` wrapper (never modifying `~/.kube/config`, with `SREGYM_SUDO=auto` and artifact ownership recovery), and `report.py` summary and `--ingest` normalizer.
  - Added `_read_sregym_state()` (`exam.sregym`), live process and `phases_attempt*.jsonl` detection, `/api/logs?source=sregym:...` streaming (`driver.log` and phase logs), and `/api/trace/<problem>?suite=sregym` ATIF-v1.7 trajectory parsing in `server.py`.
  - Added an **SREGym** suite tab in `index.html` and `docs/index.html` with auto-focused live run visibility (`LIVE` indicator, phase timeline, live elapsed timer, inline log tail, and jump-to-live banner when browsing history), separate Diagnosis and Mitigation columns, TTL and TTM, token and cost breakdowns, `svelte` vs `full` profile badges, and a sanitized public smoke-test replay in `docs/demo-data.js`.
  - Added unified live SREGym batch merging across `results.jsonl` and active run directories (suppressing stray timestamp-folder rows) plus live `omp.jsonl` and non-Stratus log and metric discovery in `server.py`.
- Bundled the runnable air-gapped six-bug `swe26` benchmark suite under `bench/swe26/` (`manifest.json`, `build.py`, `run.sh`, `report.py`, localhost air-gap proxies, and `README.md`), with automatic `SWE26_DIR` fallback in `server.py` when `KILN_SWE26_DIR` is unset and `$KILN_BENCH_DIR/swe26` does not exist.
- Added live in-progress `swe26` final-exam tracking on **05 Compare** alongside `swe26-val`, skipping `bash -c` wrapper shells, reading `SWE26_MODEL_LABEL` from `/proc/<pid>/environ`, merging and deduplicating `results.jsonl` across both configured `KILN_BENCH_DIR` and bundled `bench/` directories, falling back to on-disk `check.txt` + `stdout.jsonl` when a completed bug has not yet been flushed to JSONL, and aligning `bench/swe26/run.sh` and `bench/sregym/run.sh` default `RESULTS_FILE` resolution with `server.py`.
- Added `Dockerfile`, `.dockerignore`, `deploy/k3s/kiln.yaml`, and `docs/k3s.md` for a loopback-only k3s deployment reached with `kubectl port-forward`, and included them in release archives.
- Updated the public GitHub Pages demo (`docs/demo-data.js`) **05 Compare** leaderboard to 41 verified `swe26` evaluations and refreshed all `README.md` screenshots and the `1200x630` OpenGraph card from the public replay.

## v0.3.1, 2026-12-17

- Fixed swallowed clicks and lost keyboard focus during live polling and replay by updating RunPod pod cards, Colab session rows, and newest-event strips in place instead of replacing container `innerHTML` on metric ticks.
- Removed raw pod IDs, SSH hosts, and session endpoints from DOM `data-*` attributes while masked, keying actions by index instead.
- Eliminated awkward line wraps across the RunPod **Terminate pod** button, revealed direct SSH commands, pod metrics (`NVML mem busy`), `/workspace` disk labels, **Speed / ETA**, and compact account rows.
- Restricted signal orange `#ff6b1a` to the four roles defined in `DESIGN.md`: the primary action button, active rail or tab and focus indicator, progress bar fills, and the loss chart five-step median line.
- Made Colab **Release VM** name the active training step and hourly compute unit rate before confirmation, matching RunPod's **Terminate pod** warning.
- Aligned demo and live metrics across views: epoch updates on `MICRO` lines, RunPod VRAM ceiling reads `96 GB` consistently, **Peak VRAM** matches on **00** and **04**, ETA formatting matches across views, loss captions report window medians (`Median ...` and `Min ...`), the completed demo state shows zero active billing, **Colab model SKUs (44)** is populated on the demo Colab tab, and the **04 Train** filmstrip tracks the active lesson.
- Replaced `docs/preview.png` with a `1200x630` public OpenGraph card with zero buttons, balances, or IDs, added `docs/preview-train.png` for the README walkthrough, tightened `demo.py` privacy scanning for non-documentation SSH IPs and pod IDs, honored `prefers-reduced-motion` on `.req-progress`, fixed the setup link target, and added `DESIGN.md`, `AGENTS.md`, `skills/`, and `scripts/` to release archives.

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
