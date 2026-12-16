# KILN

**Zero-dependency LoRA distillation command center.**

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Try_in_Browser-ff8c42?style=for-the-badge)](https://mattmartinez.github.io/kiln/)
[![Latest Release](https://img.shields.io/github/v/release/mattmartinez/kiln?style=for-the-badge&color=2ea043)](https://github.com/mattmartinez/kiln/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

KILN is a local Python stdlib console (`127.0.0.1:3030`) for Colab compute and LoRA distillation. Request a machine, serve a model or follow a training run from verified bugs to held-out evaluation.

**[→ Open the Live Interactive Demo](https://mattmartinez.github.io/kiln/)** *(replays real Qwen4-35B-A3B & Inkling-2-Mini Kimi K3.1 Pro training runs, clickable teacher traces, and GPU waterfall logs directly in your browser — zero setup, zero billing).*

![KILN training replay showing progress, loss and GPU readings](docs/preview.png)

---

## Colab compute

Open **Request GPU** from any stage. Compare memory and estimated compute units per hour. Colab checks capacity on request, not while browsing. No training data is required.

- **GPU only** (default): choose a device, review the number of rounds and confirm. Active requests open a two-column monitor with a round progress bar, live tier/round/status/billing strip, newest-first attempt log (surfacing `HTTP 503` / `429` reasons without scrolling), and an always-open **Automatic idle shutdown** panel. After setup, use the `kiln-g4` session in the runner's Colab CLI. **Stop request** cancels retries; **Release VM** ends billing after shutdown.
- **Model SKUs**: search the full catalog by model, format or SKU, or filter by hardware. Compare context, hourly rate and verification status. Choosing a row fills in the device and model without starting a request.
- **Run a model**: choose a specific device and a compatible model. Review its verification status, context and estimated startup time. Confirm to serve it through ColabLLM, not to train it. With one compatible VM already assigned, **Load model** targets that machine. Open `http://127.0.0.1:3020/` on the runner for chat. **Stop model & VM** releases the machine.

![KILN Colab compute live waterfall GPU request with round progress, newest-first attempt log and always-open idle shutdown controls](docs/preview-compute.png)

## 5-Step Factory Floor

1. **Step 1 · Find Bugs** — Filter the verified pool by repository or language and open the original GitHub PR. Harvest uses the runner’s network, CPU, RAM and disk, not a GPU or teacher API. It downloads code and dependencies and runs repository tests locally. Existing tests must pass before and after the fix; the regression test must fail before and pass after. The per-repo target includes bugs already saved.
2. **Step 2 · Record Teacher Traces** — See the teacher, task, current activity and spend for each worker. Open a worker for its log or a recorded attempt for that teacher’s trace.
3. **Step 3 · Pack Dataset** — Exports verified `2/2` trajectories into clean chat/tool JSONL, verifies `0` eval-set leakage, and lets you inspect exact trained vs. masked context turns.
4. **Step 4 · Train LoRA (Colab GPU)** — Replaces manual Colab CLI/notebook juggling:
   - Use **Choose training GPU** for Auto or choose G4, H100 or A100 High-RAM. After assignment, choose a student in **Train** and **Start training** separately.
   - Live compute unit (`CU`) balance, active VM rate and an always-open configurable idle shutdown panel (default `10 min`).
   - **Auto Waterfall GPU Grabber** (`G4 96G` → `H100 80G` → `A100 80G High-RAM`) with explicit confirmation modals before every billing action.
   - **Multi-Model Training:** Supports **Qwen/Qwen4-35B-A3B** (`250` modules / `500` BF16 tensors, `41 GB` PLE pinned to CPU RAM, `16,384` overlapping windows) and **thinkingmachines/Inkling-2-Mini** (`96` attention modules / `192` BF16 tensors, all-GPU BF16).
   - **Always-Open Plain-English Controls & Live Telemetry:** Inline explanations for Student model, epochs, gradient accumulation, overlapping training windows, learning rate (with live decimal readout such as `5e-5 = 0.00005`), and **Reset defaults**. **Stop VM when finished** defaults to **off** so you can chain multiple students (such as Qwen4 then Inkling) on the same VM while the 10-minute idle timer guards against forgotten VMs. Streams per-micro-step `tok/s`, VRAM, GPU util `%`, GPU temp `°C`, clickable `MICRO` traces, and a live SVG loss curve.
5. **Step 5 · Patch & Exam (`swe26`)** — Tracks downloaded adapters, local quantization patching, and head-to-head scores on strictly locked-out post-cutoff bugs.

### Screenshots

**Step 1 · Find Bugs** — Two-column verified bug pool with clickable GitHub PR links, language/repository bar filters, and local CPU/RAM/disk harvest instructions:

![KILN Step 1 Find Bugs showing clickable GitHub PR links and language/repository filters](docs/preview-harvest.png)

**Step 2 · Record Teacher Traces** — Live worker cards identifying the active teacher model, reasoning effort, phase, turns, tokens, and spend alongside recorded attempts:

![KILN Step 2 Record Teacher Traces showing worker cards and recorded attempts](docs/preview-record.png)

**Step 4 · Train Setup** — Always-open student selector and training parameters with plain-English explanations, live decimal learning-rate readout, and multi-student-safe shutdown default:

![KILN Step 4 Train Setup showing always-open training parameters and plain-English hints](docs/preview-train-setup.png)

---

## Quick Start

**The console only** needs Python 3.10+ (standard library). The training pipeline is **not included**. For a complete example without local tools, accounts or charges, [open the replay](https://mattmartinez.github.io/kiln/).

### What you need to run jobs

These are external tools from the original training setup, not packages installed by KILN:

| Operation | Required inputs |
| --- | --- |
| Find bugs | `~/bench/swe26-train/harvest.py`, GitHub access and local test environments |
| Record solutions | `collect.py` in the same directory, a teacher API account and the offline sandbox setup |
| Pack lessons | `export_sft.py`, collected results and the held-out evaluation manifest |
| Request a GPU | Authenticated `google-colab-cli` and its Python environment, `~/ColabLLM/scripts/colab_vm.py` and `restore.py`. `colab_ccu.py` supplies usage data when present. |
| Run a model or see hardware rate estimates | ColabLLM running on the same machine at `127.0.0.1:3020` with Colab connected. Bare requests work without that listener. |
| Train | `train_lora.py` (Qwen4) or `train_lora_inkling.py` (Inkling) in the training directory, packed JSONL, the Colab CLI and an assigned GPU |
| Compare results | Run the external patch and evaluation tools separately; KILN reads adapters and `~/bench/swe26/results.jsonl`. |

**Teacher detection needs no setup prompt.** Record reads `message.model` and optional `message.provider` from assistant `message_start`, `message_end` or `turn_end` events in each worker’s `stdout.jsonl`. For external collectors, emit these fields under `$SWE26_TRAIN_OUT_ROOT/<batch>/<task>/` (default `~/.local/state/llm-eval/swe26-train/`). Before a worker identifies itself, KILN shows a matching collector’s `--model` as **Requested**, or **Model not reported**. History uses the saved `model` label in `train_results.jsonl`, which may include the reasoning level. Colab serving and the student being trained are separate.

Missing tools are listed at startup and beside affected controls. Keep the console on loopback: it has no user login. Idle shutdown defaults to 10 minutes and remembers your setting. It can stop **all** Colab VMs, including external CLI work. It pauses for KILN training and ColabLLM serving. ColabLLM has a separate idle limit. Stopping training does not release a VM.

### Option A · Download a Release
Grab the latest packaged tarball or zip from [Releases](https://github.com/mattmartinez/kiln/releases/latest):

```bash
tar -xzf kiln-v0.2.0.tar.gz
cd kiln-v0.2.0
python3 server.py --host 127.0.0.1 --port 3030
```

### Option B · Clone `main`
```bash
git clone https://github.com/mattmartinez/kiln.git
cd kiln
python3 server.py --host 127.0.0.1 --port 3030
```

Then open **http://127.0.0.1:3030/** in your browser.

### Environment Overrides

| Variable | Default | Purpose |
|---|---|---|
| `KILN_BENCH_DIR` | `~/bench` | Root directory containing `swe26/` and `swe26-train/` |
| `KILN_SWE26_DIR` | `$KILN_BENCH_DIR/swe26` | Locked-out eval suite & `results.jsonl` |
| `KILN_TRAIN_DIR` | `$KILN_BENCH_DIR/swe26-train` | Harvester, collector, SFT exporter, `train_lora*.py` |
| `KILN_COLAB_SCRIPTS` | `~/ColabLLM/scripts` | Colab CU & VM allocation helpers (`colab_ccu.py`, `colab_vm.py`, `restore.py`) |
| `KILN_COLAB_BIN` | `~/.local/bin/colab` | `google-colab-cli` binary |
| `KILN_COLAB_PY` | `~/.local/share/uv/tools/google-colab-cli/bin/python` | Python with `colab_cli` installed |
| `KILN_STATE_DIR` | `~/.local/state/kiln` | Adapter artifacts & managed process logs |
| `KILN_EXTERNAL_LOG_GLOB` | *(empty)* | Optional glob for tailing externally launched task logs |

---

## Architecture

- [`server.py`](server.py) — Single-file pure stdlib `ThreadingHTTPServer` with Server-Sent Events (`/api/stream`), live state snapshot (`/api/state`), colorized log tailing (`/api/logs`), trace loss-mask inspector (`/api/trace/<id>`), idle Colab VM watchdog, and guarded pipeline/Colab control endpoints.
- [`request_gpu.py`](request_gpu.py) — Registers the exact Colab assignment returned by a standalone request.
- [`index.html`](index.html) — Self-contained dark single-page UI (5-step factory bar, live GPU telemetry strip, clickable `MICRO` trace modals, inline metric guide, `How It Works (A–Z)` modal, universal confirmation dialogs, and SVG loss chart).
- [`docs/`](docs/) — [Interactive replay](https://mattmartinez.github.io/kiln/). Edit the root UI, then run `python3 demo.py` to rebuild the demo. `python3 demo.py --check` checks synchronization and scans public text for sensitive data.

Link directly to a stage (`#step=pack`), a replay (`#step=train&model=inkling`) or a lesson (`#trace=train_go_caddy_8227`). The replay shows excerpts from the matching lesson, not complete local transcripts. The exam image includes displayed model names and scores; review these before posting.

---

## License

MIT — see [`LICENSE`](LICENSE).
