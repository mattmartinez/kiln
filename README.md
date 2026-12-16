# KILN

**Zero-dependency LoRA distillation command center.**

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Try_in_Browser-ff8c42?style=for-the-badge)](https://mattmartinez.github.io/kiln/)
[![Latest Release](https://img.shields.io/github/v/release/mattmartinez/kiln?style=for-the-badge&color=2ea043)](https://github.com/mattmartinez/kiln/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

KILN is a single-file Python stdlib local web console (`127.0.0.1:3030`) that turns custom agentic LoRA distillation into an observable, plain-English 5-step factory line — from harvesting fresh post-cutoff open-source bugs through parallel teacher `<think>` trace collection, loss-mask inspection, Google Colab **G4 (RTX PRO 6000 96 GB)** provisioning & BF16 LoRA training, local `.basalt` patching, and locked-out benchmark grading.

**[→ Open the Live Interactive Demo](https://mattmartinez.github.io/kiln/)** *(replays real Qwen4-35B-A3B & Inkling-2-Mini Kimi K3.1 Pro training runs, clickable teacher traces, and GPU waterfall logs directly in your browser — zero setup, zero billing).*

---

## 5-Step Factory Floor

1. **Step 1 · Find Bugs** — Scans fresh post-cutoff OSS PRs across Python, Java, Go, and Rust and verifies every candidate offline (`1/2` parent failure → `2/2` gold fix) with zero web access.
2. **Step 2 · Record Teacher Traces** — Runs parallel air-gapped coding agents (e.g., `Kimi K3.1 Pro` on `max` or `DeepSeek V4.1 Flash`) and streams live per-worker `<think>` tokens, tool calls, turns, and USD spend.
3. **Step 3 · Pack Dataset** — Exports verified `2/2` trajectories into clean chat/tool JSONL, verifies `0` eval-set leakage, and lets you inspect exact trained vs. masked context turns.
4. **Step 4 · Train LoRA (Colab GPU)** — Replaces manual Colab CLI/notebook juggling:
   - Live Compute Unit (`CU`) balance, active VM uptime/burn rate, and **10-minute idle auto-stop watchdog**.
   - **Auto Waterfall GPU Grabber** (`G4 96G` → `H100 80G` → `A100 80G High-RAM`) with explicit confirmation modals before every billing action.
   - **Multi-Model Training:** Supports **Qwen/Qwen4-35B-A3B** (`250` modules / `500` BF16 tensors, `41 GB` PLE pinned to CPU RAM, `16,384` overlapping windows) and **thinkingmachines/Inkling-2-Mini** (`96` attention modules / `192` BF16 tensors, all-GPU BF16).
   - **Live GPU Telemetry Strip & Clickable Traces:** Streams per-micro-step `tok/s`, VRAM, GPU util `%`, GPU temp `°C`, active lesson (click any `MICRO` row to read the teacher's exact thinking trace), inline `Epoch / Loss / Grad` guide, and live SVG loss curve.
5. **Step 5 · Patch & Exam (`swe26`)** — Tracks downloaded adapters, local quantization patching, and head-to-head scores on strictly locked-out post-cutoff bugs.

---

## Quick Start

Requires **Python 3.10+** (pure standard library — zero `pip install` needed).

### Option A · Download a Release
Grab the latest packaged tarball or zip from [Releases](https://github.com/mattmartinez/kiln/releases/latest):

```bash
tar -xzf kiln-v0.1.0.tar.gz
cd kiln-v0.1.0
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
| `KILN_STATE_DIR` | `~/.local/state/kiln` | Adapter artifacts & managed process logs |
| `KILN_EXTERNAL_LOG_GLOB` | *(empty)* | Optional glob for tailing externally launched task logs |

---

## Architecture

- [`server.py`](server.py) — Single-file pure stdlib `ThreadingHTTPServer` with Server-Sent Events (`/api/stream`), live state snapshot (`/api/state`), colorized log tailing (`/api/logs`), trace loss-mask inspector (`/api/trace/<id>`), idle Colab VM watchdog, and guarded pipeline/Colab control endpoints.
- [`index.html`](index.html) — Self-contained dark single-page UI (5-step factory bar, live GPU telemetry strip, clickable `MICRO` trace modals, inline metric guide, `How It Works (A–Z)` modal, universal confirmation dialogs, and SVG loss chart).
- [`docs/`](docs/) — Zero-backend GitHub Pages [Live Interactive Demo](https://mattmartinez.github.io/kiln/).

---

## License

MIT — see [`LICENSE`](LICENSE).
