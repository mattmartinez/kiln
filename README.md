# KILN

**End-to-end LoRA distillation command center.**

KILN is a zero-dependency local web console (`127.0.0.1:3030`) that turns custom agentic LoRA distillation into an observable, six-station industrial factory line — from harvesting fresh post-cutoff open-source bugs all the way through parallel teacher `<think>` trace collection, Qwen4 loss-mask X-ray verification, Google Colab **G4 (RTX PRO 6000 96 GB)** provisioning & BF16 LoRA training, local Basalt MXFP8 patching, and locked-out benchmark grading.

Built to replace manual Colab notebook / CLI juggling (`ColabLLM` + terminal logs) with a single real-time operations floor.

---

## Factory Stations

1. **01 · HARVEST** — Scans fresh post-cutoff OSS PRs across Java, Python, Go, and Rust and verifies every candidate offline (`1/2` parent failure → `2/2` gold fix) with zero web access.
2. **02 · COLLECT** — Runs parallel air-gapped coding agents (e.g., `Kimi K3.1 Pro` on `max` or `DeepSeek V4.1 Flash`) and streams live per-worker `<think>` tokens, tool calls, turns, and USD spend in real time.
3. **03 · CURATE & X-RAY** — Exports verified `2/2` trajectories into the exact target chat template (`Qwen4-35B-A3B` with `preserve_thinking=True`) and lets you inspect exact masked vs. trained assistant tokens (`{% generation %}`) plus strict eval-isolation checks.
4. **04 · G4 KILN** — Replaces `ColabLLM` for training: live Google Colab Compute Unit (`CU`) balance, active VM list, G4 (`96 GB` RTX PRO 6000) / A100 (`80 GB`) / H100 (`80 GB`) race & waterfall requester with explicit billing confirmation, VRAM/CPU-RAM PLE split telemetry (`~41 GB` PLE pinned to host RAM), and live SVG training loss & gradient norm curves.
5. **05 · PATCH** — Interactive 40-layer Qwen4-35B-A3B architecture matrix (`30× GDN` + `10× Full Attention` + `40× Shared Experts` = `250` LoRA target pairs / `500` BF16 tensors; frozen PLE & MoE routers) plus downloaded adapter registry.
6. **06 · EXAM (`swe26`)** — Strictly locked-out post-cutoff benchmark ladder comparing frontier models, open-weight teachers, and locally patched MXFP8 models head-to-head.

---

## Quick Start

Requires Python 3.10+ (pure standard library — zero `pip install` needed).

```bash
python3 server.py --host 127.0.0.1 --port 3030
```

Then open **http://127.0.0.1:3030/** in your browser.

### Environment Overrides

| Variable | Default | Purpose |
|---|---|---|
| `KILN_BENCH_DIR` | `~/bench` | Root directory containing `swe26/` and `swe26-train/` |
| `KILN_SWE26_DIR` | `$KILN_BENCH_DIR/swe26` | Locked-out eval suite & `results.jsonl` |
| `KILN_TRAIN_DIR` | `$KILN_BENCH_DIR/swe26-train` | Harvester, collector, SFT exporter, `train_lora.py` |
| `KILN_COLAB_SCRIPTS` | `~/ColabLLM/scripts` | Colab CU & VM allocation helpers (`colab_ccu.py`, `colab_vm.py`) |
| `KILN_COLAB_BIN` | `~/.local/bin/colab` | `google-colab-cli` binary |
| `KILN_STATE_DIR` | `~/.local/state/kiln` | Adapter artifacts & managed process logs |
| `KILN_EXTERNAL_LOG_GLOB` | *(empty)* | Optional glob for tailing externally launched task logs |

---

## Architecture

- [`server.py`](server.py) — Single-file pure stdlib `ThreadingHTTPServer` with Server-Sent Events (`/api/stream`), live state snapshot (`/api/state`), raw worker & process log tailing (`/api/logs`), trace loss-mask inspector (`/api/trace/<id>`), and guarded pipeline/Colab control endpoints.
- [`index.html`](index.html) — Self-contained industrial single-page UI (SVG animated pipeline schematic, dual live raw console, worker `<think>` cards, Qwen4 40-layer matrix, live loss SVG chart).

---

## License

MIT — see [`LICENSE`](LICENSE).
