---
name: kiln
description: Install, configure, and operate KILN, a local web console for standalone RunPod and Google Colab GPU compute and an optional five-step LoRA training pipeline. Use when asked to set up KILN on a machine, check installed RunPod, Colab, or training tools, launch the console, or inspect runs.
---

# KILN agent skill

KILN runs `server.py` on the Python standard library and serves `index.html` as a local web console. It handles two independent jobs. You can rent and manage RunPod GPU pods or Google Colab GPUs and TPUs for any workload, and you can run an optional five-step LoRA training pipeline.

Follow these core rules on every task:

- Never run remote install scripts or install external packages without explicit user approval.
- Never print, log, or commit a RunPod API key (`rpa_...`), private SSH host, or private credential.
- Never start a billable RunPod pod, Colab VM request, model serving launch, collection batch, training run, or pod or VM termination without user confirmation. Name the device, hourly rate, or spending cap before asking.
- Keep `server.py` bound to `127.0.0.1` unless the user explicitly asks for another address, because KILN has no user login.
- Reply to the user in short, plain English unless they ask for low-level flags, paths, or JSON payloads.

## Set up KILN on this machine

Use this workflow when a user asks you to clone, install, or set up KILN.

1. Choose an install folder. If you are not already inside a cloned `kiln` repository and the user did not specify a path, clone `https://github.com/mattmartinez/kiln.git` into `~/kiln`.
2. Check Python version with `python3 --version`. Confirm Python 3.10 or newer is available.
3. Inspect existing local tools in read-only mode. Check whether these optional components are already configured:
   - RunPod key presence (without reading or printing its contents) in `KILN_RUNPOD_API_KEY`, `RUNPOD_API_KEY`, `~/.local/state/kiln/runpod-api-key`, or `~/.config/kiln/runpod-api-key`, plus local `ssh`, `scp`, and `ssh-keygen`.
   - `google-colab-cli` at `~/.local/bin/colab` or `KILN_COLAB_BIN`, plus its Python environment at `KILN_COLAB_PY`.
   - ColabLLM helper scripts `colab_vm.py`, `restore.py`, and optional `colab_ccu.py` under `~/ColabLLM/scripts` or `KILN_COLAB_SCRIPTS`.
   - A local ColabLLM listener on `http://127.0.0.1:3020` for rate estimates and model serving.
   - Optional LoRA pipeline scripts `harvest.py`, `collect.py`, `export_sft.py`, `train_lora.py`, and `train_lora_inkling.py` under `~/bench` or `KILN_BENCH_DIR`. The six-bug `swe26` suite (`bench/swe26/`) and 17-problem `SREGym` wrapper (`bench/sregym/`) are bundled in the repository and work when `KILN_SWE26_DIR` and `KILN_SREGYM_DIR` are unset.
4. If the user keeps those tools in custom directories, pass the matching `KILN_*` environment variables when starting `server.py`. See `docs/reference.md` for all variable names.
5. Check whether KILN is already running on `http://127.0.0.1:3030/api/state`. If it is not running, start `python3 server.py --host 127.0.0.1 --port 3030` detached in the background so the console stays up after your turn ends.
6. Request `http://127.0.0.1:3030/api/state` and confirm HTTP 200. Read `missing`, `runpod`, `colab`, and `compute` from the response so you report exact capabilities rather than guesses.
7. Open `http://127.0.0.1:3030/` in the user's browser if a desktop session is active. Use `open http://127.0.0.1:3030/` on macOS or `xdg-open http://127.0.0.1:3030/` on Linux.
8. Hand off in plain English. Tell the user that KILN is open at `http://127.0.0.1:3030/` and list which capabilities are ready now. Note any missing optional tools, then give three or four plain-English examples of what they can ask next.

## Operate KILN safely

Follow these rules when helping a user inspect or control a live KILN console:

- **Distinguish retry stops from resource termination.** Stopping a GPU request cancels future retries and does not release a pod or VM already assigned. Stopping a training job stops only the local controller and does not terminate a RunPod pod or release a Colab VM. **Stop job** on a local GPU ends the recorded process and everything it started.
- **Guard active external work against idle shutdown.** KILN's automatic idle watchdogs default to 10 minutes. RunPod's watchdog deletes an idle pod and its volume, with every file on it. It counts a pod as busy during managed jobs, active `logs/runpod*-train.log` streams, live runs that name the pod, local SSH processes, and GPU use at 10 percent or more. Colab's watchdog releases every idle VM on the account. It pauses during KILN training, during ColabLLM serving, and while a live run names the VM in its command and has written something in the last hour. It can't see any other script. Start external scripts with `kiln run -- colab exec -s kiln-g4 --timeout 0 -f <script>`, and warn the user before running one any other way.
- **Treat a stopped pod as billing.** A stopped RunPod pod still pays for its volume until someone deletes the pod. Never report it as free. Deleting it removes its files, so ask first.
- **Record long jobs.** Start a script that the user wants to follow with `kiln run -- <command>`, so **Runs** shows its status, log, and result. Let it print a count such as `[3/20]` after each item, because KILN reads the progress and the finish time from that. If the script first waits for another job, let it set a note that starts with `Queued:`, and another note when its work starts. Add `--pod <pod-id>` when it uses a RunPod pod. See `docs/runs.md`.
- **Keep teacher identity grounded in logs.** Step 2 reads the active teacher model from worker `stdout.jsonl` assistant messages. Never infer a teacher model from Colab serving or from a student model.
- **Check demo sync after UI changes.** Before editing `index.html`, read and follow `DESIGN.md`. After editing `index.html`, run `python3 demo.py`, `python3 demo.py --check`, and `python3 scripts/check-unicode.py`.
