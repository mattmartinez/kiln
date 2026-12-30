# Run the optional LoRA training pipeline

Use the five pipeline stages in KILN to turn verified open-source bug fixes into a trained LoRA adapter and compare benchmark scores. Skip this guide if you only use KILN for standalone RunPod or Google Colab compute.

## Prerequisites

Install either the RunPod prerequisites in [Request and manage RunPod GPU pods](runpod-compute.md) or the Colab prerequisites in [Request and manage Google Colab GPUs and TPUs](colab-compute.md), plus the external pipeline scripts under `~/bench` or `KILN_BENCH_DIR`. See [Reference](reference.md) for the exact file paths required by each stage.

If a stage lacks a required script, KILN displays a setup notice above the workspace and disables the launch button for that stage.

## Find verified bugs

Harvest scans recent merged pull requests on GitHub, downloads dependencies, and runs repository tests locally. It uses local CPU, memory, disk, and network resources. It does not use a GPU or a teacher API.

1. Click **01 Find bugs** in the left rail.
2. Open **Harvest settings** to review how verification works and adjust the parameters.
3. Set **Verified bugs per repo**. This target includes bugs already saved in `train_manifest.json`, and KILN skips repositories that already meet it.
4. Set **Minimum source lines**, **Parallel workers**, and **Merged since**.
5. Click **Start harvest**, then click **Confirm**.

To browse collected bugs, type in the search box or click a language or repository bar in **Sources and language mix**. Click any repository and pull request entry to open the original GitHub pull request in a new tab.

## Record teacher traces

Record runs an external teacher model inside an offline sandbox on unattempted bugs. Only solutions that pass both existing tests and hidden regression tests become training lessons. API calls can incur provider charges even when no GPU is running.

1. Click **02 Record** in the left rail.
2. Open **New collection batch**.
3. Choose a **Teacher**, enter a **Batch name**, and set **Workers** and **Spending cap**.
4. Click **Start batch**, then click **Confirm**.

Active worker cards display the teacher model detected from each worker's `stdout.jsonl` assistant events, along with current activity, turns, tokens, and spend. Click a worker card to view its raw log, or click a row in the attempts table to inspect that teacher's trace.

If you run an external collector outside KILN, write worker transcripts under `SWE26_TRAIN_OUT_ROOT/<batch>/<task>/stdout.jsonl` so KILN detects the teacher model without extra setup. See [Reference](reference.md) for the expected event fields.

## Pack the training dataset

Pack exports verified passing trajectories into a clean JSONL training file and verifies zero overlap with the held-out exam set. Packing runs locally on CPU and disk at zero API cost.

1. Click **03 Pack** in the left rail.
2. Click **Pack lessons**, then click **Confirm**.
3. Click any lesson row to open the trace inspector.
4. Confirm that assistant turns are marked as trained and that bug descriptions and tool outputs are marked as context only.

## Train a LoRA adapter on RunPod or Colab

Training requires a packed JSONL dataset and either one running RunPod GPU pod or one assigned Colab G4, H100, or A100 High-RAM VM.

1. If no qualifying GPU is connected, click **Choose training GPU** or **Manage GPU** to launch a RunPod pod or Colab VM.
2. Click **04 Train** in the left rail.
3. Select a **Student model** from the menu. Choosing a student resets the parameters below to tested defaults for that model.
4. Select a connected RunPod pod or Colab VM from **Compute target**.
5. Review the open **Training parameters and automatic shutdown** section:
   - **Epochs** sets how many full passes the trainer makes through all packed lessons.
   - **Gradient accumulation** sets how many training chunks the trainer averages before each weight update.
   - **Training window** sets the maximum token chunk processed at once during training to prevent out-of-memory errors. Longer lessons split into overlapping chunks instead of dropping tokens. For Qwen4 on 80 GB GPUs, use `8192`.
   - **Learning rate** sets the weight update step size and displays the plain decimal next to scientific notation.
   - **Stop VM or terminate pod when finished** defaults to unchecked so you can train a second student on the same GPU. Idle shutdown still ends a forgotten session. On RunPod it deletes the pod and its volume. Check this box to stop or terminate the GPU right after KILN downloads the finished adapter.
6. If you want to restore the selected student's defaults, click **Reset defaults**.
7. Click **Start training**, then click **Confirm**.

When training on RunPod, `runpod_gpu.py` uninstalls pre-installed `kernels` and enforces `use_kernels=False` via `/workspace/.kiln_py/sitecustomize.py` so `model.train()` avoids unnecessary Hugging Face API calls on shared pod IPs.

During training, **04 Train** shows the live telemetry strip, Stage 1 SFT and Stage 2 DPO or SimPO progress, SVG loss chart, newest-first inline training log, and a three-frame lesson filmstrip (failing test, teacher patch, passing test) when evidence is present. KILN also detects external CLI runs streaming to `KILN_STATE_DIR/logs/g4-train.log` or `KILN_STATE_DIR/logs/runpod*-train.log`. Click any `MICRO` row, the **Latest lesson** link, or the filmstrip lesson title to inspect the teacher trace.

**Warning.** Clicking **Stop training** stops only the local controller script and does not terminate a RunPod pod or release a Colab VM. Terminate the pod or release the VM in **00 GPU compute** to stop billing.

## Compare exam runs

KILN ships the runnable six-bug `swe26` benchmark suite under [`bench/swe26/`](../bench/swe26/README.md) and falls back to it automatically when `KILN_SWE26_DIR` is unset and `$KILN_BENCH_DIR/swe26` does not exist. Build the offline task checkouts once and evaluate any local OpenAI-compatible server:

```bash
python3 bench/swe26/build.py
SWE26_BASE_URL=http://127.0.0.1:8090/v1 ./bench/swe26/run.sh auto my-model-s1
```

KILN reads downloaded adapters from `KILN_STATE_DIR/adapters`, completed runs from `KILN_SWE26_DIR/results.jsonl`, and active live exam runs from `SWE26_OUT_ROOT`. It also reads the results of every exam you record with the `kiln` command and lists them in the **Exam** menu. See [Record runs and compare exams](runs.md).

KILN also includes a runnable [`bench/sregym/`](../bench/sregym/README.md) wrapper for the 17-problem `sregym-lite` Kubernetes diagnosis and mitigation benchmark. Switch between exams at the top of **05 Compare**.

1. Click **05 Compare** in the left rail.
2. Follow any active `swe26`, `swe26-val`, or `SREGym` run live as tasks complete.
3. Click a row in the grid to make it the candidate. KILN averages repeated runs of one model, and the page title says whether the gap is bigger than chance.
4. Read the pane next to the grid to see which bugs the candidate lost and gained, with their traces.
5. To share the scores, click **Copy results** under the grid. Review displayed model names and scores before posting the image.
6. On **SREGym**, open **Recorded runs** and select a run to inspect per-problem diagnosis and mitigation results, TTL and TTM, token counts, profile badges (`svelte` or `full`), and ATIF-v1.7 trajectories.
