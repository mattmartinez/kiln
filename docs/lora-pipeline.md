# Run the optional LoRA training pipeline

Use the five pipeline stages in KILN to turn verified open-source bug fixes into a trained LoRA adapter and compare benchmark scores. Skip this guide if you only use KILN for standalone Google Colab compute.

## Prerequisites

Install the standalone Colab compute prerequisites in [Request and manage Google Colab GPUs and TPUs](colab-compute.md), plus the external pipeline scripts under `~/bench` or `KILN_BENCH_DIR`. See [Reference](reference.md) for the exact file paths required by each stage.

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

Record runs an external teacher model inside an offline sandbox on unattempted bugs. Only solutions that pass both existing tests and hidden regression tests become training lessons. API calls can incur provider charges even when no Colab VM is running.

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

## Train a LoRA adapter on Colab

Training requires a packed JSONL dataset and one assigned G4, H100, or A100 High-RAM VM.

1. If no qualifying GPU is assigned, click **Choose training GPU** or **Request GPU** to provision a G4, H100, or A100 High-RAM session.
2. Click **04 Train** in the left rail.
3. Select a **Student model** from the menu. Choosing a student resets the parameters below to tested defaults for that model.
4. Review the open **Training parameters and automatic shutdown** section:
   - **Epochs** sets how many full passes the trainer makes through all packed lessons.
   - **Gradient accumulation** sets how many training chunks the trainer averages before each weight update.
   - **Training window** sets the maximum token chunk processed at once during training to prevent out-of-memory errors. Longer lessons split into overlapping chunks instead of dropping tokens. For Qwen4 on 80 GB GPUs, use `8192`.
   - **Learning rate** sets the weight update step size and displays the plain decimal next to scientific notation.
   - **Stop VM when finished** defaults to unchecked so you can train a second student on the same VM. The 10-minute idle shutdown timer still guards against forgotten VMs. Check it to release the VM right after KILN downloads the finished adapter.
5. If you want to restore the selected student's defaults, click **Reset defaults**.
6. Click **Start training**, then click **Confirm**.

During training, watch the live telemetry strip, SVG loss chart, and event log. Click any `MICRO` row or the **Latest lesson** link to inspect the teacher trace for that example.

**Warning.** Clicking **Stop training** stops the local controller script and does not release the Colab VM. Release the VM in **00 Colab compute** to stop billing.

## Compare exam runs

KILN reads downloaded adapters from `KILN_STATE_DIR/adapters` and benchmark results from `KILN_SWE26_DIR/results.jsonl`. Run your external quantization patcher and held-out benchmark suite outside KILN, then compare results in the console.

1. Click **05 Compare** in the left rail.
2. Select a **Candidate** run and a **Baseline** run from the dropdown menus.
3. Review the per-task pass matrix and the gained, lost, and unchanged counts.
4. Filter the table by text or tier if needed.
5. Click **Copy results** to render a PNG comparison image of the currently visible runs. Review displayed model names and scores before posting the image.
