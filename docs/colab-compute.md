# Request and manage Google Colab GPUs and TPUs

Use KILN as a local console for Google Colab hardware. You do not need the LoRA pipeline, training scripts, or any dataset for these tasks.

## Prerequisites

Install and verify these items on the machine that runs `server.py`:

- Python 3.10 or newer.
- An authenticated `google-colab-cli` installation and its Python environment.
- The helper scripts `colab_vm.py` and `restore.py` in `~/ColabLLM/scripts`, or in the directory set by `KILN_COLAB_SCRIPTS`.
- Optional: `colab_ccu.py` in the same scripts directory to show your live compute unit balance.
- Optional: ColabLLM listening on `http://127.0.0.1:3020` with Colab connected if you want hardware rate estimates or model serving.

If a required file is missing, KILN prints the missing path on startup and disables the affected button in the UI.

## Request a bare GPU or TPU

Follow these steps to rent a Google Colab machine for shells, scripts, notebooks, or custom training jobs.

1. Open `http://127.0.0.1:3030/` in your browser.
2. Click **00 GPU compute** in the left rail, or click **Request GPU** in the top header.
3. Select the **Colab** tab in the page header.
4. Select **GPUs** or **TPUs** from the accelerator menu.
5. Pick a specific device row, or choose **Auto** to try G4, H100, and A100 High-RAM in order.
6. Confirm that **GPU only** or **TPU only** is active under **Session settings**.
7. Set **Maximum rounds** to the number of retry rounds to attempt when Colab has no free capacity.
8. Review the estimated hourly compute unit rate and idle shutdown policy.
9. Click **Request GPU** or **Request TPU**, then click **Confirm**.

While Colab searches for capacity, KILN shows a two-column view. The left panel displays the round progress bar, current tier, round count, latest response, billing status, and a newest-first attempt log. The right panel displays active sessions first, followed by collapsed account balance and idle shutdown rows.

## Use an assigned VM from the command line

When Colab assigns a machine, `request_gpu.py` registers that exact endpoint as session `kiln-g4` in `google-colab-cli`. Billing starts at assignment and continues until you release the VM.

Run commands on the assigned VM from your terminal:

```bash
colab exec -s kiln-g4 -- nvidia-smi
```

Upload a script or file to the VM:

```bash
colab upload -s kiln-g4 ./script.py /content/script.py
```

Download output files from the VM:

```bash
colab download -s kiln-g4 /content/output.bin ./output.bin
```

## Browse Colab model SKUs before selecting hardware

Use the SKU catalog to compare all runnable ColabLLM model configurations across devices before you request hardware.

1. Open **00 GPU compute** and select the **Colab** tab.
2. Click **Colab model SKUs** in the page header.
3. Filter rows by model name, quantization, SKU identifier, or hardware device.
4. Click a row to populate the matching device and model under **Session settings**.

Selecting a SKU fills in the form and does not start a billable request.

## Serve a model with ColabLLM

Serve a compatible LLM through ColabLLM instead of requesting a bare shell session.

1. Start ColabLLM on the same machine at `http://127.0.0.1:3020` and connect your Colab account.
2. Open **00 GPU compute** and select the **Colab** tab in KILN.
3. If no VM is assigned, select a device that has compatible models, then click **Run a model**.
4. If one compatible VM is already assigned, review the warning that loading a model changes the VM environment.
5. Choose a model from **Compatible models** or click a row in the configuration matrix.
6. Check the verification status, context size, estimated startup time, and hourly rate.
7. Click **Request GPU & run model** or **Load model**, then click **Confirm**.
8. Follow live download and startup progress right on **00 GPU compute**. When the status reaches **Model ready**, open `http://127.0.0.1:3020/` on the runner machine for chat.

To stop serving and release the assigned VM, click **Stop model & VM** and confirm. Verify in Colab that the session closed.

## Configure automatic idle shutdown

KILN runs a background watchdog that stops active Colab VMs after a period of inactivity. The default timeout is 10 minutes, and KILN saves changes across restarts in `~/.local/state/kiln/idle-settings.json`.

**Warning.** Automatic idle shutdown terminates every active Colab VM on your account, including sessions started outside KILN. It pauses during KILN training and ColabLLM serving, not during external `colab exec` commands. If you run external scripts on `kiln-g4`, disable idle shutdown or raise the timeout first.

1. Open **00 GPU compute** and select the **Colab** tab.
2. Locate the **Idle stop** row in the right inspector and click **Edit**.
3. Check or uncheck **Stop idle VMs**.
4. Enter a limit between 1 and 240 in **Idle minutes**.
5. Click **Save idle limit**, then click **Confirm**.

## Stop retries or release a VM

Stopping a retry loop and releasing an assigned VM are separate actions.

- If KILN is still retrying for capacity, click **Stop request** and confirm. This action stops future retries and does not release a VM that Colab already assigned.
- If one or more VMs are assigned, click **Release VM** beside a specific endpoint in the right inspector and confirm.
- If multiple VMs are active without per-session rows, click **Terminate all VMs** and confirm to unassign every VM on your account.

After releasing a VM, click **Refresh** in the **Colab** inspector row to confirm that no active assignments remain.
