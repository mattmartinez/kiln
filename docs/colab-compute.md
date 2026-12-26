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
3. Select the **Google Colab** row. The pane next to the list shows every device with its memory and estimated rate.
4. Click **Request** next to a device. The last row, **Auto**, tries G4, H100, and A100 High-RAM in order.
5. Keep **GPU only** or **TPU only** selected.
6. Set **Maximum rounds** to the number of retry rounds to attempt when Colab has no free capacity.
7. Review the estimated hourly compute unit rate and the idle stop policy.
8. Click **Request GPU** or **Request TPU**, then click **Confirm**.

While Colab searches for capacity, the row shows the current device and round. The pane shows Colab's last answer, whether billing has started, and a log of every attempt with the newest one last.

## Use an assigned VM from the command line

When Colab assigns a machine, `request_gpu.py` registers that exact endpoint as session `kiln-g4` in `google-colab-cli`. Billing starts at assignment and continues until you release the VM.

Run a command on the assigned VM from your terminal:

```bash
colab ssh -s kiln-g4 -- nvidia-smi
```

Run a local Python script on the VM through `kiln run`:

```bash
kiln run -- colab exec -s kiln-g4 --timeout 0 -f ./script.py
```

KILN then shows the job on the VM's row and its log in the pane, and automatic idle shutdown waits for it. `--timeout 0` keeps `colab exec` from giving up when the script prints nothing for 30 seconds. [Record runs and compare exams](runs.md#set-up-the-kiln-command) shows how to set up the `kiln` command.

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

1. Open **00 GPU compute** and select the **Google Colab** row.
2. Click **Model SKUs** at the foot of the pane.
3. Filter rows by model name, quantization, SKU identifier, or hardware device.
4. Click a row to fill in its device and model.

Selecting a SKU fills in the form and does not start a billable request.

## Serve a model with ColabLLM

Serve a compatible LLM through ColabLLM instead of requesting a bare shell session.

1. Start ColabLLM on the same machine at `http://127.0.0.1:3020` and connect your Colab account.
2. Open **00 GPU compute** in KILN and select the **Google Colab** row.
3. If no VM is assigned, click **Request** next to a device that has models, then click **Run a model**.
4. If one compatible VM is already assigned, select its row and look under **Serve a model on this VM**. Loading a model changes the VM environment and may interrupt other work.
5. Choose a model from **Compatible models**.
6. Check the verification status, context size, estimated startup time, and hourly rate.
7. Click **Request GPU and run model** or **Load model**, then click **Confirm**.
8. Follow the download and startup progress on the same row. When the row says **Serving** and the model name, open `http://127.0.0.1:3020/` on the runner machine for chat.

To stop serving and release the assigned VM, click **Stop model and VM** and confirm. Verify in Colab that the session closed.

## Configure automatic idle shutdown

KILN runs a background watchdog that stops active Colab VMs after a period of inactivity. The default timeout is 10 minutes, and KILN saves changes across restarts in `~/.local/state/kiln/idle-settings.json`.

**Warning.** Automatic idle shutdown terminates every active Colab VM on your account, including sessions started outside KILN.

Idle shutdown waits while one of these is true:

- KILN itself trains on Colab or requests a VM.
- ColabLLM loads or serves a model.
- A live run in **Runs** uses a VM and has written something in the last hour. Its log, its result files, and its progress count.

KILN reads the command of a run to know which VM it uses. The command names the session, as in `-s kiln-g4`, or the endpoint of the VM. While you have one VM, any run that calls `colab` counts.

KILN can't see scripts that you start any other way, or a script that hides the VM name in its own code. Start them with `kiln run --` and name the VM, or turn off idle shutdown first. A run that writes nothing for an hour stops holding its VM, so a hung job can't bill forever.

To change the idle limit:

1. Open **00 GPU compute** and select the **Google Colab** row, or the row of a Colab VM.
2. Click **Edit** next to **Idle stop** at the foot of the pane.
3. Check or uncheck **Stop idle VMs**.
4. Enter a limit between 1 and 240 in **Idle minutes**.
5. Click **Save idle limit**, then click **Confirm**.

## Stop retries or release a VM

Stopping a retry loop and releasing an assigned VM are separate actions.

- If KILN is still retrying for capacity, click **Stop request** and confirm. This action stops future retries and does not release a VM that Colab already assigned.
- To release one VM, select its row, click **Release VM**, and confirm. The dialog names the job that ends with it.
- To release every VM on your account, click **Terminate all VMs** at the foot of the pane and confirm. KILN shows this button when you have more than one VM.

After releasing a VM, click **Refresh** at the foot of the pane. The **Google Colab** row then says **Nothing rented, nothing billing.**
