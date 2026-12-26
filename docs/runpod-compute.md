# Request and manage RunPod GPU pods

Use KILN as a local console for RunPod Pods over the RunPod REST API v2. You do not need the LoRA pipeline, training scripts, or any dataset for these tasks.

## Prerequisites

Install and verify these items on the machine that runs `server.py`:

- Python 3.10 or newer. `runpod_gpu.py` uses only the Python standard library.
- Standard `ssh`, `scp`, and `ssh-keygen` binaries on your `PATH`.
- A RunPod REST API v2 key (`rpa_...`) with pod management and billing access.

## Connect your RunPod API key

Store your RunPod key through the console, an environment variable, or a local key file. KILN never writes your key into the repository or browser logs.

1. Open `http://127.0.0.1:3030/` in your browser.
2. Click **00 GPU compute** in the left rail and select the **RunPod** row.
3. Paste your key in the pane next to the list and click **Save key**. To replace a saved key, click **API key** at the foot of the pane first.

KILN writes the key to `~/.local/state/kiln/runpod-api-key` with `0600` file permissions and loads your live balance and pods immediately. You can also set `KILN_RUNPOD_API_KEY` or `RUNPOD_API_KEY` before starting `server.py`.

## Provision a direct-SSH GPU pod

Follow these steps to launch a GPU pod for shells, scripts, notebooks, or custom training workloads.

1. Open **00 GPU compute** and select the **RunPod** row. The pane lists each GPU with its memory and its list price on Community and Secure Cloud.
2. Click **Rent** next to a GPU. The last row, **Auto**, takes the first GPU in stock.
3. Choose **Secure** (recommended for SXM and Blackwell reliability) or **Community** under **Cloud**.
4. Review the pod settings:
   - Container image defaults to `runpod/pytorch:3.1.0-cu1281-torch2121-ubuntu2404` (PyTorch 2.12.1 and CUDA 12.8.1).
   - **Stop after** sets a stop time on RunPod's side (`stopAt`). RunPod stops the pod at that time even when your machine is off. The stopped pod keeps its volume, and the volume keeps billing until you delete the pod.
   - **Min RAM** defaults to `96` GB and **Workspace** defaults to `140` GB mounted at `/workspace`.
   - Restart policy is fixed to `NEVER` with direct SSH enabled on `22/tcp`.
5. Review the estimated hourly dollar rate and the monthly price of the volume after the stop.
6. If KILN warns that your balance runs out before the stop time, pick a shorter stop time or add money. To launch without enough balance, check **Launch anyway**. At a $0 balance RunPod deletes the pod and its files.
7. Click **Launch pod**, then click **Confirm**.

To rent a second pod, select the row of the first one and click **Rent another**.

KILN ensures an SSH key pair exists at `~/.local/state/kiln/id_ed25519` (or your existing `~/.ssh/id_ed25519` key), creates the pod via `POST /v2/pods`, and polls `GET /v2/pods/{id}` until direct SSH responds.

## Connect over direct SSH

Once direct SSH responds, the pane of the pod shows its SSH command.

- Pod IDs and direct SSH commands stay masked (`••••` host and port) by default so screenshots do not leak public endpoints.
- Click **Reveal** to show the pod ID and `ssh root@<host> -p <port>` command. Click **Hide** to mask them again.
- Click **Copy SSH** to copy the exact direct SSH command without revealing it on screen.

Run commands or copy files with standard `ssh` and `scp` using your revealed host and port:

```bash
ssh root@<host> -p <port> nvidia-smi
scp -P <port> ./script.py root@<host>:/workspace/script.py
```

## Monitor billing, runway, and idle shutdown

The header keeps RunPod dollars separate from Google Colab compute units.

- **RunPod** shows your live hourly rate, or **RunPod not billing** when the account has no pods. A stopped pod still counts, because its volume costs $0.20 per GB a month. A 140 GB volume costs $28 a month.
- **Balance lasts** in the pane of a pod is the runway. KILN works it out from your prepaid balance and hourly rate. The list warns you when the balance or the stop time ends a job early.
- **Idle stop** at the foot of the pane shows the limit, with `paused` or the time that is left, or `Off`.

When RunPod doesn't answer, KILN keeps the last reading and shows its time, such as **as of 9:41 PM**.

**Runs** lists every pod with its cost. The cost of a pod goes to the run that uses it. A pod that no run uses gets a row of its own.

**Warning.** Idle shutdown deletes the pod and its volume, with every file on it. Copy your results off the pod before you leave it idle.

KILN counts a pod as busy while one of these is true:

- The pod is still starting.
- KILN itself trains on the pod or requests one.
- A RunPod training log (`logs/runpod*-train.log`) is still growing.
- A live run in **Runs** names the pod, such as one you started with `kiln run --pod`.
- A process on this machine, such as `ssh`, has the pod ID or its SSH host in its command line.
- GPU use is 10 percent or more.

A failed check doesn't restart the idle timer, and KILN deletes a pod only after a fresh reading confirms that it is idle.

To change the idle limit:

1. Select the **RunPod** row, or the row of a pod.
2. Click **Edit** next to **Idle stop** at the foot of the pane.
3. Check or uncheck **Stop idle pods** and enter a limit between 1 and 240 minutes.
4. Click **Save idle limit**, then click **Confirm**.

## Stop training or terminate a pod

Stopping a training controller and terminating a pod are separate actions.

Select the row of the pod first. Its actions sit at the top of the pane.

- Click **Stop training** to stop only the local training controller while keeping the pod running for inspection or another run. The pod keeps billing.
- Click **Terminate pod** and confirm to send `DELETE /v2/pods/{id}` and stop hourly billing immediately. The dialog names the job on the pod and how far it is.
- Click **Delete pod** on a stopped pod to end its storage billing. This deletes its files too.
- Click **Terminate all pods** at the foot of the pane to delete every pod on the account, including stopped ones. KILN shows this button when you have more than one pod.
- Click **Refresh** at the foot of the pane after termination to confirm that no pods remain.
