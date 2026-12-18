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
2. Click **00 GPU compute** in the left rail and select the **RunPod** tab.
3. Click **Edit key** or **Connect key** in the right inspector.
4. Paste your RunPod API key and click **Save key**.

KILN writes the key to `~/.local/state/kiln/runpod-api-key` with `0600` file permissions and loads your live balance and pods immediately. You can also set `KILN_RUNPOD_API_KEY` or `RUNPOD_API_KEY` before starting `server.py`.

## Provision a direct-SSH GPU pod

Follow these steps to launch a GPU pod for shells, scripts, notebooks, or custom training workloads.

1. Open **00 GPU compute** and select the **RunPod** tab.
2. Choose **Secure Cloud** (recommended for SXM and Blackwell reliability) or **Community Cloud**.
3. Pick a GPU tier such as **RTX PRO 6000 Blackwell Server**, **A100 SXM4 80GB**, **H100 80GB HBM3**, or **H100 NVL**, or choose **Auto (Waterfall)** to try compatible GPUs in order.
4. Review **Pod settings**:
   - Container image defaults to `runpod/pytorch:3.1.0-cu1281-torch2121-ubuntu2404` (PyTorch 2.12.1 and CUDA 12.8.1).
   - **Auto-stop failsafe** sets a server-side `stopAt` deadline so forgotten pods terminate even if your local machine powers off.
   - **Min host RAM** defaults to `96` GB and **Workspace volume** defaults to `140` GB mounted at `/workspace`.
   - Restart policy is fixed to `NEVER` with direct SSH enabled on `22/tcp`.
5. Review the estimated hourly dollar rate and click **Launch RunPod pod**, then click **Confirm**.

KILN ensures an SSH key pair exists at `~/.local/state/kiln/id_ed25519` (or your existing `~/.ssh/id_ed25519` key), creates the pod via `POST /v2/pods`, and polls `GET /v2/pods/{id}` until direct SSH responds.

## Connect over direct SSH

Once the pod reaches `RUNNING`, KILN displays the pod card at the top of the right inspector.

- Pod IDs and direct SSH commands stay masked (`••••` host and port) by default so screenshots do not leak public endpoints.
- Click **Reveal** to show the pod ID and `ssh root@<host> -p <port>` command. Click **Hide** to mask them again.
- Click **Copy SSH** to copy the exact direct SSH command without revealing it on screen.

Run commands or copy files with standard `ssh` and `scp` using your revealed host and port:

```bash
ssh root@<host> -p <port> nvidia-smi
scp -P <port> ./script.py root@<host>:/workspace/script.py
```

## Monitor billing, runway, and idle shutdown

The top telemetry strip keeps RunPod dollars separate from Google Colab compute units.

- **RunPod** displays your live hourly rate and prepaid balance, or **Not billing** when no pod is active.
- **Runway** estimates remaining hours from your prepaid balance and active hourly rate, alongside training ETA when a run is in flight.
- **Idle stop** reports the live watchdog state (`Paused`, countdown, armed limit, or `Off`).

KILN's RunPod idle watchdog protects active work with four checks before counting idle time: managed KILN jobs, active external RunPod logs (`logs/runpod*-train.log`), local SSH or runner processes matching the pod ID or SSH host, and live NVML GPU utilization at or above 10 percent.

To change the idle limit:

1. Locate the **Idle stop** row in the right inspector on the **RunPod** tab.
2. Click **Edit**.
3. Check or uncheck **Auto-terminate idle pods** and enter a limit between 1 and 240 minutes.
4. Click **Save idle limit**, then click **Confirm**.

## Stop training or terminate a pod

Stopping a training controller and terminating a pod are separate actions.

- Click **Stop training (pod keeps billing)** to stop only the local training controller while keeping the pod running for inspection or another run.
- Click **Terminate pod** and confirm to send `DELETE /v2/pods/{id}` and stop hourly billing immediately. If training is active, the button and confirmation dialog name the current step that will be lost.
- Click **Refresh** in the **RunPod** inspector row after termination to confirm that no active pods remain.
