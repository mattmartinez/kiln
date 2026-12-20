# SREGym

Wrapper and problem catalog for running [SREGym](https://github.com/SREGym/SREGym) Kubernetes incident diagnosis and mitigation benchmarks inside KILN.

`bench/sregym/run.sh` creates or reuses an isolated Kind cluster with Calico CNI without modifying `~/.kube/config`, executes SREGym against a local OpenAI-compatible server or cloud API, restores file ownership on completed artifacts, and appends normalized per-problem results to `bench/sregym/results.jsonl`.

## SREGym-Lite problem set

[`manifest.json`](manifest.json) lists all 17 curated problems in `sregym-lite`. Every problem evaluates both **Diagnosis** (root-cause accuracy) and **Mitigation** (cluster recovery).

| Problem ID | Application | Category | Summary |
| --- | --- | --- | --- |
| `cronjob_sidecar_blocks_completion_hotel_reservation` | Hotel Reservation | Workload | Non-terminating sidecar blocks CronJob pod completion |
| `edge_request_filter_cpu_saturation` | Astronomy Shop | Resilience | Vulnerable WAF regex saturates edge proxy CPU |
| `network_policy_block` | Hotel Reservation | Networking | Deny-all NetworkPolicy isolates `recommendation` |
| `env_variable_shadowing_astronomy_shop` | Astronomy Shop | Config | Shadowed environment variable breaks service config |
| `mutating_webhook_resource_limits_social_network` | Social Network | Admission | Mutating webhook injects restrictive pod limits |
| `finalizer_deadlock_controller_hotel_reservation` | Hotel Reservation | RBAC | Missing controller RBAC deadlocks resource finalizers |
| `kafka_poison_pill_hol_block` | Astronomy Shop | Messaging | Malformed Kafka message causes head-of-line blocking |
| `internal_traffic_policy_local_astronomy_shop` | Astronomy Shop | Networking | `internalTrafficPolicy: Local` drops cross-node traffic |
| `service_dns_resolution_failure_social_network` | Social Network | Networking | Broken cluster DNS resolution inside `social-network` |
| `service_wrong_pod_selection_hotel_reservation` | Hotel Reservation | Networking | Mismatched service selector routes traffic to wrong pods |
| `namespace_memory_limit` | Hotel Reservation | Quota | Namespace memory quota blocks pods or triggers OOM |
| `valkey_auth_disruption` | Astronomy Shop | Auth | Mismatched Valkey credentials disrupt cache traffic |
| `secret_rotation_stale_env_credentials_astronomy_shop` | Astronomy Shop | Auth | Running pods hold stale credentials after Secret rotation |
| `unschedulable_incorrect_port_assignment` | Astronomy Shop | Scheduling | Conflicting hostPort leaves pods stuck in Pending |
| `duplicate_pvc_mounts_social_network` | Social Network | Storage | Duplicate ReadWriteOnce PVC mount blocks `jaeger` startup |
| `rolling_update_misconfigured_social_network` | Social Network | Workload | Misconfigured Deployment rollout stalls updates |
| `search_rate_retry_collapse_hotel_reservation` | Hotel Reservation | Resilience | Queue and retry feedback loop collapses search throughput |

## Prerequisites

- A local [SREGym](https://github.com/SREGym/SREGym) checkout with its Python virtual environment synced (`uv sync`) and `SREGym-applications` submodule initialized.
- Docker, `kind`, `kubectl`, and `helm` 4.0 or newer on `PATH` (or `~/.local/bin`).
- At least 8 vCPU, 16 GB host RAM, and 100 GB free disk for `sregym-lite` (16 vCPU and 32 GB RAM recommended).
- A local OpenAI-compatible inference server (such as Basalt, `llama-server`, or vLLM) or hosted API credentials.

## Quick start

1. Point `SREGYM_REPO` at your SREGym checkout and run a single smoke test against a local OpenAI-compatible server:

   ```bash
   SREGYM_REPO=/path/to/SREGym \
   SREGYM_BASE_URL=http://127.0.0.1:8090/v1 \
     ./bench/sregym/run.sh auto smoke-s1 network_policy_block
   ```

2. Run the full 17-problem `sregym-lite` suite:

   ```bash
   SREGYM_REPO=/path/to/SREGym \
   SREGYM_BASE_URL=http://127.0.0.1:8090/v1 \
     ./bench/sregym/run.sh auto lite-s1
   ```

3. Print the summary table from `bench/sregym/results.jsonl`:

   ```bash
   python3 bench/sregym/report.py
   ```

4. Ingest an existing SREGym `results/<timestamp>/` directory into KILN:

   ```bash
   python3 bench/sregym/report.py --ingest /path/to/SREGym/results/1219_2149 --run smoke-s1
   ```

5. Open KILN **05 Compare** at `http://127.0.0.1:3030/#step=exam&suite=sregym`. KILN tracks active `bench/sregym/run.sh` or `SREGym/main.py` runs live from `phases_attempt*.jsonl`, streams `driver.log`, and opens ATIF-v1.7 `trajectory.json` files in the trace inspector.

## Operational safety notes

- **Isolated kubeconfig.** `run.sh` creates a dedicated Kind cluster (`sregym-kiln`) with its kubeconfig under `/tmp/sregym-kiln/kubeconfig`. It never writes to `~/.kube/config`.
- **Unprivileged vs privileged Docker.** With `SREGYM_SUDO=auto` (default), `run.sh` uses `docker` directly when permitted and falls back to `sudo -n` only if `docker info` fails unprivileged. It never edits `/etc/group` or firewall rules, and restores ownership of run artifacts back to the invoking user so KILN can read `stratus_usage.jsonl` and logs.
- **Local model access.** When `SREGYM_BASE_URL` is set, `run.sh` defaults to `--internet-access open` so agent containers can reach localhost inference servers using LiteLLM format `openai/<model_id>` with `AGENT_API_KEY=dummy`.
- **Profile comparability.** SREGym supports `svelte` (default here) and `full` deployment profiles. Because `svelte` trims optional observability components, `svelte` and `full` scores are recorded separately and are not directly comparable.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `SREGYM_REPO` | Auto-detected `./SREGym` | Path to the local SREGym checkout containing `main.py` and `kind/setup_kind_cluster.sh`. |
| `SREGYM_PYTHON` | `$SREGYM_REPO/.venv/bin/python` | Python interpreter used to launch `SREGym/main.py`. |
| `SREGYM_BASE_URL` | `http://127.0.0.1:8090/v1` for `auto` | Local OpenAI-compatible `/v1` endpoint mapped to `AGENT_API_BASE`. |
| `SREGYM_MODEL_LABEL` | Auto-detected model ID | Friendly model label recorded in `results.jsonl`. |
| `SREGYM_AGENT` | `stratus` | SREGym agent driver passed to `--agent`. |
| `SREGYM_PROFILE` | `svelte` | Deployment profile (`svelte` or `full`) passed to `--profile`. |
| `SREGYM_SUITE` | `sregym-lite` | Suite name passed to `--suite` when no problem IDs are listed. |
| `SREGYM_STAGES` | `diagnosis mitigation` | Space-separated SREGym stages passed to `--stages`. |
| `SREGYM_INTERNET_ACCESS` | `open` with `SREGYM_BASE_URL`, else `filtered` | Agent container network policy (`open` or `filtered`). |
| `SREGYM_JUDGE_MODEL` | Mirrors agent model | Optional stronger judge model passed to `--judge-model`. |
| `SREGYM_JUDGE_BASE_URL` | Mirrors `AGENT_API_BASE` | Optional separate API base URL for the judge model. |
| `SREGYM_CLUSTER` | `sregym-kiln` | Isolated Kind cluster name. |
| `SREGYM_CLUSTER_MODE` | `reuse` | Cluster lifecycle mode: `reuse`, `fresh`, `ephemeral`, or `existing`. |
| `SREGYM_KUBECONFIG_DIR` | `/tmp/sregym-kiln` | Dedicated directory holding the isolated `kubeconfig`. |
| `SREGYM_SUDO` | `auto` | Docker privilege mode: `auto`, `always`, or `never`. |
| `SREGYM_TIMEOUT` | `1800` | Per-problem agent timeout in seconds. |
| `SREGYM_ATTEMPTS` | `1` | Attempts per problem passed to `--n-attempts`. |
| `SREGYM_CACHE_DIR` | `~/.cache/sregym` | Baseline cache directory passed via `SREGYM_CACHE_DIR`. |
| `SREGYM_OUT_ROOT` | `$SREGYM_REPO/results` | SREGym run output root watched by KILN. |
| `SREGYM_RESULTS` | `bench/sregym/results.jsonl` | Destination JSONL file read by KILN **05 Compare**. |
