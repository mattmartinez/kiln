# Deploy KILN on k3s

Run the KILN console as one pod on a k3s cluster and reach it with `kubectl port-forward`. The pod serves standalone RunPod compute and the bundled benchmark views.

KILN has no user login and can start billable GPUs. The deployment keeps the server bound to loopback inside the pod and creates no Service or Ingress. Access needs cluster credentials that allow `port-forward`.

## Before you start

You need:

- Docker or another builder that produces an image tarball.
- A k3s cluster and `kubectl` access to it.
- Optionally, a RunPod REST API v2 key for standalone RunPod compute.

## Build and load the image

Build the image from the repository root:

```bash
docker build -t kiln:0.4.0 .
```

Load it into k3s. On the k3s node itself:

```bash
docker save kiln:0.4.0 | sudo k3s ctr images import -
```

From another machine, stream it to the node over SSH:

```bash
docker save kiln:0.4.0 | ssh <node> sudo k3s ctr images import -
```

On a multi-node cluster, load the image on every node or push it to a registry the cluster can pull from and change `image` in `deploy/k3s/kiln.yaml`.

## Deploy

Apply the manifest and wait for the pod:

```bash
kubectl apply -f deploy/k3s/kiln.yaml
kubectl -n kiln rollout status deploy/kiln
```

To use RunPod, store the key as a Secret and restart the pod:

```bash
kubectl -n kiln create secret generic kiln-runpod --from-literal=RUNPOD_API_KEY=<key>
kubectl -n kiln rollout restart deploy/kiln
```

## Open the console

Forward local port 3030 and open `http://127.0.0.1:3030/`:

```bash
kubectl -n kiln port-forward deploy/kiln 3030:3030
```

Keep the local port at 3030. The server only answers requests addressed to `127.0.0.1:3030` or `localhost:3030`, and control requests must come from that same origin.

## What works in the pod

| Area | Status |
| --- | --- |
| **00 GPU compute** on RunPod | Works with a RunPod key. The image includes `ssh`, `scp`, and `ssh-keygen`. |
| **Runs** | Shows the jobs that the pod itself starts. Runs you record on another machine stay there. |
| **05 Compare** | Shows the bundled `swe26` and SREGym manifests. Recorded runs appear when their result files are present under `/data/bench`. |
| **00 GPU compute** on Colab | Shows **Setup needed**. The image does not include `google-colab-cli` or ColabLLM. |
| **01** to **04** | Show **Setup required**. The harvest, collect, pack, and training scripts live outside this repository. |
| Local rig readings | Empty. The pod has no GPU. |

State, the RunPod SSH key, and any saved API key live on the `kiln-data` volume under `/data`.

## Remove the deployment

Terminate any RunPod pods from the console first. Deleting the namespace does not stop GPUs that are already billing.

```bash
kubectl delete namespace kiln
```
