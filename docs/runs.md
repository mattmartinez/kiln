# Record runs and compare exams

KILN records every job it starts, such as a training run or a recording batch. The `kiln` command records your own scripts the same way. **Runs** in the left rail shows live status, results, time, cost, and logs for all of them.

## Follow a job on its GPU

**00 GPU compute** has one row for each GPU, rented or local. The row shows the run on that GPU, how far it is, and when it finishes. Select the row to see its log and its pace.

KILN takes the count from the run's log. It looks for a count such as `[52/82]` and adds up the seconds on the same line, such as `gen=384.3s`. When every item has a time and at least five are done, the pane shows one bar for each item, and the finish time goes by the latest five. Without those times, the finish time goes by the average so far. When the count starts over, KILN shows the round and gives no finish time. A script can also [report its own progress](#report-progress-from-a-script).

To end a job on a local GPU:

1. Select the row of the GPU.
2. Click **Stop job** and check the process in the dialog.
3. Click **Confirm**.

KILN sends the stop signal to that process and to everything it started. Results that the job already wrote stay. KILN shows **Stop job** only when the record names the process.

## Find the processes on a local GPU

**Local rig** shows the leading compute process on each NVIDIA GPU. Select a linked process to open its run. **Runs → Local GPU processes** lists all processes reported by `nvidia-smi`, including unregistered work, with their PID and GPU memory. KILN checks the process and its parents against running records. It can link a GPU worker to the script that started it even when they have different PIDs.

For a Basalt pack sweep, register `eval_v1_packs.log` as the log and the scorecard folder as the output directory. KILN reads the latest arm and conversation count from the log and checks completed arms against `scorecard_v1.partial.json` and the final `scorecard_v1.json`. The table shows overall KLD, top-1 agreement, and paired-depth KLD. Remaining time is an estimate from fully timed arms. It can change as the model configuration and conversation lengths change.

## Set up the `kiln` command

The command is `runs.py` in the KILN folder. It needs Python 3.10 or newer and no packages.

1. Open a terminal in the KILN folder.
2. Link the command into a folder on your `PATH`:

```bash
ln -s "$PWD/runs.py" ~/.local/bin/kiln
```

3. Check that it works:

```bash
kiln list
```

The command and the server must use the same state folder. Both read `KILN_STATE_DIR` and default to `~/.local/state/kiln`.

## Record a script

Put `kiln run --` in front of the command:

```bash
kiln run -- python3 my_script.py
```

You still see the output, and KILN keeps a copy as the run's log. `kiln run` ends with the exit code of your command.

Options go before the `--`. This run also gets the cost of its RunPod pod:

```bash
kiln run --kind train --name my-adapter --pod <pod-id> -- ./train.sh
```

A live run that names a pod counts as work, so idle shutdown leaves that pod alone. You don't need `--pod` when your script asks KILN for the pod through `POST /api/runpod/request`. KILN then ties the pod to the run by itself.

A run on a Colab VM needs no option when its command names the VM. Idle shutdown then leaves the VM alone until the run writes nothing for an hour. [Configure automatic idle shutdown](colab-compute.md#configure-automatic-idle-shutdown) explains how KILN knows the VM.

A script can start more runs, such as the workers of an exam. The row of each one names the job that it is part of. **Runs** counts a job and the runs that it started as one run in progress.

`kiln run --help` lists every option.

## Report progress from a script

`kiln run` gives your script its run ID in `KILN_RUN_ID`:

```bash
kiln set "$KILN_RUN_ID" --done 3 --of 20 --note "scoring bug 3"
```

You can also leave the count to the log. Start the run with `--done 0 --of 20` and let your script print a count such as `[3/20]`. KILN shows the count from the log until your script reports one of its own.

When your script has to wait before it can start, begin the note with `Queued:`. **Runs** then shows the run as **Queued** and leaves it out of the runs in progress:

```bash
kiln set "$KILN_RUN_ID" --note "Queued: starts when the sweep ends"
```

Set any other note when the work starts. The run then shows **Running**, and its time counts from that moment. A queued run holds its pod or its Colab VM like any other live run.

For a run recorded with `--kind train`, print one line like this after each update you want to plot on **04 Train**.

```json
{"step": 40, "total_steps": 800, "loss": 2.4858, "lr": 0.0000795, "sec": 68.6}
```

Only `step` and `loss` are required. Use the completed step number, even if you log only every 20 steps. KILN also reads single-quoted Python dictionaries with numeric values. With a step target and at least two timed samples, KILN estimates the time to that step from the elapsed training seconds in `sec`. The estimate excludes any work after the last step. Before the first sample, Train opens the event log.

A script can also keep its own record, without `kiln run`:

```bash
id=$(kiln start --name nightly-check)
kiln set "$id" --done 1 --of 2
kiln end "$id" --exit 0
```

If a script dies before it reports, **Runs** shows **Ended without a report**.

## Record an exam

An exam is a list of tasks that several models take. `bench/swe26/run.sh` records itself when the `kiln` command is installed. Follow these steps for an exam of your own.

1. Let your script write one line of JSON per finished task to a results file. Only `task` and `passed` are required:

```json
{"task": "bug-1", "passed": true, "run": "s1", "model": "my-model", "secs": 312, "turns": 41, "tools": 55, "out_tokens": 18200}
```

2. Run it through `kiln`. When one results file holds several runs, `--name` and `--model` must match `run` and `model` in its lines:

```bash
kiln run --exam my-exam --name s1 --model my-model --results results.jsonl -- ./my_exam.sh
```

3. Open **05 Compare** and select your exam from the **Exam** menu.

To record an exam that already finished, give KILN its results file:

```bash
kiln add --exam my-exam --results results.jsonl
```

## Read a comparison

Two runs of one model rarely solve the same bugs, so a small gap can be chance. **05 Compare** takes that into account. The page title says whether the candidate differs from the baseline, and the line under it says how sure that is.

- Runs with one model label count as repeats, unless their recorded settings differ. So do labels with a rerun number, such as `my-model-r1` and `my-model-r2`. Repeats share a row that shows their average.
- KILN measures how often a repeat changes a result on this exam. From that rate it works out how often chance alone gives a gap this big.
- Below 1 time in 20, KILN calls the gap a difference. Otherwise it says **No clear difference**.
- When no model has run the exam twice, KILN says that it can't tell.

The grid has one row for each model and one cell for each task.

| Cell | Meaning |
| --- | --- |
| Green | The model solved the task. |
| Dark | The model missed the task. |
| Hollow amber | The model ran out of time. |
| Several parts | Repeats, one part for each run. When the parts get too narrow, the green part is the share of runs that solved the task. |
| A dot | The model didn't run the task. |

The first line of the grid shows the share of all tries that solved each task. A task that few models solve is hard, so missing it says little about one model. Use **Time** and **Tokens** to shade the cells by what each task took.

- Click a row to make it the candidate. Click the baseline, or **Swap**, to change the two roles. To pick another baseline or one run of several, click the model name in the pane.
- The pane next to the grid lists the tasks that the candidate lost and gained. Each has a link to its trace when one was saved. Misses show hidden test counts when the checker reported them.
- **All run stats** in the pane shows turns, tokens, speed, and settings. **How KILN judges a gap** shows the rate behind the verdict.
- Runs that stopped early are hidden. The line under the grid says how many there are, and **Show all** lists them.
- **Copy results** copies an image with the scores of every row in the grid.

An exam with one run shows the tasks that the run missed. Add a run of another model to compare.

## Delete a record

Each run has its own folder, `runs/<id>`, in the state folder. Delete that folder to remove the run from KILN. Your results files stay where they are. [Reference](reference.md#run-records) lists every field of a record.
