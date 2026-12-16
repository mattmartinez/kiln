# KILN design guide

**Signal Industrial / Process Control**

KILN has two independent jobs: get useful Colab compute and run a five-stage training pipeline. The first screen must answer **What's running? What is billing? What can I do next?** Make the process tangible through real measurements.

Apply this guide to [the local console](index.html), [the public demo](docs/index.html), charts, dialogs, screenshots and copy. Use it for new work and the components you touch. Do not copy legacy rounded cards or restyle unrelated screens.

## Keep compute independent of training

- Lead with the current operation, progress and next action. Keep spend, compute balance and any blocking condition visible near the decision. A status line like `Training · Step 42 of 95` beats `Training dashboard`.
- Keep **Request GPU** in the header on every stage when no GPU is assigned. Show the request in progress or the allocated GPU and its controls in that same spot. Never bury provisioning in advanced settings or require a finished run to be dismissed. Label previous runs as history, not current activity.
- Open standalone compute when idle. Default to hardware only. Show compatible serving models on request, never a training prerequisite. Keep wait, setup, serving and training distinct. A request is not a training run.
- Keep **Model SKUs** visible in Colab compute even when the selected device has no models. The full catalog is independent of the hardware picker. Selecting a SKU prepares a session; only confirmation may start it.
- Align memory and CU/hr by device. Label estimates, distinguish model verification from capacity and never claim stock without a live reading. Keep full model and variant names readable outside the picker. Show the selected configuration, billing start and shutdown policy before confirmation.
- Highlight the latest changed result, not every polling tick. Explain whether stopping cancels retries, ends a job or actually releases a VM. Prefer releasing one named VM to an account-wide action.
- Keep the five stages in order: find bugs, record teacher traces, pack the dataset, train, then patch and evaluate. Give each a number, verb, state and useful count. Distinguish the stage being inspected from the one actually running.
- Give the active workspace most of the screen. Align telemetry in a single strip above its chart or log. Use shared edges and thin dividers, not a separate floating card for every number.
- Show progress against a real total. If the total is unknown, show completed work or elapsed time instead of an invented percentage. Distinguish idle, waiting, running, complete, stale and failed in words.
- Put the explanation next to the reading. Start with plain English, then offer exact units, parameters, worker logs, loss masks and traces on demand. Preserve selection and scroll position during live updates.
- Keep stop and recovery controls easy to find. Confirm billable actions before starting them; name the resource and cost or rate when known. Never imply that a replay is a live, billable run.

## Status first, story second

Use the Azimuth console layout on desktop: a narrow left command rail, a compact title and telemetry strip, a central comparison workspace, a right-hand inspector with the primary action at the top, and a thin status footer. On narrow screens, collapse the comparison behind the selected hardware, keep the five stages horizontal and keep GPU access in the header. Never hide a running job when opening a past result.

| State | Answer without scrolling or opening a panel |
| --- | --- |
| Idle | What is ready, what blocks the next step, whether any VM is still billing, and where to request a GPU. Keep teacher spend separate from the Colab balance. |
| Requesting | Which tier, attempt and elapsed time, the last response and retry delay, whether billing has begun, and how to stop retries. Never imply that stopping retries releases an assigned VM. |
| Recording | Name the teacher and worker count in the headline. Pair each task with its own model, activity, last update and cost. Distinguish a requested model from a worker-reported ID and a historical label. Never infer the teacher from Colab serving or the student. |
| Training | Student model, step and epoch, loss, elapsed time, billing rate and measured spend when available. Keep **Manage GPU** and **Stop training** distinct. |

Use a real lesson **below** the controls as KILN’s visual signature: one three-frame strip showing **Failing test → Teacher patch → Passing test**. Use one short test name and the meaningful changed lines, not a wall of terminal output. Label failure and success in words as well as red and green. Stack in the same order on narrow screens. If the evidence is missing, omit the strip rather than invent output.

For sharing, use an explicitly reviewed, bundled public lesson only. A useful headline: **“The teacher fixed the bug. KILN turned the fix into LoRA training data.”** Link to that public replay. Leave out buttons, local traces, paths, session IDs, spend and account details. Label the student separately as **Training run**. The teacher passing a test is not evidence the student can solve it; only show a student result with a matching evaluation.

Test one change at a time against the last usable layout. Ask someone to identify every running job, tell whether a VM is costing money and locate the GPU control from Compare. If they have to open settings, scroll through history or remember a number from another view, the design has regressed.

## Signal Industrial visual rules

KILN and Azimuth share a warm, flat instrument panel. KILN emphasizes the active process; Azimuth emphasizes the evidence behind a result.

| Role | Treatment |
| --- | --- |
| Canvas, surface, overlay | Warm obsidian `#080706`, carbon `#0f0c09`, raised surface `#130f0b` |
| Text | Warm ivory `#f3ede4`, secondary `#a99b8c` |
| Focus and action | Signal orange `#ff6b1a` for selection, active stage and primary action. Use dark ink on orange. |
| State | Green `#3fb950` for verified or healthy, amber `#e3b341` for attention, red `#f85149` for failure or destructive actions. Pair with text or a distinct glyph. |
| Geometry | Square corners, 1px warm hairlines, aligned columns, compact spacing in 4px increments. Separate regions with tone, not shadows. |
| Type | Local monospace stack, tabular numerals, right-aligned measurements. Short uppercase section labels; sentence case for actions and explanations. |

Use the existing CSS variables in both HTML files. These are target values, not a reason to introduce a second palette or load remote fonts. Reserve motion for meaningful state changes and respect reduced motion. No gradients, glass, glow, decorative gauges, pill clusters or marketing banners.

## Before shipping a visual change

- Check the affected surface in both the console and demo at desktop and narrow widths. Keep stage order, units and actions legible; contain wide logs and tables within their own scroll areas.
- Check the relevant waiting, running, failure and completion states without starting a paid job. Missing readings must not look like zero. A failure should say what stopped and what to do next.
- Navigate changed controls by keyboard. Keep focus visible, return it after closing a dialog and make every status understandable without color.
