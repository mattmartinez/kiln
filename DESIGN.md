# KILN design guide

KILN follows a warm, flat industrial process-control style shared with Azimuth. It handles two independent jobs. You can rent and manage Google Colab compute, and you can run an optional five-stage LoRA training pipeline.

The first screen must show what is running, what is billing, and what you can do next without scrolling or opening a dialog. Ground every status in live measurements instead of generic summaries.

Apply this guide to `index.html`, `docs/index.html`, charts, dialogs, screenshots, and user-facing copy. Use it for new work and any component you touch. Do not copy legacy rounded cards or restyle unrelated views.

## Keep compute independent of training

Apply these rules to keep standalone compute usable without a dataset or training run:

- Lead with the current operation, real progress, and the next action. Place spend, compute unit balance, and blocking errors next to the decision. A title like `Training: Step 42 of 95` beats `Training dashboard`.
- Keep **Request GPU** in the top header on every stage when no VM is assigned. Show active requests, allocated VMs, and management controls in that same spot. Never hide provisioning inside a settings accordion or require dismissing a finished run first. Label finished runs as history.
- Open standalone compute when KILN is idle. Default to hardware only. Show compatible serving models on request, never as a training prerequisite. Keep waiting, setup, serving, and training states distinct.
- Keep **Model SKUs** visible in **00 Colab compute** even when the selected device has zero compatible models. The catalog is independent of the hardware picker. Selecting a SKU fills in settings, and only explicit confirmation may start a request.
- Align memory and estimated compute units per hour by device. Label estimates clearly, separate model verification from live stock, and never claim availability without a live probe. Keep full model names legible outside dropdown controls. Show the configuration, billing start, and shutdown policy before confirmation.
- Highlight the newest changed event rather than every polling tick. State whether a stop button cancels retries, stops a local controller, or releases a Colab VM. Prefer releasing one named VM over an account-wide termination.
- Keep the five pipeline stages in fixed order: Find bugs, Record, Pack, Train, and Compare. Give each stage a number, verb, state, and meaningful count. Distinguish the stage you are viewing from the stage currently running.
- Give the active workspace most of the screen. Place telemetry in one horizontal strip above its chart or log. Use shared edges and 1px dividers rather than separate floating cards for every metric.
- Show progress against a real denominator. When the total is unknown, show completed counts or elapsed time instead of an invented percentage. State idle, waiting, running, complete, stale, and failed conditions in words.
- Place plain-English explanations beside every control and metric, then offer exact parameters, raw logs, loss masks, and traces on demand. Keep forms, scroll positions, and active focus stable across live polls.
- Keep stop and recovery buttons visible. Confirm every billable or destructive action before launch. Name the target resource and known rate. Never imply that a public replay is live or billable.

## Status first, story second

On desktop screens, use the Azimuth console layout. Put a narrow command rail on the left and a header with telemetry across the top. Put the primary workspace in the center and an inspector on the right with the main action at the top. Anchor a fixed status footer across the bottom. On narrow screens, collapse hardware comparisons behind the selected device, lay out the five stages horizontally, and keep GPU controls in the header. Never hide a running job while inspecting past results.

| State | Must answer without scrolling or opening a panel |
| --- | --- |
| Idle | What is ready, what blocks the next step, whether any VM is billing, and where to request a GPU. Keep teacher API spend separate from the Colab balance. |
| Requesting | Active tier, round and attempt count, elapsed time, latest response and retry delay, whether billing has started, and how to stop retries without implying that a VM was released. |
| Recording | Active teacher model and worker count in the heading. Show each task with its own model ID, current phase, last update, and spend. Distinguish a requested model from a worker-reported ID and a saved history label. Never infer the teacher from Colab serving or the student model. |
| Training | Student model, step and epoch, loss, elapsed time, billing rate, and measured spend when available. Keep **Manage GPU** and **Stop training** distinct. |

Place a real lesson below the controls as a three-frame strip with the failing test, the teacher patch, and the passing test. Show one short test name and the changed lines rather than a wall of terminal output. Label failure and success in words as well as red and green. Stack frames in the same order on narrow screens, and omit the strip when evidence is missing.

For shared images, use only a reviewed public lesson from the demo dataset. Leave out buttons, local file paths, session IDs, account balances, and private spend. Label student results separately from teacher runs, because a teacher fix does not prove student performance without a held-out evaluation.

Verify every layout change against the previous working screen. A reader should identify every active job and see whether a VM is billing at a glance. They should also reach GPU controls from **05 Compare** without opening settings, scrolling through history, or memorizing numbers from another view.

## Visual tokens and geometry

KILN and Azimuth share a warm dark instrument palette. KILN emphasizes active execution, while Azimuth emphasizes benchmark evidence.

| Role | Token treatment |
| --- | --- |
| Canvas, panel, raised card | Warm obsidian `#080706`, carbon `#0f0c09`, raised card `#17130f` |
| Text | Warm ivory `#f3ede4` for primary text and `#b9ac9e` for secondary text |
| Focus and primary action | Signal orange `#ff6b1a` for selection, active navigation, and primary actions, with `#080706` text on orange fills |
| Status | Green `#63ce8a` for verified or healthy, amber `#eac068` for warnings, red `#ff8679` for errors or destructive actions, always paired with text or a distinct symbol |
| Geometry | Square corners, 1px warm hairlines, aligned columns, and spacing on a 4px grid. Separate regions with tone rather than shadows |
| Typography | Local monospace stack, tabular numerals, right-aligned numbers, uppercase section eyebrows, and sentence case for labels and explanations |

Use the existing CSS variables in `index.html`. Do not introduce a second palette or load remote fonts. Reserve motion for meaningful state transitions and respect `prefers-reduced-motion`. Avoid gradients, glass effects, glow, decorative gauges, badge clusters, and marketing banners.

## Pre-ship checklist

Run these checks before shipping any UI or copy change:

- Inspect every changed view in both `index.html` and `docs/index.html` at desktop and narrow mobile widths. Confirm that stage order, units, and buttons remain legible and that wide tables and logs scroll inside their own containers.
- Check waiting, running, failure, and completion states without starting a paid job. Missing values must display as unknown or `—`, never as zero. Error states must name what stopped and what to do next.
- Navigate changed controls by keyboard. Confirm visible focus rings, focus restoration when closing dialogs, and full clarity without relying on color.
