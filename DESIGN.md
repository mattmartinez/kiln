# KILN design guide

KILN follows a warm, flat industrial process-control style shared with Azimuth. It handles two independent jobs. You can rent and manage GPU compute on RunPod Pods or Google Colab, and you can run an optional five-stage LoRA training pipeline.

The first screen must tell an operator whether to intervene. Show what is running, what is billing, and what you can do next without scrolling or opening a dialog. Ground every status in live measurements instead of generic summaries.

Apply this guide to `index.html`, `docs/index.html`, charts, dialogs, screenshots, and user-facing copy. Use it for new work and any component you touch. Do not copy legacy rounded cards or restyle unrelated views.

## Keep compute independent of training

Apply these rules to keep standalone compute usable without a dataset or training run:

- Lead with the current operation, real progress, and the next action. Place billing rate, balance, runway, and blocking errors next to the decision. A title like `Training: Step 49 of 125` beats a hardware name.
- Keep **Request GPU** or **Manage GPU** in the top header on every stage. Never hide provisioning inside a settings accordion or require dismissing a finished run first. Label finished runs as history.
- Keep **00 GPU compute** provider-neutral with compact tabs for RunPod and Google Colab. State explicitly when a provider is not billing. Never mix dollar and compute-unit currencies in one header state or metric cell.
- Show balance runway when a GPU is billing, alongside active training ETA when available. Report honest idle-shutdown states (`Paused`, countdown, armed minutes, or `Off`).
- Scope **Colab model SKUs** to the Google Colab tab in **00 GPU compute**, and keep it visible there even when the selected Colab device has zero compatible models. Never imply that ColabLLM SKUs run on RunPod.
- Align memory and estimated hourly rates by device. Label estimates clearly, separate model verification from live stock, and never claim availability without a live probe. Show the configuration, billing start, auto-stop failsafe, and shutdown policy before confirmation.
- Put the active pod or VM card at the top of the inspector during a live job. Keep **Stop training** and **Terminate pod** or **Release VM** distinct, naming the target step loss and hourly rate before confirmation. Collapse account balance, API key, and idle-limit editors into one-line rows with an **Edit** button while a job runs.
- Mask pod IDs and direct SSH host and port values until the operator clicks **Reveal**, while keeping one-click **Copy SSH** available. Display auto-stop times in local time rather than raw UTC jargon.
- Keep full training logs and loss curves on **04 Train**. During active training steps on **00 GPU compute**, show workload progress, peak VRAM, one newest-event line, and an **Open 04 Train** action, keeping full logs expanded on **00 GPU compute** for provisioning, weight loading, and ColabLLM serving.
- Keep the five pipeline stages in fixed order: Find bugs, Record, Pack, Train, and Compare. Give each stage a number, verb, state, and meaningful count. Distinguish the stage you are viewing from the stage currently running.
- Give the active workspace most of the screen. Place telemetry in one horizontal strip above its chart or log. Use shared edges and 1px dividers rather than separate floating cards for every metric.
- Show progress against a real denominator. When the total is unknown, show completed counts or elapsed time instead of an invented percentage. State idle, waiting, running, complete, stale, and failed conditions in words.
- Place plain-English explanations beside every control and metric, then offer exact parameters, raw logs, loss masks, and traces on demand. Keep forms, scroll positions, reveal toggles, and active focus stable across live polls.
- Keep stop and recovery buttons visible. Confirm every billable or destructive action before launch. Name the target resource and known rate. Never imply that a public replay is live or billable.

## One decision per workspace

Apply these rules to every stage:

- Open each workspace with one decision panel that says in a sentence whether work can continue and what would change that. Put the supporting calculation one click away. Hide the panel when there is nothing to decide.
- Show a positive assurance such as **On track** only when every limit that applies is known and fresh. A known shortfall warrants a warning even when another limit is unknown. When a reading is stale, keep the last values, label them stale, and remove the assurance.
- Use the provider's total rate for account runway and the rate of the matched pod or VM for the cost to finish. Name what the estimate leaves out.
- Count a training step once its update lands. Report the step being collected and its microbatch separately. Use the same count on **00 GPU compute**, **04 Train**, the rail, and the progress bar.
- Show the hourly rate once in the header. Repeat it only on the resource itself and in a confirmation.
- Keep at most one filled orange action in a workspace. A healthy live run can have none.
- Keep explanations next to their evidence behind a specific label. Never make an operator pick a skill level.
- Let an operator follow one packed lesson across the training stages (`01`–`04`) with its identity intact.

## Status first, story second

On desktop screens, use the Azimuth console layout. Put a narrow command rail on the left, grouped as Workspace, Training, and Benchmarks, and a header that carries one billing state per provider. Put the primary workspace in the center and an inspector on the right with the main action at the top. Anchor a fixed status footer across the bottom. On narrow screens, collapse hardware comparisons behind the selected device, lay out the five stages horizontally, and keep GPU controls in the header. Never hide a running job while inspecting past results.

| State | Must answer without scrolling or opening a panel |
| --- | --- |
| Idle | What is ready, what blocks the next step, whether RunPod or Colab is billing, and where to request a GPU. Keep teacher API spend, RunPod dollars, and Colab compute units separate. |
| Requesting | Provider, active tier, round and attempt count, elapsed time, latest response and retry delay, whether billing has started, and how to stop retries without implying that a GPU was released. |
| Recording | Active teacher model and worker count in the heading. Show each task with its own model ID, current phase, last update, and spend. Distinguish a requested model from a worker-reported ID and a saved history label. Never infer the teacher from Colab serving or the student model. |
| Training | Student model, step and epoch, loss, elapsed or remaining time, peak VRAM, billing rate, and runway when available. Keep **Manage GPU**, **Stop training**, and **Terminate pod** distinct. |

Place a real lesson below the controls as a three-frame strip with the failing test, the teacher patch, and the passing test. Show one short test name and the changed lines rather than a wall of terminal output. Label failure and success in words as well as red and green. Stack frames in the same order on narrow screens, and omit the strip when evidence is missing.

For shared social cards (`docs/preview.png` at `1200x630` and Step 5 **Copy results**), use only reviewed public data from the demo dataset. Leave out buttons, local file paths, pod IDs, SSH hosts, session IDs, account balances, and private spend. For documentation walkthrough screenshots in `README.md`, capture only the zero-billing public replay in `docs/index.html` with masked IDs and synthetic demo values, never live account balances or real endpoints. Label student results separately from teacher runs, because a teacher fix does not prove student performance without a held-out evaluation.

Verify every layout change against the previous working screen. A reader should identify every active job and see whether RunPod or Colab is billing at a glance. They should also reach GPU controls from **05 Compare** without opening settings, scrolling through history, or memorizing numbers from another view.

## Visual tokens and geometry

KILN and Azimuth share a warm dark instrument palette. KILN emphasizes active execution, while Azimuth emphasizes benchmark evidence.

| Role | Token treatment |
| --- | --- |
| Canvas, panel, raised card | Warm obsidian `#080706`, carbon `#0f0c09`, raised card `#17130f` |
| Text | Warm ivory `#f3ede4` for primary text and `#b9ac9e` for secondary text |
| Focus and primary action | Reserve signal orange `#ff6b1a` for the one primary action, active rail indicator, progress fill, and loss median, with `#080706` text on orange fills |
| Status | Green `#63ce8a` for verified or healthy, amber `#eac068` for warnings, red `#ff8679` for errors or destructive actions, always paired with text or a distinct symbol |
| Geometry | Square corners, 1px warm hairlines, aligned columns, and spacing on a 4px grid. Separate regions with tone rather than shadows |
| Typography | Local monospace stack, tabular numerals, right-aligned numbers, uppercase section eyebrows, and sentence case for labels and explanations |

Use the existing CSS variables in `index.html`. Do not introduce a second palette or load remote fonts. Reserve motion for meaningful state transitions and respect `prefers-reduced-motion`. Avoid gradients, glass effects, glow, decorative gauges, badge clusters, excessive orange chrome, and marketing banners.

## Pre-ship checklist

Run these checks before shipping any UI or copy change:

- Inspect every changed view in both `index.html` and `docs/index.html` at desktop and narrow mobile widths. Confirm that stage order, units, and buttons remain legible without awkward wrapping and that wide tables and logs scroll inside their own containers.
- Check waiting, running, failure, and completion states without starting a paid job. Missing values must display as unknown or `—`, never as zero. Error states must name what stopped and what to do next.
- Navigate changed controls by keyboard. Confirm visible focus rings, focus restoration when closing dialogs, and full clarity without relying on color.
