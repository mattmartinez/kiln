/* KILN Interactive Browser Demo Engine (zero backend · zero billing) */
(function () {
  const D = window.KILN_DEMO;
  if (!D) return;

  const deepClone = (x) => JSON.parse(JSON.stringify(x));
  let DEMO_STATE = deepClone(D.state);
  let ACTIVE_LOG = {
    g4_train: [],
    colab_vm: D.waterfall_log.slice(),
    collect_batch: [
      "=== Batch 4 · Kimi K3.1 Pro (max) · 6 parallel air-gapped sandboxes ===",
      "PASS  train_python_mypy_22190 (2/2) · 30 turns · 21.6K out tok · $0.54",
      "PASS  train_go_caddy_8343 (2/2) · 24 turns · 18.9K out tok · $0.41",
      "PASS  train_java_jackson_core_1797 (2/2) · 27 turns · 23.1K out tok · $0.49",
      "PASS  train_rust_rustfmt_7192 (2/2) · 22 turns · 16.4K out tok · $0.38",
      "=== Batch 4 complete: 46 verified 2/2 polyglot lessons · 0 eval leaks ==="
    ],
    harvest: [
      "=== Scanning Nov-Dec 2026 OSS PRs (Java · Python · Go · Rust) ===",
      "VERIFY train_python_mypy_22190: parent=1/2 (fails test) -> gold=2/2 (passes) ✓",
      "VERIFY train_go_prometheus_20489: parent=1/2 -> gold=2/2 ✓",
      "VERIFY train_java_jackson_databind_6427: parent=1/2 -> gold=2/2 ✓",
      "VERIFY train_rust_tokio_8593: parent=1/2 -> gold=2/2 ✓",
      "=== Pool ready: 166 offline-verified bugs (7 swe26 eval PRs hard-excluded) ==="
    ],
    collect_proxy: [
      "[proxy] 127.0.0.1:41280 air-gapped OpenAI proxy · 969 x HTTP 200 · 0 retries · 0 leaks"
    ]
  };

  let timer = null;
  let replayKind = null; // 'qwen4' | 'inkling' | 'waterfall'

  function stopReplay() {
    if (timer) { clearInterval(timer); timer = null; }
    replayKind = null;
    updateDemoBar();
  }

  function applyTrainLine(line, isInkling) {
    ACTIVE_LOG.g4_train.push(line);
    if (ACTIVE_LOG.g4_train.length > 120) ACTIVE_LOG.g4_train.shift();
    const tr = DEMO_STATE.train;
    tr.last_line = line;
    const mm = line.match(/MICRO\s+ep=(\S+)\s+micro=(\S+)\s+step=(\d+)\/(\d+)\s+lesson=(\S+)\s+lang=(\S+)\s+tokens=(\d+)\s+tok_s=(\d+)\s+vram=([0-9.]+)\/([0-9.]+)GB\s+util=(\d+)\s+temp=(\d+)\s+loss=([0-9.]+)/);
    if (mm) {
      tr.current_micro = mm[2];
      tr.current_step = +mm[3];
      tr.total_steps = +mm[4];
      tr.current_lesson = mm[5];
      tr.current_lang = mm[6];
      tr.tok_s = +mm[8];
      tr.vram_peak_gb = Math.max(tr.vram_peak_gb || 0, +mm[9]);
      tr.vram_total_gb = +mm[10];
      tr.gpu_util = +mm[11];
      tr.gpu_temp = +mm[12];
      tr.last_loss = +mm[13];
    }
    const lm = line.match(/ep=(\d+)\/(\d+)\s+step=\s*(\d+)\/(\d+)\s+loss=([0-9.]+)\s+gnorm=([0-9.]+)\s+lr=([0-9.eE+-]+)\s+vram_peak=([0-9.]+)GB(?:\s+tok_s=(\d+))?\s+elapsed=(\d+)s(?:\s+eta=(\d+)s)?/);
    if (lm) {
      const pt = {
        epoch: +lm[1], total_epochs: +lm[2], step: +lm[3], total_steps: +lm[4],
        loss: +lm[5], gnorm: +lm[6], lr: +lm[7], vram_gb: +lm[8],
        tok_s: lm[9] ? +lm[9] : tr.tok_s, elapsed_s: +lm[10], eta_s: lm[11] ? +lm[11] : 0
      };
      if (!tr.points.some(p => p.step === pt.step)) tr.points.push(pt);
      tr.vram_peak_gb = Math.max(tr.vram_peak_gb || 0, pt.vram_gb);
      tr.current_step = pt.step;
      tr.total_steps = pt.total_steps;
      tr.tok_s = pt.tok_s || tr.tok_s;
      tr.eta_s = pt.eta_s;
      tr.last_loss = pt.loss;
    }
    if (line.includes("DONE training") || line.includes("G4 FOUNDRY JOB COMPLETE")) {
      tr.status = "completed";
      tr.eta_s = 0;
      DEMO_STATE.colab.active_gpu_work = false;
      DEMO_STATE.managed.g4_train = { running: false };
    }
  }

  function startTrainReplay(which, preloadSteps) {
    stopReplay();
    const isInk = which === "inkling";
    replayKind = which;
    const srcLines = isInk ? D.inkling_log : D.qwen4_log;
    ACTIVE_LOG.g4_train = [];
    DEMO_STATE.colab.assignments = ["G4 (STANDARD) · gpu-g4-s-demo-01"];
    DEMO_STATE.colab.active_gpu_work = true;
    DEMO_STATE.colab.rate_per_hour = 11.2;
    DEMO_STATE.managed = { g4_train: { running: true }, colab_vm: { running: false } };
    DEMO_STATE.train = {
      status: "running",
      base_model: isInk ? "thinkingmachines/Inkling-2-Mini" : "Qwen/Qwen4-35B-A3B",
      endpoint: "gpu-g4-s-demo-01",
      dataset: "~/kiln-data/swe26-train/sft_kimi_polyglot.jsonl",
      started_at: Date.now() / 1000 - 120,
      log_file: "~/.local/state/kiln/logs/g4-train.log",
      points: [],
      vram_peak_gb: isInk ? 48.6 : 70.1,
      vram_total_gb: 95.0,
      ram_ple_gb: isInk ? 0.0 : 41.0,
      tok_s: 0, gpu_util: 98, gpu_temp: 46,
      current_lesson: null, current_lang: null, current_micro: null,
      current_step: 0, total_steps: isInk ? 81 : 95,
      eta_s: isInk ? 3350 : 2876, last_loss: null,
      last_line: "Loading base model on simulated G4...",
      output_adapter: isInk
        ? "~/.local/state/kiln/adapters/inkling2-kimi31-demo/adapter_bf16.safetensors"
        : "~/.local/state/kiln/adapters/qwen4-kimi31-demo/adapter_bf16.safetensors"
    };
    if (typeof window.TRAIN_CFG !== "undefined") {
      window.TRAIN_CFG.base = DEMO_STATE.train.base_model;
      window.TRAIN_CFG.seq = isInk ? 4096 : 16384;
      window.TRAIN_CFG.ep = isInk ? 1 : 2;
      window.TRAIN_CFG.ga = isInk ? 8 : 4;
    }
    if (typeof window.STEP !== "undefined") window.STEP = "train";
    if (typeof window.STEP4_LOG !== "undefined") window.STEP4_LOG = "g4_train";

    let idx = 0;
    const targetStep = preloadSteps || 0;
    while (idx < srcLines.length && (DEMO_STATE.train.current_step || 0) < targetStep) {
      applyTrainLine(srcLines[idx++], isInk);
    }
    triggerRefresh();
    updateDemoBar();

    timer = setInterval(() => {
      if (idx >= srcLines.length) {
        DEMO_STATE.train.status = "completed";
        DEMO_STATE.colab.active_gpu_work = false;
        DEMO_STATE.managed.g4_train = { running: false };
        stopReplay();
        triggerRefresh();
        return;
      }
      applyTrainLine(srcLines[idx++], isInk);
      DEMO_STATE.colab.uptime_s = (DEMO_STATE.colab.uptime_s || 0) + 12;
      triggerRefresh();
    }, 520);
  }

  function startWaterfallReplay() {
    stopReplay();
    replayKind = "waterfall";
    ACTIVE_LOG.colab_vm = [];
    DEMO_STATE.colab.assignments = [];
    DEMO_STATE.colab.active_gpu_work = false;
    DEMO_STATE.managed = { g4_train: { running: false }, colab_vm: { running: true } };
    if (typeof window.STEP !== "undefined") window.STEP = "train";
    if (typeof window.STEP4_LOG !== "undefined") window.STEP4_LOG = "colab_vm";
    let idx = 0;
    triggerRefresh();
    updateDemoBar();
    timer = setInterval(() => {
      if (idx >= D.waterfall_log.length) {
        DEMO_STATE.colab.assignments = ["G4 (STANDARD) · gpu-g4-s-demo-01"];
        DEMO_STATE.managed.colab_vm = { running: false };
        stopReplay();
        triggerRefresh();
        return;
      }
      const ln = D.waterfall_log[idx++];
      ACTIVE_LOG.colab_vm.push(ln);
      if (ln.startsWith("REQ_OK ")) {
        DEMO_STATE.colab.assignments = ["G4 (STANDARD) · gpu-g4-s-demo-01"];
      }
      triggerRefresh();
    }, 650);
  }

  function showCompletedSnapshot() {
    stopReplay();
    DEMO_STATE = deepClone(D.state);
    ACTIVE_LOG.g4_train = D.qwen4_log.slice(-80);
    ACTIVE_LOG.colab_vm = D.waterfall_log.slice();
    DEMO_STATE.managed = { g4_train: { running: false }, colab_vm: { running: false } };
    if (typeof window.STEP4_LOG !== "undefined") window.STEP4_LOG = "g4_train";
    triggerRefresh();
    updateDemoBar();
  }

  function triggerRefresh() {
    if (typeof window.fetchState === "function") window.fetchState(false);
    if (typeof window.loadStep4Log === "function") window.loadStep4Log();
    if (typeof window.loadRawLogs === "function") window.loadRawLogs();
  }

  function updateDemoBar() {
    const map = {
      "demo-btn-qwen": replayKind === "qwen4",
      "demo-btn-ink": replayKind === "inkling",
      "demo-btn-wf": replayKind === "waterfall",
      "demo-btn-done": replayKind === null
    };
    Object.entries(map).forEach(([id, on]) => {
      const el = document.getElementById(id);
      if (el) el.style.borderColor = on ? "#ff8c42" : "rgba(255,255,255,0.16)";
      if (el) el.style.background = on ? "rgba(255,140,66,0.2)" : "rgba(255,255,255,0.06)";
    });
  }

  window.KILN_DEMO_CTRL = {
    playQwen4: () => startTrainReplay("qwen4", 0),
    playInkling: () => startTrainReplay("inkling", 0),
    playWaterfall: () => startWaterfallReplay(),
    showDone: () => showCompletedSnapshot()
  };

  // Stub EventSource so SSE never errors on static hosting
  window.EventSource = function () {
    return { onmessage: null, onerror: null, close: function () {} };
  };

  // Intercept /api/* requests cleanly in browser
  const realFetch = window.fetch.bind(window);
  const jsonResp = (obj) => Promise.resolve(new Response(JSON.stringify(obj), {
    status: 200, headers: { "Content-Type": "application/json" }
  }));

  window.fetch = function (input, init) {
    const url = typeof input === "string" ? input : (input && input.url) || "";
    if (!url.startsWith("/api/")) return realFetch(input, init);

    if (url.startsWith("/api/state")) {
      DEMO_STATE.ts = Date.now() / 1000;
      return jsonResp(DEMO_STATE);
    }
    if (url.startsWith("/api/logs")) {
      const qs = new URLSearchParams(url.split("?")[1] || "");
      const src = qs.get("source") || "g4_train";
      const lines = ACTIVE_LOG[src] || [];
      return jsonResp({
        source: src,
        path: `logs/${src.replace("_", "-")}.log (demo)`,
        events: lines.map((text, i) => ({
          idx: i,
          kind: /error|traceback|oom/i.test(text) ? "err" : "info",
          text
        }))
      });
    }
    if (url.startsWith("/api/trace/")) {
      const tid = decodeURIComponent(url.slice("/api/trace/".length)).replace(/#w\d+$/, "");
      let rec = D.traces[tid];
      if (!rec) {
        const meta = D.lesson_meta[tid] || {};
        const lang = meta.lang || (tid.includes("java") ? "java" : tid.includes("go") ? "go" : tid.includes("rust") ? "rust" : "python");
        const fallback = Object.values(D.traces).find(t => t.lang === lang) || Object.values(D.traces)[0];
        rec = deepClone(fallback);
        rec.id = tid;
        rec.messages.unshift({
          role: "system",
          content: `[Interactive Demo] Showing a representative verified 2/2 ${lang.toUpperCase()} Kimi K3.1 Pro trace from this 46-lesson corpus (${fallback.id}). Run KILN locally to browse all 46 full traces.`
        });
      }
      return jsonResp({ source: "demo_sft_jsonl", record: rec });
    }
    if (url.startsWith("/api/train/start")) {
      const body = init && init.body ? JSON.parse(init.body) : {};
      const isInk = String(body.base_model || "").toLowerCase().includes("inkling");
      startTrainReplay(isInk ? "inkling" : "qwen4", 0);
      return jsonResp({ ok: true, message: `Demo: streaming real ${isInk ? "Inkling-2-Mini" : "Qwen4-35B-A3B"} G4 run (zero billing)` });
    }
    if (url.startsWith("/api/train/stop")) {
      stopReplay();
      DEMO_STATE.train.status = "idle";
      DEMO_STATE.colab.active_gpu_work = false;
      DEMO_STATE.managed.g4_train = { running: false };
      return jsonResp({ ok: true, message: "Demo training playback paused" });
    }
    if (url.startsWith("/api/colab/request/stop")) {
      stopReplay();
      DEMO_STATE.managed.colab_vm = { running: false };
      return jsonResp({ ok: true, message: "Demo GPU waterfall stopped" });
    }
    if (url.startsWith("/api/colab/request")) {
      startWaterfallReplay();
      return jsonResp({ ok: true, message: "Demo: replaying real 15-round G4 → H100 → A100 waterfall" });
    }
    if (url.startsWith("/api/colab/terminate")) {
      stopReplay();
      DEMO_STATE.colab.assignments = [];
      DEMO_STATE.colab.active_gpu_work = false;
      DEMO_STATE.colab.rate_per_hour = 0;
      return jsonResp({ ok: true, message: "Demo: simulated Colab VM terminated (0 active VMs)" });
    }
    if (url.startsWith("/api/colab/watchdog")) {
      const body = init && init.body ? JSON.parse(init.body) : {};
      DEMO_STATE.colab.idle_timeout_min = body.idle_timeout_min || 10;
      DEMO_STATE.colab.watchdog_enabled = body.watchdog_enabled !== false;
      return jsonResp({ ok: true, message: `Demo: idle auto-stop set to ${DEMO_STATE.colab.idle_timeout_min} min` });
    }
    return jsonResp({ ok: true, message: "Simulated in KILN Interactive Demo (no local files or billing touched)" });
  };

  // Start immediately on Step 4 streaming real Qwen4 training from Step 14 -> 95 so the page feels alive!
  window.addEventListener("DOMContentLoaded", () => {
    setTimeout(() => startTrainReplay("qwen4", 14), 120);
  });
})();
