// A replay is an in-memory data source. It never contacts a local control endpoint.
window.replay = (() => {
  const data = window.KILN_DEMO;
  const state = structuredClone(data.state);
  const logs = {
    harvest: state.harvest.tasks.map(t => `Verified ${t.id} · ${t.title}`),
    collect_batch: state.collect.recent_results.map(r => `${r.passed ? 'PASS' : 'SKIP'} ${r.task} · ${r.turns} turns`),
    collect_proxy: [`${state.collect.proxy.ok_200} successful calls · ${state.collect.proxy.retries} retries`],
    colab_vm: data.waterfall_log, g4_train: []
  };
  let timer, workerTimer;
  const api = {state, logs, traces: data.traces, start, workers, action, paused: false};

  function trainLine(line) {
    logs.g4_train.push(line);
    const t = state.train;
    t.last_line = line;
    const micro = line.match(/^MICRO .*?micro=(\S+) step=(\d+)\/(\d+) lesson=(\S+) lang=(\S+) tokens=\d+ tok_s=(\d+) vram=([\d.]+)\/([\d.]+)GB util=(\d+) temp=(\d+) loss=([\d.]+)/);
    if (micro) {
      const [,part,step,total,lesson,lang,speed,mem,capacity,util,temp,loss] = micro;
      Object.assign(t, {current_micro:part, current_step:+step, total_steps:+total, current_lesson:lesson,
        current_lang:lang, tok_s:+speed, vram_peak_gb:Math.max(t.vram_peak_gb, +mem), vram_total_gb:+capacity,
        gpu_util:+util, gpu_temp:+temp, last_loss:+loss});
    }
    const match = line.match(/ep=(\d+)\/(\d+)\s+step=\s*(\d+)\/(\d+)\s+loss=([\d.]+)\s+gnorm=([\d.]+)\s+lr=([\d.eE+-]+)\s+vram_peak=([\d.]+)GB(?:\s+tok_s=(\d+))?\s+elapsed=(\d+)s(?:\s+eta=(\d+)s)?/);
    if (!match) return;
    const [,epoch,epochs,step,total,loss,grad,lr,vram,speed,elapsed,eta] = match;
    const p = {epoch:+epoch,total_epochs:+epochs,step:+step,total_steps:+total,loss:+loss,gnorm:+grad,lr:+lr,
      vram_gb:+vram,tok_s:speed ? +speed : t.tok_s,elapsed_s:+elapsed,eta_s:eta ? +eta : null};
    if (t.points.at(-1)?.step !== p.step) t.points.push(p);
    Object.assign(t, {current_step:p.step, total_steps:p.total_steps, last_loss:p.loss, eta_s:p.eta_s,
      tok_s:p.tok_s, vram_peak_gb:Math.max(t.vram_peak_gb,p.vram_gb)});
  }

  function stop() {
    clearInterval(timer);
    state.managed = {};
    state.colab.active_gpu_work = false;
    if (state.train.status === 'running') state.train.status = 'stopped';
  }

  function start(kind, preload = 0) {
    stop();
    api.kind = kind;
    api.paused = false;
    const gpu = kind === 'waterfall';
    const ink = kind === 'inkling';
    state.colab = {...data.state.colab, idle_remaining_s:null};
    if (kind === 'done') {
      state.train = structuredClone(data.state.train);
      logs.g4_train = data.qwen4_log;
      logs.colab_vm = data.waterfall_log;
      return;
    }
    const lines = data[kind + '_log'];
    state.managed[gpu ? 'colab_vm' : 'g4_train'] = {running:true};
    state.train = {status:gpu ? 'idle' : 'running', points:[], current_step:0, total_steps:gpu ? 0 : ink ? 81 : 95,
      base_model:ink ? 'thinkingmachines/Inkling-2-Mini' : 'Qwen/Qwen4-35B-A3B', vram_peak_gb:0};
    logs.g4_train = [];
    state.colab.active_gpu_work = !gpu;
    state.colab.uptime_s = 0;
    if (gpu) {
      logs.colab_vm = [lines[0]];
      state.colab.assignments = [];
      state.colab.rate_per_hour = 0;
    }
    let index = gpu ? 1 : 0;
    while (index < lines.length && state.train.current_step < preload) trainLine(lines[index++]);
    timer = setInterval(() => {
      if (api.paused) return;
      const line = lines[index++];
      if (gpu) {
        logs.colab_vm.push(line);
        if (line.startsWith('REQ_OK ')) {
          state.colab.assignments = data.state.colab.assignments;
          state.colab.rate_per_hour = data.state.colab.rate_per_hour;
        }
      } else {
        trainLine(line);
        state.colab.uptime_s = state.train.points.at(-1)?.elapsed_s || 0;
      }
      if (index === lines.length) {
        if (!gpu) Object.assign(state.train,{status:'completed',eta_s:0});
        stop();
      }
      api.onchange();
    }, gpu ? 650 : 520);
  }

  function workers() {
    clearInterval(workerTimer);
    const c = state.collect;
    const samples = Object.values(data.traces)
      .map(t => ({id:t.id, lang:t.lang, turns:t.messages.filter(m => m.role==='assistant' && m.reasoning_content)}))
      .filter(t => t.turns.length).slice(0,3);
    const length = Math.min(...samples.map(t => t.turns.length));
    // These bundled excerpts are from the Kimi K3.1 Pro max run, independent of the student replay.
    c.active_workers = samples.map(t => ({task:t.id, lang:t.lang, model:'kimi-k3.1-pro', effort:'max', phase:'Replay', turns:0, tools:0}));
    c.active = true;
    for (const w of c.active_workers) logs['worker:'+w.task] = [];
    function tick() {
      for (const [i,w] of c.active_workers.entries()) {
        const turn = samples[i].turns[w.turns++];
        w.last_think = turn.reasoning_content;
        const calls = turn.tool_calls || [];
        w.tools += calls.length;
        logs['worker:'+w.task].push(`Turn ${w.turns} · ${w.last_think}`, ...calls.map(t => `Tool · ${t.function.name}`));
      }
      if (c.active_workers[0].turns === length) {
        clearInterval(workerTimer);
        c.active = false;
        for (const w of c.active_workers) w.phase = 'Replay ended';
      }
      api.onchange();
    }
    workerTimer = setInterval(tick, 2500);
    tick();
  }

  function action(path, body) {
    switch (path) {
      case 'train/start': start(body.base_model.includes('Inkling') ? 'inkling' : 'qwen4'); break;
      case 'colab/request': start('waterfall'); break;
      case 'train/stop': case 'colab/request/stop': stop(); break;
      case 'colab/terminate': stop(); state.colab.assignments = []; state.colab.rate_per_hour = 0; break;
      case 'colab/watchdog': Object.assign(state.colab,body); break;
      case 'collect/start': workers(); break;
      case 'collect/stop': clearInterval(workerTimer); state.collect.active = false; state.collect.active_workers = []; break;
      case 'harvest/start': return 'Replay: showing the recorded bug pool. No scan was launched.';
      case 'export/run': return 'Replay: showing the recorded dataset. No files were changed.';
    }
    return 'Replay updated · No billing';
  }
  return api;
})();
