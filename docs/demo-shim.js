// A replay is an in-memory data source. It never contacts a local control endpoint.
window.replay = (() => {
  const data = window.KILN_DEMO;
  const state = structuredClone(data.state);
  const runpodGpus = [
    {id:'NVIDIA RTX PRO 6000 Blackwell Server Edition',short:'RTX PRO 6000 Blackwell Server',memory:96,min_ram:96,secure_usd:2.69,community_usd:1.69,train:true},
    {id:'NVIDIA RTX PRO 6000 Blackwell Workstation Edition',short:'RTX PRO 6000 Blackwell Workstation',memory:96,min_ram:96,secure_usd:2.79,community_usd:1.89,train:true},
    {id:'NVIDIA A100-SXM4-80GB',short:'A100 SXM4 80GB',memory:80,min_ram:96,secure_usd:2.19,community_usd:1.39,train:true},
    {id:'NVIDIA H100 80GB HBM3',short:'H100 80GB HBM3',memory:80,min_ram:96,secure_usd:2.99,community_usd:2.39,train:true},
    {id:'NVIDIA H100 NVL',short:'H100 NVL',memory:94,min_ram:96,secure_usd:3.19,community_usd:2.59,train:true}
  ];
  state.runpod = {
    configured:true, key_source:'demo', balance_usd:24.50, billing_mode:'PREPAID',
    rate_per_hour_usd:0, pods:[], gpus:runpodGpus,
    default_image:'runpod/pytorch:3.1.0-cu1281-torch2121-ubuntu2404',
    ssh_key_ready:true, idle_timeout_min:10, watchdog_enabled:true,
    active_gpu_work:false, uptime_s:0, idle_s:0, idle_remaining_s:null, error:null
  };
  const logs = {
    harvest: state.harvest.tasks.map(t => `Verified ${t.id} · ${t.title}`),
    collect_batch: state.collect.recent_results.map(r => `${r.passed ? 'PASS' : 'SKIP'} ${r.task} · ${r.turns} turns`),
    collect_proxy: [`${state.collect.proxy.ok_200} successful calls · ${state.collect.proxy.retries} retries`],
    colab_vm: data.waterfall_log, g4_train: [], runpod_vm: [], runpod_train: []
  };
  const sampleStrip = data.filmstrips?.train_go_caddy_8255
    ? {...data.filmstrips.train_go_caddy_8255, sample: true}
    : null;
  state.train.lesson_filmstrip = sampleStrip;
  let timer, workerTimer;
  const api = {state, logs, traces: data.traces, start, workers, action, paused: false};

  function stripFor(lesson) {
    const clean = (lesson || '').replace(/#w\d+$/, '').split('__', 1)[0];
    const hit = data.filmstrips?.[clean];
    return hit ? {...hit, sample: false} : null;
  }

  function trainLine(line) {
    const isRp = state.train.provider === 'runpod';
    (isRp ? logs.runpod_train : logs.g4_train).push(line);
    const t = state.train;
    t.last_line = line;
    const micro = line.match(/^MICRO\s+ep=(\d+)\/(\d+)\s+micro=(\S+)\s+step=(\d+)\/(\d+)\s+lesson=(\S+)\s+lang=(\S+)\s+tokens=\d+\s+tok_s=(\d+)\s+vram=([\d.]+)\/([\d.]+)GB\s+util=(\d+)\s+temp=(\d+)\s+loss=([\d.]+)/);
    if (micro) {
      const [,ep,epTot,part,step,total,lesson,lang,speed,mem,capacity,util,temp,loss] = micro;
      Object.assign(t, {current_epoch:+ep, total_epochs:+epTot, current_micro:part, current_step:+step, total_steps:+total,
        current_lesson:lesson, current_lang:lang, tok_s:+speed, vram_peak_gb:Math.max(t.vram_peak_gb, +mem),
        vram_total_gb:isRp ? 96 : +capacity, gpu_util:+util, gpu_temp:+temp, last_loss:+loss,
        phase:'Training LoRA (SFT)', phase_detail:`Step ${step}/${total}`,
        progress_pct: Math.min(99, Math.round(100 * (+step) / Math.max(1, +total))),
        lesson_filmstrip: stripFor(lesson)});
    }
    const match = line.match(/ep=(\d+)\/(\d+)\s+step=\s*(\d+)\/(\d+)\s+loss=([\d.]+)\s+gnorm=([\d.]+)\s+lr=([\d.eE+-]+)\s+vram_peak=([\d.]+)GB(?:\s+tok_s=(\d+))?\s+elapsed=(\d+)s(?:\s+eta=(\d+)s)?/);
    if (!match) return;
    const [,epoch,epochs,step,total,loss,grad,lr,vram,speed,elapsed,eta] = match;
    const p = {epoch:+epoch,total_epochs:+epochs,step:+step,total_steps:+total,loss:+loss,gnorm:+grad,lr:+lr,
      vram_gb:+vram,tok_s:speed ? +speed : t.tok_s,elapsed_s:+elapsed,eta_s:eta ? +eta : null};
    if (t.points.at(-1)?.step !== p.step) t.points.push(p);
    Object.assign(t, {current_epoch:p.epoch, total_epochs:p.total_epochs, current_step:p.step, total_steps:p.total_steps,
      last_loss:p.loss, eta_s:p.eta_s, tok_s:p.tok_s, vram_peak_gb:Math.max(t.vram_peak_gb,p.vram_gb),
      phase:'Training LoRA (SFT)', phase_detail:`Step ${p.step}/${p.total_steps}`,
      progress_pct: Math.min(99, Math.round(100 * p.step / Math.max(1, p.total_steps)))});
  }

  function stop() {
    clearInterval(timer);
    state.managed = {};
    state.colab.active_gpu_work = false;
    state.runpod.active_gpu_work = false;
    if (state.train.status === 'running') state.train.status = 'stopped';
  }

  function start(kind, preload = 0) {
    stop();
    api.kind = kind;
    api.paused = false;
    const gpu = kind === 'waterfall';
    const ink = kind === 'inkling';
    const rp = kind === 'runpod';
    state.colab = {...data.state.colab, idle_remaining_s:null};
    state.runpod.pods = [];
    state.runpod.rate_per_hour_usd = 0;
    state.runpod.active_gpu_work = false;
    if (kind === 'done') {
      state.colab.assignments = [];
      state.colab.sessions = [];
      state.colab.rate_per_hour = 0;
      state.train = structuredClone(data.state.train);
      state.train.lesson_filmstrip = sampleStrip;
      logs.g4_train = data.qwen4_log;
      logs.colab_vm = data.waterfall_log;
      return;
    }
    const lines = data[(rp ? 'qwen4' : kind) + '_log'];
    state.managed[gpu ? 'colab_vm' : rp ? 'runpod_train' : 'g4_train'] = {running:true};
    state.train = {status:gpu ? 'idle' : 'running', provider:rp ? 'runpod' : 'colab',
      log_source:rp ? 'runpod_train' : 'g4_train', pod_id:rp ? 'demo9k2r4m8q' : null,
      cost_per_hour_usd:rp ? 2.69 : null, phase:gpu ? null : 'Training LoRA (SFT)',
      points:[], current_epoch:1, total_epochs:ink ? 1 : 2, current_step:0, total_steps:gpu ? 0 : ink ? 81 : 95,
      base_model:ink ? 'thinkingmachines/Inkling-2-Mini' : 'Qwen/Qwen4-35B-A3B', vram_peak_gb:0,
      vram_total_gb:rp ? 96 : 95, lesson_filmstrip: gpu ? sampleStrip : null};
    logs.g4_train = [];
    logs.runpod_train = [];
    state.colab.active_gpu_work = !gpu && !rp;
    state.colab.uptime_s = 0;
    if (rp) {
      state.colab.assignments = [];
      state.colab.sessions = [];
      state.colab.rate_per_hour = 0;
      state.runpod.pods = [{
        id:'demo9k2r4m8q', name:'kiln-rtx-pro-6000', status:'RUNNING', cloud:'SECURE', cost_per_hour:2.69,
        datacenter:'US-NC-1', gpu_id:'NVIDIA RTX PRO 6000 Blackwell Server Edition',
        gpu_short:'RTX PRO 6000 Blackwell Server', gpu_count:1, gpu_vram_gb:96,
        ram_gb:188, vcpu_count:16, image:state.runpod.default_image, disk_gb:50,
        volume_gb:140, stop_at:new Date(Date.now()+2.5*3600*1000).toISOString(),
        ssh_direct:{host:'203.0.113.10',port:22022,username:'root',command:'ssh root@203.0.113.10 -p 22022'},
        runtime:{uptime_s:3900,cpu_util:14,mem_util:42,gpu_util:98,gpu_mem_util:38}, trainable:true
      }];
      state.runpod.rate_per_hour_usd = 2.69;
      state.runpod.active_gpu_work = true;
    }
    if (gpu) {
      logs.colab_vm = [lines[0]];
      state.colab.assignments = [];
      state.colab.sessions = [];
      state.colab.rate_per_hour = 0;
    }
    let index = gpu ? 1 : 0;
    while (index < lines.length && state.train.current_step < preload) trainLine(lines[index++]);
    // If preloaded onto the first micro of an epoch boundary, consume one more micro so epoch/lesson align cleanly.
    if (preload > 0 && index < lines.length && lines[index].startsWith('MICRO ')) trainLine(lines[index++]);
    timer = setInterval(() => {
      if (api.paused) return;
      const line = lines[index++];
      if (gpu) {
        logs.colab_vm.push(line);
        if (line.startsWith('REQ_OK ')) {
          state.colab.assignments = data.state.colab.assignments;
          state.colab.sessions = data.state.colab.sessions || [];
          state.colab.rate_per_hour = data.state.colab.rate_per_hour;
        }
      } else {
        trainLine(line);
        if (rp && state.runpod.pods[0]?.runtime) {
          state.runpod.pods[0].runtime.uptime_s = 1200 + (state.train.points.at(-1)?.elapsed_s || 0);
        } else {
          state.colab.uptime_s = state.train.points.at(-1)?.elapsed_s || 0;
        }
      }
      if (index === lines.length) {
        if (!gpu) Object.assign(state.train,{status:'completed',eta_s:0,progress_pct:100});
        stop();
      }
      api.onchange();
    }, gpu ? 800 : 950);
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
      case 'train/start': start(body.backend === 'runpod' ? 'runpod' : body.base_model.includes('Inkling') ? 'inkling' : 'qwen4'); break;
      case 'colab/request': start('waterfall'); break;
      case 'train/stop': case 'colab/request/stop': stop(); break;
      case 'colab/terminate': stop(); state.colab.assignments = []; state.colab.sessions = []; state.colab.rate_per_hour = 0; break;
      case 'colab/watchdog': Object.assign(state.colab,body); break;
      case 'runpod/watchdog': Object.assign(state.runpod,body); break;
      case 'runpod/request': {
        const g = runpodGpus.find(x => x.id === body.gpu_id) || runpodGpus[0];
        const cloud = body.cloud || 'SECURE';
        const cost = cloud === 'COMMUNITY' ? g.community_usd : g.secure_usd;
        state.runpod.pods = [{
          id:'demo-pod-01', name:'kiln-demo-pod', status:'RUNNING', cloud, cost_per_hour:cost,
          datacenter:'US-NC-1', gpu_id:g.id, gpu_short:g.short, gpu_count:1, gpu_vram_gb:g.memory,
          ram_gb:188, vcpu_count:16, image:state.runpod.default_image, disk_gb:body.disk_gb||50,
          volume_gb:body.volume_gb||140, stop_at:new Date(Date.now()+4*3600*1000).toISOString(),
          ssh_direct:{host:'203.0.113.10',port:22022,username:'root',command:'ssh root@203.0.113.10 -p 22022'},
          runtime:{uptime_s:42,cpu_util:4,mem_util:18,gpu_util:0,gpu_mem_util:2}, trainable:true
        }];
        state.runpod.rate_per_hour_usd = cost;
        logs.runpod_vm = [
          `PROVISIONED pod_id=demo-pod-01 | gpu=${g.id} | cloud=${cloud} | cost=${cost} | dc=US-NC-1`,
          'SSH_READY!', 'RUNPOD_READY pod_id=demo-pod-01 ssh=ssh root@203.0.113.10 -p 22022'
        ];
        return 'Replay: simulated RunPod pod ready · No billing';
      }
      case 'runpod/terminate':
        state.runpod.pods = body.pod_id ? state.runpod.pods.filter(p => p.id !== body.pod_id) : [];
        state.runpod.rate_per_hour_usd = state.runpod.pods.reduce((s,p) => s + (p.cost_per_hour||0), 0);
        return 'Replay: simulated RunPod pod terminated · No billing';
      case 'collect/start': workers(); break;
      case 'collect/stop': clearInterval(workerTimer); state.collect.active = false; state.collect.active_workers = []; break;
      case 'harvest/start': return 'Replay: showing the recorded bug pool. No scan was launched.';
      case 'export/run': return 'Replay: showing the recorded dataset. No files were changed.';
    }
    return 'Replay updated · No billing';
  }
  return api;
})();
