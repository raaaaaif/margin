/**
 * MARGIN V4 — Aleph Hardware, JAX FP32/INT8 Neural Estimator & Elodin Foundry UI Module
 * Lazy-loaded when the user opens the "Aleph & ML" tab. 100% offline, zero external URLs.
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v != null) el.setAttribute(k, String(v));
  }
  return el;
}

function esc(s) {
  return String(s)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

const TRACE_COLORS = {
  pd_latest_500: '#1D8B68',
  pd_fifo_500: '#C84B35',
  neural_fp32_latest: '#0F6D8C',
  neural_fp32_fifo: '#D96B27',
  neural_int8_latest: '#2EA37E',
  neural_int8_drift_fifo: '#A9324A',
  neural_int8_recal_latest: '#3F7EC4',
  foundry_repaired_fifo: '#5F4AD1',
};

const GROUPS = {
  all: null,
  quant: new Set(['pd_latest_500', 'neural_fp32_latest', 'neural_fp32_fifo', 'neural_int8_latest']),
  drift: new Set(['neural_int8_latest', 'neural_int8_drift_fifo', 'neural_int8_recal_latest']),
  foundry: new Set(['pd_latest_500', 'pd_fifo_500', 'foundry_repaired_fifo']),
};

function renderSpearmanBars(container, items) {
  if (!container || !items) return;
  container.innerHTML = items
    .map((it) => {
      const rho = Number(it.spearman_rho || 0);
      const pct = Math.min(100, Math.abs(rho) * 100);
      const cls = rho >= 0 ? 'is-pos' : 'is-neg';
      return `
        <div class="spearman-row">
          <code class="mono-small">${esc(it.param)}</code>
          <div class="spearman-track"><div class="spearman-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="mono-small" style="text-align:right">r = ${rho >= 0 ? '+' : ''}${rho.toFixed(2)}</span>
        </div>`;
    })
    .join('');
}

const SHORT_LABELS = {
  pd_latest_500: 'PD · Latest (+116.5 mm)',
  pd_fifo_500: 'PD · FIFO (−93.2 mm)',
  neural_fp32_latest: 'FP32 Net · Latest (+128.1 mm)',
  neural_fp32_fifo: 'FP32 Net · FIFO (−97.5 mm)',
  neural_int8_latest: 'INT8 Net · Latest (+127.8 mm)',
  neural_int8_drift_fifo: 'INT8 Silent Drift + FIFO (−24.3 mm)',
  neural_int8_recal_latest: 'INT8 ReFIT Recal + Latest (+129.9 mm)',
  foundry_repaired_fifo: 'Foundry Age-Comp FIFO (+208.1 mm)',
};

function renderAlephTraceChart(host, legendEl, scenarios, activeGroup) {
  if (!host) return;
  host.innerHTML = '';
  const allow = GROUPS[activeGroup] || null;
  const visible = scenarios.filter((s) => !allow || allow.has(s.scenario_id));

  if (legendEl) {
    legendEl.innerHTML = visible
      .map((s) => {
        const col = TRACE_COLORS[s.scenario_id] || '#333';
        const dash = s.scenario_id === 'neural_int8_latest' ? 'border-bottom:2px dashed ' + col + ';background:transparent;height:0;width:12px;' : 'background:' + col + ';';
        return `<span class="aleph-leg-item"><i class="swatch" style="${dash}"></i>${esc(SHORT_LABELS[s.scenario_id] || s.label)}</span>`;
      })
      .join('');
  }

  const W = 940;
  const H = 260;
  const m = { t: 26, r: 24, b: 32, l: 68 };
  const pw = W - m.l - m.r;
  const ph = H - m.t - m.b;

  const tMin = 2.5;
  const tMax = 6.5;
  let yMin = -0.15;
  let yMax = 0.62;
  for (const s of visible) {
    for (const c of s.trace_event.clearance_m) {
      if (c < yMin) yMin = Math.floor((c - 0.03) * 20) / 20;
    }
  }

  const sx = (t) => m.l + ((t - tMin) / (tMax - tMin)) * pw;
  const sy = (c) => m.t + ((yMax - c) / (yMax - yMin)) * ph;

  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart-svg', role: 'img', 'aria-label': 'Native Elodin clearance traces across neural and Foundry scenarios' });

  // Pause band (3.70 -> 4.20 s)
  svg.appendChild(svgEl('rect', {
    x: sx(3.7), y: m.t, width: sx(4.2) - sx(3.7), height: ph,
    fill: '#E7E2D8', opacity: '0.62',
  }));
  const pLbl = svgEl('text', {
    x: sx(3.95), y: m.t - 7, 'text-anchor': 'middle',
    'font-family': 'ui-monospace, SFMono-Regular, Menlo, monospace', 'font-size': 10.5, 'font-weight': 600, fill: '#6E777E',
  });
  pLbl.textContent = '500 ms Orin stall';
  svg.appendChild(pLbl);

  // Horizontal grid + zero-breach line
  for (const yv of [-0.1, 0.0, 0.2, 0.4, 0.57]) {
    if (yv < yMin || yv > yMax) continue;
    const py = sy(yv);
    const isZero = Math.abs(yv) < 1e-6;
    svg.appendChild(svgEl('line', {
      x1: m.l, x2: W - m.r, y1: py, y2: py,
      stroke: isZero ? '#C84B35' : '#DDD8CE',
      'stroke-width': isZero ? 1.5 : 1,
      'stroke-dasharray': isZero ? '5 3' : null,
    }));
    const lbl = svgEl('text', {
      x: m.l - 8, y: py + 3.5, 'text-anchor': 'end',
      'font-family': 'ui-monospace, SFMono-Regular, Menlo, monospace', 'font-size': 10.5, fill: isZero ? '#B64A32' : '#6A737A',
    });
    lbl.textContent = `${(yv * 1000).toFixed(0)} mm`;
    svg.appendChild(lbl);
  }

  for (const tv of [2.5, 3.0, 3.7, 4.2, 5.0, 5.5, 6.5]) {
    const px = sx(tv);
    svg.appendChild(svgEl('line', { x1: px, x2: px, y1: m.t, y2: m.t + ph, stroke: '#EAE6DD', 'stroke-width': 1 }));
    const lbl = svgEl('text', {
      x: px, y: H - 10, 'text-anchor': 'middle',
      'font-family': 'ui-monospace, SFMono-Regular, Menlo, monospace', 'font-size': 10.5, fill: '#6A737A',
    });
    lbl.textContent = `${tv.toFixed(1)}s`;
    svg.appendChild(lbl);
  }

  for (const s of visible) {
    const color = TRACE_COLORS[s.scenario_id] || '#333';
    const ts = s.trace_event.t_s;
    const cs = s.trace_event.clearance_m;
    const pts = ts.map((t, i) => `${sx(t).toFixed(1)},${sy(cs[i]).toFixed(1)}`).join(' ');
    const isHero = s.scenario_id === 'foundry_repaired_fifo' || s.scenario_id === 'pd_fifo_500';
    svg.appendChild(svgEl('polyline', {
      points: pts,
      fill: 'none',
      stroke: color,
      'stroke-width': isHero ? 2.6 : 1.85,
      'stroke-dasharray': s.scenario_id === 'neural_int8_latest' ? '5 3' : null,
      opacity: '0.94',
    }));

    // Min marker dot
    const mx = sx(s.clearance_min_t_s);
    const my = sy(s.clearance_m);
    svg.appendChild(svgEl('circle', { cx: mx, cy: my, r: isHero ? 4.2 : 3.2, fill: color, stroke: '#FAF9F5', 'stroke-width': 1.2 }));
  }

  // Direct inline callout labels for key headline trajectories (instant 1-second comprehension)
  const visIds = new Set(visible.map((s) => s.scenario_id));
  const addInlineTag = (x, y, text, fill, anchor = 'start') => {
    const t = svgEl('text', {
      x, y, 'text-anchor': anchor,
      'font-family': 'ui-monospace, SFMono-Regular, Menlo, monospace',
      'font-size': 10.5, 'font-weight': 700, fill,
      stroke: '#FAF9F5', 'stroke-width': 4, 'paint-order': 'stroke', 'stroke-linejoin': 'round',
    });
    t.textContent = text;
    svg.appendChild(t);
  };
  if (visIds.has('foundry_repaired_fifo')) {
    addInlineTag(sx(4.92), sy(0.43), 'Foundry FIFO Repair (+208 mm)', TRACE_COLORS.foundry_repaired_fifo, 'start');
  }
  if (visIds.has('neural_int8_latest')) {
    addInlineTag(sx(5.02), sy(0.285), 'FP32 / INT8 Latest (+128 mm)', TRACE_COLORS.neural_fp32_latest, 'start');
  } else if (visIds.has('pd_latest_500')) {
    addInlineTag(sx(5.02), sy(0.26), 'Latest-pending (+117 mm)', TRACE_COLORS.pd_latest_500, 'start');
  }
  if (visIds.has('neural_fp32_fifo') || visIds.has('pd_fifo_500')) {
    addInlineTag(sx(5.36), sy(-0.112), 'FIFO Breach (−93 to −97 mm)', TRACE_COLORS.pd_fifo_500, 'start');
  } else if (visIds.has('neural_int8_drift_fifo')) {
    addInlineTag(sx(5.32), sy(-0.045), 'Silent Drift Breach (−24 mm)', TRACE_COLORS.neural_int8_drift_fifo, 'start');
  }

  host.appendChild(svg);
}

function renderAdversarialScatter(host, adv) {
  if (!host || !adv) return;
  host.innerHTML = '';
  const pts = adv.scatter_points || [];
  const W = 480;
  const H = 228;
  const m = { t: 30, r: 18, b: 32, l: 56 };
  const pw = W - m.l - m.r;
  const ph = H - m.t - m.b;

  const sx = (on) => m.l + ((on - 2.65) / (4.25 - 2.65)) * pw;
  const sy = (dur) => m.t + ((580 - dur) / (580 - 140)) * ph;

  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart-svg', role: 'img', 'aria-label': 'Foundry adversarial evolutionary discovery scatter' });

  for (const dur of [200, 300, 400, 500]) {
    const py = sy(dur);
    svg.appendChild(svgEl('line', { x1: m.l, x2: W - m.r, y1: py, y2: py, stroke: '#E5E1D8', 'stroke-width': 1 }));
    const lbl = svgEl('text', {
      x: m.l - 7, y: py + 3.5, 'text-anchor': 'end',
      'font-family': 'ui-monospace, SFMono-Regular, Menlo, monospace', 'font-size': 10, fill: '#6A737A',
    });
    lbl.textContent = `${dur}ms`;
    svg.appendChild(lbl);
  }
  for (const on of [2.8, 3.2, 3.7, 4.1]) {
    const px = sx(on);
    svg.appendChild(svgEl('line', { x1: px, x2: px, y1: m.t, y2: m.t + ph, stroke: '#ECE8DF', 'stroke-width': 1 }));
    const lbl = svgEl('text', {
      x: px, y: H - 10, 'text-anchor': 'middle',
      'font-family': 'ui-monospace, SFMono-Regular, Menlo, monospace', 'font-size': 10, fill: '#6A737A',
    });
    lbl.textContent = `${on.toFixed(1)}s`;
    svg.appendChild(lbl);
  }

  // Reference fixed onset 3.70 s vertical rule
  svg.appendChild(svgEl('line', {
    x1: sx(3.7), x2: sx(3.7), y1: m.t, y2: m.t + ph,
    stroke: '#6E777E', 'stroke-dasharray': '3 3', 'stroke-width': 1.2,
  }));

  for (const p of pts) {
    const breached = p.feasible && p.fifo_clr_mm < 0;
    const fill = !p.feasible ? '#8D959B' : breached ? '#C84B35' : '#1D8B68';
    const r = Math.max(3.2, Math.min(7.5, 3.0 + Math.max(0, p.loss_mm) / 65));
    const c = svgEl('circle', {
      cx: sx(p.onset_s), cy: sy(p.dur_ms), r: r.toFixed(1),
      fill, opacity: p.feasible ? '0.82' : '0.35', stroke: '#FAF9F5', 'stroke-width': 0.9,
    });
    const title = svgEl('title');
    title.textContent = `Gen ${p.gen}: onset ${p.onset_s}s, ${p.dur_ms}ms, gust ${p.gust} m/s² -> Latest ${p.latest_clr_mm}mm vs FIFO ${p.fifo_clr_mm}mm (loss ${p.loss_mm}mm)`;
    c.appendChild(title);
    svg.appendChild(c);
  }

  // Highlight discovered worst-case point cleanly in dedicated top header band (zero dot overlap)
  const bp = adv.best_adversarial?.params;
  if (bp) {
    const bx = sx(bp.pause_onset_s);
    const by = sy(bp.pause_duration_ms);
    svg.appendChild(svgEl('circle', { cx: bx, cy: by, r: 9.5, fill: 'none', stroke: '#B64A32', 'stroke-width': 2 }));
    svg.appendChild(svgEl('line', {
      x1: bx, y1: by - 10, x2: bx, y2: 18,
      stroke: '#B64A32', 'stroke-width': 1, 'stroke-dasharray': '2 2', opacity: '0.75',
    }));
    const lbl = svgEl('text', {
      x: W - m.r, y: 14, 'text-anchor': 'end',
      'font-family': 'ui-monospace, SFMono-Regular, Menlo, monospace', 'font-size': 10, fill: '#B64A32', 'font-weight': 700,
    });
    lbl.textContent = `Peak collapse: ${adv.best_adversarial.native_clearance_loss_mm.toFixed(0)} mm loss @ 3.79s · 530ms`;
    svg.appendChild(lbl);
  }

  host.appendChild(svg);
}

export function renderAlephBenchUI(root, bench) {
  const loading = root.querySelector('#aleph-loading');
  const content = root.querySelector('#aleph-content');
  if (loading) loading.hidden = true;
  if (content) content.hidden = false;

  // 1. Aleph two-tier hardware cards
  const tiersEl = root.querySelector('#aleph-tiers');
  const tierClasses = { stm32h757: 'tier-stm', elodin_db: 'tier-bus', orin_nx: 'tier-orin' };
  if (tiersEl) {
    tiersEl.innerHTML = bench.architecture_mapping.tiers
      .map((t) => `
        <div class="aleph-tier-card ${tierClasses[t.id] || ''}">
          <div class="aleph-tier-top">
            <strong>${esc(t.name)}</strong>
            <span class="aleph-tier-rate">${t.rate_hz} Hz · ${t.slot_ms} ms</span>
          </div>
          <span class="aleph-tier-role">${esc(t.role)}</span>
          <span class="aleph-tier-detail">${esc(t.sensors)}</span>
          <span class="aleph-tier-detail"><em>${esc(t.timing_class)}</em></span>
        </div>`)
      .join('');
  }
  const citeEl = root.querySelector('#aleph-citation');
  if (citeEl) citeEl.textContent = bench.architecture_mapping.lineage_citation;

  // 2. JAX Neural Estimator KPIs
  const nm = bench.neural_model;
  const archEl = root.querySelector('#aleph-net-arch');
  if (archEl) archEl.textContent = `${nm.architecture} · ${nm.framework}`;
  const parEl = root.querySelector('#aleph-parity-badge');
  if (parEl) {
    parEl.textContent = `FP32 vs INT8 closed-loop RMS diff: ${nm.closed_loop_parity.fp32_vs_int8_rms_pos_diff_mm.toFixed(2)} mm (max ${nm.closed_loop_parity.fp32_vs_int8_max_pos_diff_mm.toFixed(2)} mm)`;
  }

  const kpiEl = root.querySelector('#aleph-neural-kpis');
  if (kpiEl) {
    const kpis = [
      { label: 'VAL R² (FP32 / INT8)', val: `${nm.val_r2_fp32.toFixed(4)}`, sub: `INT8 ${nm.val_r2_int8.toFixed(4)}` },
      { label: 'INT8 COMPRESSION', val: `${nm.weight_compression_ratio}×`, sub: `${nm.fp32_weight_bytes}→${nm.int8_weight_bytes} B` },
      { label: 'MEAN QUANT SQNR', val: `${nm.layer_sqnr_db.mean_db} dB`, sub: `Per-channel int8` },
      { label: 'ZERO-BIAS EQUIL.', val: `${nm.zero_equilibrium_bias_mps2.toFixed(3)}`, sub: `bias=False head` },
      { label: 'PARAMS / MACS', val: `${nm.param_count.toLocaleString()}`, sub: `${nm.receptive_field_ms} ms window` },
      { label: 'HEAD INF. (HOST)', val: `${nm.host_latency_us.fp32_p50} µs`, sub: `p99 ${nm.host_latency_us.fp32_p99} µs (measured)` },
    ];
    kpiEl.innerHTML = kpis
      .map((k) => `<div class="aleph-kpi"><span class="micro-label">${k.label}</span><strong>${k.val}</strong><span class="kpi-sub">${k.sub}</span></div>`)
      .join('');
  }

  // Interactive trace overlay + legend + filters
  const traceHost = root.querySelector('#chart-aleph-traces');
  const legendHost = root.querySelector('#aleph-trace-legend');
  let activeGroup = 'all';
  renderAlephTraceChart(traceHost, legendHost, bench.scenarios, activeGroup);
  root.querySelectorAll('#aleph-trace-filters [data-aleph-group]').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeGroup = btn.dataset.alephGroup;
      root.querySelectorAll('#aleph-trace-filters [data-aleph-group]').forEach((b) => b.classList.toggle('is-active', b === btn));
      renderAlephTraceChart(traceHost, legendHost, bench.scenarios, activeGroup);
    });
  });

  // 8-scenario native table
  const tbody = root.querySelector('#aleph-scenarios-tbody');
  if (tbody) {
    tbody.innerHTML = bench.scenarios
      .map((s) => {
        const swatch = TRACE_COLORS[s.scenario_id] || '#444';
        const clrCls = s.clearance_mm < 0 ? 'clr-cand' : 'clr-ref';
        const vCls = s.overall === 'PASS' ? 'clr-ref' : 'clr-cand';
        return `
          <tr>
            <th scope="row"><i class="swatch" style="background:${swatch}"></i>${esc(s.label)}</th>
            <td class="mono-small">${esc(s.policy.toUpperCase())} · ${(s.service_us / 1000).toFixed(0)}ms</td>
            <td class="mono ${clrCls}"><strong>${s.clearance_mm >= 0 ? '+' : ''}${s.clearance_mm.toFixed(2)} mm</strong></td>
            <td class="mono">${s.dsnr.drain_window_dsnr.toFixed(2)}</td>
            <td class="mono">${s.dsnr.drain_phase_reversal_pct.toFixed(1)}%</td>
            <td class="mono">${s.peak_queue_depth}</td>
            <td class="mono ${vCls}"><strong>${s.overall}</strong></td>
          </tr>`;
      })
      .join('');
  }

  // 3A. Foundry Auto-Ontology ECS DAG
  const ont = bench.foundry.ontology_audit;
  const alephSystems = ont.targets?.aleph_world?.systems || [];
  const dagEl = root.querySelector('#foundry-ecs-dag');
  if (dagEl) {
    dagEl.innerHTML = alephSystems
      .map((sys) => {
        const isEnv = sys.name.includes('env');
        return `
          <div class="ecs-node ${isEnv ? 'is-env' : ''}">
            <code>${esc(sys.name)}</code>
            <span class="ecs-io">[${esc(sys.reads.join(', '))}] &rarr; [${esc(sys.writes.join(', '))}]</span>
          </div>`;
      })
      .join('');
  }
  const ontV = root.querySelector('#foundry-ontology-verdict');
  if (ontV) {
    ontV.innerHTML = `
      <strong>${ont.strict_estimate_only_verified ? 'VERIFIED · strict_estimate_only = TRUE' : 'AUDIT WARNING'} · ${ont.truth_leak_count} truth leaks · ${ont.unspawned_components_count} unspawned components</strong>
      <span class="mono-small">${esc(ont.targets.aleph_world.structural_audits.sensor_isolation.detail)}</span>
      <span class="mono-small">Audit SHA-256: ${esc(ont.audit_sha256.slice(0, 24))}&hellip;</span>`;
  }

  // 3B. Foundry Controller Synthesizer
  const synth = bench.foundry.controller_synthesis;
  const nv = synth.native_verified;
  const synthEl = root.querySelector('#foundry-synth-compare');
  if (synthEl && nv) {
    synthEl.innerHTML = `
      <div class="synth-cell">
        <span class="micro-label">NAIVE FIFO (500 MS)</span>
        <strong class="clr-cand">&minus;93.2 mm</strong>
        <span class="mono-small">FAIL · 73% phase rev</span>
      </div>
      <div class="synth-cell">
        <span class="micro-label">FOUNDRY REPAIRED FIFO</span>
        <strong class="clr-ref">+${nv.d0500_fifo_clearance_mm.toFixed(1)} mm</strong>
        <span class="mono-small">${nv.d0500_fifo_overall} · +${nv.d0500_fifo_improvement_mm.toFixed(1)} mm gain</span>
      </div>
      <div class="synth-cell">
        <span class="micro-label">NOMINAL (0 MS CHECK)</span>
        <strong class="clr-ref">+${nv.d0000_nominal_clearance_mm.toFixed(1)} mm</strong>
        <span class="mono-small">${nv.d0000_nominal_overall} · zero regression</span>
      </div>`;
  }
  renderSpearmanBars(root.querySelector('#foundry-synth-spearman'), synth.spearman_sensitivity);

  // 3C. Foundry Adversarial Discovery Scatter & Spearman
  const adv = bench.foundry.adversarial_discovery;
  const advSub = root.querySelector('#foundry-adv-sub');
  if (advSub && adv.best_adversarial) {
    const ba = adv.best_adversarial;
    advSub.textContent = `Global peak collapse found at onset ${ba.params.pause_onset_s} s, ${ba.params.pause_duration_ms} ms stall, ${ba.params.gust_peak_mps2} m/s² gust: Latest +${ba.native_latest_clearance_mm} mm PASS vs FIFO ${ba.native_fifo_clearance_mm} mm FAIL (${ba.native_clearance_loss_mm} mm loss).`;
  }
  renderAdversarialScatter(root.querySelector('#chart-foundry-adv'), adv);
  renderSpearmanBars(root.querySelector('#foundry-adv-spearman'), adv.spearman_sensitivity);

  // 3D. Foundry Independent Verifier Ledger
  const verEl = root.querySelector('#foundry-verifier-cards');
  if (verEl) {
    verEl.innerHTML = (bench.foundry.verifier_reports || [])
      .map((rep) => `
        <div class="verifier-card">
          <div class="verifier-head">
            <strong>${esc(rep.label)}</strong>
            <span class="mono-small clr-ref"><strong>${rep.checks_passed}/${rep.checks_total} PASS</strong></span>
          </div>
          <div class="verifier-checks">
            ${rep.checks.map((c) => `<span class="v-chip">${esc(c.name)} ✓</span>`).join('')}
          </div>
          <div class="mono-small">Evidence SHA-256: ${esc(rep.evidence_hash.slice(0, 28))}&hellip;</div>
        </div>`)
      .join('');
  }
}
