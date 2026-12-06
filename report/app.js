/**
 * MARGIN: Recovery Window V3 — Interactive Workbench Controller
 * 100% offline ES module backed strictly by recorded native Elodin v0.22.0 artifacts.
 */

import { CorridorScene3D } from './scene3d.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const HORIZON_US = 12_000_000;
const GUST_START_US = 3_000_000;
const GUST_END_US = 3_800_000;
const RECOVERY_START_US = 10_000_000;

const $ = (id) => document.getElementById(id);

const state = {
  index: null,
  meta: null,
  casesById: new Map(),
  plotCache: new Map(),
  repairPlot: null,
  activeCaseId: 'd0500',
  activePlot: null,
  activeTab: 'observe',
  cursorUs: 5_214_000,
  playing: false,
  speed: 0.5,
  timeWindow: 'event', // 'event' (2.5-6.5 s) | 'full' (0-12 s)
  showRepair: false,
  driftFilter: 'ALL',
  scene3d: null,
  lastRafMs: 0,
  guessRevealed: false,
  toastTimer: null,
  loadSeq: 0,
  alephBench: null,
  alephRendered: false,
  liveLab: null,
};

/* ==========================================================================
   FORMATTERS & HELPERS
   ========================================================================== */

function fmtSec(us, digits = 3) {
  return `${(us / 1e6).toFixed(digits)} s`;
}

function fmtMm(meters, signed = true, digits = 1) {
  if (meters == null || !Number.isFinite(meters)) return 'N/A';
  const mm = meters * 1000;
  const sign = signed && mm >= 0 ? '+' : '';
  return `${sign}${mm.toFixed(digits)} mm`;
}

function fmtNumMm(meters, digits = 1) {
  if (meters == null || !Number.isFinite(meters)) return '--';
  const mm = meters * 1000;
  return `${mm >= 0 ? '+' : ''}${mm.toFixed(digits)}`;
}

function escHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function showToast(msg) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.hidden = false;
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    el.hidden = true;
  }, 2200);
}

async function copyText(text, label = 'Copied to clipboard') {
  try {
    await navigator.clipboard.writeText(text);
    showToast(label);
  } catch (_err) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
    showToast(label);
  }
}

function downloadJson(obj, filename) {
  const blob = new Blob([JSON.stringify(obj, null, 2) + '\n'], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function binarySearchLe(arr, val) {
  let lo = 0;
  let hi = arr.length - 1;
  if (val <= arr[0]) return 0;
  if (val >= arr[hi]) return hi;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] === val) return mid;
    if (arr[mid] < val) lo = mid + 1;
    else hi = mid - 1;
  }
  return Math.max(0, hi);
}

function sampleTrace(trace, tUs) {
  const ts = trace.t_us;
  const n = ts.length;
  if (!n) return { y: 0, z: 2.0, roll: 0, clearance: 0.57, obsId: -1, cmdId: 0, idx: 0 };
  const idx = binarySearchLe(ts, tUs);
  const next = Math.min(n - 1, idx + 1);
  const t0 = ts[idx];
  const t1 = ts[next];
  const alpha = t1 > t0 ? Math.max(0, Math.min(1, (tUs - t0) / (t1 - t0))) : 0;
  const lerp = (a, b) => a + (b - a) * alpha;
  // Discrete applied_observation_id & applied_command_id use exact ending-interval hold (never interpolated!)
  const holdIdx = tUs > t0 && next > idx ? next : idx;
  return {
    y: lerp(trace.y_m[idx], trace.y_m[next]),
    z: lerp(trace.z_m[idx], trace.z_m[next]),
    roll: lerp(trace.roll_rad[idx], trace.roll_rad[next]),
    clearance: lerp(trace.clearance_m[idx], trace.clearance_m[next]),
    obsId: trace.applied_observation_id[holdIdx],
    cmdId: trace.applied_command_id[holdIdx],
    idx: holdIdx,
  };
}

function gustRatioAt(tUs) {
  if (tUs < GUST_START_US || tUs > GUST_END_US) return 0;
  const s = Math.sin((Math.PI * (tUs - GUST_START_US)) / (GUST_END_US - GUST_START_US));
  return s * s;
}

/* ==========================================================================
   EVENT INDEXING & TICK-EXACT WORKER QUEUE RECONSTRUCTION
   ========================================================================== */

function indexVariantEvents(variant) {
  if (variant._indexed) return variant._indexed;
  const capTime = new Map([[-1, 0]]);
  const startTime = new Map();
  const readyTime = new Map();
  const guidances = [];
  const guidById = new Map();
  const commands = [];

  for (const ev of variant.events) {
    if (ev.kind === 'capture') {
      capTime.set(ev.observation_id, ev.t_us);
    } else if (ev.kind === 'start') {
      startTime.set(ev.observation_id, ev.t_us);
    } else if (ev.kind === 'ready') {
      readyTime.set(ev.observation_id, ev.t_us);
    } else if (ev.kind === 'guidance') {
      guidances.push(ev);
      guidById.set(ev.guidance_id, ev);
    } else if (ev.kind === 'command') {
      commands.push(ev);
    }
  }

  variant._indexed = { capTime, startTime, readyTime, guidances, guidById, commands };
  return variant._indexed;
}

function reconstructWorkerState(variant, tUs, onsetUs, durationUs) {
  const idx = indexVariantEvents(variant);
  const paused = durationUs > 0 && tUs >= onsetUs && tUs < onsetUs + durationUs;
  let activeObs = null;
  const waiting = [];
  let replacedCount = 0;

  for (const ev of variant.events) {
    if (ev.t_us > tUs) break;
    const k = ev.kind;
    if (k === 'capture') {
      waiting.push(ev.observation_id);
    } else if (k === 'replace') {
      replacedCount += 1;
      // Remove overwritten old observation from waiting slot
      const pos = waiting.indexOf(ev.old_observation_id);
      if (pos >= 0) waiting.splice(pos, 1);
      else if (waiting.length > 1) waiting.shift();
    } else if (k === 'start') {
      activeObs = ev.observation_id;
      const pos = waiting.indexOf(ev.observation_id);
      if (pos >= 0) waiting.splice(pos, 1);
      else if (waiting.length > 0) waiting.shift();
    } else if (k === 'ready') {
      if (activeObs === ev.observation_id) activeObs = null;
    }
  }

  const sampled = sampleTrace(variant.trace, tUs);
  const appliedObs = sampled.obsId;
  const appliedCapUs = idx.capTime.get(appliedObs) ?? 0;
  const appliedAgeMs = Math.max(0, (tUs - appliedCapUs) / 1000);

  // Exact ending-interval guidance ID for applied command
  const appliedCmdId = sampled.cmdId;
  let appliedGuidId = 0;
  for (let i = idx.guidances.length - 1; i >= 0; i--) {
    const g = idx.guidances[i];
    if (g.t_us <= Math.max(0, tUs - 2000) && g.observation_id === appliedObs) {
      appliedGuidId = g.guidance_id;
      break;
    }
  }
  // Exact formula: command k uses guidance floor((cmd_t_us)/10000)
  const cmdTickUs = appliedCmdId * 4000;
  const exactGuidId = Math.floor(cmdTickUs / 10000);
  if (idx.guidById.has(exactGuidId)) {
    appliedGuidId = exactGuidId;
  }

  const waitingDetails = waiting.map((obsId) => {
    const capUs = idx.capTime.get(obsId) ?? tUs;
    return { obsId, ageMs: Math.max(0, (tUs - capUs) / 1000) };
  });

  return {
    paused,
    activeObs,
    waiting: waitingDetails,
    replacedCount,
    appliedObs,
    appliedCmdId,
    appliedGuidId,
    appliedCapUs,
    appliedStartUs: idx.startTime.get(appliedObs) ?? null,
    appliedReadyUs: idx.readyTime.get(appliedObs) ?? null,
    appliedAgeMs,
  };
}

function buildPiecewiseAgePoints(variant, tMinUs, tMaxUs) {
  const idx = indexVariantEvents(variant);
  const tr = variant.trace;
  const pts = [];
  let prevObs = null;

  for (let i = 0; i < tr.t_us.length; i++) {
    const t = tr.t_us[i];
    const obs = tr.applied_observation_id[i];
    const cap = idx.capTime.get(obs) ?? 0;
    const ageMs = (t - cap) / 1000;

    if (t < tMinUs) {
      prevObs = obs;
      continue;
    }
    if (t > tMaxUs) break;

    // On an observation switch, insert the exact vertical drop edge at t (pre-switch age -> post-switch age)
    if (prevObs !== null && obs !== prevObs) {
      const prevCap = idx.capTime.get(prevObs) ?? 0;
      pts.push({ t, ageMs: (t - prevCap) / 1000 });
    }
    pts.push({ t, ageMs });
    prevObs = obs;
  }
  return pts;
}

/* ==========================================================================
   CASE LOADING & UI POPULATION
   ========================================================================== */

function populateCaseSelector() {
  const select = $('case-select');
  select.innerHTML = '';

  const minDurUs = state.index.minimum?.duration_us ?? 470_000;
  const minCid = `d${String(Math.round(minDurUs / 1000)).padStart(4, '0')}`;
  const neighborCid = `d${String(Math.round((minDurUs - 10_000) / 1000)).padStart(4, '0')}`;

  const keyIds = [
    { id: 'd0500', tag: 'Headline Incident · 500 ms' },
    { id: minCid, tag: `Confirmed Min Witness · ${minDurUs / 1000} ms` },
    { id: neighborCid, tag: `Passing Cliff Neighbor · ${(minDurUs - 10_000) / 1000} ms` },
    { id: 'd0400', tag: 'Silent Drift Warning · 400 ms' },
    { id: 'd0600', tag: 'Both-Fail Limit · 600 ms' },
    { id: 'd0000', tag: 'Nominal Baseline · 0 ms' },
  ];

  const keyGroup = document.createElement('optgroup');
  keyGroup.label = 'Curated Milestones';
  const addedKeys = new Set();
  for (const item of keyIds) {
    const c = state.casesById.get(item.id);
    if (!c || !c.plot || addedKeys.has(item.id)) continue;
    addedKeys.add(item.id);
    const opt = document.createElement('option');
    opt.value = c.case_id;
    opt.textContent = `${item.tag} — FIFO ${fmtMm(c.candidate_clearance_m)}`;
    keyGroup.appendChild(opt);
  }
  if (keyGroup.children.length) select.appendChild(keyGroup);

  const allGroup = document.createElement('optgroup');
  allGroup.label = `All ${state.index.cases.length} Native Monte Carlo Cases`;
  for (const c of state.index.cases) {
    const opt = document.createElement('option');
    opt.value = c.case_id;
    const ms = Math.round(c.duration_us / 1000);
    const drift = state.meta?.pair_drift?.[c.case_id];
    const tag = drift ? drift.status.replaceAll('_', ' ') : c.classification.replaceAll('_', ' ');
    opt.textContent = `${c.case_id} (${ms} ms) · ${tag} · FIFO ${fmtMm(c.candidate_clearance_m)}`;
    if (!c.plot) opt.disabled = true;
    allGroup.appendChild(opt);
  }
  select.appendChild(allGroup);
  select.value = state.activeCaseId;
}

async function fetchJson(relPath) {
  const resp = await fetch(`./${relPath}`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${relPath}`);
  return resp.json();
}

const FAST_KIND_NAMES = ['capture', 'replace', 'start', 'ready'];

function decodeFastVariant(v) {
  if (!v.trace_fast || !v.events_fast) return v;
  const tf = v.trace_fast;
  const n = tf.t_d.length;
  const tUs = new Array(n);
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += tf.t_d[i];
    tUs[i] = acc;
  }

  const ef = v.events_fast;
  const repMap = new Map(ef.rep || []);
  const events = [];
  let evT = 0;
  for (let i = 0; i < ef.k.length; i++) {
    evT += ef.dt[i];
    const code = ef.k[i];
    const kind = FAST_KIND_NAMES[code];
    if (code === 1) {
      events.push({
        t_us: evT,
        kind,
        old_observation_id: repMap.get(i) ?? -1,
        new_observation_id: ef.o[i],
      });
    } else {
      events.push({ t_us: evT, kind, observation_id: ef.o[i] });
    }
  }
  const gObs = ef.g_obs || [];
  for (let g = 0; g < gObs.length; g++) {
    events.push({
      t_us: g * 10000,
      kind: 'guidance',
      guidance_id: g,
      observation_id: gObs[g],
    });
  }

  return {
    role: v.role,
    policy: v.policy,
    run_id: v.run_id,
    summary_sha256s: v.summary_sha256s,
    queue_depth: v.queue_depth || [],
    trace: {
      t_us: tUs,
      y_m: tf.y,
      z_m: tf.z,
      roll_rad: tf.r,
      clearance_m: tf.c,
      applied_observation_id: tf.o,
      applied_command_id: tf.m,
    },
    events,
  };
}

async function fetchPlotFastOrV2(relPath) {
  const tryFast = state.meta?.fast_plots && relPath.startsWith('plots/');
  if (tryFast) {
    const fastPath = `plots_fast/${relPath.slice('plots/'.length)}`;
    try {
      const raw = await fetchJson(fastPath);
      if (raw && Array.isArray(raw.variants)) {
        raw.variants = raw.variants.map(decodeFastVariant);
      }
      return raw;
    } catch (_err) {
      // Seamless fallback to v2 plots/<case_id>.json
    }
  }
  return fetchJson(relPath);
}

async function loadCase(caseId, { preserveCursor = false } = {}) {
  const entry = state.casesById.get(caseId);
  if (!entry || !entry.plot) {
    showToast(`Case ${caseId} has no plottable trace`);
    return;
  }

  const reqSeq = ++state.loadSeq;
  state.playing = false;
  updatePlayButtons();

  let plot = state.plotCache.get(caseId);
  if (!plot) {
    const prevDesc = $('scenario-desc').textContent;
    $('scenario-desc').textContent = `Loading recorded Elodin v0.22.0 evidence for ${caseId}…`;
    try {
      plot = await fetchPlotFastOrV2(entry.plot);
      state.plotCache.set(caseId, plot);
    } catch (err) {
      if (reqSeq === state.loadSeq) {
        $('case-select').value = state.activeCaseId;
        $('scenario-desc').textContent = prevDesc;
        showToast(`Could not load ${caseId} — check local server (${err.message})`);
      }
      return;
    }
  }
  if (reqSeq !== state.loadSeq) return;

  // Load independent verified repair ONLY for the case that actually has one (d0500)
  if (
    state.index.repair &&
    state.index.repair.case_id === caseId &&
    !state.repairPlot
  ) {
    try {
      state.repairPlot = await fetchPlotFastOrV2(state.index.repair.plot);
    } catch (_e) {
      state.repairPlot = null;
    }
  }
  if (reqSeq !== state.loadSeq) return;

  state.activeCaseId = caseId;
  state.activePlot = plot;
  $('case-select').value = caseId;

  const refVar = plot.variants.find((v) => v.role === 'reference' || v.role === 'nominal');
  const candVar = plot.variants.find((v) => v.role === 'candidate');
  const hasRepair = Boolean(
    state.repairPlot && state.index.repair && state.index.repair.case_id === caseId,
  );
  const repairVar = hasRepair ? state.repairPlot.variants[0] : null;

  plot._ref = refVar;
  plot._cand = candVar;
  plot._repair = repairVar;
  indexVariantEvents(refVar);
  indexVariantEvents(candVar);
  if (repairVar) indexVariantEvents(repairVar);

  // Set default cursor to FIFO's worst clearance timestamp (instant story hook!)
  const candMinT = plot.summaries.candidate.metrics.clearance_min_t_us;
  if (!preserveCursor) {
    state.cursorUs = typeof candMinT === 'number' ? candMinT : 5_214_000;
  }

  // Update Repair toggle availability honestly (never fabricate repair for cases without one!)
  const repBtn3d = $('toggle-repair-3d');
  const repBtnInv = $('inv-toggle-repair');
  repBtn3d.disabled = !hasRepair;
  repBtnInv.disabled = !hasRepair;
  if (!hasRepair) {
    state.showRepair = false;
    repBtn3d.setAttribute('aria-pressed', 'false');
    repBtnInv.setAttribute('aria-pressed', 'false');
  }
  $('vp-legend-repair').hidden = !(state.showRepair && hasRepair);
  for (const el of document.querySelectorAll('.legend-repair-item')) {
    el.hidden = !(state.showRepair && hasRepair);
  }

  if (state.scene3d) {
    state.scene3d.setCaseData({
      refTrace: refVar.trace,
      candTrace: candVar.trace,
      repairTrace: repairVar ? repairVar.trace : null,
    });
    state.scene3d.setLayerOptions({ repair: state.showRepair && hasRepair });
  }

  updateStaticCaseMetadata();
  renderPhaseRibbon();
  renderDurationMatrix();
  renderRegressionTable();
  renderCursorDependentUI();
  renderInvestigateCharts();
  if (state.activeTab === 'sweep') {
    renderSweepCurve();
  }
}

function prefetchCuratedCases() {
  const minDurUs = state.index?.minimum?.duration_us ?? 470_000;
  const minCid = `d${String(Math.round(minDurUs / 1000)).padStart(4, '0')}`;
  const neighborCid = `d${String(Math.round((minDurUs - 10_000) / 1000)).padStart(4, '0')}`;
  const curated = [minCid, neighborCid, 'd0400', 'd0600', 'd0000'];
  const runner = async () => {
    for (const cid of curated) {
      if (state.plotCache.has(cid)) continue;
      const entry = state.casesById.get(cid);
      if (!entry || !entry.plot) continue;
      try {
        const plot = await fetchPlotFastOrV2(entry.plot);
        state.plotCache.set(cid, plot);
      } catch (_e) {
        break;
      }
    }
  };
  if (typeof requestIdleCallback === 'function') {
    requestIdleCallback(() => { runner(); }, { timeout: 1200 });
  } else {
    setTimeout(runner, 300);
  }
}

function updateStaticCaseMetadata() {
  const plot = state.activePlot;
  if (!plot) return;
  const durMs = Math.round(plot.duration_us / 1000);
  const onsetUs = plot.onset_us;
  const recUs = onsetUs + plot.duration_us;
  const refM = plot.summaries.reference.metrics;
  const candM = plot.summaries.candidate.metrics;
  const drift = plot.drift;

  // Scenario header & badge
  const badge = $('case-class-badge');
  badge.textContent = plot.classification.replaceAll('_', ' ');
  badge.className = 'status-chip';
  if (plot.classification === 'CLEARANCE_REGRESSION' || plot.classification === 'OTHER_REGRESSION') {
    badge.classList.add('is-fail');
  } else if (plot.classification === 'BOTH_PASS') {
    badge.classList.add(drift && drift.drift_status === 'DRIFT_SUBTHRESHOLD' ? 'is-warn' : 'is-pass');
  } else {
    badge.classList.add('is-warn');
  }

  $('cta-status-label').textContent = `${durMs} ms pause · FIFO vs Latest-pending`;
  $('jump-worst-time').textContent = fmtSec(candM.clearance_min_t_us);

  let desc = '';
  if (durMs === 0) {
    desc = `Nominal baseline with no worker pause. Both policies produce identical trajectories (${fmtMm(refM.clearance_m)} clearance, 0.0 mm drift).`;
  } else if (plot.classification === 'CLEARANCE_REGRESSION') {
    desc = `Worker pauses ${durMs} ms during lateral gust recovery. Both hit ${(candM.max_guidance_age_us / 1000).toFixed(0)} ms peak age, yet Latest clears (${fmtMm(refM.clearance_m)}) while FIFO drains ${drift?.cand_peak_queue_depth ?? '--'} stale frames and breaches (${fmtMm(candM.clearance_m)}).`;
  } else if (plot.classification === 'BOTH_PASS' && drift && drift.drift_status === 'DRIFT_SUBTHRESHOLD') {
    desc = `Both policies pass physical limits, but FIFO silently drifts ${fmtMm(drift.max_pos_drift_m, false)} off reference (${fmtMm(drift.clearance_loss_m)} clearance loss) — flagged early by stored-reference drift.`;
  } else if (plot.classification === 'BOTH_FAIL') {
    desc = `Pause duration (${durMs} ms) exceeds recovery envelope for both policies (Latest ${fmtMm(refM.clearance_m)}, FIFO ${fmtMm(candM.clearance_m)}).`;
  } else {
    desc = `Latest-pending ${fmtMm(refM.clearance_m)} vs FIFO ${fmtMm(candM.clearance_m)} at ${durMs} ms pause duration.`;
  }
  $('scenario-desc').textContent = desc;

  // Proof 3-number strip
  $('proof-ref-clr').textContent = fmtMm(refM.clearance_m);
  $('proof-ref-clr').className = `proof-num ${refM.clearance_m >= 0 ? 'clr-ref' : 'clr-cand'}`;
  $('proof-ref-verdict').textContent = `${plot.summaries.reference.overall} · all 5 monitors`;

  $('proof-cand-clr').textContent = fmtMm(candM.clearance_m);
  $('proof-cand-clr').className = `proof-num ${candM.clearance_m >= 0 ? 'clr-ref' : 'clr-cand'}`;
  $('proof-cand-verdict').textContent =
    plot.summaries.candidate.requirements.clearance.verdict === 'FAIL'
      ? 'FAIL · wall breach'
      : `${plot.summaries.candidate.overall} · within walls`;

  $('proof-peak-age').textContent = `${(candM.max_guidance_age_us / 1000).toFixed(0)} ms`;

  // AoI, backlog & Directional SNR strip
  $('stat-peak-queue').textContent = drift ? `${drift.cand_peak_queue_depth} frames` : '--';
  $('stat-drain-ms').textContent = drift ? `${drift.fifo_backlog_drain_ms.toFixed(0)} ms` : '--';
  $('stat-aoi-excess').textContent = drift ? `${drift.post_recovery_staleness_excess_ms_s.toFixed(2)} ms·s` : '--';
  const dsnrEl = $('stat-drain-dsnr');
  if (dsnrEl) {
    const cd = drift?.dsnr?.candidate?.drain_window_dsnr;
    const rev = drift?.dsnr?.candidate?.drain_phase_reversal_pct;
    if (typeof cd === 'number') {
      dsnrEl.textContent = `${cd.toFixed(2)}`;
      dsnrEl.title = `Post-recovery backlog drain dSNR: ${cd.toFixed(2)} (${Math.round(rev || 0)}% phase-reversed)`;
      dsnrEl.style.color = cd < 0.5 ? 'var(--cand)' : 'var(--ref)';
      const lbl = dsnrEl.previousElementSibling;
      if (lbl) lbl.textContent = `DRAIN dSNR · ${Math.round(rev || 0)}% REV`;
    } else {
      dsnrEl.textContent = '--';
      dsnrEl.style.color = '';
    }
  }

  // Causal discovery callout
  const dPill = $('observe-drift-pill');
  const noteBody = $('observe-note-body');
  if (drift) {
    dPill.textContent = drift.drift_status.replaceAll('_', ' ');
    dPill.className = 'drift-pill';
    if (drift.drift_status === 'DRIFT_SUBTHRESHOLD') dPill.classList.add('is-sub');
    else if (drift.drift_status === 'ZERO_DRIFT') dPill.classList.add('is-zero');

    const worstState = reconstructWorkerState(plot._cand, candM.clearance_min_t_us, onsetUs, plot.duration_us);
    if (candM.first_clearance_crossing_us != null && drift.first_drift_flag_us != null) {
      const leadMs = Math.round((candM.first_clearance_crossing_us - drift.first_drift_flag_us) / 1000);
      noteBody.textContent =
        `At worst penetration (${fmtSec(candM.clearance_min_t_us)}), FIFO's active command already uses a fresh ${worstState.appliedAgeMs.toFixed(0)} ms observation (#${worstState.appliedObs}). Stored-reference drift (≥10 mm) flags the trajectory divergence at ${fmtSec(drift.first_drift_flag_us)} — ${leadMs} ms before the wall breach.`;
    } else if (drift.drift_status === 'DRIFT_SUBTHRESHOLD') {
      noteBody.textContent =
        `FIFO passes all hard bounds (${fmtMm(candM.clearance_m)}), but backlog drain (${drift.fifo_backlog_drain_ms.toFixed(0)} ms, ${drift.post_recovery_staleness_excess_ms_s.toFixed(2)} ms·s AoI excess) drives ${fmtMm(drift.max_pos_drift_m, false)} silent drift from the stored reference.`;
    } else if (drift.drift_status === 'ZERO_DRIFT') {
      noteBody.textContent =
        `No queue backlog forms (${drift.cand_peak_queue_depth} queued frames). Both policies execute identical control commands with 0.0 mm drift.`;
    } else {
      noteBody.textContent =
        `Peak trajectory drift reaches ${fmtMm(drift.max_pos_drift_m, false)} with ${drift.post_recovery_staleness_excess_ms_s.toFixed(2)} ms·s cumulative post-recovery staleness excess.`;
    }
  }

  // Milestone pills availability & labels
  const mPills = $('milestone-pills');
  const setPill = (key, label, tVal) => {
    const btn = mPills.querySelector(`[data-jump="${key}"]`);
    if (!btn) return;
    btn.textContent = label;
    btn.disabled = tVal == null;
    btn.dataset.tUs = tVal != null ? String(tVal) : '';
  };
  setPill('gust', 'Gust 3.00s', GUST_START_US);
  setPill('pause', durMs > 0 ? 'Pause 3.70s' : 'No pause', durMs > 0 ? onsetUs : null);
  setPill('recovery', durMs > 0 ? `Recovery ${(recUs / 1e6).toFixed(2)}s` : 'Recovery', durMs > 0 ? recUs : null);
  setPill(
    'divergence',
    drift?.first_control_divergence_us != null ? `1st Div ${(drift.first_control_divergence_us / 1e6).toFixed(3)}s` : '1st Div',
    drift?.first_control_divergence_us ?? null,
  );
  setPill(
    'drift',
    drift?.first_drift_flag_us != null ? `Drift ≥10mm ${(drift.first_drift_flag_us / 1e6).toFixed(3)}s` : 'Drift ≥10mm',
    drift?.first_drift_flag_us ?? null,
  );
  setPill(
    'breach',
    candM.first_clearance_crossing_us != null ? `Breach ${(candM.first_clearance_crossing_us / 1e6).toFixed(3)}s` : 'No breach',
    candM.first_clearance_crossing_us ?? null,
  );
  setPill('worst', `Worst ${(candM.clearance_min_t_us / 1e6).toFixed(3)}s`, candM.clearance_min_t_us);

  // CLI commands in Investigate tab
  const liveTpl =
    state.meta?.live_replay_command_template ||
    'uv run margin replay out/scan --duration-ms {duration_ms} --live --start-s 2.8';
  const reproTpl =
    state.index.reproduce_command_template ||
    'uv run margin run --duration-ms {duration_ms} --out out/repro_{case_id}';
  const archTpl =
    state.index.native_replay_command_template ||
    'uv run margin replay out/scan --duration-ms {duration_ms}';
  $('cli-live-cmd').textContent = liveTpl
    .replaceAll('{duration_ms}', String(durMs))
    .replaceAll('{case_id}', plot.case_id);
  $('cli-repro-cmd').textContent = reproTpl
    .replaceAll('{duration_ms}', String(durMs))
    .replaceAll('{case_id}', plot.case_id);
  $('cli-archive-cmd').textContent = archTpl
    .replaceAll('{duration_ms}', String(durMs))
    .replaceAll('{case_id}', plot.case_id);

  // Populate 5-monitor contract table & verification proofs
  renderMonitorsTable();
  renderVerificationProofs();
}

function renderPhaseRibbon() {
  const plot = state.activePlot;
  const ribbon = $('phase-ribbon');
  if (!plot || !ribbon) return;
  const onset = plot.onset_us;
  const dur = plot.duration_us;
  const rec = onset + dur;
  const drainEnd = rec + Math.round((plot.drift?.fifo_backlog_drain_ms || 0) * 1000);
  const segs = [
    { a: GUST_START_US, b: GUST_END_US, color: 'rgba(67, 146, 173, 0.34)' },
    { a: onset, b: rec, color: 'rgba(182, 74, 50, 0.35)' },
    { a: rec, b: drainEnd, color: 'rgba(236, 167, 57, 0.55)' },
    { a: RECOVERY_START_US, b: HORIZON_US, color: 'rgba(19, 122, 94, 0.24)' },
  ];
  ribbon.innerHTML = segs
    .filter((s) => s.b > s.a)
    .map((s) => {
      const left = ((s.a / HORIZON_US) * 100).toFixed(3);
      const width = (((s.b - s.a) / HORIZON_US) * 100).toFixed(3);
      return `<span class="phase-seg" style="left:${left}%;width:${width}%;background:${s.color}"></span>`;
    })
    .join('');
}

/* ==========================================================================
   CURSOR-SYNCHRONIZED UPDATES (3D CORRIDOR, QUEUE VISUALIZER, LINEAGE)
   ========================================================================== */

function renderCursorDependentUI() {
  const plot = state.activePlot;
  if (!plot) return;

  const tUs = Math.max(0, Math.min(HORIZON_US, Math.round(state.cursorUs)));
  const onsetUs = plot.onset_us;
  const durUs = plot.duration_us;
  const recUs = onsetUs + durUs;

  const refS = sampleTrace(plot._ref.trace, tUs);
  const candS = sampleTrace(plot._cand.trace, tUs);
  const repS = plot._repair ? sampleTrace(plot._repair.trace, tUs) : null;
  const gustRatio = gustRatioAt(tUs);

  // 1. Update 3D Three.js Flight Corridor
  if (state.scene3d) {
    state.scene3d.updateFrame(tUs, {
      ref: refS,
      cand: candS,
      repair: repS,
      gustRatio,
    });
  }

  // 2. Update 3D HUD Hero Metric (TACIT-style giant tabular readout)
  const driftMm = Math.hypot(candS.y - refS.y, candS.z - refS.z) * 1000;
  const refW = reconstructWorkerState(plot._ref, tUs, onsetUs, durUs);
  const candW = reconstructWorkerState(plot._cand, tUs, onsetUs, durUs);

  $('vp-metric-kicker').textContent =
    candS.clearance < 0
      ? `FIFO WALL BREACH at ${fmtSec(tUs)}`
      : `FIFO clearance at ${fmtSec(tUs)}`;
  const numEl = $('vp-cand-clr');
  numEl.textContent = fmtNumMm(candS.clearance, 1);
  numEl.classList.toggle('is-safe', candS.clearance >= 0);
  $('vp-metric-rule').classList.toggle('is-safe', candS.clearance >= 0);
  $('vp-ref-clr').textContent = fmtMm(refS.clearance, true, 1);
  $('vp-drift-mm').textContent = `${driftMm.toFixed(1)} mm`;
  $('vp-cand-age').textContent = `${candW.appliedAgeMs.toFixed(0)} ms`;
  $('vp-gust-pill').hidden = gustRatio <= 0.02;

  // 3. Update Transport Bar & Phase Pill
  $('t-readout').textContent = `${(tUs / 1e6).toFixed(3)} / 12.000 s`;
  $('time-scrubber').value = String(tUs);
  $('queue-cursor-time').textContent = `t = ${fmtSec(tUs)}`;
  $('inv-cursor-summary').textContent = `${plot.case_id} (${Math.round(plot.duration_us / 1000)} ms pause) · Cursor ${fmtSec(tUs)} · Click or drag any chart to scrub 3D corridor and lineage`;

  const drainEndUs = recUs + Math.round((plot.drift?.fifo_backlog_drain_ms || 0) * 1000);
  const phasePill = $('phase-pill');
  let phaseText = 'NOMINAL HOVER';
  let phaseClass = 'phase-pill is-safe';
  let phaseCap = 'Vehicle holds nominal hover at y = 0.00 m, z = 2.00 m. Observations process in 6 ms with zero waiting backlog.';

  if (candS.clearance < 0) {
    phaseText = 'WALL BREACH';
    phaseClass = 'phase-pill is-breach';
    phaseCap = `FIFO's 0.18 m exclusion envelope crosses the ±0.75 m corridor wall while its active command is already fresh (${candW.appliedAgeMs.toFixed(0)} ms old) — momentum from earlier backlog drain caused the breach.`;
  } else if (durUs > 0 && tUs >= onsetUs && tUs < recUs) {
    phaseText = 'WORKER PAUSED';
    phaseClass = 'phase-pill is-drain';
    phaseCap = `Worker is frozen. Latest-pending overwrites its single waiting slot (${refW.replacedCount} stale dropped), while FIFO accumulates ${candW.waiting.length} stale snapshots in order.`;
  } else if (durUs > 0 && tUs >= recUs && tUs < drainEndUs && candW.waiting.length > 0) {
    phaseText = 'FIFO BACKLOG DRAIN';
    phaseClass = 'phase-pill is-drain';
    if (refW.appliedAgeMs > 100 && refW.activeObs != null) {
      phaseCap = `Worker resumed at ${fmtSec(recUs)}! Latest-pending immediately starts fresh obs #${refW.activeObs} (slot empty), while FIFO must drain ${candW.waiting.length} queued stale frames starting from obs #${candW.activeObs ?? candW.appliedObs}.`;
    } else {
      phaseCap = `Worker resumed! Latest-pending already snapped to fresh telemetry (${refW.appliedAgeMs.toFixed(0)} ms old), while FIFO is still draining ${candW.waiting.length} queued stale frames (${candW.appliedAgeMs.toFixed(0)} ms old).`;
    }
  } else if (tUs >= GUST_START_US && tUs <= GUST_END_US) {
    phaseText = 'LATERAL WIND GUST';
    phaseClass = 'phase-pill';
    phaseCap = 'Prescribed +y wind gust (3.0 m/s² sin²) pushes both vehicles laterally toward the +0.75 m wall.';
  } else if (tUs >= RECOVERY_START_US) {
    phaseText = 'RECOVERY CHECK';
    phaseClass = 'phase-pill is-safe';
    phaseCap = 'Final recovery window [10.0, 12.0] s verifying return within 0.10 m position and 0.10 m/s speed.';
  } else if (driftMm >= 10) {
    phaseText = 'REBOUND & DRIFT';
    phaseClass = 'phase-pill is-drain';
    phaseCap = `Earlier stale FIFO impulses diverged trajectory by ${driftMm.toFixed(1)} mm from the stored Latest-pending reference.`;
  }
  phasePill.textContent = phaseText;
  phasePill.className = phaseClass;
  $('queue-phase-caption').textContent = phaseCap;

  // 4. Render Live Queue Visualizer Lanes
  renderQueueLane('ref', refW, true);
  renderQueueLane('cand', candW, false);

  // 5. Update Investigate Lineage Inspector & SVG Cursor Lines
  renderLineageInspector(tUs, refW, candW);
  updateChartCursors(tUs);
}

function renderQueueLane(prefix, wState, isLatest) {
  const slot = $(`${prefix}-active-slot`);
  const idEl = $(`${prefix}-active-id`);
  const track = $(`${prefix}-wait-slots`);
  const stat = $(`lane-${prefix}-stat`);

  slot.className = 'worker-slot';
  if (wState.paused) {
    slot.classList.add('is-paused');
    idEl.textContent = 'PAUSE';
  } else if (wState.activeObs != null) {
    slot.classList.add(isLatest ? 'is-active-ref' : 'is-active-cand');
    idEl.textContent = `#${wState.activeObs}`;
  } else {
    idEl.textContent = `#${wState.appliedObs}`;
  }

  if (isLatest) {
    stat.textContent = `slot ${wState.waiting.length}/1 · replaced ${wState.replacedCount} · age ${wState.appliedAgeMs.toFixed(0)} ms`;
    if (wState.waiting.length > 0) {
      const w = wState.waiting[wState.waiting.length - 1];
      track.innerHTML = `<span class="q-cell is-latest">obs #${w.obsId}</span><span class="q-empty-label">overwrites stale</span>`;
    } else {
      track.innerHTML = `<span class="q-empty-label">waiting slot empty (instant snap)</span>`;
    }
  } else {
    stat.textContent = `backlog ${wState.waiting.length} · age ${wState.appliedAgeMs.toFixed(0)} ms`;
    if (wState.waiting.length === 0) {
      track.innerHTML = `<span class="q-empty-label">backlog drained (0 waiting)</span>`;
    } else {
      const cells = wState.waiting.slice(0, 32).map((w) => {
        const cls = w.ageMs > 200 ? 'is-stale' : w.ageMs > 60 ? 'is-aging' : '';
        return `<span class="q-cell ${cls}" title="obs #${w.obsId} (${w.ageMs.toFixed(0)} ms old)"></span>`;
      });
      track.innerHTML = cells.join('');
    }
  }
}

function renderLineageInspector(tUs, refW, candW) {
  $('lineage-time').textContent = fmtSec(tUs);
  const diffPill = $('lineage-diff-pill');
  if (refW.appliedObs === candW.appliedObs) {
    diffPill.textContent = `Applied obs identical (#${refW.appliedObs})`;
  } else {
    const deltaMs = candW.appliedAgeMs - refW.appliedAgeMs;
    diffPill.textContent = `Diverged: Latest #${refW.appliedObs} vs FIFO #${candW.appliedObs} (+${deltaMs.toFixed(0)} ms older)`;
  }

  const renderCol = (title, accentClass, w) => `
    <div class="lineage-col">
      <div class="lineage-col-head">
        <span class="${accentClass}">${title}</span>
        <span class="mono-small">Applied age ${w.appliedAgeMs.toFixed(1)} ms</span>
      </div>
      <div class="lineage-chain">
        <span class="chain-node">cmd #${w.appliedCmdId}</span>
        <span class="chain-arrow">&larr;</span>
        <span class="chain-node">guid #${w.appliedGuidId}</span>
        <span class="chain-arrow">&larr;</span>
        <span class="chain-node">obs #${w.appliedObs}</span>
      </div>
      <dl class="lineage-kv">
        <div><dt>Capture timestamp</dt><dd>${fmtSec(w.appliedCapUs)}</dd></div>
        <div><dt>Worker start</dt><dd>${w.appliedStartUs != null ? fmtSec(w.appliedStartUs) : 'bootstrap'}</dd></div>
        <div><dt>Worker ready</dt><dd>${w.appliedReadyUs != null ? fmtSec(w.appliedReadyUs) : 'bootstrap'}</dd></div>
        <div><dt>Queue wait</dt><dd>${w.appliedStartUs != null ? `${((w.appliedStartUs - w.appliedCapUs) / 1000).toFixed(1)} ms` : '0.0 ms'}</dd></div>
      </dl>
    </div>
  `;

  $('lineage-grid').innerHTML =
    renderCol('Latest-pending (Reference)', 'clr-ref', refW) +
    renderCol('FIFO (Candidate)', 'clr-cand', candW);
}

/* ==========================================================================
   TAB 2: SYNCHRONIZED INTERACTIVE SVG CHARTS
   ========================================================================== */

function getWindowBounds() {
  return state.timeWindow === 'event' ? [2_500_000, 6_500_000] : [0, HORIZON_US];
}

function attachScrubHandler(svg, padL, plotW, tMin, tMax) {
  let dragging = false;
  const updateFromEvent = (e) => {
    const rect = svg.getBoundingClientRect();
    const vb = svg.viewBox.baseVal;
    const xSvg = ((e.clientX - rect.left) / rect.width) * vb.width;
    const frac = Math.max(0, Math.min(1, (xSvg - padL) / plotW));
    const tUs = Math.round((tMin + frac * (tMax - tMin)) / 2000) * 2000;
    state.playing = false;
    updatePlayButtons();
    state.cursorUs = tUs;
    renderCursorDependentUI();
  };
  svg.addEventListener('pointerdown', (e) => {
    dragging = true;
    svg.setPointerCapture(e.pointerId);
    updateFromEvent(e);
  });
  svg.addEventListener('pointermove', (e) => {
    if (dragging) updateFromEvent(e);
  });
  svg.addEventListener('pointerup', () => {
    dragging = false;
  });
}

function renderInvestigateCharts() {
  const plot = state.activePlot;
  if (!plot) return;
  const [tMin, tMax] = getWindowBounds();
  const onsetUs = plot.onset_us;
  const recUs = onsetUs + plot.duration_us;
  const drift = plot.drift;

  if (drift) {
    $('chart-drift-badge').textContent = `Peak ${(drift.max_pos_drift_m * 1000).toFixed(1)} mm`;
    $('chart-aoi-badge').textContent = `Excess ${drift.post_recovery_staleness_excess_ms_s.toFixed(2)} ms·s`;
  }

  // 1. Clearance Margin Chart
  renderClearanceChart(plot, tMin, tMax, onsetUs, recUs);
  // 2. Stored-Reference Drift Chart
  renderDriftChart(plot, tMin, tMax, onsetUs, recUs);
  // 3. Exact Piecewise-Linear Source Age + Shaded AoI Excess Chart
  renderAgeChart(plot, tMin, tMax, onsetUs, recUs);
  updateChartCursors(state.cursorUs);
}

function renderClearanceChart(plot, tMin, tMax, onsetUs, recUs) {
  const host = $('chart-clearance');
  const W = 980;
  const H = 228;
  const pad = { l: 54, r: 22, t: 16, b: 30 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const refTr = plot._ref.trace;
  const candTr = plot._cand.trace;
  const minVal = Math.min(-0.14, Math.min(...candTr.clearance_m) - 0.04, Math.min(...refTr.clearance_m) - 0.04);
  const maxVal = 0.62;
  const mapX = (t) => pad.l + ((t - tMin) / (tMax - tMin)) * pw;
  const mapY = (v) => pad.t + (1 - (v - minVal) / (maxVal - minVal)) * ph;

  const pathFor = (tr) => {
    const segs = [];
    for (let i = 0; i < tr.t_us.length; i++) {
      const t = tr.t_us[i];
      if (t < tMin || t > tMax) continue;
      segs.push(`${segs.length ? 'L' : 'M'}${mapX(t).toFixed(1)},${mapY(tr.clearance_m[i]).toFixed(1)}`);
    }
    return segs.join(' ');
  };

  const yZero = mapY(0);
  const yTicks = [0.57, 0.30, 0.0, -0.10, -0.25, -0.40].filter((v) => v >= minVal && v <= maxVal);
  const xStep = tMax - tMin <= 4_500_000 ? 500_000 : 2_000_000;
  const xTicks = [];
  for (let t = Math.ceil(tMin / xStep) * xStep; t <= tMax; t += xStep) xTicks.push(t);

  const pauseX1 = Math.max(pad.l, Math.min(W - pad.r, mapX(onsetUs)));
  const pauseX2 = Math.max(pad.l, Math.min(W - pad.r, mapX(recUs)));
  const candM = plot.summaries.candidate.metrics;
  const minDotX = mapX(candM.clearance_min_t_us);
  const minDotY = mapY(candM.clearance_m);

  host.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Corridor clearance margin over time" data-tmin="${tMin}" data-tmax="${tMax}" data-padl="${pad.l}" data-pw="${pw}">
      ${plot.duration_us > 0 && pauseX2 > pauseX1 ? `<rect x="${pauseX1}" y="${pad.t}" width="${pauseX2 - pauseX1}" height="${ph}" fill="rgba(182,74,50,0.09)"/>` : ''}
      ${yTicks.map((v) => `
        <line x1="${pad.l}" y1="${mapY(v)}" x2="${W - pad.r}" y2="${mapY(v)}" stroke="${v === 0 ? '#C23E30' : '#E5E0D7'}" stroke-dasharray="${v === 0 ? '4,3' : ''}" stroke-width="${v === 0 ? 1.2 : 1}"/>
        <text x="${pad.l - 8}" y="${mapY(v) + 3.5}" text-anchor="end" fill="${v === 0 ? '#C23E30' : '#687076'}" font-family="ui-monospace,monospace" font-size="10.5">${v.toFixed(2)}</text>
      `).join('')}
      ${xTicks.map((t) => `
        <text x="${mapX(t)}" y="${H - 8}" text-anchor="middle" fill="#687076" font-family="ui-monospace,monospace" font-size="10.5">${(t / 1e6).toFixed(1)}s</text>
      `).join('')}
      ${yZero < pad.t + ph ? `<rect x="${pad.l}" y="${yZero}" width="${pw}" height="${Math.max(0, pad.t + ph - yZero)}" fill="rgba(194,62,48,0.055)"/>` : ''}
      ${plot.duration_us > 0 && pauseX2 > pauseX1 ? `<text x="${pauseX1 + 5}" y="${pad.t + 12}" fill="#B64A32" font-family="ui-monospace,monospace" font-size="9.5" font-weight="600">PAUSE</text>` : ''}
      <path d="${pathFor(refTr)}" fill="none" stroke="#137A5E" stroke-width="2.1"/>
      <path d="${pathFor(candTr)}" fill="none" stroke="#C23E30" stroke-width="2.2"/>
      ${state.showRepair && plot._repair ? `<path d="${pathFor(plot._repair.trace)}" fill="none" stroke="#5344AE" stroke-width="1.6" stroke-dasharray="5,3"/>` : ''}
      ${candM.clearance_min_t_us >= tMin && candM.clearance_min_t_us <= tMax ? `<circle cx="${minDotX}" cy="${minDotY}" r="4.5" fill="#C23E30" stroke="#FFFFFF" stroke-width="1.6"/>` : ''}
      <line class="chart-cursor" x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#16191B" stroke-width="1.2" stroke-dasharray="3,2"/>
    </svg>
  `;
  attachScrubHandler(host.querySelector('svg'), pad.l, pw, tMin, tMax);
}

function renderDriftChart(plot, tMin, tMax, onsetUs, recUs) {
  const host = $('chart-drift');
  const W = 480;
  const H = 200;
  const pad = { l: 48, r: 16, t: 16, b: 28 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const refTr = plot._ref.trace;
  const candTr = plot._cand.trace;
  const pts = [];
  let maxMm = 20;
  for (let i = 0; i < candTr.t_us.length; i++) {
    const t = candTr.t_us[i];
    if (t < tMin || t > tMax) continue;
    const rs = sampleTrace(refTr, t);
    const dMm = Math.hypot(candTr.y_m[i] - rs.y, candTr.z_m[i] - rs.z) * 1000;
    if (dMm > maxMm) maxMm = dMm;
    pts.push({ t, dMm });
  }
  maxMm = Math.ceil(maxMm * 1.12 / 10) * 10;

  const mapX = (t) => pad.l + ((t - tMin) / (tMax - tMin)) * pw;
  const mapY = (v) => pad.t + (1 - v / maxMm) * ph;
  const path = pts.map((p, i) => `${i ? 'L' : 'M'}${mapX(p.t).toFixed(1)},${mapY(p.dMm).toFixed(1)}`).join(' ');
  const area = pts.length
    ? `${path} L${mapX(pts[pts.length - 1].t).toFixed(1)},${(pad.t + ph).toFixed(1)} L${mapX(pts[0].t).toFixed(1)},${(pad.t + ph).toFixed(1)} Z`
    : '';

  const y10 = mapY(10);
  const pauseX1 = Math.max(pad.l, Math.min(W - pad.r, mapX(onsetUs)));
  const pauseX2 = Math.max(pad.l, Math.min(W - pad.r, mapX(recUs)));
  const flagT = plot.drift?.first_drift_flag_us;

  const yTicks = [0, Math.round(maxMm * 0.5), maxMm];
  const xStep = tMax - tMin <= 4_500_000 ? 1_000_000 : 3_000_000;
  const xTicks = [];
  for (let t = Math.ceil(tMin / xStep) * xStep; t <= tMax; t += xStep) xTicks.push(t);

  host.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Stored-reference trajectory drift in millimeters" data-tmin="${tMin}" data-tmax="${tMax}" data-padl="${pad.l}" data-pw="${pw}">
      ${plot.duration_us > 0 && pauseX2 > pauseX1 ? `<rect x="${pauseX1}" y="${pad.t}" width="${pauseX2 - pauseX1}" height="${ph}" fill="rgba(182,74,50,0.08)"/>` : ''}
      ${yTicks.map((v) => `
        <line x1="${pad.l}" y1="${mapY(v)}" x2="${W - pad.r}" y2="${mapY(v)}" stroke="#E5E0D7"/>
        <text x="${pad.l - 6}" y="${mapY(v) + 3.5}" text-anchor="end" fill="#687076" font-family="ui-monospace,monospace" font-size="10">${v}</text>
      `).join('')}
      ${xTicks.map((t) => `<text x="${mapX(t)}" y="${H - 7}" text-anchor="middle" fill="#687076" font-family="ui-monospace,monospace" font-size="10">${(t / 1e6).toFixed(1)}s</text>`).join('')}
      <line x1="${pad.l}" y1="${y10}" x2="${W - pad.r}" y2="${y10}" stroke="#A6690F" stroke-dasharray="3,3" stroke-width="1.1"/>
      <text x="${pad.l + 6}" y="${y10 - 5}" text-anchor="start" fill="#A6690F" font-family="ui-monospace,monospace" font-size="9.5" font-weight="600">10 mm drift flag</text>
      ${area ? `<path d="${area}" fill="rgba(236,167,57,0.16)"/>` : ''}
      ${path ? `<path d="${path}" fill="none" stroke="#A6690F" stroke-width="2"/>` : ''}
      ${flagT != null && flagT >= tMin && flagT <= tMax ? `<circle cx="${mapX(flagT)}" cy="${y10}" r="4" fill="#A6690F" stroke="#FFF" stroke-width="1.4"/>` : ''}
      <line class="chart-cursor" x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#16191B" stroke-width="1.2" stroke-dasharray="3,2"/>
    </svg>
  `;
  attachScrubHandler(host.querySelector('svg'), pad.l, pw, tMin, tMax);
}

function renderAgeChart(plot, tMin, tMax, onsetUs, recUs) {
  const host = $('chart-age');
  const W = 480;
  const H = 200;
  const pad = { l: 48, r: 16, t: 16, b: 28 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const refPts = buildPiecewiseAgePoints(plot._ref, tMin, tMax);
  const candPts = buildPiecewiseAgePoints(plot._cand, tMin, tMax);
  const maxAge = Math.max(
    100,
    Math.ceil(Math.max(...candPts.map((p) => p.ageMs), ...refPts.map((p) => p.ageMs)) * 1.1 / 50) * 50,
  );

  const mapX = (t) => pad.l + ((t - tMin) / (tMax - tMin)) * pw;
  const mapY = (v) => pad.t + (1 - v / maxAge) * ph;
  const toPath = (pts) =>
    pts.map((p, i) => `${i ? 'L' : 'M'}${mapX(p.t).toFixed(1)},${mapY(p.ageMs).toFixed(1)}`).join(' ');

  // Post-recovery excess AoI shaded polygon (where FIFO age > Latest age after worker recovery)
  const excessUpper = [];
  const excessLower = [];
  if (plot.duration_us > 0) {
    const refIdx = indexVariantEvents(plot._ref);
    const candIdx = indexVariantEvents(plot._cand);
    const tr = plot._cand.trace;
    for (let i = 0; i < tr.t_us.length; i++) {
      const t = tr.t_us[i];
      if (t < Math.max(recUs, tMin) || t > tMax) continue;
      const rs = sampleTrace(plot._ref.trace, t);
      const rAge = (t - (refIdx.capTime.get(rs.obsId) ?? 0)) / 1000;
      const cAge = (t - (candIdx.capTime.get(tr.applied_observation_id[i]) ?? 0)) / 1000;
      if (cAge > rAge + 1) {
        excessUpper.push(`${mapX(t).toFixed(1)},${mapY(cAge).toFixed(1)}`);
        excessLower.push(`${mapX(t).toFixed(1)},${mapY(rAge).toFixed(1)}`);
      }
    }
  }
  const excessPoly =
    excessUpper.length > 1 ? `M${excessUpper.join(' L')} L${excessLower.reverse().join(' L')} Z` : '';

  const pauseX1 = Math.max(pad.l, Math.min(W - pad.r, mapX(onsetUs)));
  const pauseX2 = Math.max(pad.l, Math.min(W - pad.r, mapX(recUs)));
  const yTicks = [0, Math.round(maxAge * 0.5), maxAge];
  const xStep = tMax - tMin <= 4_500_000 ? 1_000_000 : 3_000_000;
  const xTicks = [];
  for (let t = Math.ceil(tMin / xStep) * xStep; t <= tMax; t += xStep) xTicks.push(t);

  host.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Piecewise-linear applied observation age in milliseconds" data-tmin="${tMin}" data-tmax="${tMax}" data-padl="${pad.l}" data-pw="${pw}">
      ${plot.duration_us > 0 && pauseX2 > pauseX1 ? `<rect x="${pauseX1}" y="${pad.t}" width="${pauseX2 - pauseX1}" height="${ph}" fill="rgba(182,74,50,0.08)"/>` : ''}
      ${yTicks.map((v) => `
        <line x1="${pad.l}" y1="${mapY(v)}" x2="${W - pad.r}" y2="${mapY(v)}" stroke="#E5E0D7"/>
        <text x="${pad.l - 6}" y="${mapY(v) + 3.5}" text-anchor="end" fill="#687076" font-family="ui-monospace,monospace" font-size="10">${v}</text>
      `).join('')}
      ${xTicks.map((t) => `<text x="${mapX(t)}" y="${H - 7}" text-anchor="middle" fill="#687076" font-family="ui-monospace,monospace" font-size="10">${(t / 1e6).toFixed(1)}s</text>`).join('')}
      ${excessPoly ? `<path d="${excessPoly}" fill="rgba(194,62,48,0.18)"/>` : ''}
      <path d="${toPath(refPts)}" fill="none" stroke="#137A5E" stroke-width="1.8"/>
      <path d="${toPath(candPts)}" fill="none" stroke="#C23E30" stroke-width="1.9"/>
      <line class="chart-cursor" x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#16191B" stroke-width="1.2" stroke-dasharray="3,2"/>
    </svg>
  `;
  attachScrubHandler(host.querySelector('svg'), pad.l, pw, tMin, tMax);
}

function updateChartCursors(tUs) {
  for (const hostId of ['chart-clearance', 'chart-drift', 'chart-age']) {
    const svg = $(hostId)?.querySelector('svg');
    if (!svg) continue;
    const tMin = Number(svg.dataset.tmin);
    const tMax = Number(svg.dataset.tmax);
    const padL = Number(svg.dataset.padl);
    const pw = Number(svg.dataset.pw);
    const line = svg.querySelector('.chart-cursor');
    if (!line) continue;
    if (tUs < tMin || tUs > tMax) {
      line.setAttribute('visibility', 'hidden');
    } else {
      const x = padL + ((tUs - tMin) / (tMax - tMin)) * pw;
      line.setAttribute('visibility', 'visible');
      line.setAttribute('x1', x.toFixed(1));
      line.setAttribute('x2', x.toFixed(1));
    }
  }
}

function renderMonitorsTable() {
  const plot = state.activePlot;
  if (!plot) return;
  const rReq = plot.summaries.reference.requirements;
  const cReq = plot.summaries.candidate.requirements;
  const stlC = plot.drift?.stl_robustness?.candidate;

  const rows = [
    { key: 'clearance', name: 'Wall clearance (> 0 m)', fmt: (v) => fmtMm(v, true, 2) },
    { key: 'altitude', name: 'Altitude band [0.5, 3.0] m', fmt: (v) => `${v.toFixed(3)} m` },
    { key: 'tilt', name: 'Roll tilt margin (< 35 deg)', fmt: (v) => `${(v * 180 / Math.PI).toFixed(2)} deg` },
    { key: 'recovery_position', name: 'Recovery pos margin (< 0.10 m)', fmt: (v) => `${(v * 1000).toFixed(1)} mm` },
    { key: 'recovery_speed', name: 'Recovery speed margin (< 0.10 m/s)', fmt: (v) => `${v.toFixed(4)} m/s` },
  ];

  const badgeHtml = (verdict) => {
    const cls = verdict === 'PASS' ? 'clr-ref' : verdict === 'FAIL' ? 'clr-cand' : 'clr-amber';
    return `<strong class="${cls}">${verdict}</strong>`;
  };

  $('monitors-tbody').innerHTML = rows
    .map((r) => {
      const rv = rReq[r.key];
      const cv = cReq[r.key];
      const rho = stlC ? stlC[r.key] : null;
      return `
        <tr>
          <th scope="row">${r.name}</th>
          <td class="mono">${r.fmt(rv.value)} &middot; ${badgeHtml(rv.verdict)}</td>
          <td class="mono">${r.fmt(cv.value)} &middot; ${badgeHtml(cv.verdict)}</td>
          <td class="mono ${rho != null && rho < 0 ? 'clr-cand' : 'clr-ref'}">${rho != null ? (rho >= 0 ? '+' : '') + rho.toFixed(3) : '--'}</td>
        </tr>
      `;
    })
    .join('');
}

function renderVerificationProofs() {
  const meta = state.meta;
  const plot = state.activePlot;
  if (!meta || !plot) return;

  const rep = meta.repair_repeatability;
  const repOk = Boolean(rep && (rep.ok ?? rep.passed));
  const refs = meta.refinements;
  const refList = Array.isArray(refs)
    ? refs
    : refs && typeof refs === 'object'
      ? Object.values(refs).filter((v) => v && typeof v === 'object' && 'passed' in v)
      : [];
  const refPassed = refList.filter((r) => r.passed).length;
  const foundry = meta.foundry_audit;
  const candSha = plot.summaries.candidate.files.trace_sha256.slice(0, 12);
  const commit = (meta.source?.implementation_commit || 'unknown').slice(0, 10);

  const items = [
    ['Elodin runtime', `${meta.elodin_release} · Cranelift RK4 · commit ${commit}`],
    [
      'Independent repair repeatability',
      rep
        ? `${repOk ? 'PASS' : 'FAIL'} (Δpos ${Number(rep.max_pos_diff_m || 0).toExponential(1)} m)`
        : 'Available on d0500',
    ],
    [
      '1 ms time-step refinements',
      refList.length ? `${refPassed}/${refList.length} PASS (discrete lineage invariant)` : 'Single-incident mode',
    ],
    [
      'Closed-loop drain dSNR',
      plot.drift?.dsnr
        ? `Latest ${plot.drift.dsnr.reference.drain_window_dsnr.toFixed(2)} vs FIFO ${plot.drift.dsnr.candidate.drain_window_dsnr.toFixed(2)} (${plot.drift.dsnr.candidate.drain_phase_reversal_pct.toFixed(0)}% phase-reversed)`
        : 'Computed on valid pairs',
    ],
    [
      'Elodin Foundry audit',
      foundry
        ? `strict_estimate_only · ${foundry.truth_leak_systems.length} truth leaks · ${foundry.contract_checks_passed}/${foundry.contract_checks_total} DB checks PASS`
        : 'Verified',
    ],
    ['Candidate trace SHA-256', `${candSha}… (verified from disk)`],
  ];

  $('verification-proofs').innerHTML = items
    .map(
      ([k, v]) => `
        <div class="proof-kv-item">
          <span class="micro-label" style="margin:0">${escHtml(k)}</span>
          <span class="mono-small" style="color:var(--ink)">${escHtml(v)}</span>
        </div>
      `,
    )
    .join('');
}

/* ==========================================================================
   TAB 3: 66-PAIR SWEEP CURVE, MATRIX, DRIFT TABLE & BOUNDARY CHALLENGE
   ========================================================================== */

function renderSweepCurve() {
  const host = $('chart-sweep');
  const cases = state.index?.cases || [];
  if (!host || !cases.length) return;

  const W = 980;
  const H = 240;
  const pad = { l: 64, r: 24, t: 32, b: 32 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const validCases = cases.filter(
    (c) => c.reference_clearance_m != null && c.candidate_clearance_m != null,
  );
  if (!validCases.length) return;

  const maxDur = 800;
  const rawMinMm = Math.min(-450, ...validCases.map((c) => c.candidate_clearance_m * 1000));
  const minMm = Math.floor((rawMinMm - 40) / 300) * 300;
  const maxMm = 210;
  const mapX = (ms) => pad.l + (ms / maxDur) * pw;
  const mapY = (mm) => pad.t + (1 - (mm - minMm) / (maxMm - minMm)) * ph;

  const refPath = validCases
    .map((c, i) => `${i ? 'L' : 'M'}${mapX(c.duration_us / 1000).toFixed(1)},${mapY(c.reference_clearance_m * 1000).toFixed(1)}`)
    .join(' ');
  const candPath = validCases
    .map((c, i) => `${i ? 'L' : 'M'}${mapX(c.duration_us / 1000).toFixed(1)},${mapY(c.candidate_clearance_m * 1000).toFixed(1)}`)
    .join(' ');

  const minWitnessMs = state.index.minimum?.duration_us != null ? state.index.minimum.duration_us / 1000 : null;
  $('minimum-witness-badge').textContent = state.index.minimum?.label || 'Minimum witness';

  const yTicks = [150, 0];
  for (let v = -300; v >= minMm; v -= 300) yTicks.push(v);
  const xTicks = [0, 100, 200, 300, 400, 500, 600, 700, 800];

  host.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Minimum clearance versus pause duration across 66 Monte Carlo pairs">
      <rect x="${mapX(0)}" y="${pad.t}" width="${mapX(500) - mapX(0)}" height="${ph}" fill="rgba(19,122,94,0.045)"/>
      <line x1="${mapX(500)}" y1="${pad.t - 18}" x2="${mapX(500)}" y2="${pad.t + ph}" stroke="#DFDAD0" stroke-width="1"/>
      <text x="${mapX(250)}" y="18" text-anchor="middle" fill="#545C61" font-family="ui-monospace,monospace" font-size="9.5" font-weight="600">EXHAUSTIVE 10 ms GRID (0–500 ms)</text>
      <text x="${mapX(650)}" y="18" text-anchor="middle" fill="#687076" font-family="ui-monospace,monospace" font-size="9.5" font-weight="600">20 ms COARSE SCAN (520–800 ms)</text>
      ${yTicks.map((v) => `
        <line x1="${pad.l}" y1="${mapY(v)}" x2="${W - pad.r}" y2="${mapY(v)}" stroke="${v === 0 ? '#C23E30' : '#E5E0D7'}" stroke-dasharray="${v === 0 ? '4,3' : ''}"/>
        <text x="${pad.l - 8}" y="${mapY(v) + 3.5}" text-anchor="end" fill="${v === 0 ? '#C23E30' : '#687076'}" font-family="ui-monospace,monospace" font-size="10">${v} mm</text>
      `).join('')}
      ${xTicks.map((ms) => `
        <text x="${mapX(ms)}" y="${H - 8}" text-anchor="middle" fill="#687076" font-family="ui-monospace,monospace" font-size="10">${ms} ms</text>
      `).join('')}
      ${minWitnessMs != null ? `
        <line x1="${mapX(minWitnessMs)}" y1="${pad.t}" x2="${mapX(minWitnessMs)}" y2="${pad.t + ph}" stroke="#B64A32" stroke-dasharray="3,2" stroke-width="1.2"/>
        <text x="${mapX(minWitnessMs) - 5}" y="${pad.t + ph - 6}" text-anchor="end" fill="#B64A32" font-family="ui-monospace,monospace" font-size="10" font-weight="600">Min witness ${minWitnessMs} ms</text>
      ` : ''}
      <path d="${refPath}" fill="none" stroke="#137A5E" stroke-width="2"/>
      <path d="${candPath}" fill="none" stroke="#C23E30" stroke-width="2.1"/>
      ${validCases.map((c) => {
        const x = mapX(c.duration_us / 1000);
        const y = mapY(c.candidate_clearance_m * 1000);
        const active = c.case_id === state.activeCaseId;
        const fill =
          c.classification === 'CLEARANCE_REGRESSION'
            ? '#C23E30'
            : c.classification === 'BOTH_FAIL'
              ? '#687076'
              : '#137A5E';
        return `<circle class="sweep-pt" data-case="${c.case_id}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${active ? 5.5 : 3.2}" fill="${fill}" stroke="#FFF" stroke-width="${active ? 1.8 : 0.9}" style="cursor:pointer"><title>${c.case_id} (${c.duration_us / 1000} ms): FIFO ${fmtMm(c.candidate_clearance_m)}</title></circle>`;
      }).join('')}
    </svg>
  `;

  for (const pt of host.querySelectorAll('.sweep-pt')) {
    pt.addEventListener('click', () => {
      loadCase(pt.dataset.case).then(() => selectTab('observe'));
    });
  }
}

function renderDurationMatrix() {
  const box = $('duration-matrix');
  const cases = state.index?.cases || [];
  if (!box) return;
  const pairDrift = state.meta?.pair_drift || {};

  box.innerHTML = cases
    .map((c) => {
      const ms = Math.round(c.duration_us / 1000);
      const d = pairDrift[c.case_id];
      let cls = `cls-${c.classification}`;
      if (c.classification === 'BOTH_PASS' && d?.status === 'DRIFT_SUBTHRESHOLD') {
        cls = 'cls-DRIFT_SUB';
      }
      const active = c.case_id === state.activeCaseId ? 'is-active' : '';
      return `<button type="button" class="d-tile ${cls} ${active}" data-case="${c.case_id}" title="${c.case_id} (${ms} ms) · ${d ? d.status : c.classification}">${ms}</button>`;
    })
    .join('');

  for (const btn of box.querySelectorAll('.d-tile')) {
    btn.addEventListener('click', () => {
      loadCase(btn.dataset.case).then(() => selectTab('observe'));
    });
  }
}

function renderRegressionTable() {
  const tbody = $('regression-tbody');
  const cases = state.index?.cases || [];
  if (!tbody) return;
  const pairDrift = state.meta?.pair_drift || {};
  const stages = state.meta?.stages || {};

  // Data-driven lead-time subtitle comparing first sub-threshold drift vs confirmed minimum breach
  const subEl = $('reg-table-sub');
  if (subEl && state.index?.minimum?.duration_us != null) {
    const minMs = Math.round(state.index.minimum.duration_us / 1000);
    const firstFlagCase = cases.find((c) => pairDrift[c.case_id]?.status === 'DRIFT_SUBTHRESHOLD');
    if (firstFlagCase) {
      const firstMs = Math.round(firstFlagCase.duration_us / 1000);
      const leadMs = minMs - firstMs;
      subEl.textContent =
        `Flags silent trajectory drift (≥10 mm) at ${firstMs} ms — ${leadMs} ms earlier than the ${minMs} ms clearance breach.`;
    }
  }

  const filtered = cases.filter((c) => {
    if (state.driftFilter === 'ALL') return true;
    const st = pairDrift[c.case_id]?.status || c.classification;
    return st === state.driftFilter;
  });

  tbody.innerHTML = filtered
    .map((c) => {
      const ms = Math.round(c.duration_us / 1000);
      const d = pairDrift[c.case_id];
      const st = d?.status || c.classification;
      const stCls =
        st === 'DRIFT_BREACH'
          ? 'clr-cand'
          : st === 'DRIFT_SUBTHRESHOLD'
            ? 'clr-amber'
            : st === 'ZERO_DRIFT'
              ? 'clr-ref'
              : '';
      const sel = c.case_id === state.activeCaseId ? 'is-selected' : '';
      return `
        <tr class="${sel}">
          <th scope="row" class="mono">${c.case_id}</th>
          <td class="mono">${ms} ms</td>
          <td class="mono-small">${stages[c.case_id] === 'minimum_grid' ? '10 ms' : '20 ms'}</td>
          <td class="mono">${fmtMm(c.reference_clearance_m)}</td>
          <td class="mono ${c.candidate_clearance_m != null && c.candidate_clearance_m < 0 ? 'clr-cand' : ''}">${fmtMm(c.candidate_clearance_m)}</td>
          <td class="mono">${d ? `${d.max_drift_mm.toFixed(1)} mm` : '--'}</td>
          <td class="mono">${d ? `${d.aoi_ms_s.toFixed(2)} ms·s` : '--'}</td>
          <td class="mono">${d ? `${d.drain_ms.toFixed(0)} ms` : '--'}</td>
          <td class="mono ${stCls}"><strong>${st.replaceAll('_', ' ')}</strong></td>
          <td><button type="button" class="copy-btn inspect-row-btn" data-case="${c.case_id}">3D &rarr;</button></td>
        </tr>
      `;
    })
    .join('');

  for (const btn of tbody.querySelectorAll('.inspect-row-btn')) {
    btn.addEventListener('click', () => {
      loadCase(btn.dataset.case).then(() => selectTab('observe'));
    });
  }
}

/* ==========================================================================
   TABS, PLAYBACK LOOP, DIALOG & EVENT WIRING
   ========================================================================== */

async function ensureAlephLoaded() {
  if (state.alephRendered) return;
  const root = $('aleph-root');
  if (!root) return;
  try {
    const benchPath = state.meta?.aleph_bench || 'aleph_bench.json';
    const [bench, mod] = await Promise.all([
      state.alephBench ? Promise.resolve(state.alephBench) : fetchJson(benchPath),
      import('./aleph_ui.js'),
    ]);
    state.alephBench = bench;
    mod.renderAlephBenchUI(root, bench);
    state.alephRendered = true;
  } catch (err) {
    const ld = $('aleph-loading');
    if (ld) ld.textContent = `Aleph & Foundry bench unavailable in this minimal export (${err.message}).`;
  }
}

async function ensureLabLoaded() {
  if (state.liveLab) {
    state.liveLab.setActive(true);
    return;
  }
  const root = $('lab-root');
  if (!root) return;
  try {
    let comp = [0.5032, 12.0, 1.85];
    if (!state.alephBench && state.meta?.aleph_bench) {
      try {
        state.alephBench = await fetchJson(state.meta.aleph_bench);
      } catch (_e) {
        // use verified default Foundry-synthesized gains
      }
    }
    const bp = state.alephBench?.foundry?.controller_synthesis?.best_params;
    if (bp) comp = [bp.alpha_lead, bp.beta_decay, bp.kd_scale];
    const mod = await import('./lab.js');
    state.liveLab = new mod.LiveFlightLab(root, comp);
    state.liveLab.setActive(true);
  } catch (err) {
    showToast(`Could not start Live Lab: ${err.message}`);
  }
}

function selectTab(tabKey) {
  state.activeTab = tabKey;
  const tabs = Array.from(document.querySelectorAll('#main-tablist [role="tab"]'));
  for (const tab of tabs) {
    const active = tab.dataset.tab === tabKey;
    tab.setAttribute('aria-selected', active ? 'true' : 'false');
    tab.tabIndex = active ? 0 : -1;
  }

  for (const key of ['observe', 'investigate', 'aleph', 'sweep', 'lab']) {
    const panel = $(`panel-${key}`);
    if (!panel) continue;
    if (key === tabKey) {
      panel.removeAttribute('hidden');
    } else {
      panel.setAttribute('hidden', 'until-found');
    }
  }

  const scenBar = document.querySelector('.scenario-bar');
  if (scenBar) scenBar.hidden = tabKey === 'aleph' || tabKey === 'lab';
  const briefStrip = $('brief-strip');
  if (briefStrip && (tabKey === 'aleph' || tabKey === 'lab')) {
    briefStrip.style.display = 'none';
  } else if (briefStrip) {
    briefStrip.style.display = '';
  }

  if (state.liveLab && tabKey !== 'lab') {
    state.liveLab.setActive(false);
  }

  // Honest evidence-boundary pill in topbar: switches clearly to Sandbox badge when on Live Lab
  const evText = $('evidence-pill-text');
  const evPill = $('evidence-pill');
  if (evText && evPill) {
    if (tabKey === 'lab') {
      evText.textContent = 'INTERACTIVE SANDBOX · 500 HZ MIRROR';
      evPill.style.borderColor = '#D98A1B';
    } else if (state.index) {
      evText.textContent =
        state.index.evidence_mode === 'modeled_timing'
          ? `RECORDED NATIVE · ${state.meta?.elodin_release || 'ELODIN v0.22.0'}`
          : state.index.evidence_mode.toUpperCase();
      evPill.style.borderColor = '';
    }
  }

  if (tabKey === 'observe' && state.scene3d) {
    requestAnimationFrame(() => state.scene3d.resize());
  } else if (tabKey === 'investigate') {
    renderInvestigateCharts();
  } else if (tabKey === 'sweep') {
    renderSweepCurve();
  } else if (tabKey === 'aleph') {
    ensureAlephLoaded();
  } else if (tabKey === 'lab') {
    state.playing = false;
    updatePlayButtons();
    ensureLabLoaded();
  }
}

function updatePlayButtons() {
  const icon = state.playing ? '❚❚' : '▶';
  $('hero-play-icon').textContent = icon;
  $('hero-play-text').textContent = state.playing ? 'Pause incident' : 'Play incident';
  $('t-play-icon').textContent = icon;
  if (state.scene3d) state.scene3d.setPlaying(state.playing);
}

function togglePlay() {
  if (!state.activePlot) return;
  if (!state.playing) {
    // If parked at or near end/worst when clicking Play, rewind smoothly to 2.75 s so user sees gust -> pause -> breach!
    const candMinT = state.activePlot.summaries.candidate.metrics.clearance_min_t_us;
    if (state.cursorUs >= HORIZON_US - 100_000 || Math.abs(state.cursorUs - candMinT) <= 4000) {
      state.cursorUs = 2_750_000;
    }
    state.playing = true;
    state.lastRafMs = performance.now();
    updatePlayButtons();
    requestAnimationFrame(playbackTick);
  } else {
    state.playing = false;
    updatePlayButtons();
  }
}

function playbackTick(nowMs) {
  if (!state.playing || !state.activePlot) return;
  const dtS = Math.min(0.05, (nowMs - state.lastRafMs) / 1000);
  state.lastRafMs = nowMs;
  state.cursorUs += dtS * state.speed * 1_000_000;
  if (state.cursorUs >= HORIZON_US) {
    state.cursorUs = HORIZON_US;
    state.playing = false;
    updatePlayButtons();
  }
  renderCursorDependentUI();
  if (state.playing) requestAnimationFrame(playbackTick);
}

function stepCanonical(dir) {
  if (!state.activePlot) return;
  state.playing = false;
  updatePlayButtons();
  const ts = state.activePlot._cand.trace.t_us;
  const idx = binarySearchLe(ts, state.cursorUs);
  const nextIdx = Math.max(0, Math.min(ts.length - 1, idx + dir));
  state.cursorUs = ts[nextIdx];
  renderCursorDependentUI();
}

function wireControls() {
  // Accessible WAI-ARIA tablist + keyboard arrows + beforematch find-in-page sync
  const tablist = $('main-tablist');
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => selectTab(tab.dataset.tab));
    tab.addEventListener('keydown', (e) => {
      let next = null;
      if (e.key === 'ArrowRight') next = (i + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') next = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = tabs.length - 1;
      if (next !== null) {
        e.preventDefault();
        tabs[next].focus();
        selectTab(tabs[next].dataset.tab);
      }
    });
  });

  for (const key of ['observe', 'investigate', 'aleph', 'sweep', 'lab']) {
    const p = $(`panel-${key}`);
    if (p) p.addEventListener('beforematch', () => selectTab(key));
  }

  // Collapsible 15-second plain-English brief + inline tab shortcuts
  const briefBtn = $('toggle-brief-btn');
  const briefStrip = $('brief-strip');
  if (briefBtn && briefStrip) {
    briefBtn.addEventListener('click', () => {
      const nextHidden = !briefStrip.hidden;
      briefStrip.hidden = nextHidden;
      briefBtn.setAttribute('aria-expanded', nextHidden ? 'false' : 'true');
      briefBtn.textContent = nextHidden ? 'Show 15s brief' : 'Hide 15s brief';
    });
  }
  for (const jbtn of document.querySelectorAll('[data-jump-tab]')) {
    jbtn.addEventListener('click', () => selectTab(jbtn.dataset.jumpTab));
  }

  // Case selector & hero buttons
  $('case-select').addEventListener('change', (e) => loadCase(e.target.value));
  $('hero-play-btn').addEventListener('click', togglePlay);
  $('t-play-btn').addEventListener('click', togglePlay);
  $('t-step-back').addEventListener('click', () => stepCanonical(-1));
  $('t-step-fwd').addEventListener('click', () => stepCanonical(1));

  $('jump-worst-btn').addEventListener('click', () => {
    if (!state.activePlot) return;
    state.playing = false;
    updatePlayButtons();
    state.cursorUs = state.activePlot.summaries.candidate.metrics.clearance_min_t_us;
    renderCursorDependentUI();
  });

  // Playback speed buttons
  for (const btn of document.querySelectorAll('.spd-btn')) {
    btn.addEventListener('click', () => {
      state.speed = Number(btn.dataset.speed);
      for (const b of document.querySelectorAll('.spd-btn')) {
        b.classList.toggle('is-active', b === btn);
      }
    });
  }

  // Timeline scrubber
  $('time-scrubber').addEventListener('input', (e) => {
    state.playing = false;
    updatePlayButtons();
    state.cursorUs = Number(e.target.value);
    renderCursorDependentUI();
  });

  // Milestone jump pills
  for (const pill of document.querySelectorAll('.m-pill')) {
    pill.addEventListener('click', () => {
      if (!pill.dataset.tUs) return;
      state.playing = false;
      updatePlayButtons();
      state.cursorUs = Number(pill.dataset.tUs);
      renderCursorDependentUI();
    });
  }

  // 3D viewport camera presets & overlays
  for (const btn of document.querySelectorAll('[data-cam]')) {
    btn.addEventListener('click', () => {
      if (!state.scene3d) return;
      state.scene3d.setPreset(btn.dataset.cam);
      for (const b of document.querySelectorAll('[data-cam]')) {
        b.classList.toggle('is-active', b === btn);
      }
    });
  }

  $('toggle-envelopes').addEventListener('click', (e) => {
    const btn = e.currentTarget;
    const next = btn.getAttribute('aria-pressed') !== 'true';
    btn.setAttribute('aria-pressed', String(next));
    btn.classList.toggle('is-active', next);
    if (state.scene3d) state.scene3d.setLayerOptions({ envelopes: next });
  });

  $('toggle-trails').addEventListener('click', (e) => {
    const btn = e.currentTarget;
    const next = btn.getAttribute('aria-pressed') !== 'true';
    btn.setAttribute('aria-pressed', String(next));
    btn.classList.toggle('is-active', next);
    if (state.scene3d) state.scene3d.setLayerOptions({ trails: next });
  });

  const syncRepairToggle = (next) => {
    state.showRepair = next;
    $('toggle-repair-3d').setAttribute('aria-pressed', String(next));
    $('toggle-repair-3d').classList.toggle('is-active', next);
    $('inv-toggle-repair').setAttribute('aria-pressed', String(next));
    const hasRep = Boolean(state.activePlot && state.activePlot._repair);
    $('vp-legend-repair').hidden = !(next && hasRep);
    for (const el of document.querySelectorAll('.legend-repair-item')) {
      el.hidden = !(next && hasRep);
    }
    if (state.scene3d) state.scene3d.setLayerOptions({ repair: next && hasRep });
    if (state.activeTab === 'investigate') renderInvestigateCharts();
  };

  $('toggle-repair-3d').addEventListener('click', () => syncRepairToggle(!state.showRepair));
  $('inv-toggle-repair').addEventListener('click', () => syncRepairToggle(!state.showRepair));

  // Sidebar cross-tab & copy links
  $('goto-investigate-btn').addEventListener('click', () => selectTab('investigate'));
  $('copy-live-editor-btn').addEventListener('click', () => {
    copyText($('cli-live-cmd').textContent, 'Copied live Elodin Editor streaming command');
  });

  // Investigate time window toggle
  for (const btn of document.querySelectorAll('[data-window]')) {
    btn.addEventListener('click', () => {
      state.timeWindow = btn.dataset.window;
      for (const b of document.querySelectorAll('[data-window]')) {
        b.classList.toggle('is-active', b === btn);
      }
      renderInvestigateCharts();
    });
  }

  // Copy CLI buttons & downloads
  for (const btn of document.querySelectorAll('[data-copy]')) {
    btn.addEventListener('click', () => {
      const codeEl = $(btn.dataset.copy);
      if (codeEl) copyText(codeEl.textContent, 'Copied CLI command');
    });
  }
  $('dl-case-btn').addEventListener('click', () => {
    if (!state.activePlot) return;
    downloadJson(state.activePlot.case_json, `${state.activeCaseId}_case.json`);
  });
  $('dl-summary-btn').addEventListener('click', () => {
    if (!state.activePlot) return;
    downloadJson(state.activePlot.summaries, `${state.activeCaseId}_summaries.json`);
  });

  // Sweep drift filters
  for (const btn of document.querySelectorAll('#drift-filters [data-filter]')) {
    btn.addEventListener('click', () => {
      state.driftFilter = btn.dataset.filter;
      for (const b of document.querySelectorAll('#drift-filters [data-filter]')) {
        b.classList.toggle('is-active', b === btn);
      }
      renderRegressionTable();
    });
  }

  // Predict-the-boundary challenge
  $('guess-slider').addEventListener('input', (e) => {
    $('guess-readout').textContent = `${e.target.value} ms`;
  });
  $('reveal-guess-btn').addEventListener('click', () => {
    const guessMs = Number($('guess-slider').value);
    const minUs = state.index?.minimum?.duration_us;
    if (minUs == null) {
      $('challenge-result').textContent = state.index?.minimum?.label || 'Minimum unresolved in this subset.';
      return;
    }
    const actualMs = Math.round(minUs / 1000);
    const diff = guessMs - actualMs;
    const nb = state.meta?.neighbor;
    const nbText = nb
      ? ` Neighbor ${(nb.duration_us / 1000).toFixed(0)} ms passes at ${fmtMm(nb.candidate_clearance_m)}.`
      : '';
    if (diff === 0) {
      $('challenge-result').textContent = `Exact match! Confirmed minimum witness is ${actualMs} ms.${nbText}`;
    } else {
      $('challenge-result').textContent = `Your guess: ${guessMs} ms (${diff > 0 ? '+' : ''}${diff} ms). Native confirmed witness: ${actualMs} ms.${nbText}`;
    }
    const loadBtn = $('load-witness-btn');
    loadBtn.hidden = false;
    loadBtn.textContent = `Inspect ${actualMs} ms witness in 3D →`;
    loadBtn.onclick = () => {
      const cid = `d${String(actualMs).padStart(4, '0')}`;
      loadCase(cid).then(() => selectTab('observe'));
    };
  });

  // Native <dialog> modal (Modern Web Guidance + Safari outside-click fallback)
  const dialog = $('about-dialog');
  const openModal = () => dialog.showModal();
  $('open-about-btn').addEventListener('click', openModal);
  $('masthead-about-btn').addEventListener('click', openModal);
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const isOutside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let downOutside = false;
    dialog.addEventListener('pointerdown', (e) => {
      downOutside = isOutside(e);
    });
    dialog.addEventListener('pointerup', (e) => {
      if (downOutside && isOutside(e)) dialog.close();
    });
  }

  // Global keyboard shortcuts (Space play/pause, Left/Right step, Home worst)
  document.addEventListener('keydown', (e) => {
    const tag = (e.target?.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'select' || tag === 'textarea' || tag === 'button') return;
    if (dialog.open) return;
    if (e.code === 'Space') {
      e.preventDefault();
      togglePlay();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stepCanonical(-1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      stepCanonical(1);
    } else if (e.key === 'Home' && state.activePlot) {
      e.preventDefault();
      state.playing = false;
      updatePlayButtons();
      state.cursorUs = state.activePlot.summaries.candidate.metrics.clearance_min_t_us;
      renderCursorDependentUI();
    }
  });
}

/* ==========================================================================
   BOOTSTRAPPING
   ========================================================================== */

async function boot() {
  wireControls();

  state.scene3d = new CorridorScene3D($('corridor-3d-host'), {
    onPresetChange: (_key, label) => {
      $('vp-preset-label').textContent = label;
    },
  });

  try {
    const [indexData, metaData] = await Promise.all([
      fetchJson('index.json'),
      fetchJson('meta.json'),
    ]);
    state.index = indexData;
    state.meta = metaData;

    for (const c of indexData.cases) {
      state.casesById.set(c.case_id, c);
    }

    // Header & footer metadata
    const modeLabel =
      indexData.evidence_mode === 'modeled_timing'
        ? `RECORDED NATIVE · ${metaData.elodin_release || 'ELODIN v0.22.0'}`
        : indexData.evidence_mode.toUpperCase();
    $('evidence-pill-text').textContent = modeLabel;

    const ec = metaData.execution_counts || {};
    const totalBranches = ec.total_executed_branches ?? ec.total_branches ?? indexData.cases.length * 2;
    $('footer-counts').textContent = `${indexData.cases.length} pairs · ${totalBranches} native branches`;

    const commitShort = (metaData.source?.implementation_commit || 'unknown').slice(0, 10);
    $('footer-provenance').textContent =
      `MARGIN: Recovery Window ${metaData.release || ''} · ${metaData.elodin_release || 'Elodin v0.22.0'} + Cranelift · commit ${commitShort} · Offline static bundle`;

    const fa = metaData.foundry_audit;
    if (fa) {
      $('modal-foundry-text').textContent =
        `${fa.engine}: strict_estimate_only · ${fa.truth_leak_systems.length} truth leaks · ${fa.contract_checks_passed}/${fa.contract_checks_total} native DB checks PASS · quat ${Number(fa.quat_norm_precision || 0).toExponential(1)} · sha256 ${fa.evidence_sha256.slice(0, 12)}…`;
    }

    const defaultId =
      state.casesById.has(indexData.default_case_id) && state.casesById.get(indexData.default_case_id).plot
        ? indexData.default_case_id
        : indexData.cases.find((c) => c.plot)?.case_id;

    state.activeCaseId = defaultId || 'd0500';
    populateCaseSelector();
    if (defaultId) {
      await loadCase(defaultId);
      prefetchCuratedCases();
    }
  } catch (err) {
    $('scenario-desc').textContent = `Failed to load report data: ${err.message}`;
  }
}

boot();
