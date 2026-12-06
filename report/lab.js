/**
 * MARGIN: Recovery Window — Live Flight Lab & Aleph Flight Qualification Challenge
 * Lazy-loaded interactive client-side 500 Hz RK4 physics mirror of hover_yz_roll_v2.
 * Clearly separated from recorded native Elodin v0.22.0 evidence. Zero external URLs.
 */

import { CorridorScene3D } from './scene3d.js';

const MASS = 1.2;
const IXX = 0.02;
const ARM = 0.18;
const LEVER = ARM / Math.SQRT2;
const G = 9.81;
const DRAG = 0.18;
const TAU = 0.03;
const HOVER_ROTOR = (MASS * G) / 4.0;
const HOVER_TOTAL = MASS * G;
const DT_US = 2000;
const DT_S = 0.002;
const OBS_PERIOD_US = 20000;
const GUID_PERIOD_US = 10000;
const ATT_PERIOD_US = 4000;
const TILT_MAX = (35.0 * Math.PI) / 180.0;
const CLR_LIMIT = 0.75 - 0.18;

const clip = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

function advanceMotor(f, u) {
  const r = Math.exp(-DT_S / TAU);
  const fNext = u + (f - u) * r;
  const fAvg = u + (f - u) * (TAU / DT_S) * (1.0 - r);
  return [fNext, fAvg];
}

function teacherAccel(y, vy, z, vz) {
  return [
    clip(-4.0 * y - 2.8 * vy, -4.0, 4.0),
    clip(-6.0 * (z - 2.0) - 4.0 * vz, -3.0, 3.0),
  ];
}

class SimBranch {
  constructor({ policy = 'fifo', mode = 'pd', serviceUs = 6000, compParams = [0.5032, 12.0, 1.85], biasDrift = 0.0, recal = false }) {
    this.policy = policy;
    this.mode = mode;
    this.serviceUs = serviceUs;
    this.compParams = compParams;
    this.biasDrift = biasDrift;
    this.recal = recal;
    this.reset();
  }

  reset() {
    this.tUs = 0;
    this.y = 0.0;
    this.z = 2.0;
    this.vy = 0.0;
    this.vz = 0.0;
    this.roll = 0.0;
    this.wx = 0.0;
    this.fPlus = HOVER_ROTOR;
    this.fMinus = HOVER_ROTOR;
    this.uPlus = HOVER_ROTOR;
    this.uMinus = HOVER_ROTOR;
    this.phiDes = 0.0;
    this.tDes = HOVER_TOTAL;

    this.completed = { id: -1, capUs: 0, y: 0.0, vy: 0.0, z: 2.0, vz: 0.0 };
    this.active = null;
    this.remSvcUs = 0;
    this.waiting = [];
    this.obsSeq = 0;
    this.peakQueue = 0;
    this.recalEst = 0.0;
    this.lastApplied = [0.0, 0.0];

    this.minClearanceM = CLR_LIMIT;
    this.breached = false;
    this.sigWindow = [];
    this.noiseWindow = [];
    this.quietTicks = 0;
    this.ageWindow = [];
    this.trail = [{ y: 0.0, z: 2.0 }];
  }

  step(paused, gustAccel, driftScale = 1.0) {
    const tUs = this.tUs;

    // 1. Credit preceding active service if not paused
    if (this.active !== null && !paused) {
      this.remSvcUs -= DT_US;
      if (this.remSvcUs <= 0) {
        const done = this.active;
        this.active = null;
        if (done.id > this.completed.id) {
          this.completed = done;
        }
      }
    }

    // 2. Capture at 50 Hz
    if (tUs % OBS_PERIOD_US === 0) {
      const obs = { id: this.obsSeq++, capUs: tUs, y: this.y, vy: this.vy, z: this.z, vz: this.vz };
      if (this.policy === 'latest') {
        this.waiting = [obs];
      } else {
        if (this.waiting.length < 64) this.waiting.push(obs);
      }
    }

    // 3. Dispatch if idle and unpaused
    if (this.active === null && this.waiting.length > 0 && !paused) {
      this.active = this.waiting.shift();
      this.remSvcUs = this.serviceUs;
    }

    if (this.waiting.length > this.peakQueue) this.peakQueue = this.waiting.length;

    // 4. Guidance at 100 Hz
    if (tUs % GUID_PERIOD_US === 0) {
      const c = this.completed;
      const ageS = Math.max(0.0, (tUs - c.capUs) / 1e6);
      let ay, az;

      if (this.mode === 'foundry_comp') {
        const [alpha, beta, kdS] = this.compParams;
        const tauEff = Math.min(ageS, 0.40);
        const yPred = c.y + alpha * tauEff * c.vy;
        const zPred = c.z + alpha * tauEff * c.vz;
        const atten = Math.exp(-beta * Math.max(0.0, ageS - 0.02));
        ay = clip(atten * (-4.0 * yPred - (2.8 * kdS) * c.vy), -4.0, 4.0);
        az = clip(-6.0 * (zPred - 2.0) - 4.0 * c.vz, -3.0, 3.0);
      } else {
        [ay, az] = teacherAccel(c.y, c.vy, c.z, c.vz);
      }

      if (this.biasDrift !== 0.0) {
        const activeDrift = this.biasDrift * driftScale;
        if (this.recal && ageS <= 0.04) {
          this.recalEst += 0.14 * (activeDrift - this.recalEst);
        }
        ay = clip(ay + activeDrift - this.recalEst, -4.0, 4.0);
      }

      this.lastApplied = [ay, az];
      const azTot = az + G;
      this.phiDes = clip(-Math.atan2(ay, azTot), -TILT_MAX, TILT_MAX);
      this.tDes = clip(MASS * (-ay * Math.sin(this.roll) + azTot * Math.cos(this.roll)), 0.0, 28.0);
    }

    // 5. Attitude inner loop at 250 Hz (STM32H757 tier)
    if (tUs % ATT_PERIOD_US === 0) {
      const tauX = -0.8 * Math.sin(this.roll - this.phiDes) - 0.25 * this.wx;
      this.uPlus = clip(this.tDes / 4.0 + tauX / (4.0 * LEVER), 0.0, 7.0);
      this.uMinus = clip(this.tDes / 4.0 - tauX / (4.0 * LEVER), 0.0, 7.0);
    }

    // 6. Motor lag + RK4 rigid-body step
    const [fpNext, fpAvg] = advanceMotor(this.fPlus, this.uPlus);
    const [fmNext, fmAvg] = advanceMotor(this.fMinus, this.uMinus);
    this.fPlus = fpNext;
    this.fMinus = fmNext;
    const thrust = 2.0 * (fpAvg + fmAvg);
    const torque = 2.0 * LEVER * (fpAvg - fmAvg);

    const deriv = (y, z, vy, vz, r, wx) => {
      const fy = -thrust * Math.sin(r) + MASS * gustAccel - DRAG * vy;
      const fz = thrust * Math.cos(r) - MASS * G - DRAG * vz;
      return [vy, vz, fy / MASS, fz / MASS, wx, torque / IXX];
    };

    const s0 = [this.y, this.z, this.vy, this.vz, this.roll, this.wx];
    const k1 = deriv(...s0);
    const k2 = deriv(s0[0] + 0.5 * DT_S * k1[0], s0[1] + 0.5 * DT_S * k1[1], s0[2] + 0.5 * DT_S * k1[2], s0[3] + 0.5 * DT_S * k1[3], s0[4] + 0.5 * DT_S * k1[4], s0[5] + 0.5 * DT_S * k1[5]);
    const k3 = deriv(s0[0] + 0.5 * DT_S * k2[0], s0[1] + 0.5 * DT_S * k2[1], s0[2] + 0.5 * DT_S * k2[2], s0[3] + 0.5 * DT_S * k2[3], s0[4] + 0.5 * DT_S * k2[4], s0[5] + 0.5 * DT_S * k2[5]);
    const k4 = deriv(s0[0] + DT_S * k3[0], s0[1] + DT_S * k3[1], s0[2] + DT_S * k3[2], s0[3] + DT_S * k3[3], s0[4] + DT_S * k3[4], s0[5] + DT_S * k3[5]);

    this.y = clip(s0[0] + (DT_S / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), -1.15, 1.15);
    this.z = clip(s0[1] + (DT_S / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]), 0.55, 2.95);
    this.vy = s0[2] + (DT_S / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
    this.vz = s0[3] + (DT_S / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]);
    this.roll = s0[4] + (DT_S / 6.0) * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4]);
    this.wx = s0[5] + (DT_S / 6.0) * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5]);
    this.tUs += DT_US;

    const clr = CLR_LIMIT - Math.abs(this.y);
    if (clr < this.minClearanceM) this.minClearanceM = clr;
    if (clr < 0.0) this.breached = true;

    // Rolling 100 ms peak observation age (eliminates 50 Hz sawtooth aliasing flicker in HUD)
    const instAgeMs = Math.max(0, (this.tUs - this.completed.capUs) / 1000.0);
    this.ageWindow.push(instAgeMs);
    if (this.ageWindow.length > 50) this.ageWindow.shift();

    // Rolling Directional SNR (Willsey et al. Nature Medicine 2025)
    if (this.tUs % 10000 === 0) {
      const [iy, iz] = teacherAccel(this.y, this.vy, this.z, this.vz);
      const inorm = Math.hypot(iy, iz);
      if (inorm >= 0.08) {
        this.quietTicks = 0;
        const ey = iy / inorm;
        const ez = iz / inorm;
        const proj = this.lastApplied[0] * ey + this.lastApplied[1] * ez;
        const sig = proj > 0 ? proj : 0;
        const ny = this.lastApplied[0] - sig * ey;
        const nz = this.lastApplied[1] - sig * ez;
        this.sigWindow.push(sig);
        this.noiseWindow.push(ny * ny + nz * nz);
        if (this.sigWindow.length > 40) {
          this.sigWindow.shift();
          this.noiseWindow.shift();
        }
      } else {
        this.quietTicks += 1;
        if (this.quietTicks > 120) {
          this.sigWindow.length = 0;
          this.noiseWindow.length = 0;
        }
      }
      this.trail.push({ y: this.y, z: this.z });
      if (this.trail.length > 140) this.trail.shift();
    }
  }

  getClearanceM() {
    return CLR_LIMIT - Math.abs(this.y);
  }

  getAgeMs() {
    if (!this.ageWindow.length) return this.serviceUs / 1000.0;
    let mx = 0;
    for (let i = 0; i < this.ageWindow.length; i++) {
      if (this.ageWindow[i] > mx) mx = this.ageWindow[i];
    }
    return mx;
  }

  getRollingDSNR() {
    if (this.sigWindow.length < 3) return null;
    const meanS = this.sigWindow.reduce((a, b) => a + b, 0) / this.sigWindow.length;
    const rmsN = Math.sqrt(this.noiseWindow.reduce((a, b) => a + b, 0) / this.noiseWindow.length);
    return Math.min(25.0, meanS / Math.max(rmsN, 0.02));
  }
}

const QUAL_STAGES = [
  {
    id: 1,
    name: 'Stage 1 · Nominal Gust + Orin Jitter',
    desc: '3.0 m/s² crosswind gust with a brief 180 ms Orin perception stall. Baseline flight-envelope verification.',
    gustPeak: 3.0,
    gustStartUs: 600000,
    gustDurUs: 800000,
    stallStartUs: 1300000,
    stallDurUs: 180000,
    biasDrift: 0.0,
    requireInt8: false,
    horizonUs: 4600000,
  },
  {
    id: 2,
    name: 'Stage 2 · Orin 500 ms Thermal Stall',
    desc: 'Full 500 ms GPU contention stall during gust recovery. Unguarded FIFO drains stale frames past the wall.',
    gustPeak: 3.0,
    gustStartUs: 600000,
    gustDurUs: 800000,
    stallStartUs: 1300000,
    stallDurUs: 500000,
    biasDrift: 0.0,
    requireInt8: false,
    horizonUs: 5000000,
  },
  {
    id: 3,
    name: 'Stage 3 · Contested Corridor + Silent Drift (4 ms INT8 Budget)',
    desc: '3.15 m/s² gust + 480 ms stall + −0.42 m/s² uncalibrated decoder bias drift under a strict ≤4 ms Orin compute budget.',
    gustPeak: 3.15,
    gustStartUs: 600000,
    gustDurUs: 800000,
    stallStartUs: 1300000,
    stallDurUs: 480000,
    biasDrift: -0.42,
    requireInt8: true,
    horizonUs: 5200000,
  },
];

export class LiveFlightLab {
  constructor(rootEl, compParams = [0.5032, 12.0, 1.85]) {
    this.root = rootEl;
    this.compParams = compParams;
    this.scene = null;
    this.rafId = null;
    this.active = false;
    this.holdingStall = false;
    this.manualStallUntilUs = 0;
    this.manualGustStartUs = -1;
    this.manualGustPeak = 3.0;

    this.cfg = {
      policy: 'fifo',       // 'fifo' | 'latest' | 'foundry'
      precision: 'fp32',    // 'fp32' (6 ms) | 'int8' (4 ms)
      biasDrift: 0.0,
      recal: false,
    };

    this.qualMode = null;   // active stage object or null (free sandbox)
    this.qualPassed = new Set();

    this.refBranch = new SimBranch({ policy: 'latest', mode: 'pd', serviceUs: 6000 });
    this.candBranch = this._makeCandBranch();

    this._bindDom();
    this._mountScene();
    this._updateBudgetUI();
    this._startLoop();
  }

  _makeCandBranch() {
    const isFoundry = this.cfg.policy === 'foundry';
    const serviceUs = this.cfg.precision === 'int8' ? 4000 : 6000;
    return new SimBranch({
      policy: isFoundry ? 'fifo' : this.cfg.policy,
      mode: isFoundry ? 'foundry_comp' : 'pd',
      serviceUs,
      compParams: this.compParams,
      biasDrift: this.qualMode ? this.qualMode.biasDrift : this.cfg.biasDrift,
      recal: this.cfg.recal,
    });
  }

  _mountScene() {
    const host = this.root.querySelector('#lab-3d-host');
    if (!host) return;
    this.scene = new CorridorScene3D(host);
    this.scene.setPlaying(true);
    this.root.querySelectorAll('[data-lab-cam]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.root.querySelectorAll('[data-lab-cam]').forEach((b) => b.classList.remove('is-active'));
        btn.classList.add('is-active');
        this.scene.setPreset(btn.dataset.labCam);
      });
    });
  }

  _bindDom() {
    const $ = (sel) => this.root.querySelector(sel);

    this.els = {
      clrNum: $('#lab-clr-num'),
      clrKicker: $('#lab-clr-kicker'),
      refClr: $('#lab-ref-clr'),
      queueStat: $('#lab-queue-stat'),
      ageStat: $('#lab-age-stat'),
      dsnrStat: $('#lab-dsnr-stat'),
      minClrStat: $('#lab-min-clr'),
      statusPill: $('#lab-status-pill'),
      gustPill: $('#lab-gust-pill'),
      stallPill: $('#lab-stall-pill'),
      budgetBar: $('#lab-budget-fill'),
      budgetText: $('#lab-budget-text'),
      driftSlider: $('#lab-drift-slider'),
      driftVal: $('#lab-drift-val'),
      recalToggle: $('#lab-recal-toggle'),
      verdictBox: $('#lab-qual-verdict'),
      qualCount: $('#lab-qual-count'),
    };

    // Policy selector
    this.root.querySelectorAll('[data-lab-policy]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.cfg.policy = btn.dataset.labPolicy;
        this.root.querySelectorAll('[data-lab-policy]').forEach((b) => b.classList.toggle('is-active', b === btn));
        this._applyLiveConfig();
      });
    });

    // Precision selector (FP32 vs INT8)
    this.root.querySelectorAll('[data-lab-prec]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.cfg.precision = btn.dataset.labPrec;
        this.root.querySelectorAll('[data-lab-prec]').forEach((b) => b.classList.toggle('is-active', b === btn));
        this._applyLiveConfig();
      });
    });

    // Silent bias drift slider
    if (this.els.driftSlider) {
      this.els.driftSlider.addEventListener('input', () => {
        this.cfg.biasDrift = -Number(this.els.driftSlider.value);
        this.els.driftVal.textContent = `${this.cfg.biasDrift.toFixed(2)} m/s²`;
        if (!this.qualMode) this.candBranch.biasDrift = this.cfg.biasDrift;
      });
    }

    // ReFIT zero-mean drift guard toggle
    if (this.els.recalToggle) {
      this.els.recalToggle.addEventListener('change', () => {
        this.cfg.recal = this.els.recalToggle.checked;
        this.candBranch.recal = this.cfg.recal;
        if (!this.cfg.recal) this.candBranch.recalEst = 0.0;
        this._updateBudgetUI();
      });
    }

    // Hold-to-stall button
    const holdBtn = $('#lab-hold-stall');
    if (holdBtn) {
      const startHold = (e) => { e.preventDefault(); this.holdingStall = true; holdBtn.classList.add('is-engaged'); };
      const endHold = () => { this.holdingStall = false; holdBtn.classList.remove('is-engaged'); };
      holdBtn.addEventListener('pointerdown', startHold);
      window.addEventListener('pointerup', endHold);
      holdBtn.addEventListener('pointerleave', endHold);
    }

    // Preset burst buttons
    this.root.querySelectorAll('[data-lab-stall-ms]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (this.qualMode) this._exitQualMode();
        const ms = Number(btn.dataset.labStallMs);
        this.manualStallUntilUs = Math.max(this.manualStallUntilUs, this.candBranch.tUs) + ms * 1000;
      });
    });

    // Gust button
    const gustBtn = $('#lab-fire-gust');
    if (gustBtn) {
      gustBtn.addEventListener('click', () => {
        if (this.qualMode) this._exitQualMode();
        this.manualGustStartUs = this.candBranch.tUs;
        this.manualGustPeak = 3.0;
      });
    }

    // Combo button: Gust + 500 ms Stall (one-click live reproduction of the paradox!)
    const comboBtn = $('#lab-fire-paradox');
    if (comboBtn) {
      comboBtn.addEventListener('click', () => {
        this._exitQualMode();
        this.resetSandbox();
        this.manualGustStartUs = 200000;
        this.manualGustPeak = 3.0;
        this.manualStallUntilUs = 0;
        this._scheduledStall = { startUs: 900000, endUs: 1400000 };
      });
    }

    // Reset button
    const resetBtn = $('#lab-reset-btn');
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        this._exitQualMode();
        this.resetSandbox();
      });
    }

    // 3-Stage Aleph Qualification buttons
    this.root.querySelectorAll('[data-qual-stage]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sid = Number(btn.dataset.qualStage);
        const stage = QUAL_STAGES.find((s) => s.id === sid);
        if (stage) this._startQualStage(stage);
      });
    });
  }

  _applyLiveConfig() {
    const isFoundry = this.cfg.policy === 'foundry';
    this.candBranch.policy = isFoundry ? 'fifo' : this.cfg.policy;
    this.candBranch.mode = isFoundry ? 'foundry_comp' : 'pd';
    this.candBranch.serviceUs = this.cfg.precision === 'int8' ? 4000 : 6000;
    this.candBranch.recal = this.cfg.recal;
    if (!this.cfg.recal) this.candBranch.recalEst = 0.0;
    this._updateBudgetUI();
  }

  _updateBudgetUI() {
    const isInt8 = this.cfg.precision === 'int8';
    const svcMs = isInt8 ? 4.0 : 6.0;
    const extraMs = this.cfg.recal ? 0.3 : 0.0;
    const totalMs = svcMs + 0.4 + extraMs; // + 0.4 ms elodin-db IPC
    const pct = Math.min(100, (totalMs / 20.0) * 100);
    const kb = isInt8 ? '3.8 KB INT8' : '13.4 KB FP32';
    if (this.els.budgetBar) this.els.budgetBar.style.width = `${pct.toFixed(1)}%`;
    if (this.els.budgetText) {
      this.els.budgetText.textContent = `${totalMs.toFixed(1)} / 20.0 ms Orin frame (${pct.toFixed(0)}%) · ${kb}`;
    }
  }

  resetSandbox() {
    this._scheduledStall = null;
    this.manualStallUntilUs = 0;
    this.manualGustStartUs = -1;
    this.refBranch.reset();
    this.candBranch = this._makeCandBranch();
    if (this.els.verdictBox) this.els.verdictBox.hidden = true;
  }

  _exitQualMode() {
    this.qualMode = null;
    this.root.querySelectorAll('[data-qual-stage]').forEach((b) => b.classList.remove('is-running'));
  }

  _startQualStage(stage) {
    this.qualMode = stage;
    this._scheduledStall = null;
    this.manualStallUntilUs = 0;
    this.manualGustStartUs = -1;
    this.refBranch.reset();
    this.candBranch = this._makeCandBranch();
    this.candBranch.biasDrift = stage.biasDrift;

    this.root.querySelectorAll('[data-qual-stage]').forEach((b) => {
      b.classList.toggle('is-running', Number(b.dataset.qualStage) === stage.id);
    });
    if (this.els.verdictBox) {
      this.els.verdictBox.hidden = false;
      this.els.verdictBox.className = 'lab-verdict is-pending';
      this.els.verdictBox.innerHTML = `<strong>Running ${stage.name}</strong><span>${stage.desc}</span><div class="lab-qual-track"><div class="lab-qual-fill" id="lab-qual-fill" style="width:0%"></div></div>`;
    }
  }

  _finishQualStage() {
    const st = this.qualMode;
    this._exitQualMode();
    const minMm = this.candBranch.minClearanceM * 1000.0;
    const budgetOk = !st.requireInt8 || this.cfg.precision === 'int8';
    const clrOk = minMm > 2.0;
    const passed = clrOk && budgetOk;

    if (passed) {
      this.qualPassed.add(st.id);
      const btn = this.root.querySelector(`[data-qual-stage="${st.id}"]`);
      if (btn) btn.classList.add('is-qualified');
    }
    if (this.els.qualCount) {
      const n = this.qualPassed.size;
      this.els.qualCount.textContent = n === 3 ? '3 / 3 ALEPH CERTIFIED' : `${n} / 3 stages qualified`;
      this.els.qualCount.classList.toggle('is-certified', n === 3);
    }

    let diagnosis;
    if (passed) {
      diagnosis = `QUALIFIED: Min clearance +${minMm.toFixed(1)} mm, peak backlog ${this.candBranch.peakQueue} frames.`;
    } else if (!clrOk && this.cfg.policy === 'fifo') {
      diagnosis = `MARGIN BREACH (${minMm.toFixed(1)} mm): FIFO drained ${this.candBranch.peakQueue} stale frames after recovery. Switch to Latest-pending or Foundry Age-Comp.`;
    } else if (!clrOk && st.biasDrift !== 0 && !this.cfg.recal) {
      diagnosis = `MARGIN BREACH (${minMm.toFixed(1)} mm): Uncalibrated silent bias drift (${st.biasDrift} m/s²) eroded margin. Enable Zero-Mean Drift Guard (ReFIT).`;
    } else if (!budgetOk) {
      diagnosis = `BUDGET EXCEEDED: Clearance passed (+${minMm.toFixed(1)} mm), but FP32 (6 ms) exceeds Stage 3's ≤4 ms Orin compute budget. Quantize to INT8.`;
    } else {
      diagnosis = `MARGIN BREACH (${minMm.toFixed(1)} mm): Tune queue policy, INT8 precision, and Zero-Mean Drift Guard.`;
    }

    if (this.els.verdictBox) {
      this.els.verdictBox.hidden = false;
      this.els.verdictBox.className = `lab-verdict ${passed ? 'is-pass' : 'is-fail'}`;
      this.els.verdictBox.innerHTML = `<strong>${passed ? 'QUALIFIED' : 'MARGIN BREACH'} · ${st.name}</strong><span>${diagnosis}</span>`;
    }
  }

  setActive(isActive) {
    this.active = isActive;
    if (isActive && this.scene) {
      this.scene.resize();
    }
  }

  _startLoop() {
    let lastHudMs = 0;
    const stepFrame = (nowMs) => {
      this.rafId = requestAnimationFrame(stepFrame);
      if (!this.active || document.hidden) return;

      // Advance 10 x 2 ms = 20 ms simulated time per 60 fps frame (~1.2x real time)
      const substeps = this.qualMode ? 12 : 8;
      let paused = false;
      let gust = 0.0;

      for (let i = 0; i < substeps; i++) {
        const tUs = this.candBranch.tUs;
        if (this.qualMode) {
          const st = this.qualMode;
          paused = tUs >= st.stallStartUs && tUs < st.stallStartUs + st.stallDurUs;
          if (tUs >= st.gustStartUs && tUs <= st.gustStartUs + st.gustDurUs) {
            const s = Math.sin((Math.PI * (tUs - st.gustStartUs)) / st.gustDurUs);
            gust = st.gustPeak * s * s;
          } else {
            gust = 0.0;
          }
          const driftScale = clip(tUs / 1200000.0, 0.0, 1.0);
          this.refBranch.step(paused, gust, 0.0);
          this.candBranch.step(paused, gust, driftScale);
          if (this.candBranch.tUs >= st.horizonUs) {
            this._finishQualStage();
            break;
          }
        } else {
          const schedPaused = this._scheduledStall && tUs >= this._scheduledStall.startUs && tUs < this._scheduledStall.endUs;
          paused = this.holdingStall || tUs < this.manualStallUntilUs || Boolean(schedPaused);
          if (this.manualGustStartUs >= 0 && tUs >= this.manualGustStartUs && tUs <= this.manualGustStartUs + 800000) {
            const s = Math.sin((Math.PI * (tUs - this.manualGustStartUs)) / 800000.0);
            gust = this.manualGustPeak * s * s;
          } else {
            gust = 0.0;
          }
          this.refBranch.step(paused, gust, 0.0);
          this.candBranch.step(paused, gust, 1.0);
        }
      }

      if (this.scene) {
        this.scene.updateFrame(this.candBranch.tUs, {
          ref: { y: this.refBranch.y, z: this.refBranch.z, roll: this.refBranch.roll },
          cand: { y: this.candBranch.y, z: this.candBranch.z, roll: this.candBranch.roll },
          repair: null,
          gustRatio: clip(gust / 3.0, 0, 1),
        });
        this.scene.setLiveTrails(this.refBranch.trail, this.candBranch.trail);
      }

      if (nowMs - lastHudMs >= 64) {
        lastHudMs = nowMs;
        this._renderReadouts(paused, gust);
      }
    };
    this.rafId = requestAnimationFrame(stepFrame);
  }

  _renderReadouts(paused, gust) {
    const clrMm = this.candBranch.getClearanceM() * 1000.0;
    const refMm = this.refBranch.getClearanceM() * 1000.0;
    const minMm = this.candBranch.minClearanceM * 1000.0;
    const ageMs = this.candBranch.getAgeMs();
    const dsnr = this.candBranch.getRollingDSNR();
    const policyLabel =
      this.cfg.policy === 'foundry' ? 'FOUNDRY COMP' : this.cfg.policy === 'latest' ? 'LATEST' : 'FIFO';

    if (this.els.clrNum) {
      this.els.clrNum.textContent = `${clrMm >= 0 ? '+' : ''}${clrMm.toFixed(1)}`;
      this.els.clrNum.classList.toggle('is-breach', clrMm < 0);
    }
    if (this.els.clrKicker) {
      this.els.clrKicker.textContent = `${policyLabel} (${this.cfg.precision.toUpperCase()}) · t = ${(this.candBranch.tUs / 1e6).toFixed(2)} s`;
    }
    if (this.els.refClr) this.els.refClr.textContent = `${refMm >= 0 ? '+' : ''}${refMm.toFixed(1)} mm`;
    if (this.els.queueStat) this.els.queueStat.textContent = `${this.candBranch.waiting.length} frames`;
    if (this.els.ageStat) this.els.ageStat.textContent = `${ageMs.toFixed(0)} ms`;
    if (this.els.dsnrStat) this.els.dsnrStat.textContent = dsnr !== null ? dsnr.toFixed(2) : '—';
    if (this.els.minClrStat) {
      this.els.minClrStat.textContent = `${minMm >= 0 ? '+' : ''}${minMm.toFixed(1)} mm`;
      this.els.minClrStat.style.color = minMm < 0 ? 'var(--cand)' : 'var(--ref)';
    }
    if (this.els.gustPill) this.els.gustPill.hidden = gust < 0.08;
    if (this.els.stallPill) this.els.stallPill.hidden = !paused;
    if (this.els.statusPill) {
      if (this.qualMode) {
        const fill = this.root.querySelector('#lab-qual-fill');
        if (fill) {
          const pct = Math.min(100, (this.candBranch.tUs / this.qualMode.horizonUs) * 100);
          fill.style.width = `${pct.toFixed(0)}%`;
        }
      }
      if (paused) {
        this.els.statusPill.textContent = 'ORIN GPU STALLED';
        this.els.statusPill.className = 'phase-pill is-warn';
      } else if (this.candBranch.waiting.length > 1) {
        this.els.statusPill.textContent = `DRAINING BACKLOG (${this.candBranch.waiting.length})`;
        this.els.statusPill.className = 'phase-pill is-danger';
      } else if (clrMm < 0) {
        this.els.statusPill.textContent = 'CORRIDOR BREACH';
        this.els.statusPill.className = 'phase-pill is-danger';
      } else {
        this.els.statusPill.textContent = this.qualMode ? `QUALIFYING STAGE ${this.qualMode.id}` : 'LIVE 500 HZ SANDBOX';
        this.els.statusPill.className = 'phase-pill';
      }
    }
  }
}
