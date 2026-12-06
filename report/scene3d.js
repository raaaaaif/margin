/**
 * MARGIN: Recovery Window — Frontier Three.js 3D Flight Corridor Viewport
 * 100% offline ES module (local MIT Three.js r172 + OrbitControls, zero CDN calls).
 *
 * Coordinate mapping (Elodin ENU -> Three.js Y-up):
 *   Elodin y (lateral, [-0.75, +0.75] m) -> Three.js +X (left = -0.75, right = +0.75)
 *   Elodin z (altitude, [0.50, 3.00] m)  -> Three.js +Y (up)
 *   Elodin x (depth, planar = 0.0 m)     -> Three.js +Z (depth toward viewer)
 *   Elodin roll_rad (around +x)          -> Three.js rotation.z = +roll_rad
 *     (body thrust (0,1,0) rotates to (-sin(roll), cos(roll), 0), matching Elodin world_linear y = -T*sin(roll))
 */

import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';

const COLORS = {
  bg: 0x10171c,
  floor: 0x131c22,
  gridMajor: 0x2a3b45,
  gridMinor: 0x1c2830,
  wallAmber: 0xeca739,
  wallGlass: 0xd9962b,
  limitSlate: 0x627785,
  refEmerald: 0x3bd6a7,
  candCoral: 0xf46b5a,
  repairIndigo: 0x9b8cff,
  breachRed: 0xf45d4c,
  gustCyan: 0x8cc8db,
  driftAmber: 0xf2b544,
  frameDark: 0x202b33,
  frameMetal: 0x455561,
};

const PRESETS = {
  '3d': {
    pos: new THREE.Vector3(0.58, 2.26, 3.36),
    target: new THREE.Vector3(-0.32, 1.90, 0.0),
    depthScale: 1.0,
    label: '3D Perspective · ±0.75 m walls',
  },
  yz: {
    pos: new THREE.Vector3(-0.26, 1.92, 3.55),
    target: new THREE.Vector3(-0.26, 1.92, 0.0),
    depthScale: 0.0,
    label: 'Y-Z Cross-Section · parallax-free',
  },
  top: {
    pos: new THREE.Vector3(-0.18, 4.45, 0.42),
    target: new THREE.Vector3(-0.18, 1.88, 0.0),
    depthScale: 1.0,
    label: 'Overhead Track · lateral drift',
  },
  breach: {
    pos: new THREE.Vector3(-0.48, 2.04, 1.72),
    target: new THREE.Vector3(-0.74, 1.94, -0.05),
    depthScale: 0.35,
    label: 'Breach Close-Up · -0.75 m wall',
  },
};

function makeLabelTexture(text, colorHex, bgHex = 'rgba(16,23,28,0.72)') {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (bgHex) {
    ctx.fillStyle = bgHex;
    ctx.fillRect(8, 10, 240, 44);
    ctx.strokeStyle = colorHex;
    ctx.lineWidth = 2;
    ctx.strokeRect(8, 10, 240, 44);
  }
  ctx.font = '600 24px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = colorHex;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 128, 33);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function makeLabelSprite(text, colorHex, scaleX = 0.36, scaleY = 0.09, bgHex = 'rgba(16,23,28,0.78)') {
  const tex = makeLabelTexture(text, colorHex, bgHex);
  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    depthWrite: false,
    depthTest: true,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(scaleX, scaleY, 1);
  return sprite;
}

/** Build an articulated 3D quadrotor spanning exact 0.36 m (2 * 0.18 m exclusion radius). */
function createQuadrotorUnit(accentHex, isGhost = false) {
  const group = new THREE.Group();
  const baseOpacity = isGhost ? 0.42 : 1.0;

  const accentMat = new THREE.MeshStandardMaterial({
    color: accentHex,
    roughness: 0.36,
    metalness: 0.28,
    emissive: accentHex,
    emissiveIntensity: isGhost ? 0.24 : 0.16,
    transparent: isGhost,
    opacity: baseOpacity,
  });
  const bodyMat = new THREE.MeshStandardMaterial({
    color: isGhost ? accentHex : COLORS.frameDark,
    roughness: 0.48,
    metalness: 0.55,
    transparent: isGhost,
    opacity: isGhost ? 0.35 : 1.0,
  });
  const metalMat = new THREE.MeshStandardMaterial({
    color: COLORS.frameMetal,
    roughness: 0.35,
    metalness: 0.72,
    transparent: isGhost,
    opacity: isGhost ? 0.35 : 1.0,
  });

  // Central avionics fuselage + payload sled
  const core = new THREE.Mesh(new THREE.BoxGeometry(0.115, 0.036, 0.092), bodyMat);
  group.add(core);

  const canopy = new THREE.Mesh(new THREE.BoxGeometry(0.088, 0.016, 0.068), accentMat);
  canopy.position.set(0, 0.022, 0);
  group.add(canopy);

  const battery = new THREE.Mesh(new THREE.BoxGeometry(0.072, 0.022, 0.052), metalMat);
  battery.position.set(0, -0.026, 0);
  group.add(battery);

  // Precision X-frame arms extending to radius 0.155 m (+ rotor discs reaching 0.18 m envelope)
  const armLen = 0.295;
  const armGeo = new THREE.BoxGeometry(armLen, 0.011, 0.014);
  for (const angle of [Math.PI / 4, -Math.PI / 4]) {
    const arm = new THREE.Mesh(armGeo, bodyMat);
    arm.rotation.y = angle;
    group.add(arm);
  }

  // Lateral crossbar accent rail for razor-sharp roll readability in Y-Z cross-section
  const rollBar = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.008, 0.008), accentMat);
  rollBar.position.set(0, 0.009, 0);
  group.add(rollBar);

  // Four brushless motor pods + translucent swept rotor discs
  const rotors = [];
  const motorGeo = new THREE.CylinderGeometry(0.015, 0.017, 0.024, 16);
  const discGeo = new THREE.CircleGeometry(0.072, 28);
  discGeo.rotateX(-Math.PI / 2);
  const rimGeo = new THREE.TorusGeometry(0.072, 0.0026, 8, 28);
  rimGeo.rotateX(Math.PI / 2);
  const bladeGeo = new THREE.BoxGeometry(0.136, 0.002, 0.011);

  const discMat = new THREE.MeshBasicMaterial({
    color: accentHex,
    transparent: true,
    opacity: isGhost ? 0.12 : 0.20,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const rimMat = new THREE.MeshBasicMaterial({
    color: accentHex,
    transparent: true,
    opacity: isGhost ? 0.35 : 0.72,
  });
  const bladeMat = new THREE.MeshBasicMaterial({
    color: 0xdbe5eb,
    transparent: true,
    opacity: isGhost ? 0.22 : 0.55,
  });

  const offsets = [
    [-0.104, 0.104],
    [0.104, 0.104],
    [-0.104, -0.104],
    [0.104, -0.104],
  ];
  for (let i = 0; i < offsets.length; i++) {
    const [ox, oz] = offsets[i];
    const pod = new THREE.Mesh(motorGeo, metalMat);
    pod.position.set(ox, 0.011, oz);
    group.add(pod);

    const rotorHolder = new THREE.Group();
    rotorHolder.position.set(ox, 0.026, oz);

    const disc = new THREE.Mesh(discGeo, discMat);
    rotorHolder.add(disc);
    const rim = new THREE.Mesh(rimGeo, rimMat);
    rotorHolder.add(rim);
    const blade = new THREE.Mesh(bladeGeo, bladeMat);
    blade.rotation.y = i * 0.7;
    rotorHolder.add(blade);

    group.add(rotorHolder);
    rotors.push({ holder: rotorHolder, blade, dir: i % 2 === 0 ? 1 : -1 });
  }

  // Subtle body-axis thrust orientation needle (upward normal)
  const thrustLineGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0.03, 0),
    new THREE.Vector3(0, 0.17, 0),
  ]);
  const thrustLine = new THREE.Line(
    thrustLineGeo,
    new THREE.LineBasicMaterial({
      color: accentHex,
      transparent: true,
      opacity: isGhost ? 0.35 : 0.72,
    }),
  );
  group.add(thrustLine);

  // True-scale 0.18 m exclusion envelope (translucent sphere + crisp equatorial Y-Z ring)
  const envelopeGroup = new THREE.Group();
  const sphereGeo = new THREE.SphereGeometry(0.18, 24, 18);
  const sphereMat = new THREE.MeshBasicMaterial({
    color: accentHex,
    transparent: true,
    opacity: isGhost ? 0.045 : 0.085,
    depthWrite: false,
    side: THREE.FrontSide,
  });
  envelopeGroup.add(new THREE.Mesh(sphereGeo, sphereMat));

  const ringYZ = new THREE.Mesh(
    new THREE.TorusGeometry(0.18, isGhost ? 0.0022 : 0.0036, 10, 64),
    new THREE.MeshBasicMaterial({
      color: accentHex,
      transparent: true,
      opacity: isGhost ? 0.45 : 0.88,
    }),
  );
  envelopeGroup.add(ringYZ);

  const ringXZ = new THREE.Mesh(
    new THREE.TorusGeometry(0.18, 0.0018, 8, 48),
    new THREE.MeshBasicMaterial({
      color: accentHex,
      transparent: true,
      opacity: isGhost ? 0.16 : 0.28,
    }),
  );
  ringXZ.rotation.x = Math.PI / 2;
  envelopeGroup.add(ringXZ);

  group.add(envelopeGroup);

  return { group, rotors, envelopeGroup, accentMat, ringYZ };
}

export class CorridorScene3D {
  constructor(containerEl, opts = {}) {
    this.container = containerEl;
    this.onPresetChange = opts.onPresetChange || (() => {});
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.webglReady = false;
    this.disposed = false;

    this.presetKey = '3d';
    this.depthScale = PRESETS['3d'].depthScale;
    this.targetDepthScale = PRESETS['3d'].depthScale;
    this.camLerp = null;

    this.showEnvelopes = true;
    this.showTrails = true;
    this.showRepair = false;
    this.isPlaying = false;

    this.caseData = null;
    this.cursorUs = 5_214_000;
    this.simState = {
      ref: { y: 0, z: 2.0, roll: 0, clearance: 0.57 },
      cand: { y: 0, z: 2.0, roll: 0, clearance: 0.57 },
      repair: null,
      gustRatio: 0,
    };

    this._initRenderer();
    if (this.webglReady) {
      this._buildEnvironment();
      this._buildVehicles();
      this._buildTrailsAndTether();
      this._buildGustField();
      this._setupResize();
      this._startLoop();
    } else {
      this._initFallbackCanvas();
    }
  }

  _initRenderer() {
    try {
      this.renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: 'high-performance',
      });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.setClearColor(COLORS.bg, 1);
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.08;
      this.renderer.domElement.className = 'viewport-webgl-canvas';
      this.renderer.domElement.setAttribute('aria-label', 'Interactive 3D flight corridor visualization');

      const w = Math.max(320, this.container.clientWidth || 760);
      const h = Math.max(320, this.container.clientHeight || 520);
      this.renderer.setSize(w, h, false);
      this.container.appendChild(this.renderer.domElement);

      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(COLORS.bg);
      this.scene.fog = new THREE.FogExp2(COLORS.bg, 0.048);

      this.camera = new THREE.PerspectiveCamera(40, w / h, 0.05, 40);
      this.camera.position.copy(PRESETS['3d'].pos);

      this.controls = new OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.08;
      this.controls.enablePan = true;
      this.controls.minDistance = 0.9;
      this.controls.maxDistance = 8.5;
      this.controls.maxPolarAngle = Math.PI * 0.62;
      this.controls.target.copy(PRESETS['3d'].target);
      this.controls.update();

      // Studio lighting: crisp architectural legibility without neon glare
      const hemi = new THREE.HemisphereLight(0xd9e8f2, 0x152028, 1.05);
      this.scene.add(hemi);

      const key = new THREE.DirectionalLight(0xfffaf2, 1.55);
      key.position.set(2.4, 4.6, 3.2);
      this.scene.add(key);

      const rim = new THREE.DirectionalLight(0x7db3cc, 0.65);
      rim.position.set(-2.6, 2.2, -2.5);
      this.scene.add(rim);

      this.webglReady = true;
    } catch (_err) {
      this.webglReady = false;
    }
  }

  _initFallbackCanvas() {
    const canvas = document.createElement('canvas');
    canvas.className = 'viewport-webgl-canvas';
    canvas.width = 960;
    canvas.height = 600;
    this.fallbackCanvas = canvas;
    this.container.appendChild(canvas);
  }

  _buildEnvironment() {
    const env = new THREE.Group();

    // Calibrated test-bay floor at z = 0.50 m (altitude floor)
    const floorY = 0.50;
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(3.8, 3.2),
      new THREE.MeshStandardMaterial({
        color: COLORS.floor,
        roughness: 0.9,
        metalness: 0.15,
      }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(0, floorY - 0.002, 0);
    env.add(floor);

    // Metric grid on floor (0.25 m pitch)
    const gridPts = [];
    const gridMajorPts = [];
    for (let x = -1.5; x <= 1.501; x += 0.25) {
      const target = Math.abs(x % 0.75) < 0.01 ? gridMajorPts : gridPts;
      target.push(new THREE.Vector3(x, floorY, -1.1), new THREE.Vector3(x, floorY, 1.1));
    }
    for (let z = -1.0; z <= 1.001; z += 0.25) {
      const target = Math.abs(z) < 0.01 ? gridMajorPts : gridPts;
      target.push(new THREE.Vector3(-1.5, floorY, z), new THREE.Vector3(1.5, floorY, z));
    }
    env.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(gridPts),
        new THREE.LineBasicMaterial({ color: COLORS.gridMinor, transparent: true, opacity: 0.75 }),
      ),
    );
    env.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(gridMajorPts),
        new THREE.LineBasicMaterial({ color: COLORS.gridMajor, transparent: true, opacity: 0.9 }),
      ),
    );

    // Hover nominal target crosshair at (y=0, z=2.0 m)
    const targetRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.06, 0.0022, 8, 36),
      new THREE.MeshBasicMaterial({ color: 0x7b93a3, transparent: true, opacity: 0.55 }),
    );
    targetRing.position.set(0, 2.0, 0);
    env.add(targetRing);

    const centerAxis = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, floorY, 0),
        new THREE.Vector3(0, 3.0, 0),
      ]),
      new THREE.LineDashedMaterial({
        color: 0x455a67,
        dashSize: 0.06,
        gapSize: 0.05,
        transparent: true,
        opacity: 0.65,
      }),
    );
    centerAxis.computeLineDistances();
    env.add(centerAxis);

    // Corridor boundary planes at y = +/- 0.75 m, z in [0.50, 3.00] m
    const wallHeight = 2.50;
    const wallDepth = 1.50;
    const wallCenterY = 1.75;

    this.breachPanels = {};
    for (const sign of [-1, 1]) {
      const wx = sign * 0.75;
      const wallGroup = new THREE.Group();
      wallGroup.position.set(wx, wallCenterY, 0);

      // Smoked architectural amber glass plane
      const glass = new THREE.Mesh(
        new THREE.PlaneGeometry(wallDepth, wallHeight),
        new THREE.MeshBasicMaterial({
          color: COLORS.wallGlass,
          transparent: true,
          opacity: 0.065,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );
      glass.rotation.y = Math.PI / 2;
      wallGroup.add(glass);

      // Crisp rectangular frame + altitude tick lines every 0.5 m
      const framePts = [];
      const hd = wallDepth / 2;
      const hh = wallHeight / 2;
      // Vertical edge stanchions
      framePts.push(new THREE.Vector3(0, -hh, -hd), new THREE.Vector3(0, hh, -hd));
      framePts.push(new THREE.Vector3(0, -hh, hd), new THREE.Vector3(0, hh, hd));
      // Horizontal rails at z = 0.5, 1.0, 1.5, 2.0, 2.5, 3.0 m
      for (let zVal = 0.5; zVal <= 3.001; zVal += 0.5) {
        const ly = zVal - wallCenterY;
        framePts.push(new THREE.Vector3(0, ly, -hd), new THREE.Vector3(0, ly, hd));
      }
      wallGroup.add(
        new THREE.LineSegments(
          new THREE.BufferGeometry().setFromPoints(framePts),
          new THREE.LineBasicMaterial({
            color: COLORS.wallAmber,
            transparent: true,
            opacity: 0.42,
          }),
        ),
      );

      // Bold primary front-edge ochre rail
      const frontRail = new THREE.Mesh(
        new THREE.BoxGeometry(0.011, wallHeight, 0.011),
        new THREE.MeshBasicMaterial({ color: COLORS.wallAmber, transparent: true, opacity: 0.9 }),
      );
      frontRail.position.set(0, 0, hd);
      wallGroup.add(frontRail);

      // Wall coordinate badge at base
      const lbl = makeLabelSprite(
        sign < 0 ? '-0.75 m WALL' : '+0.75 m WALL',
        '#ECA739',
        0.42,
        0.105,
        'rgba(16,23,28,0.82)',
      );
      lbl.position.set(0, -hh + 0.09, hd + 0.04);
      wallGroup.add(lbl);

      // Dynamic breach impact plane & contact ring (lights up strictly when FIFO clearance < 0)
      const breachGlow = new THREE.Mesh(
        new THREE.PlaneGeometry(wallDepth * 0.94, 0.62),
        new THREE.MeshBasicMaterial({
          color: COLORS.breachRed,
          transparent: true,
          opacity: 0.0,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );
      breachGlow.rotation.y = Math.PI / 2;
      breachGlow.position.set(sign * -0.003, 0.25, 0);
      wallGroup.add(breachGlow);

      const breachRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.18, 0.006, 10, 48),
        new THREE.MeshBasicMaterial({
          color: COLORS.breachRed,
          transparent: true,
          opacity: 0.0,
        }),
      );
      breachRing.rotation.y = Math.PI / 2;
      breachRing.position.set(sign * -0.004, 0.25, 0);
      wallGroup.add(breachRing);

      this.breachPanels[sign < 0 ? 'minus' : 'plus'] = {
        glow: breachGlow,
        ring: breachRing,
        wallCenterY,
      };
      env.add(wallGroup);

      // +/- 0.57 m center-excursion limit dashed guide
      const limX = sign * 0.57;
      const limLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(limX, floorY, 0),
          new THREE.Vector3(limX, 3.0, 0),
        ]),
        new THREE.LineDashedMaterial({
          color: COLORS.limitSlate,
          dashSize: 0.05,
          gapSize: 0.05,
          transparent: true,
          opacity: 0.5,
        }),
      );
      limLine.computeLineDistances();
      env.add(limLine);
    }

    // Subtle altitude scale ticks on right rear stanchion
    for (const alt of [1.0, 2.0, 3.0]) {
      const s = makeLabelSprite(`${alt.toFixed(1)} m`, '#93A6B2', 0.22, 0.055, null);
      s.position.set(0.92, alt, -0.72);
      env.add(s);
    }

    this.scene.add(env);
  }

  _buildVehicles() {
    this.refUnit = createQuadrotorUnit(COLORS.refEmerald, false);
    this.candUnit = createQuadrotorUnit(COLORS.candCoral, false);
    this.repairUnit = createQuadrotorUnit(COLORS.repairIndigo, true);
    this.repairUnit.group.visible = false;

    this.scene.add(this.refUnit.group);
    this.scene.add(this.candUnit.group);
    this.scene.add(this.repairUnit.group);

    // Penetration bracket line when breached (from wall -0.75 to FIFO outer envelope tip)
    this.penetrationLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: COLORS.breachRed, linewidth: 2 }),
    );
    this.penetrationLine.visible = false;
    this.scene.add(this.penetrationLine);
  }

  _buildTrailsAndTether() {
    const makeLine = (color, opacity) => {
      const geo = new THREE.BufferGeometry();
      const mat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity,
      });
      return new THREE.Line(geo, mat);
    };

    this.trailsGroup = new THREE.Group();
    this.refGhostTrail = makeLine(COLORS.refEmerald, 0.20);
    this.candGhostTrail = makeLine(COLORS.candCoral, 0.22);
    this.refActiveTrail = makeLine(COLORS.refEmerald, 0.92);
    this.candActiveTrail = makeLine(COLORS.candCoral, 0.95);
    this.repairTrail = makeLine(COLORS.repairIndigo, 0.55);
    this.repairTrail.visible = false;

    this.trailsGroup.add(
      this.refGhostTrail,
      this.candGhostTrail,
      this.refActiveTrail,
      this.candActiveTrail,
      this.repairTrail,
    );
    this.scene.add(this.trailsGroup);

    // Lateral drift tether connecting latest <-> FIFO when ||Δp|| >= 10 mm
    this.driftTether = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineDashedMaterial({
        color: COLORS.driftAmber,
        dashSize: 0.025,
        gapSize: 0.018,
        transparent: true,
        opacity: 0.85,
      }),
    );
    this.driftTether.visible = false;
    this.scene.add(this.driftTether);
  }

  _buildGustField() {
    // Dynamic lateral +y wind gust streamlines during t in [3.0, 3.8] s
    this.gustGroup = new THREE.Group();
    this.gustLines = [];
    const streakGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-0.22, 0, 0),
      new THREE.Vector3(0.22, 0, 0),
    ]);
    const rows = [1.48, 1.72, 1.96, 2.20, 2.44];
    const depths = [-0.45, 0.0, 0.45];
    let idx = 0;
    for (const yAlt of rows) {
      for (const zDep of depths) {
        const mat = new THREE.LineBasicMaterial({
          color: COLORS.gustCyan,
          transparent: true,
          opacity: 0.0,
        });
        const line = new THREE.Line(streakGeo, mat);
        const phase = (idx * 0.37) % 1.0;
        line.position.set(-0.7 + phase * 1.4, yAlt, zDep);
        this.gustGroup.add(line);
        this.gustLines.push({ line, mat, phase, yAlt, zDep });
        idx += 1;
      }
    }
    this.scene.add(this.gustGroup);
  }

  _setupResize() {
    if (typeof ResizeObserver === 'undefined') return;
    this.resizeObserver = new ResizeObserver(() => {
      if (this._resizeRaf) cancelAnimationFrame(this._resizeRaf);
      this._resizeRaf = requestAnimationFrame(() => this.resize());
    });
    this.resizeObserver.observe(this.container);
  }

  resize() {
    if (!this.webglReady || this.disposed) return;
    const w = Math.max(240, this.container.clientWidth);
    const h = Math.max(240, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  setCaseData(caseData) {
    this.caseData = caseData;
    this._rebuildStaticTrails();
    this.updateFrame(this.cursorUs, this.simState);
  }

  _zOffset(role) {
    if (role === 'ref') return 0.14 * this.depthScale;
    if (role === 'cand') return -0.14 * this.depthScale;
    return 0.28 * this.depthScale;
  }

  _rebuildStaticTrails() {
    if (!this.webglReady || !this.caseData) return;
    const buildPts = (trace, zOff) => {
      const pts = [];
      const n = trace.t_us.length;
      const stride = Math.max(1, Math.floor(n / 600));
      for (let i = 0; i < n; i += stride) {
        pts.push(new THREE.Vector3(trace.y_m[i], trace.z_m[i], zOff));
      }
      if (n > 0) {
        pts.push(new THREE.Vector3(trace.y_m[n - 1], trace.z_m[n - 1], zOff));
      }
      return pts;
    };

    if (this.caseData.refTrace) {
      this.refGhostTrail.geometry.dispose();
      this.refGhostTrail.geometry = new THREE.BufferGeometry().setFromPoints(
        buildPts(this.caseData.refTrace, this._zOffset('ref')),
      );
    }
    if (this.caseData.candTrace) {
      this.candGhostTrail.geometry.dispose();
      this.candGhostTrail.geometry = new THREE.BufferGeometry().setFromPoints(
        buildPts(this.caseData.candTrace, this._zOffset('cand')),
      );
    }
    if (this.caseData.repairTrace) {
      this.repairTrail.geometry.dispose();
      this.repairTrail.geometry = new THREE.BufferGeometry().setFromPoints(
        buildPts(this.caseData.repairTrace, this._zOffset('repair')),
      );
    }
  }

  _updateActiveTrail(lineObj, trace, cursorUs, zOff) {
    if (!trace || !trace.t_us.length) return;
    const pts = [];
    const tArr = trace.t_us;
    const yArr = trace.y_m;
    const zArr = trace.z_m;
    // Show active trail over the last 3.2 seconds for crisp motion clarity
    const windowStart = Math.max(0, cursorUs - 3_200_000);
    for (let i = 0; i < tArr.length; i++) {
      if (tArr[i] < windowStart) continue;
      if (tArr[i] > cursorUs) break;
      pts.push(new THREE.Vector3(yArr[i], zArr[i], zOff));
    }
    if (pts.length < 2) {
      const y0 = yArr[0] || 0;
      const z0 = zArr[0] || 2.0;
      pts.push(new THREE.Vector3(y0, z0, zOff), new THREE.Vector3(y0, z0 + 0.001, zOff));
    }
    lineObj.geometry.dispose();
    lineObj.geometry = new THREE.BufferGeometry().setFromPoints(pts);
  }

  setPreset(key) {
    const preset = PRESETS[key] || PRESETS['3d'];
    this.presetKey = key in PRESETS ? key : '3d';
    this.targetDepthScale = preset.depthScale;
    this.onPresetChange(this.presetKey, preset.label);
    if (!this.webglReady) {
      this._drawFallback();
      return;
    }
    if (this.reducedMotion) {
      this.camera.position.copy(preset.pos);
      this.controls.target.copy(preset.target);
      this.depthScale = preset.depthScale;
      this.controls.update();
      this._rebuildStaticTrails();
      this.updateFrame(this.cursorUs, this.simState);
      return;
    }
    this.camLerp = {
      startPos: this.camera.position.clone(),
      endPos: preset.pos.clone(),
      startTarget: this.controls.target.clone(),
      endTarget: preset.target.clone(),
      startDepth: this.depthScale,
      endDepth: preset.depthScale,
      t: 0,
    };
  }

  setLayerOptions({ envelopes, trails, repair }) {
    if (typeof envelopes === 'boolean') this.showEnvelopes = envelopes;
    if (typeof trails === 'boolean') this.showTrails = trails;
    if (typeof repair === 'boolean') this.showRepair = repair;
    if (this.webglReady) {
      this.refUnit.envelopeGroup.visible = this.showEnvelopes;
      this.candUnit.envelopeGroup.visible = this.showEnvelopes;
      this.repairUnit.envelopeGroup.visible = this.showEnvelopes;
      this.trailsGroup.visible = this.showTrails;
      const hasRepair = Boolean(this.caseData && this.caseData.repairTrace);
      this.repairUnit.group.visible = this.showRepair && hasRepair;
      this.repairTrail.visible = this.showRepair && hasRepair && this.showTrails;
    } else {
      this._drawFallback();
    }
  }

  setPlaying(playing) {
    this.isPlaying = Boolean(playing);
  }

  updateFrame(cursorUs, simState) {
    this.cursorUs = cursorUs;
    this.simState = simState;

    if (!this.webglReady) {
      this._drawFallback();
      return;
    }

    const { ref, cand, repair } = simState;
    const refZ = this._zOffset('ref');
    const candZ = this._zOffset('cand');
    const repZ = this._zOffset('repair');

    this.refUnit.group.position.set(ref.y, ref.z, refZ);
    this.refUnit.group.rotation.z = ref.roll;

    this.candUnit.group.position.set(cand.y, cand.z, candZ);
    this.candUnit.group.rotation.z = cand.roll;

    const hasRepair = Boolean(repair && this.caseData && this.caseData.repairTrace);
    this.repairUnit.group.visible = this.showRepair && hasRepair;
    this.repairTrail.visible = this.showRepair && hasRepair && this.showTrails;
    if (hasRepair) {
      this.repairUnit.group.position.set(repair.y, repair.z, repZ);
      this.repairUnit.group.rotation.z = repair.roll;
    }

    // Active progressive trails
    if (this.caseData && this.showTrails) {
      this._updateActiveTrail(this.refActiveTrail, this.caseData.refTrace, cursorUs, refZ);
      this._updateActiveTrail(this.candActiveTrail, this.caseData.candTrace, cursorUs, candZ);
    }

    // Lateral drift tether between latest & FIFO when separation >= 10 mm
    const driftDist = Math.hypot(cand.y - ref.y, cand.z - ref.z);
    if (driftDist >= 0.01) {
      this.driftTether.visible = true;
      this.driftTether.geometry.dispose();
      this.driftTether.geometry = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(ref.y, ref.z, refZ),
        new THREE.Vector3(cand.y, cand.z, candZ),
      ]);
      this.driftTether.computeLineDistances();
    } else {
      this.driftTether.visible = false;
    }

    // Wall breach illumination + penetration indicator
    const minusBreach = cand.y - 0.18 < -0.75 ? (-0.75 - (cand.y - 0.18)) : 0;
    const plusBreach = cand.y + 0.18 > 0.75 ? ((cand.y + 0.18) - 0.75) : 0;
    const setBreachVisual = (panel, penM, zHeight) => {
      if (penM > 0) {
        const intensity = Math.min(1, 0.25 + penM * 7.5);
        panel.glow.material.opacity = 0.28 * intensity;
        panel.glow.position.y = zHeight - panel.wallCenterY;
        panel.ring.material.opacity = 0.88;
        panel.ring.position.y = zHeight - panel.wallCenterY;
        panel.ring.scale.setScalar(0.55 + Math.min(0.85, penM * 7.0));
      } else {
        panel.glow.material.opacity = 0.0;
        panel.ring.material.opacity = 0.0;
      }
    };
    setBreachVisual(this.breachPanels.minus, minusBreach, cand.z);
    setBreachVisual(this.breachPanels.plus, plusBreach, cand.z);

    if (minusBreach > 0 || plusBreach > 0) {
      const wallX = minusBreach > 0 ? -0.75 : 0.75;
      const tipX = minusBreach > 0 ? cand.y - 0.18 : cand.y + 0.18;
      this.penetrationLine.visible = true;
      this.penetrationLine.geometry.dispose();
      this.penetrationLine.geometry = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(wallX, cand.z, candZ),
        new THREE.Vector3(tipX, cand.z, candZ),
      ]);
    } else {
      this.penetrationLine.visible = false;
    }

    // Gust streamlines opacity proportional to exact sin^2 gust profile
    const gustRatio = simState.gustRatio || 0;
    for (const item of this.gustLines) {
      item.mat.opacity = gustRatio > 0.01 ? 0.42 * gustRatio : 0.0;
    }
  }

  /** Update live rolling 3D trails for interactive Live Flight Lab sandbox mode. */
  setLiveTrails(refPts, candPts) {
    if (!this.webglReady || !this.refActiveTrail || !this.candActiveTrail) return;
    const refZ = 0.06 * this.depthScale;
    const candZ = -0.06 * this.depthScale;
    const updateLine = (lineObj, pts, zOff) => {
      if (!lineObj) return;
      if (!pts || pts.length < 2 || !this.showTrails) {
        lineObj.visible = false;
        return;
      }
      const vecs = pts.map((p) => new THREE.Vector3(p.y, p.z, zOff));
      lineObj.geometry.dispose();
      lineObj.geometry = new THREE.BufferGeometry().setFromPoints(vecs);
      lineObj.visible = true;
    };
    if (this.refGhostTrail) this.refGhostTrail.visible = false;
    if (this.candGhostTrail) this.candGhostTrail.visible = false;
    if (this.repairTrail) this.repairTrail.visible = false;
    updateLine(this.refActiveTrail, refPts, refZ);
    updateLine(this.candActiveTrail, candPts, candZ);
  }

  _startLoop() {
    let lastTs = performance.now();
    const tick = (now) => {
      if (this.disposed) return;
      this._rafId = requestAnimationFrame(tick);
      if (document.hidden || !this.container || this.container.clientWidth < 10 || this.container.clientHeight < 10) {
        lastTs = now;
        return;
      }
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;

      // Smooth camera preset transition
      if (this.camLerp) {
        this.camLerp.t = Math.min(1, this.camLerp.t + dt * 3.1);
        const s = 1 - Math.pow(1 - this.camLerp.t, 3);
        this.camera.position.lerpVectors(this.camLerp.startPos, this.camLerp.endPos, s);
        this.controls.target.lerpVectors(this.camLerp.startTarget, this.camLerp.endTarget, s);
        const nextDepth =
          this.camLerp.startDepth + (this.camLerp.endDepth - this.camLerp.startDepth) * s;
        if (Math.abs(nextDepth - this.depthScale) > 0.002) {
          this.depthScale = nextDepth;
          this._rebuildStaticTrails();
          this.updateFrame(this.cursorUs, this.simState);
        }
        if (this.camLerp.t >= 1) {
          this.depthScale = this.camLerp.endDepth;
          this.camLerp = null;
          this._rebuildStaticTrails();
          this.updateFrame(this.cursorUs, this.simState);
        }
      }

      // Subtle rotor spin & lateral wind-gust streamline drift (paused under prefers-reduced-motion)
      if (!this.reducedMotion) {
        const spinRate = this.isPlaying ? 26.0 : 5.5;
        for (const unit of [this.refUnit, this.candUnit, this.repairUnit]) {
          if (!unit.group.visible) continue;
          for (const r of unit.rotors) {
            r.blade.rotation.y += dt * spinRate * r.dir;
          }
        }
        const gustRatio = this.simState.gustRatio || 0;
        if (gustRatio > 0.01) {
          for (const item of this.gustLines) {
            item.phase = (item.phase + dt * (0.65 + 1.15 * gustRatio)) % 1.0;
            item.line.position.x = -0.85 + item.phase * 1.70;
          }
        }
      }

      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _drawFallback() {
    if (!this.fallbackCanvas) return;
    const ctx = this.fallbackCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.fallbackCanvas.width;
    const h = this.fallbackCanvas.height;
    ctx.fillStyle = '#10171C';
    ctx.fillRect(0, 0, w, h);

    const mapX = (y) => w * 0.5 + (y / 1.05) * (w * 0.42);
    const mapY = (z) => h * 0.86 - ((z - 0.5) / 2.5) * (h * 0.72);

    // Walls
    ctx.strokeStyle = '#ECA739';
    ctx.lineWidth = 2;
    for (const wy of [-0.75, 0.75]) {
      const px = mapX(wy);
      ctx.beginPath();
      ctx.moveTo(px, mapY(0.5));
      ctx.lineTo(px, mapY(3.0));
      ctx.stroke();
    }

    const drawDrone = (st, color) => {
      const cx = mapX(st.y);
      const cy = mapY(st.z);
      const rPx = (0.18 / 1.05) * (w * 0.42);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
      ctx.stroke();
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(-st.roll);
      ctx.beginPath();
      ctx.moveTo(-rPx * 0.85, 0);
      ctx.lineTo(rPx * 0.85, 0);
      ctx.stroke();
      ctx.restore();
    };
    drawDrone(this.simState.ref, '#3BD6A7');
    drawDrone(this.simState.cand, '#F46B5A');
  }

  dispose() {
    this.disposed = true;
    if (this._rafId) cancelAnimationFrame(this._rafId);
    if (this.resizeObserver) this.resizeObserver.disconnect();
    if (this.controls) this.controls.dispose();
    if (this.renderer) this.renderer.dispose();
  }
}
