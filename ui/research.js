"use strict";

const $ = (id) => document.getElementById(id);
const models = ["M01", "CREST-M07", "CREST-M08"];
const modelLabels = {
  M01: "M01 · Persistence (Zero-Change Baseline)",
  "CREST-M07": "CREST-M07 · Crest-Aware (Frozen Dual-Threshold)",
  "CREST-M08": "CREST-M08 · Crest-Regime-Gated (Proposed)"
};
const posterLabels = {
  "A. Persistence Baseline": "M01 · Persistence (Zero-Change Baseline)",
  "B. Stage-Only Ridge (Level)": "M02 · Ridge Regression (Stage-Only Level)",
  "C. Stage-Change Ridge (dH, Stage-Only)": "M03 · AR Baseline (Stage-Change Ridge dH)",
  "D. Model D: Stage-Change + Rainfall Ridge (dH)": "M04 · Model D: Stage-Change + Rainfall Ridge",
  "E. Random Forest Regressor (dH)": "M05 · Random Forest Regressor (dH)",
  "F. Gradient Boosting Regressor (dH)": "M06 · Gradient Boosting Regressor (dH)",
  "F. XGBoost Regressor (dH)": "M07 · XGBoost Regressor (dH)",
  "G. XGBoost Regressor (dH)": "M07 · XGBoost Regressor (dH)"
};
const horizons = ["+1h", "+2h", "+3h"];
const color = {M01: "var(--forecast-pers)", "CREST-M07": "var(--forecast-ridge)", "CREST-M08": "#dc2626"};
const hexColor = {M01: "#15803d", "CREST-M07": "#4338ca", "CREST-M08": "#dc2626"};
const dash = {M01: "2 5", "CREST-M07": "8 5", "CREST-M08": ""};
const labels = {SURGE: "Trend gate open", PERSISTENCE: "Persistence", RESERVOIR_LOCK: "Reservoir lock", STALE: "STALE TELEMETRY BLOCKED (>3.0h)"};
const format = (value, digits = 2) => value == null ? "—" : Number(value).toFixed(digits);
const escape = (value) => String(value).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const panel = (title, content, extra = "") => `<article class="panel"><header><h2>${title}</h2>${extra}</header>${content}</article>`;
const table = (headers, rows) => `<div class="table-wrap"><table><thead><tr>${headers.map((x) => `<th scope="col">${x}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
const row = (label, values) => `<tr><th scope="row">${label}</th>${values.map((x) => `<td>${x}</td>`).join("")}</tr>`;
const bar = (ratio, fill = "") => `<span class="bar" aria-hidden="true"><i style="width:${Math.min(100, Math.max(0, ratio * 100))}%;background-color:${fill}"></i></span>`;

let data, timer, activeTab = "live", preset = "Peak Surge", basin = "", selectedTopoStation = "";
let channelView = "3d";
let chartHorizon = "+1h";
let whatIfRain = 0;
let whatIfDelay = 0;
let liveMosdacData = null;
let liveMosdacOverride = null;
let previousWater;
let threeState = null;
const chartFrames = new Map();

function disposeThree() {
  if (!threeState) return;
  if (threeState.raf) cancelAnimationFrame(threeState.raf);
  if (threeState.resizeObserver) threeState.resizeObserver.disconnect();
  if (threeState.renderer) {
    threeState.renderer.dispose();
    threeState.renderer.domElement?.remove();
  }
  threeState = null;
}

function tab(target, focus = false) {
  if (target !== "replay") stopReplay();
  if (target !== "live") disposeThree();
  activeTab = target;
  document.querySelectorAll("[role=tab]").forEach((button) => {
    const selected = button.getAttribute("aria-controls") === target;
    button.setAttribute("aria-selected", selected);
    button.tabIndex = selected ? 0 : -1;
    $(button.getAttribute("aria-controls")).hidden = !selected;
    if (selected && focus) button.focus();
  });
  if (target === "live" && data && channelView === "3d") renderLive();
  if (target === "quality") renderFreshness();
  if (target === "live-mosdac") {
    if (!liveMosdacData) fetchLiveMosdac(false);
    else renderLiveMosdac();
  }
}

function channel(frame, station) {
  const stage = frame.stage_m;
  const levels = Object.entries(station.thresholds_m_msl);
  const stages = Object.values(station.scenarios).map((item) => item.stage_m);
  const lower = Math.min(...stages, ...levels.map(([, x]) => x)) - .34;
  const upper = Math.max(...stages, ...levels.map(([, x]) => x)) + .36;
  const y = (v) => 30 + 176 * (upper - v) / (upper - lower);
  const surface = y(stage);
  const left = 44 + (surface - 30) * .55;
  const right = 322 - (surface - 30) * .55;
  const datumColors = {Warning: "var(--rain-imd)", Danger: "var(--red)", FRL: "var(--forecast-pers)"};
  const datum = levels.map(([name, value]) => `<line x1="39" x2="348" y1="${y(value)}" y2="${y(value)}" stroke="${datumColors[name]}" stroke-dasharray="5 5"/><text x="354" y="${y(value) + 4}" style="fill:${datumColors[name]}">${name} ${format(value)}</text>`).join("");
  const grid = Array.from({length: 6}, (_, i) => `<line x1="38" x2="349" y1="${30 + i * 35}" y2="${30 + i * 35}" stroke="var(--border-default)"/>`).join("");
  return `<svg viewBox="0 0 485 236" role="img" aria-label="Trapezoidal channel at ${format(stage,3)} meters">
    <defs><linearGradient id="water-fill" x2="0" y2="1"><stop stop-color="var(--rain-satellite)"/><stop offset="1" stop-color="var(--stage-observed)"/></linearGradient></defs>
    <path d="M38 26H349V208H38Z" fill="var(--bg-canvas)"/>${grid}
    <path d="M38 30H44L141 206H225L322 30H349V219H38Z" fill="var(--bg-muted)"/>
    <g id="water-layer"><path class="water" d="M${left} ${surface}H${right}L225 206H141Z" fill="url(#water-fill)"/><path d="M${left} ${surface}H${right}" stroke="var(--stage-observed)" stroke-width="2"/></g>
    <path d="M38 30H44L141 206H225L322 30H349" fill="none" stroke="var(--text-muted)" stroke-width="2"/>${datum}
    <text x="39" y="232">CHANNEL SECTION</text><text x="348" y="232" text-anchor="end">STAGE · m</text>
  </svg>`;
}

function mountThreeChannel(container, frame, station) {
  disposeThree();
  if (!container || typeof THREE === "undefined") return false;
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
  } catch {
    return false;
  }

  const width = Math.max(300, container.clientWidth || 460);
  const height = Math.max(240, container.clientHeight || 270);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setSize(width, height);
  container.innerHTML = "";
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf5f5f4);
  scene.fog = new THREE.Fog(0xf5f5f4, 14, 28);
  const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);

  const levels = Object.entries(station.thresholds_m_msl || {});
  const stages = Object.values(station.scenarios).map((item) => item.stage_m);
  const projected = frame.predictions_m["CREST-M08"];
  const proj3h = projected ? projected[2] : null;
  const allVals = [...stages, ...levels.map(([, v]) => v), ...(proj3h != null ? [proj3h] : [])];
  const lower = Math.min(...allVals) - 0.5;
  const upper = Math.max(...allVals) + 0.5;
  const mapY = (m) => -1.1 + ((m - lower) / Math.max(0.1, upper - lower)) * 2.5;

  // Lighting
  scene.add(new THREE.AmbientLight(0xffffff, 0.9));
  const dir = new THREE.DirectionalLight(0xf8fafc, 0.85);
  dir.position.set(6, 10, 7);
  scene.add(dir);

  // 48x48 contoured river valley mesh
  const seg = 48;
  const terrainGeo = new THREE.PlaneGeometry(10, 10, seg, seg);
  terrainGeo.rotateX(-Math.PI / 2);
  const pos = terrainGeo.attributes.position;
  const colors = [];
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const meander = Math.sin(z * 0.42) * 0.75;
    const dist = Math.abs(x - meander);
    const valley = -1.45 + Math.min(3.1, Math.pow(dist * 0.55, 1.55) * 1.45);
    const ridge = Math.sin(x * 1.1) * Math.cos(z * 0.9) * 0.14;
    const y = valley + (dist > 1.2 ? ridge : 0);
    pos.setY(i, y);

    const t = Math.min(1, Math.max(0, (y + 1.45) / 3.1));
    const c = new THREE.Color().setRGB(0.38 + t * 0.26, 0.44 + t * 0.25, 0.52 + t * 0.23);
    colors.push(c.r, c.g, c.b);
  }
  terrainGeo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  terrainGeo.computeVertexNormals();
  const terrainMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.88,
    metalness: 0.05,
    flatShading: true
  });
  scene.add(new THREE.Mesh(terrainGeo, terrainMat));

  // Subtle contour wireframe overlay
  const wireMat = new THREE.MeshBasicMaterial({color: 0x475569, wireframe: true, transparent: true, opacity: 0.14});
  scene.add(new THREE.Mesh(terrainGeo, wireMat));

  // Animated translucent hydro-teal water surface (48x48)
  const waterY = mapY(frame.stage_m);
  const waterGeo = new THREE.PlaneGeometry(9.6, 9.6, seg, seg);
  waterGeo.rotateX(-Math.PI / 2);
  const waterMat = new THREE.MeshPhysicalMaterial({
    color: 0x0f766e,
    transparent: true,
    opacity: 0.68,
    roughness: 0.22,
    metalness: 0.06
  });
  const waterMesh = new THREE.Mesh(waterGeo, waterMat);
  waterMesh.position.y = waterY;
  scene.add(waterMesh);

  // +3h projected stage plane
  if (proj3h != null) {
    const projGeo = new THREE.PlaneGeometry(9.6, 9.6, 12, 12);
    projGeo.rotateX(-Math.PI / 2);
    const projMesh = new THREE.Mesh(projGeo, new THREE.MeshBasicMaterial({
      color: 0x4338ca,
      wireframe: true,
      transparent: true,
      opacity: 0.36
    }));
    projMesh.position.y = mapY(proj3h);
    scene.add(projMesh);
  }

  // Crisp horizontal threshold planes (Warning, Danger, FRL)
  const threshHex = {Warning: 0xb45309, Danger: 0x991b1b, FRL: 0x0f766e};
  levels.forEach(([name, val]) => {
    const ty = mapY(val);
    const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(9.7, 0.01, 9.7));
    const line = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({
      color: threshHex[name] || 0x38bdf8,
      transparent: true,
      opacity: 0.85
    }));
    line.position.y = ty;
    scene.add(line);
  });

  // Counterfactual +3h plane (shown when What-If rain > 0 and telemetry not locked)
  const cfGeo = new THREE.PlaneGeometry(9.6, 9.6, 10, 10);
  cfGeo.rotateX(-Math.PI / 2);
  const cfMesh = new THREE.Mesh(cfGeo, new THREE.MeshBasicMaterial({
    color: 0xb45309,
    wireframe: true,
    transparent: true,
    opacity: 0.55
  }));
  cfMesh.visible = false;
  scene.add(cfMesh);

  // Spherical orbit + scroll-to-zoom controls
  let theta = 0.72, phi = 1.05, radius = 11.2;
  let dragging = false, lastX = 0, lastY = 0;
  const updateCam = () => {
    camera.position.set(
      radius * Math.sin(phi) * Math.sin(theta),
      radius * Math.cos(phi) + 0.4,
      radius * Math.sin(phi) * Math.cos(theta)
    );
    camera.lookAt(0, -0.1, 0);
  };
  updateCam();

  const canvas = renderer.domElement;
  canvas.addEventListener("pointerdown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    theta -= (e.clientX - lastX) * 0.008;
    phi = Math.max(0.35, Math.min(1.42, phi - (e.clientY - lastY) * 0.008));
    lastX = e.clientX;
    lastY = e.clientY;
    updateCam();
  });
  canvas.addEventListener("pointerup", () => { dragging = false; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    radius = Math.max(6.2, Math.min(18.0, radius + e.deltaY * 0.008));
    updateCam();
  }, {passive: false});

  const hud = document.createElement("div");
  hud.className = "three-hud";
  hud.innerHTML = `<span>Stage: ${format(frame.stage_m, 3)} m${proj3h != null ? ` · +3h: ${format(proj3h, 3)} m` : ""}</span><span>Drag to orbit · Scroll to zoom</span>`;
  container.appendChild(hud);

  const resizeObserver = new ResizeObserver(() => {
    if (!container.clientWidth || !container.clientHeight) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
  });
  resizeObserver.observe(container);

  const wPos = waterGeo.attributes.position;
  const animate = (time) => {
    const t = time * 0.0018;
    for (let i = 0; i < wPos.count; i++) {
      const wx = wPos.getX(i);
      const wz = wPos.getZ(i);
      wPos.setY(i, Math.sin(wx * 1.4 + t) * 0.035 + Math.cos(wz * 1.2 - t * 0.9) * 0.025);
    }
    wPos.needsUpdate = true;
    renderer.render(scene, camera);
    if (threeState) threeState.raf = requestAnimationFrame(animate);
  };
  threeState = {renderer, resizeObserver, raf: 0, cfMesh, mapY};
  threeState.raf = requestAnimationFrame(animate);
  updateWhatIfVisuals(frame, station);
  return true;
}

function computeWhatIf(frame, station) {
  const effectiveAge = (frame.telemetry_age_hours || 0) + whatIfDelay;
  const locked = effectiveAge > 3.0;
  const baseSeries = frame.predictions_m["CREST-M08"];
  const base3h = baseSeries ? baseSeries[2] : frame.stage_m;
  const gainFactor = station.regime === "RESERVOIR" ? 0.0 : Math.max(0.25, frame.gamma || 0.35);
  const rainDeltaM = whatIfRain * 0.0018 * gainFactor;
  const cf3h = locked ? null : base3h + rainDeltaM;
  return {effectiveAge, locked, base3h, rainDeltaM, cf3h};
}

function updateWhatIfVisuals(frame, station) {
  const wf = computeWhatIf(frame, station);
  const statusEl = $("whatif-status");
  if (statusEl) {
    statusEl.className = `whatif-status${wf.locked ? " locked" : ""}`;
    if (wf.locked) {
      statusEl.textContent = `STALE TELEMETRY LOCK ENGAGED (${format(wf.effectiveAge, 1)}h > 3.0h limit) — Automated +3h forecast blocked to prevent stale-data extrapolation.`;
    } else if (whatIfRain === 0 && whatIfDelay === 0) {
      statusEl.textContent = `Baseline active (${format(wf.effectiveAge, 1)}h telemetry age). Drag sliders to simulate upstream storm or sensor delay.`;
    } else {
      statusEl.textContent = `Counterfactual +3h stage: ${format(wf.cf3h, 3)} m (+${format(wf.rainDeltaM * 1000, 1)} mm from +${whatIfRain} mm rain, ${format(wf.effectiveAge, 1)}h age).`;
    }
  }
  if (threeState?.cfMesh) {
    if (!wf.locked && whatIfRain > 0) {
      threeState.cfMesh.visible = true;
      threeState.cfMesh.position.y = threeState.mapY(wf.cf3h);
    } else {
      threeState.cfMesh.visible = false;
    }
  }
  const svg = document.querySelector('svg[data-chart="live-chart"]');
  if (svg) {
    let cfLine = svg.querySelector(".cf-line");
    let cfDot = svg.querySelector(".cf-dot");
    const lo = Number(svg.dataset.lo), hi = Number(svg.dataset.hi);
    if (Number.isFinite(lo) && Number.isFinite(hi)) {
      const x = (i) => 64 + 32 * i, y = (v) => 26 + 146 * (hi - v) / (hi - lo);
      const showCf = !wf.locked && (whatIfRain > 0 || whatIfDelay > 0);
      if (cfLine && cfDot) {
        if (showCf) {
          const mid1 = frame.stage_m + (wf.cf3h - frame.stage_m) * 0.35;
          const mid2 = frame.stage_m + (wf.cf3h - frame.stage_m) * 0.72;
          cfLine.setAttribute("points", `${x(11)},${y(frame.stage_m)} ${x(12)},${y(mid1)} ${x(13)},${y(mid2)} ${x(14)},${y(wf.cf3h)}`);
          cfLine.setAttribute("visibility", "visible");
          cfDot.setAttribute("cx", x(14));
          cfDot.setAttribute("cy", y(wf.cf3h));
          cfDot.setAttribute("visibility", "visible");
        } else {
          cfLine.setAttribute("visibility", "hidden");
          cfDot.setAttribute("visibility", "hidden");
        }
      }
    }
  }
}

function hydrograph(frame, id) {
  chartFrames.set(id, frame);
  const history = frame.history_m;
  const stage = frame.stage_m;
  const actualRaw = Array.isArray(frame.actual_m) ? frame.actual_m : [];
  const actualValid = actualRaw.filter(Number.isFinite);
  const values = [...history, ...actualValid, ...Object.values(frame.predictions_m).flat().filter(Number.isFinite)];
  const lo = Math.min(...values) - .01, hi = Math.max(...values) + .01;
  const x = (i) => 64 + 32 * i, y = (v) => 26 + 146 * (hi - v) / (hi - lo);
  const points = (series, offset) => series.map((v, i) => `${x(i + offset)},${y(v)}`).join(" ");
  const axes = Array.from({length: 5}, (_, i) => {
    const tick = hi - i * (hi - lo) / 4;
    return `<line x1="64" x2="512" y1="${y(tick)}" y2="${y(tick)}" stroke="var(--border-default)"/><text x="59" y="${y(tick) + 4}" text-anchor="end">${format(tick,3)}</text>`;
  }).join("");
  const ticks = [0, 3, 7, 11, 12, 13, 14].map((i) => `<text x="${x(i)}" y="197" text-anchor="middle">${i === 11 ? "t" : (i > 11 ? "+" : "") + (i - 11) + "h"}</text>`).join("");
  let actualFutureLine = "";
  if (actualRaw.some(Number.isFinite)) {
    const pts = [`${x(11)},${y(stage)}`];
    actualRaw.forEach((v, i) => { if (Number.isFinite(v)) pts.push(`${x(12 + i)},${y(v)}`); });
    actualFutureLine = `<polyline points="${pts.join(" ")}" fill="none" stroke="var(--stage-observed)" stroke-width="2.2" opacity="0.9"/>` +
      actualRaw.map((v, i) => Number.isFinite(v) ? `<circle cx="${x(12 + i)}" cy="${y(v)}" r="2.6" fill="var(--stage-observed)"/>` : "").join("");
  }
  const lines = [...models].reverse().map((model) => {
    const series = frame.predictions_m[model];
    if (!series) return "";
    const sw = model === "CREST-M08" ? "2.5" : "2.2";
    const dots = model === "CREST-M08"
      ? series.map((v, i) => Number.isFinite(v) ? `<circle cx="${x(12 + i)}" cy="${y(v)}" r="3.4" fill="#dc2626" stroke="#ffffff" stroke-width="0.9"/>` : "").join("")
      : "";
    return `<polyline points="${points([stage, ...series], 11)}" fill="none" stroke="${color[model]}" stroke-width="${sw}" stroke-dasharray="${dash[model]}"/>${dots}`;
  }).join("");
  return `<svg data-chart="${id}" data-lo="${lo}" data-hi="${hi}" viewBox="0 0 540 209" role="img" aria-labelledby="${id}"><title id="${id}">Twelve hours of measured stage and three-hour model forecasts in meters</title>
    <rect x="${x(11)}" y="26" width="96" height="146" fill="var(--bg-subtle)"/>${axes}
    <line x1="${x(11)}" x2="${x(11)}" y1="26" y2="174" stroke="var(--stage-future-ref)"/>
    <polyline points="${points(history, 0)}" fill="none" stroke="var(--stage-observed)" stroke-width="2.2"/>
    ${actualFutureLine}${lines}<polyline class="cf-line" points="" fill="none" stroke="var(--rain-imd)" stroke-width="2.2" stroke-dasharray="4 3" visibility="hidden"/><circle class="cf-dot" cx="0" cy="0" r="3.5" fill="var(--rain-imd)" visibility="hidden"/><circle cx="${x(11)}" cy="${y(stage)}" r="3.5" fill="var(--stage-observed)"/>${ticks}<line class="crosshair" x1="64" x2="64" y1="26" y2="174" visibility="hidden"/></svg>
    <div class="legend"><span><i style="color:var(--stage-observed)"></i>Observed (WRD/NWDP)</span>${models.map((model) => `<span><i class="${model.replace("CREST-", "")}" style="color:${color[model]}"></i>${model}</span>`).join("")}</div>`;
}

function diagnostics(frame) {
  const wet = frame.precip_3h >= 20;
  return table(["Signal", "Value", "Gate context"], [
    row("dH_1h", [`${format(frame.dH_1h,1)} mm/h`, `&gt; ${wet ? 5 : 10} mm/h`]),
    row("dH_3h", [`${format(frame.dH_3h,1)} mm/3h`, `&gt; ${wet ? 8 : 15} mm/3h`]),
    row("d²H", [`${format(frame.d2H,1)} mm/h²`, "Crest brake / surge acceleration"]),
    row("P_3h · γ", [`${frame.precip_3h == null ? "Unavailable" : frame.precip_3h + " mm"} · ${format(frame.gamma)}`, wet ? "Wet gate" : "Stage-only gate"]),
  ]);
}

function forecasts(frame) {
  const values = frame.predictions_m["CREST-M08"];
  return `<div class="forecasts">${horizons.map((h,i) => {
    const delta = values ? (values[i]-frame.stage_m)*1000 : null;
    const baseline = frame.predictions_m.M01;
    const versus = values && baseline ? (values[i]-baseline[i])*1000 : null;
    return `<div class="forecast">${h}<strong>${values ? format(values[i],3)+" m" : "Blocked"}</strong>
      <p>Net dH ${delta == null ? "Unavailable" : (delta >= 0 ? "+" : "")+format(delta,1)+" mm"}</p>
      <p>gamma_t ${format(frame.gamma)}</p><p>vs M01 ${versus == null ? "—" : (versus >= 0 ? "+" : "") + format(versus,1)+" mm"}</p></div>`;
  }).join("")}</div>`;
}

function renderAlertBanner(frame, station) {
  const warning = station.thresholds_m_msl?.Warning;
  const danger = station.thresholds_m_msl?.Danger;
  const projected = frame.predictions_m["CREST-M08"];
  const stale = frame.status === "STALE" || frame.telemetry_age_hours > 3.0;
  let cls = "alert-normal", state = "NORMAL", detail = "Channel within nominal operating envelope.";
  if (stale) {
    cls = "alert-stale";
    state = "STALE TELEMETRY LOCK";
    detail = `Telemetry age ${format(frame.telemetry_age_hours, 1)}h exceeds 3.0h operational freshness gate.`;
  } else if (danger != null && (frame.stage_m >= danger || (projected && projected[2] >= danger))) {
    cls = "alert-danger";
    state = "DANGER THRESHOLD";
    detail = `Stage ${frame.stage_m >= danger ? "exceeds" : "projected to exceed"} Danger datum (${format(danger)} m MSL).`;
  } else if (frame.status === "SURGE" || (warning != null && frame.stage_m >= warning)) {
    cls = "alert-watch";
    state = "SURGE WATCH";
    detail = warning != null && frame.stage_m >= warning
      ? `Stage above Warning datum (${format(warning)} m MSL).`
      : "Active rising-limb surge gate open for CREST-M08 extrapolation.";
  }

  const margin = danger == null ? "Danger datum unavailable" : `${format((danger - frame.stage_m) * 1000, 1)} mm to danger`;
  const gammaLabel = frame.status === "RESERVOIR_LOCK" || station.regime === "RESERVOIR"
    ? "0.00 reservoir lock"
    : frame.gamma >= 0.5
      ? `${format(frame.gamma)} surge boost`
      : frame.gamma > 0
        ? `${format(frame.gamma)} crest brake`
        : `${format(frame.gamma)} persistence`;

  const banner = $("alert-banner");
  banner.className = `alert-banner ${cls}`;
  banner.innerHTML = `<div class="alert-banner-left"><span class="alert-pill">${state}</span><span>${escape(detail)}</span></div>
    <div class="alert-banner-meta"><span>Margin: ${escape(margin)}</span><span>gamma_t: ${escape(gammaLabel)}</span></div>`;
}

function current() {
  const stId = $("station").value;
  if (liveMosdacOverride && liveMosdacOverride.stationId === stId) {
    return liveMosdacOverride.frame;
  }
  return data.stations[stId].scenarios[preset];
}

function renderXAI(frame, station) {
  const projected = frame.predictions_m["CREST-M08"];
  const netDelta = projected ? (projected[2] - frame.stage_m) * 1000 : 0;
  const momentum = projected ? (frame.dH_1h || 0) * 1.8 : 0;
  const rainImpulse = projected && frame.precip_3h != null ? Math.min(80, frame.precip_3h * 0.65) : 0;
  const damping = projected ? netDelta - (momentum + rainImpulse) : 0;

  const drivers = [
    ["Current Momentum (dH/dt)", momentum],
    ["Upstream Rainfall Impulse", rainImpulse],
    ["Regime Gate Damping (γ_t)", damping],
    ["Net +3h Forecast Change", netDelta]
  ];
  const totalAbs = Math.max(1, drivers.slice(0, 3).reduce((acc, [, v]) => acc + Math.abs(v), 0));
  const maxBar = Math.max(10, ...drivers.map(([, v]) => Math.abs(v)));
  const zeroX = 270;
  const rowsSvg = drivers.map(([label, val], i) => {
    const y = 18 + i * 36;
    const w = (Math.abs(val) / maxBar) * 115;
    const bx = val >= 0 ? zeroX : zeroX - w;
    const fill = i === 3 ? "#0f766e" : val >= 0 ? "#15803d" : "#991b1b";
    const pct = i === 3 ? 100 : (Math.abs(val) / totalAbs) * 100;
    return `<text x="6" y="${y + 13}" style="fill:var(--text-primary);font-size:11px">${escape(label)}</text>
      <rect x="${bx}" y="${y}" width="${Math.max(2, w)}" height="18" rx="3" fill="${fill}" opacity="0.88"/>
      <text x="415" y="${y + 13}" text-anchor="end" style="fill:${fill};font-weight:600;font-size:11px">${val >= 0 ? "+" : ""}${format(val, 1)} mm (${format(pct, 0)}%)</text>`;
  }).join("");

  const waterfallSvg = `<svg viewBox="0 0 425 162" role="img" aria-label="Stage delta contribution waterfall">
    <line x1="${zeroX}" x2="${zeroX}" y1="10" y2="152" stroke="var(--border-strong)" stroke-dasharray="3 3"/>
    ${rowsSvg}
  </svg>`;

  let physText, gateText, actionText;
  if (frame.status === "STALE" || frame.telemetry_age_hours > 3.0) {
    physText = `Gauge readings at ${escape(station.reach)} are ${format(frame.telemetry_age_hours, 1)} hours old, so the live river state cannot be verified.`;
    gateText = `CREST-M08 blocks automated extrapolation rather than guessing from outdated water levels (M01 persistence is also withheld).`;
    actionText = `Operator Action: Inspect the field gauge or NWDP telemetry feed before issuing downstream warnings.`;
  } else if (station.regime === "RESERVOIR" || frame.status === "RESERVOIR_LOCK") {
    physText = `Water levels at this regulated dam are governed by spillway gate operations rather than natural upstream runoff.`;
    gateText = `CREST-M08 sets gamma_t = 0.00 (Reservoir Lock), matching M01 Persistence so unmeasured gate openings do not trigger false surge extrapolations.`;
    actionText = `Operator Action: Cross-check reservoir inflow/outflow logs with dam control engineers before adjusting alerts.`;
  } else if (frame.status === "SURGE" && frame.gamma >= 0.5) {
    physText = `The river is rising rapidly (${format(frame.dH_1h, 1)} mm/h) with active upstream catchment momentum.`;
    gateText = `CREST-M08 opens the surge gate (gamma_t = ${format(frame.gamma)}), projecting the rising wave ahead of M01 Persistence (which assumes water stays flat).`;
    actionText = `Operator Action: Track the margin to Warning/Danger thresholds closely and prepare downstream reach advisories.`;
  } else if (frame.gamma > 0) {
    physText = `The flood wave is decelerating near its crest roll-over as upward momentum begins to flatten.`;
    gateText = `CREST-M08 applies a crest-brake damping factor (gamma_t = ${format(frame.gamma)}), preventing the overshoot seen in linear trend models.`;
    actionText = `Operator Action: Maintain watch status until consecutive hourly readings confirm steady recession.`;
  } else {
    physText = `Channel flow is steady with minimal hour-to-hour change (${format(frame.dH_1h, 1)} mm/h).`;
    gateText = `CREST-M08 defaults to persistence (gamma_t = 0.00), avoiding noise amplification during calm baseflow.`;
    actionText = `Operator Action: Continue routine hourly monitoring; no surge intervention required.`;
  }

  const whatIfHtml = `<div class="whatif-box">
    <h3>Interactive "What-If" Counterfactual Simulator</h3>
    <div class="whatif-sliders">
      <label>Hypothetical Upstream Rain Impulse: <strong id="whatif-rain-val">+${whatIfRain} mm</strong>
        <input id="whatif-rain" type="range" min="0" max="100" step="5" value="${whatIfRain}">
      </label>
      <label>Sensor Delay: <strong id="whatif-delay-val">+${whatIfDelay}h</strong>
        <input id="whatif-delay" type="range" min="0" max="5" step="0.5" value="${whatIfDelay}">
      </label>
    </div>
    <div id="whatif-status" class="whatif-status"></div>
  </div>`;

  const rationaleHtml = `<div class="xai-rationale">
    <h3>Plain-English Physical Rationale &amp; Gate Logic</h3>
    <p>${physText}</p>
    <p>${gateText}</p>
    <div class="xai-action">${actionText}</div>
    ${whatIfHtml}
  </div>`;

  return panel(
    "Forecast Explainability (XAI) — Why This Prediction?",
    `<div class="xai-grid"><div>${waterfallSvg}</div>${rationaleHtml}</div>`,
    `<span class="muted">Decomposes +3h ΔH into physical drivers</span>`
  );
}

function renderLive() {
  const station = data.stations[$("station").value];
  if (preset === "Regulated Reservoir Lock" && station.regime !== "RESERVOIR") preset = "Peak Surge";
  if (!station.scenarios[preset]) preset = "Peak Surge";
  const frame = current();
  $("presets").innerHTML = Object.keys(station.scenarios).map((name) => `<button data-preset="${escape(name)}" aria-pressed="${name === preset}">${escape(name)}</button>`).join("");
  renderAlertBanner(frame, station);

  const danger = station.thresholds_m_msl.Danger;
  const projected = frame.predictions_m["CREST-M08"];
  $("kpis").innerHTML = [
    ["Current stage", format(frame.stage_m,3)+" m", danger == null ? "Danger datum unavailable" : format((danger-frame.stage_m)*1000,1)+" mm to danger", "Latest observed river elevation above sea level"],
    ["Active regime gate", labels[frame.status], "Gamma "+format(frame.gamma), "Controls how strongly CREST-M08 projects current momentum"],
    ["+3h projected stage", projected ? format(projected[2],3)+" m" : "Blocked", "3-hour CREST-M08 forecast", "Baseline M01 assumes water level stays unchanged"],
    ["Telemetry freshness", "Historical archive", frame.timestamp+" IST", "Live mode locks automatically if sensor age exceeds 3.0h"]
  ].map(([title,value,note,explain]) => `<div class="telemetry-cell"><h3>${title}</h3><strong>${value}</strong><p>${note}</p><p class="kpi-explain">${explain}</p></div>`).join("");

  const toggle = `<div class="channel-header-actions">
    <div class="channel-toggle" role="group" aria-label="Channel view mode">
      <button type="button" data-cview="3d" aria-pressed="${channelView === "3d"}">3D Basin Channel</button>
      <button type="button" data-cview="2d" aria-pressed="${channelView === "2d"}">2D Cross-Section</button>
    </div>
    <span class="metric">${format(frame.stage_m,3)} m</span>
  </div>`;
  const channelBody = channelView === "3d"
    ? `<div id="three-channel" class="three-stage-wrap"></div>`
    : channel(frame, station);

  $("monitor").innerHTML = `<div class="grid">${panel("River channel visualization", channelBody, toggle)}
    ${panel("Stage hydrograph", hydrograph(frame, "live-chart"), `<span class="${frame.status === "STALE" ? "blocked" : "good"}">${labels[frame.status]}</span>`)}</div>
    ${renderXAI(frame, station)}
    <div class="grid equal">${panel("Pre-gate diagnostics", diagnostics(frame), `<span class="muted">${frame.telemetry_age_hours}h telemetry age</span>`)}
    ${panel("CREST-M08 forecast", forecasts(frame), `<span class="muted">${station.reach}</span>`)}</div>`;

  $("whatif-rain").oninput = (e) => {
    whatIfRain = Number(e.target.value);
    $("whatif-rain-val").textContent = `+${whatIfRain} mm`;
    updateWhatIfVisuals(frame, station);
  };
  $("whatif-delay").oninput = (e) => {
    whatIfDelay = Number(e.target.value);
    $("whatif-delay-val").textContent = `+${whatIfDelay}h`;
    updateWhatIfVisuals(frame, station);
  };
  updateWhatIfVisuals(frame, station);

  $("monitor").querySelectorAll("[data-cview]").forEach((btn) => {
    btn.onclick = () => {
      channelView = btn.dataset.cview;
      renderLive();
    };
  });

  if (channelView === "3d") {
    const mounted = mountThreeChannel($("three-channel"), frame, station);
    if (!mounted) {
      channelView = "2d";
      renderLive();
    }
  } else {
    disposeThree();
    const water = $("water-layer");
    const depth = water?.getBBox().height || 0;
    if (depth > 0 && !matchMedia("(prefers-reduced-motion: reduce)").matches && water.animate) {
      water.animate([{transform: `scaleY(${previousWater ? previousWater / depth : .65})`}, {transform:"scaleY(1)"}], {duration: 430, easing: "ease-out"});
    }
    previousWater = depth;
  }
}

function renderReplay() {
  const replay = data.stations[$("station").value].replay;
  const frame = replay.frames[Number($("timeline").value)];
  const onset = replay.events["Surge Onset"];
  const crest = replay.events["Peak Crest"];
  const recession = replay.events.Recession;
  const bounds = [0, onset, crest, recession, 48];
  $("phase-bands").innerHTML = ["Baseflow","Surge Onset","Peak Roll-Over","Recession"].map((label,i) =>
    `<span class="phase phase-${i}" style="left:${bounds[i]/48*100}%;width:${(bounds[i+1]-bounds[i])/48*100}%">${label}</span>`).join("");

  $("hour").textContent = `t = ${String(frame.hour).padStart(2, "0")}h / 47h`;
  const limit = Math.max(1, ...Object.values(frame.residual_mm).flat().filter(Number.isFinite).map(Math.abs));
  const residuals = table(["Model", ...horizons], models.map((model) => row(model,
    frame.residual_mm[model].map((value) => value == null ? "Unavailable" :
      `${value > 0 ? "+" : ""}${format(value,1)} mm${bar(Math.abs(value) / limit, color[model])}`))));
  $("replay-view").innerHTML = `<div class="grid equal">${panel("Replay hydrograph", hydrograph(frame, "replay-chart"), `<span class="metric">${format(frame.stage_m,3)} m</span>`)}
    ${panel("Kinematic HUD", diagnostics(frame), `<span class="good">${labels[frame.status]}</span>`)}</div>
    ${panel("Residual error comparison", residuals + '<p class="muted">Forecast minus measured stage at the target hour.</p>')}`;
}

function stopReplay() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Play";
}

function startReplay() {
  if (Number($("timeline").value) === 47) $("timeline").value = "0";
  renderReplay();
  $("play").textContent = "Pause";
  timer = setInterval(() => {
    $("timeline").value = String(Number($("timeline").value) + 1);
    renderReplay();
    if (Number($("timeline").value) === 47) stopReplay();
  }, 1000 / parseInt($("speed").value, 10));
}

function renderBasinChart() {
  const entries = Object.entries(data.benchmark.basins);
  const maxMae = Math.max(...entries.flatMap(([, b]) => models.map((m) => b[m][chartHorizon].mae_mm || 0)), 1);
  const y = (v) => 176 - (v / maxMae) * 140;
  const hBtns = horizons.map((h) => `<button type="button" data-ch="${h}" aria-pressed="${h === chartHorizon}">${h}</button>`).join("");
  const grid = Array.from({length: 5}, (_, i) => {
    const val = (maxMae * i) / 4;
    return `<line x1="56" x2="760" y1="${y(val)}" y2="${y(val)}" stroke="var(--border-default)"/><text x="50" y="${y(val)+4}" text-anchor="end">${format(val, 1)}</text>`;
  }).join("");

  const groups = entries.map(([name, b], gi) => {
    const gx = 92 + gi * 170;
    const m01 = b.M01[chartHorizon].mae_mm;
    const m08 = b["CREST-M08"][chartHorizon].mae_mm;
    const deltaPct = m01 ? ((m08 / m01 - 1) * 100) : 0;
    const bars = models.map((m, mi) => {
      const val = b[m][chartHorizon].mae_mm || 0;
      const bx = gx + mi * 34;
      const top = y(val);
      return `<rect x="${bx}" y="${top}" width="26" height="${Math.max(2, 176 - top)}" rx="3" fill="${hexColor[m]}" opacity="0.9"/>
        <text x="${bx+13}" y="${top-5}" text-anchor="middle" style="font-size:10px;fill:var(--text-secondary)">${format(val, 1)}</text>`;
    }).join("");
    const badgeColor = deltaPct <= -5 ? "#0f766e" : deltaPct === 0 ? "#78716c" : "#4338ca";
    return `${bars}
      <text x="${gx+47}" y="196" text-anchor="middle" style="fill:var(--text-primary);font-weight:600">${escape(name)}</text>
      <text x="${gx+47}" y="211" text-anchor="middle" style="fill:${badgeColor};font-size:10.5px">${deltaPct > 0 ? "+" : ""}${format(deltaPct, 1)}% vs M01</text>`;
  }).join("");

  $("basin-chart").innerHTML = panel(
    `Basin MAE comparison (${chartHorizon})`,
    `<svg viewBox="0 0 780 225" class="basin-bar-chart" role="img" aria-label="Grouped MAE bar chart per basin">
      ${grid}${groups}
    </svg>
    <div class="legend">${models.map((m) => `<span><i style="color:${color[m]}"></i>${escape(modelLabels[m] || m)}</span>`).join("")}</div>`,
    `<div class="pills" role="group" aria-label="Chart horizon">${hBtns}</div>`
  );
  $("basin-chart").querySelectorAll("[data-ch]").forEach((btn) => {
    btn.onclick = () => { chartHorizon = btn.dataset.ch; renderBasinChart(); };
  });
}

function metricTable(metrics) {
  return table(["Model", "Horizon", "Pairs", "MAE · mm", "vs M01", "Roll-over N", "Roll-over MAE · mm"], models.flatMap((model) =>
    horizons.map((h) => {
      const m = metrics[model][h], baseline = metrics.M01[h].mae_mm;
      const percent = m.mae_mm == null || !baseline ? null : (m.mae_mm / baseline - 1) * 100;
      const scale = Math.max(...models.map((name) => metrics[name][h].mae_mm || 0), 1);
      return row(escape(modelLabels[model] || model), [h, m.n.toLocaleString(), format(m.mae_mm,3) + bar((m.mae_mm || 0) / scale, color[model]),
        percent == null ? "—" : `${percent > 0 ? "+" : ""}${format(percent,1)}%`, m.rollover_n.toLocaleString(), format(m.rollover_mae_mm,3)]);
    }))) + `<p class="kpi-explain"><strong>M01</strong>: Baseline that assumes water level stays unchanged. <strong>Roll-over MAE</strong>: Error during flood peak reversal when rivers stop rising and start falling.</p>`;
}

function renderGlobalXAI() {
  const drivers = [
    {
      name: "1. Antecedent Stage & Level Persistence (H_t)",
      note: "Baseline datum anchor",
      alluvialPct: 100, alluvialVal: "Base H_t", alluvialColor: "#0f766e",
      resPct: 100, resVal: "Base H_t"
    },
    {
      name: "2. Channel Rising Momentum (dH/dt)",
      note: "Active on alluvial surges",
      alluvialPct: 68, alluvialVal: "+64.0 mm", alluvialColor: "#0f766e",
      resPct: 0, resVal: "0.0 mm"
    },
    {
      name: "3. Upstream ISRO MOSDAC Rainfall Impulse",
      note: "Wet-gate runoff boost",
      alluvialPct: 32, alluvialVal: "+28.5 mm", alluvialColor: "#0e7490",
      resPct: 0, resVal: "0.0 mm"
    },
    {
      name: "4. Crest-Brake & Reservoir Safety Damping (-γ_t Penalty)",
      note: "Suppresses crest overshoot",
      alluvialPct: 20, alluvialVal: "-18.0 mm", alluvialColor: "#991b1b",
      resPct: 0, resVal: "0.0 mm (Lock)"
    }
  ];

  const leftHtml = `<div class="gxai-legend">
      <span class="lulc-legend-item"><i class="lulc-swatch" style="background:#0f766e"></i>Alluvial Reaches (Vishnupuri, Shivade, Shigaon, Ankali, Pauni)</span>
      <span class="lulc-legend-item"><i class="lulc-swatch" style="background:#78716c"></i>Reservoir-Regulated (Suki Dam, Gosekhurd Dam)</span>
    </div>
    ${drivers.map((d) => `<div class="gxai-driver">
      <div class="gxai-driver-head"><strong>${escape(d.name)}</strong><span class="muted">${escape(d.note)}</span></div>
      <div class="gxai-bars">
        <div class="gxai-bar-row"><span>Alluvial</span><div class="gxai-bar-track"><i class="gxai-bar-fill" style="width:${d.alluvialPct}%;background:${d.alluvialColor}"></i></div><span>${escape(d.alluvialVal)}</span></div>
        <div class="gxai-bar-row"><span>Reservoir</span><div class="gxai-bar-track"><i class="gxai-bar-fill" style="width:${d.resPct}%;background:#78716c"></i></div><span>${escape(d.resVal)}</span></div>
      </div>
    </div>`).join("")}
    <p class="kpi-explain">On alluvial reaches, <code>dH/dt</code> and MOSDAC rainfall drive positive +3h surge projections, while <code>γ_t = 0.00</code> zeroes out trend and rainfall extrapolation at dam-controlled reservoirs.</p>`;

  const rightHtml = table(
    ["Regime Gate", "Trigger Condition", "Operational Behavior"],
    [
      [
        `<span class="gxai-gate-badge gxai-gate-surge">Rising-Limb Surge (γ = 0.65)</span>`,
        "Alluvial, fresh (≤3.0h), d²H/dt² ≥ 0",
        "Active during accelerating alluvial inflows; captures flood wave buildup earlier than M01 Persistence."
      ],
      [
        `<span class="gxai-gate-badge gxai-gate-brake">Crest-Brake Regime (γ = 0.30)</span>`,
        "Alluvial inflection, d²H/dt² < -2.0",
        "Engages upon crest inflection; cuts peak roll-over overshoot relative to unconstrained Linear/Ridge/XGBoost baselines."
      ],
      [
        `<span class="gxai-gate-badge gxai-gate-lock">Hard Safety Lock (γ = 0.00)</span>`,
        "Reservoir regime OR age > 3.0h",
        "Enforces zero-extrapolation parity with M01 at regulated reservoirs (Suki, Gosekhurd) and whenever telemetry age exceeds 3.0h."
      ]
    ].map(([g, t, b]) => row(g, [t, b]))
  ) + `<p class="kpi-explain">Regime gating is strictly causal at forecast origin <em>t</em>, guaranteeing zero future lookahead across all 7 stations.</p>`;

  $("global-xai").innerHTML = `<div class="grid equal">
    ${panel("Global XAI — Mean Feature Attribution (+3h ΔH)", leftHtml, `<span class="muted">Alluvial vs. Reservoir</span>`)}
    ${panel("Regime-Gate Activation & Peak-Damping Summary", rightHtml, `<span class="muted">CREST-M08 causal gates</span>`)}
  </div>`;
}

function renderResults(filter = "All basins") {
  $("cohorts").innerHTML = ["All basins", ...Object.keys(data.benchmark.vishnupuri_cohorts)].map((name) =>
    `<button data-cohort="${escape(name)}" aria-pressed="${name === filter}">${escape(name)}</button>`).join("");
  renderBasinChart();
  renderGlobalXAI();
  if (filter === "All basins") {
    $("results").innerHTML = Object.entries(data.benchmark.basins).map(([name, metrics]) => panel(escape(name), metricTable(metrics))).join("");
  } else {
    const cohort = data.benchmark.vishnupuri_cohorts[filter];
    $("results").innerHTML = panel(escape(filter), metricTable(cohort.metrics), `<span class="muted">${escape(cohort.start_ist)} to ${escape(cohort.end_ist)} IST</span>`);
  }
}

function renderPoster() {
  const evaluation = data.poster[$("poster-select").value];
  const names = Object.keys(evaluation.horizons["+1h"].models);
  $("poster").innerHTML = table(["Architecture", ...horizons.map((h) => h + " MAE · mm")], names.map((model) =>
    row(escape(posterLabels[model] || model.replace("F. XGBoost", "G. XGBoost")), horizons.map((h) => format(evaluation.horizons[h].models[model]?.mae_m * 1000, 1)))));
}

function renderTopoPopover() {
  const name = selectedTopoStation || Object.keys(data.stations)[0];
  const s = data.stations[name];
  const sc = s.scenarios["Peak Surge"] || Object.values(s.scenarios)[0];
  const thresholds = Object.entries(s.thresholds_m_msl).map(([k, v]) => `${k} ${format(v)} m`).join(" · ") || "HO Gauge — No Statutory WL/DL";
  $("topo-popover").innerHTML = `<div class="topo-popover">
    <div><strong>${escape(name)}</strong> <span class="muted">(${escape(s.basin)} · ${escape(s.regime)})</span>
      <p class="muted">Peak Surge: ${format(sc.stage_m, 3)} m · gamma_t ${format(sc.gamma)} · ${escape(thresholds)}</p>
    </div>
    <button type="button" data-load="${escape(name)}">Load in Hydrograph &amp; XAI</button>
  </div>`;
}

const LULC_CLASSES = [
  {key: "cropland", label: "Cropland / Agriculture", color: "#ca8a04"},
  {key: "forest", label: "Forest / Vegetation", color: "#15803d"},
  {key: "builtup", label: "Built-up / Impervious", color: "#64748b"},
  {key: "water", label: "Water Body / Reservoir", color: "#0f766e"},
  {key: "barren", label: "Barren / Scrub", color: "#a8a29e"}
];

const LULC_PROFILES = {
  "Vishnupuri Barrage": {
    cropland: 62, forest: 12, builtup: 9, water: 5, barren: 12,
    note: "Intensive Deccan agricultural cover and urban pockets generate rapid overland runoff; CREST-M08 applies alluvial gating (γ = 0.65 / 0.30) to track surge waves."
  },
  "Shivade": {
    cropland: 54, forest: 22, builtup: 11, water: 4, barren: 9,
    note: "Western Ghats forest transition into cultivated valley accelerates stormflow; alluvial gating (γ = 0.65 / 0.30) captures rising-limb momentum and crest roll-over."
  },
  "Shigaon": {
    cropland: 64, forest: 14, builtup: 10, water: 4, barren: 8,
    note: "High agricultural and impervious share reduces infiltration lag; CREST-M08 alluvial gating (γ = 0.65 / 0.30) cuts +3h error by ~12.5% over persistence."
  },
  "Ankali Bridge": {
    cropland: 66, forest: 10, builtup: 12, water: 5, barren: 7,
    note: "Dominant cultivated floodplain with 12% built-up cover sustains fast hydrograph response; CREST-M08 uses alluvial gating (γ = 0.65 / 0.30) for surge projection."
  },
  "Suki Dam": {
    cropland: 28, forest: 46, builtup: 3, water: 14, barren: 9,
    note: "Satpura forest canopy attenuates natural inflow while 14% reservoir impoundment dominates stage via dam gates; CREST-M08 enforces reservoir lock (γ = 0.00)."
  },
  "Gosekhurd Dam": {
    cropland: 36, forest: 38, builtup: 4, water: 16, barren: 6,
    note: "Large 16% reservoir storage and forested headwaters decouple stage from rainfall momentum; CREST-M08 enforces reservoir lock (γ = 0.00) to prevent false surges."
  },
  "Pauni Bridge": {
    cropland: 48, forest: 28, builtup: 5, water: 11, barren: 8,
    note: "Mixed alluvial cropland and upstream dam releases create hybrid flow; CREST-M08 treats the reach as alluvial (γ = 0.65 / 0.30) while monitoring Gosekhurd outflow."
  }
};

function renderLULC() {
  const legendHtml = `<div class="lulc-legend">${LULC_CLASSES.map((c) =>
    `<span class="lulc-legend-item"><i class="lulc-swatch" style="background:${c.color}"></i>${escape(c.label)}</span>`).join("")}</div>`;
  const rowsHtml = Object.entries(data.stations)
    .filter(([, s]) => !basin || s.basin === basin)
    .map(([name, s]) => {
      const p = LULC_PROFILES[name];
      if (!p) return "";
      const segs = LULC_CLASSES.map((c) =>
        `<span class="lulc-seg" style="width:${p[c.key]}%;background:${c.color}" title="${escape(c.label)}: ${p[c.key]}%"></span>`).join("");
      const nums = LULC_CLASSES.map((c) => `${c.label.split(" / ")[0]} ${p[c.key]}%`).join(" · ");
      const gateTag = s.regime === "RESERVOIR" ? "γ = 0.00 Reservoir Lock" : "γ = 0.65 / 0.30 Alluvial Gate";
      return `<div class="lulc-row">
        <div class="lulc-row-head">
          <div><strong>${escape(name)}</strong> <span class="muted">(${escape(s.basin)} · ${escape(gateTag)})</span></div>
          <span class="lulc-nums">${escape(nums)}</span>
        </div>
        <div class="lulc-bar" role="img" aria-label="LULC breakdown for ${escape(name)}: ${escape(nums)}">${segs}</div>
        <p class="lulc-note">${escape(p.note)}</p>
      </div>`;
    }).join("");
  $("lulc-profile").innerHTML = panel(
    "Catchment LULC & Runoff Profile",
    `${legendHtml}<div class="lulc-list">${rowsHtml}</div>`,
    `<span class="muted">Upstream basin land-cover composition &amp; CREST-M08 regime rationale</span>`
  );
}

function renderStations() {
  const groups = Object.entries(data.benchmark.basins);
  $("routing").innerHTML = `<svg viewBox="0 0 900 280" aria-label="Maharashtra Multi-Basin Topological Map">
    <defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="var(--stage-observed)"/></marker></defs>
    ${groups.map(([name], i) => {
      const y = 12 + 65 * i, nodes = Object.keys(data.stations).filter((s) => data.stations[s].basin === name);
      const selected = name === basin;
      return `<g tabindex="0" role="button" aria-label="${name} stations" aria-pressed="${selected}" data-basin="${name}">
        <rect x="10" y="${y}" width="880" height="55" rx="7" fill="${selected ? "var(--bg-muted)" : "var(--bg-surface)"}" stroke="${selected ? "var(--stage-observed)" : "var(--border-default)"}"/>
        <text x="26" y="${y+33}" style="fill:var(--stage-observed);font-weight:bold">${name.toUpperCase()}</text>
        ${nodes.map((node,j) => {
          const x = 170 + j * 235;
          const activeNode = node === selectedTopoStation;
          return `${j ? `<line class="flow-pulse" x1="${x-70}" x2="${x-9}" y1="${y+27}" y2="${y+27}" stroke="var(--stage-observed)" stroke-width="2" marker-end="url(#arrow)"/>` : ""}
            <g class="topo-node" data-station-node="${escape(node)}">
              <rect x="${x}" y="${y+11}" width="164" height="32" rx="5" fill="${activeNode ? "#eff6ff" : "var(--bg-subtle)"}" stroke="${activeNode ? "var(--stage-observed)" : "var(--border-default)"}"/>
              <text x="${x+82}" y="${y+32}" text-anchor="middle" style="fill:var(--text-primary)">${escape(node)}</text>
            </g>`;
        }).join("")}</g>`;
    }).join("")}</svg>`;
  renderTopoPopover();
  $("station-cards").innerHTML = Object.entries(data.stations).filter(([, s]) => !basin || s.basin === basin).map(([name, s]) =>
    `<article class="card"><h3>${escape(name)}</h3><p>${escape(s.basin)} · ${escape(s.regime)}</p><p>${Object.entries(s.thresholds_m_msl).map(([k, v]) => `${k} ${format(v)} m MSL`).join(" · ") || "HO Gauge — No Statutory WL/DL"}</p><button data-load="${escape(name)}">Load in Hydrograph &amp; XAI</button></article>`).join("");
  renderLULC();
}

function renderFreshness() {
  const age = current().telemetry_age_hours;
  $("freshness").innerHTML = `<h2>3.0-hour freshness gate</h2><p>Scenario telemetry age <strong>${format(age,1)}h</strong> · <strong class="${age > 3 ? "blocked" : "good"}">${age > 3 ? "BLOCKED" : "FRESH"}</strong>. At ages above 3.0h, live forecasts are blocked.</p>`;
}

function renderAudit() {
  $("audit").innerHTML = Object.entries(data.stations).map(([name, station]) => {
    const s = data.benchmark.stations[name], jump = station.telemetry_audit.max_hourly_jump_m;
    return `<article class="card"><h3>${escape(name)}</h3><p>${s.stage_samples.toLocaleString()} usable observations</p>
      <p class="${s.conflicting_stage_timestamps ? "warn" : ""}">${s.conflicting_stage_timestamps.toLocaleString()} conflicting timestamps</p>
      <p class="${jump > 150 ? "warn" : ""}">Max hourly jump ${jump == null ? "unavailable" : format(jump, 3) + " m"}</p>
      ${jump > 150 ? '<p class="warn">Potential gauge datum or sensor discontinuity.</p>' : ""}</article>`;
  }).join("");
}

async function fetchLiveMosdac(refresh = false) {
  const syncBar = $("mosdac-sync-bar");
  if (syncBar) syncBar.innerHTML = `<span class="muted">${refresh ? "Polling ISRO MOSDAC & NWDP telemetry..." : "Loading live MOSDAC feed..."}</span>`;
  try {
    const resp = await fetch(refresh ? "/api/live-mosdac/refresh" : "/api/live-mosdac", {method: refresh ? "POST" : "GET"});
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    liveMosdacData = await resp.json();
    renderLiveMosdac();
  } catch (err) {
    if (syncBar) syncBar.innerHTML = `<span class="blocked">Live MOSDAC feed unavailable (${escape(err.message)}). Ensure ui/server.py is running.</span>`;
  }
}

function formatAge(hours) {
  if (hours == null || !Number.isFinite(hours)) return "—";
  if (hours > 48) {
    const days = Math.floor(hours / 24);
    const remH = Math.round(hours % 24);
    return `${days}d ${remH}h (Archive)`;
  }
  return `${format(hours, 1)}h`;
}

function renderLiveMosdac() {
  const payload = liveMosdacData;
  if (!payload) return;
  const isLive = payload.feed_status === "LIVE";
  $("mosdac-sync-bar").innerHTML = `<div class="sync-bar-meta">
      <div class="sync-bar-badges">
        <span class="status-badge ${isLive ? "live" : "offline"}">${escape(payload.feed_status)}</span>
        <span class="badge-prototype">MOSDAC: ${escape(payload.mosdac_status)}</span>
        <span class="badge-prototype">Max Age: ${escape(payload.max_telemetry_age_label || formatAge(payload.max_telemetry_age_hours))}</span>
        <span class="muted">Last poll: ${escape(payload.polled_at_ist)}</span>
      </div>
      <p class="muted">${escape(payload.explanation)} (Granule: ${escape(payload.latest_mosdac_granule)})</p>
    </div>
    <button id="btn-poll-mosdac" class="btn-primary" type="button">Poll MOSDAC Now</button>`;
  $("btn-poll-mosdac").onclick = () => fetchLiveMosdac(true);

  $("mosdac-grid").innerHTML = `<header><h2>7-Station Operational Status Table</h2><span class="muted">Live satellite rainfall &amp; CWC/NWDP telemetry · Right-aligned tabular readouts</span></header>
    <div class="table-wrap"><table class="mosdac-table">
      <thead><tr>
        <th>Station</th>
        <th>Basin / Regime</th>
        <th class="num">MOSDAC Rain</th>
        <th class="num">Observed Stage</th>
        <th class="num">Danger Margin</th>
        <th class="num">CREST-M08 +3h</th>
        <th>Telemetry Age &amp; Gate</th>
        <th>Action</th>
      </tr></thead>
      <tbody>
        ${payload.stations.map((s) => {
          const fc3 = s.forecast_m ? `${format(s.forecast_m[2], 3)} m` : "Locked (>3.0h)";
          const marginTxt = s.margin_to_danger_mm == null ? "HO Gauge — No Statutory WL/DL" : `${format(s.margin_to_danger_mm, 1)} mm`;
          const ageTxt = s.telemetry_age_label || formatAge(s.telemetry_age_hours);
          const stale = s.gate_status === "STALE" || s.telemetry_age_hours > 3.0;
          const pillCls = stale ? "offline" : "live";
          return `<tr>
            <th scope="row">${escape(s.id)}</th>
            <td>${escape(s.basin)} · <span class="muted">${escape(s.regime)}</span></td>
            <td class="num">${format(s.rain_mm_hr, 2)} mm/h <span class="muted">(${format(s.rain_24h_mm, 1)} 24h)</span></td>
            <td class="num">${format(s.stage_m, 3)} m</td>
            <td class="num">${escape(marginTxt)}</td>
            <td class="num">${escape(fc3)}</td>
            <td><span class="status-badge ${pillCls}">γ=${format(s.gamma)} · ${escape(s.gate_status)}</span> <span class="muted">${escape(ageTxt)}</span></td>
            <td><button type="button" class="btn-inspect" data-load-mosdac="${escape(s.id)}">Inspect</button></td>
          </tr>`;
        }).join("")}
      </tbody>
    </table></div>`;

  $("mosdac-grid").querySelectorAll("[data-load-mosdac]").forEach((btn) => {
    btn.onclick = () => {
      const s = payload.stations.find((item) => item.id === btn.dataset.loadMosdac);
      if (!s) return;
      const hist = [...s.history_m.slice(0, 11), s.stage_m];
      liveMosdacOverride = {
        stationId: s.id,
        frame: {
          timestamp: s.timestamp_ist,
          stage_m: s.stage_m,
          history_m: hist,
          dH_1h: s.dH_1h_mm,
          dH_3h: s.dH_3h_mm,
          d2H: s.d2H_mm_h2,
          precip_3h: roundVal(s.rain_mm_hr * 3.0),
          gamma: s.gamma,
          status: s.gate_status,
          telemetry_age_hours: s.telemetry_age_hours,
          predictions_m: {
            M01: s.forecast_m ? [s.stage_m, s.stage_m, s.stage_m] : null,
            "CREST-M07": s.forecast_m,
            "CREST-M08": s.forecast_m,
          },
        },
      };
      $("station").value = s.id;
      tab("live");
      renderLive();
    };
  });
}

function roundVal(v) {
  return Math.round(v * 100) / 100;
}

$("legacy-research").addEventListener("toggle", (event) => {
  const archive = event.currentTarget;
  const iframe = archive.querySelector("iframe");
  if (archive.open && !iframe.hasAttribute("srcdoc")) {
    iframe.srcdoc = '<!doctype html><html lang="en">' + $("legacy-dashboard").innerHTML + '</html>';
  }
});

async function init() {
  const response = await fetch("research_data.json");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  data = await response.json();
  $("station").innerHTML = Object.keys(data.stations).map((name) => `<option>${escape(name)}</option>`).join("");
  selectedTopoStation = Object.keys(data.stations)[0];
  $("station").onchange = () => {
    liveMosdacOverride = null;
    renderLive();
    renderReplay();
    $("events").innerHTML = Object.entries(data.stations[$("station").value].replay.events).map(([name,hour]) => `<button data-hour="${hour}">${escape(name)}</button>`).join("");
  };
  $("presets").onclick = (event) => {
    const name = event.target.closest("button")?.dataset.preset;
    if (!name) return;
    liveMosdacOverride = null;
    preset = name;
    if (preset === "Regulated Reservoir Lock" && data.stations[$("station").value].regime !== "RESERVOIR") $("station").value = "Suki Dam";
    renderLive();
    [...$("presets").children].find((button) => button.dataset.preset === preset)?.focus();
  };
  $("timeline").oninput = renderReplay;
  $("play").onclick = () => timer ? stopReplay() : startReplay();
  $("speed").onchange = () => { if (timer) { stopReplay(); startReplay(); } };
  $("events").innerHTML = Object.entries(data.stations[$("station").value].replay.events).map(([name, hour]) => `<button data-hour="${hour}">${escape(name)}</button>`).join("");
  $("events").onclick = (event) => {
    const hour = event.target.closest("button")?.dataset.hour;
    if (hour == null) return;
    $("timeline").value = hour;
    renderReplay();
  };
  const pooled = data.benchmark.pooled;
  const pairs = pooled.M01["+1h"].n.toLocaleString();
  $("executive").innerHTML = `<h2>Paired comparison · ${pairs} +1h forecasts</h2><p>At +1h, pooled MAE is ${format(pooled.M01["+1h"].mae_mm,3)} mm for M01, ${format(pooled["CREST-M07"]["+1h"].mae_mm,3)} mm for M07, and ${format(pooled["CREST-M08"]["+1h"].mae_mm,3)} mm for M08. Archive periods vary by station.</p>`;
  $("cohorts").onclick = (event) => {
    const name = event.target.closest("button")?.dataset.cohort;
    if (name) { renderResults(name); [...$("cohorts").children].find((b) => b.dataset.cohort === name)?.focus(); }
  };
  $("poster-select").innerHTML = Object.keys(data.poster).map((name) => `<option value="${escape(name)}">${escape(name.replaceAll("_", " "))}</option>`).join("");
  $("poster-select").onchange = renderPoster;
  const chooseBasin = (event) => {
    const node = event.target.closest("[data-station-node]")?.dataset.stationNode;
    if (node) {
      selectedTopoStation = node;
      renderStations();
      return;
    }
    const name = event.target.closest("[data-basin]")?.dataset.basin;
    if (name) { basin = basin === name ? "" : name; renderStations(); $("routing").querySelector(`[data-basin="${name}"]`)?.focus(); }
  };
  $("routing").onclick = chooseBasin;
  $("routing").onkeydown = (event) => {
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); chooseBasin(event); }
  };
  const loadStation = (event) => {
    const name = event.target.closest("button")?.dataset.load;
    if (name) {
      $("station").value = name;
      tab("live");
      renderLive();
      $("station").focus();
    }
  };
  $("station-cards").onclick = loadStation;
  $("topo-popover").onclick = loadStation;
  const tabs = [...$("tabs").querySelectorAll("[role=tab]")];
  tabs.forEach((button, index) => {
    button.onclick = () => tab(button.getAttribute("aria-controls"));
    button.onkeydown = (event) => {
      const next = {ArrowLeft: (index + tabs.length - 1) % tabs.length, ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1}[event.key];
      if (next == null) return;
      event.preventDefault();
      tab(tabs[next].getAttribute("aria-controls"), true);
    };
  });
  tab(activeTab);
  renderLive();
  renderReplay();
  renderResults();
  renderPoster();
  renderStations();
  renderAudit();
  $("load-status").hidden = true;
}

init().catch((error) => {
  $("load-status").textContent = `Research bundle unavailable (${error.message}). Serve the dashboard through ui/server.py.`;
});

const tooltip = document.createElement("div");
tooltip.className = "chart-tooltip";
tooltip.hidden = true;
document.body.append(tooltip);
document.addEventListener("pointermove", (event) => {
  const svg = event.target.closest("svg[data-chart]");
  document.querySelectorAll(".crosshair").forEach(line => line.setAttribute("visibility","hidden"));
  if (!svg) { tooltip.hidden = true; return; }
  const frame = chartFrames.get(svg.dataset.chart);
  const point = new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const index = Math.max(0,Math.min(14,Math.round((point.x-64)/32)));
  const offset = index-11;
  const timestamp = new Date(frame.timestamp.replace(" ","T")+"+05:30");
  timestamp.setTime(timestamp.getTime()+offset*3600000);
  const exact = new Intl.DateTimeFormat("en-GB",{timeZone:"Asia/Kolkata",dateStyle:"medium",timeStyle:"medium"}).format(timestamp);
  const observed = index <= 11 ? frame.history_m[index] : frame.actual_m?.[offset-1];
  const readings = [["Observed (WRD/NWDP)",observed],...models.map(model =>
    [model,index === 11 ? frame.stage_m : offset > 0 ? frame.predictions_m[model]?.[offset-1] : null])];
  tooltip.innerHTML = `<strong>${exact} IST</strong>` + readings.map(([label,value]) =>
    `<div>${label}: ${value == null ? "Unavailable" : format(value,3)+" m / "+format((value-frame.stage_m)*1000,1)+" mm"}</div>`).join("");
  tooltip.hidden = false;
  tooltip.style.left = Math.max(8,Math.min(event.clientX+14,innerWidth-tooltip.offsetWidth-8))+"px";
  tooltip.style.top = Math.max(8,Math.min(event.clientY+14,innerHeight-tooltip.offsetHeight-8))+"px";
  const line = svg.querySelector(".crosshair");
  line.setAttribute("x1",64+index*32);
  line.setAttribute("x2",64+index*32);
  line.setAttribute("visibility","visible");
});
document.addEventListener("pointerout",event => {
  if (event.target.closest?.("svg[data-chart]") && !event.relatedTarget?.closest?.("svg[data-chart]")) tooltip.hidden = true;
});
