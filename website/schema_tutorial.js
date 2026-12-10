

/* ============================================================
   Utilities
   ============================================================ */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function() {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function permute(n, rng) {
  const arr = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}
function sigmoid(x) {
  const c = Math.max(-30, Math.min(30, x));
  return 1 / (1 + Math.exp(-c));
}
function setupHiDPI(canvas, logicalH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(260, Math.floor(rect.width || 440));
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(logicalH * dpr);
  canvas.style.height = logicalH + "px";
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h: logicalH };
}

/* ============================================================
   Navigation & View Switching
   ============================================================ */
let currentView = "intro";
function stopAnimations() {
  tseState.playing = false; tseState.lastTs = 0;
  if (tseState.rafId) cancelAnimationFrame(tseState.rafId);
  tseState.rafId = null;
  document.getElementById("tse-play-btn").textContent = "▷ Play Animation";
  for (const [state, id] of [[s1State, 's1-play-btn'], [s3State, 's3-play-btn']]) {
    clearInterval(state.timer); state.playing = false;
    document.getElementById(id).textContent = '▷';
  }
  clearInterval(pxState.autoTimer); pxState.autoTimer = null;
  clearTimeout(pxState.pendingTimer); pxState.pendingTimer = null;
  if (pxState.rafId) cancelAnimationFrame(pxState.rafId);
  pxState.rafId = null; pxState.loopRunning = false;
}
const routeAliases = {intro:'introduction',learning:'sec-2',representations:'sec-1',plasticity:'sec-3',freezing:'sec-3',competitive:'sec-4'};
function applyRoute() {
  stopAnimations();
  const hash = location.hash.slice(1) || 'introduction', target = routeAliases[hash] || hash;
  const isIntro = ['introduction','intro-history','intro-tse'].includes(target);
  currentView = isIntro ? 'intro' : 'model';
  if (hash === 'freezing') document.getElementById('s2-view-select').value = 'freeze';
  document.getElementById('introduction').classList.toggle('active', isIntro);
  document.getElementById('model').classList.toggle('active', !isIntro);
  for (const [id, active] of [['nav-intro',isIntro],['nav-model',!isIntro]]) {
    document.getElementById(id).classList.toggle('active',active);
    if (active) document.getElementById(id).setAttribute('aria-current','page');
    else document.getElementById(id).removeAttribute('aria-current');
  }
  document.querySelector('.navigation-toggle')?.setAttribute('aria-expanded','false');
  document.getElementById('toc-intro-links').style.display = isIntro ? 'block' : 'none';
  document.getElementById('toc-model-links').style.display = isIntro ? 'none' : 'block';
  requestAnimationFrame(() => {
    if (isIntro) renderTseCanvas();
    else { renderSim1Plots(); renderPixelGame(); startSokoLoop(); renderSim2Plots(); renderSim3Plots(); }
    if (['introduction','model'].includes(target)) window.scrollTo({top:0,behavior:'instant'});
    else document.getElementById(target)?.scrollIntoView({behavior:'instant'});
  });
}
window.addEventListener('hashchange', applyRoute);
document.addEventListener('visibilitychange',()=>{if(document.hidden) stopAnimations();else if(currentView==='model') startSokoLoop();});

window.addEventListener("scroll", () => {
  const ids = currentView === "intro" ? ["intro-history", "intro-tse"] : ["sec-1", "sec-2", "sec-3", "sec-4", "sec-5"];
  let cur = ids[0];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (el && el.getBoundingClientRect().top <= 130) cur = id;
  }
  document.querySelectorAll(".toc-link").forEach((a) => {
    a.classList.toggle("active", a.getAttribute("href") === "#" + cur);
  });
}, { passive: true });

/* ============================================================
   VIEW 1: Animated Tse et al. (2007, 2011) Rodent Experiment
   ============================================================ */
const TSE_STAGES = [
  {
    title: "Step 1 (Weeks 1–6): Building the Spatial Schema (OPA)",
    text: "In the Start Box, the rat tastes a tiny pellet of Flavor 2, the gate slides open, and it runs straight to Well 2 to dig. Over 6 weeks, the 6 original pairs (OPA) form a rock-solid spatial schema in the neocortex.",
    iegNPA: 0.22, iegNM: 0.0, iegNPALbl: "Baseline (22%)", iegNMLbl: "—",
  },
  {
    title: "Step 2 (Day 20): Single-Day Training on New Pairs (NPA vs. NM)",
    text: "Left (NPA): 2 new flavors (7, 8) replace wells inside the familiar arena—triggering a huge cortical plasticity (IEG) surge. Right (NM): 6 new flavors (A–F) are introduced in an unfamiliar room with new landmarks.",
    iegNPA: 0.92, iegNM: 0.28, iegNPALbl: "High Surge (92%)", iegNMLbl: "Weak (28%)",
  },
  {
    title: "Step 3 (48 Hours Later): Memory Test After Hippocampal Lesion",
    text: "Given Flavor 7 in the familiar arena (left), the rat runs straight to Well 7 and digs up the pellet—proving rapid cortical consolidation! In the novel room (right), it wanders to empty wrong wells near chance.",
    iegNPA: 0.94, iegNM: 0.25, iegNPALbl: "Consolidated (94%)", iegNMLbl: "Failed (25%)",
  }
];

let tseState = {
  stage: 0,
  phase: 0.0,
  playing: true,
  rafId: null,
  lastTs: 0,
  sandSeeds: Array.from({ length: 55 }, (_, i) => ({
    rx: ((i * 73 + 19) % 94 + 3) / 100,
    ry: ((i * 41 + 11) % 92 + 4) / 100,
    r: (i % 3 === 0) ? 1.3 : 0.85,
  })),
};

function drawTseRat(ctx, x, y, angle, furColor, timeSec, isRunning, isDigging) {
  ctx.save();
  ctx.translate(x, y);
  const wiggle = isDigging ? Math.sin(timeSec * 32) * 0.22 : (isRunning ? Math.sin(timeSec * 20) * 0.07 : 0);
  ctx.rotate(angle + wiggle);

  // Soft ground shadow
  ctx.fillStyle = "rgba(15, 23, 42, 0.16)";
  ctx.beginPath();
  ctx.ellipse(-1, 3, 10.5, 6.2, 0, 0, Math.PI * 2);
  ctx.fill();

  // Scurrying tiny pink paws
  const pawShift = isRunning ? Math.sin(timeSec * 24) * 2.5 : (isDigging ? Math.sin(timeSec * 36) * 2.2 : 0);
  ctx.fillStyle = "#f472b6";
  ctx.beginPath();
  ctx.ellipse(4 + pawShift, -5.8, 2.4, 1.3, 0.2, 0, Math.PI * 2);
  ctx.ellipse(4 - pawShift, 5.8, 2.4, 1.3, -0.2, 0, Math.PI * 2);
  ctx.ellipse(-4 - pawShift * 0.7, -5.5, 2.2, 1.3, -0.2, 0, Math.PI * 2);
  ctx.ellipse(-4 + pawShift * 0.7, 5.5, 2.2, 1.3, 0.2, 0, Math.PI * 2);
  ctx.fill();

  // Wiggling pink tail
  const tailWag = Math.sin(timeSec * (isRunning ? 16 : 5)) * 4.5;
  ctx.strokeStyle = "#f9a8d4";
  ctx.lineWidth = 2.0;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(-9, 0);
  ctx.quadraticCurveTo(-15, tailWag, -21, -tailWag * 0.6);
  ctx.stroke();

  // Plump teardrop body
  ctx.fillStyle = furColor;
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.ellipse(0, 0, 10, 6.2, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Subtle back highlight
  ctx.fillStyle = "rgba(255,255,255,0.55)";
  ctx.beginPath();
  ctx.ellipse(-1, -1.5, 5.5, 2.4, -0.1, 0, Math.PI * 2);
  ctx.fill();

  // Cute round ears (outer + pink inner)
  [-4.4, 4.4].forEach(ey => {
    ctx.fillStyle = furColor;
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(4.2, ey, 3.0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#fda4af";
    ctx.beginPath(); ctx.arc(4.4, ey, 1.6, 0, Math.PI * 2); ctx.fill();
  });

  // Beady eyes
  ctx.fillStyle = "#0f172a";
  ctx.beginPath();
  ctx.arc(6.8, -2.2, 1.15, 0, Math.PI * 2);
  ctx.arc(6.8, 2.2, 1.15, 0, Math.PI * 2);
  ctx.fill();

  // Whiskers
  ctx.strokeStyle = "rgba(71,85,105,0.55)";
  ctx.lineWidth = 0.7;
  ctx.beginPath();
  ctx.moveTo(9, -1.5); ctx.lineTo(13, -4.2);
  ctx.moveTo(9, -0.8); ctx.lineTo(13.5, -1.8);
  ctx.moveTo(9, 1.5); ctx.lineTo(13, 4.2);
  ctx.moveTo(9, 0.8); ctx.lineTo(13.5, 1.8);
  ctx.stroke();

  // Pink nose
  ctx.fillStyle = "#fb7185";
  ctx.beginPath(); ctx.arc(10.2, 0, 1.6, 0, Math.PI * 2); ctx.fill();

  ctx.restore();
}

function drawTseWell(ctx, cx, cy, lbl, style, digProgress, timeSec) {
  ctx.save();
  // Expanding radar ring on active target
  if (digProgress > 0) {
    const rPulse = 14 + ((timeSec * 22) % 12);
    const alpha = Math.max(0, 0.55 - ((rPulse - 14) / 12) * 0.55);
    ctx.strokeStyle = style === "new" ? `rgba(230,126,34,${alpha})` : `rgba(22,163,74,${alpha})`;
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(cx, cy, rPulse, 0, Math.PI * 2); ctx.stroke();
  }

  // Outer sand mound rim
  ctx.fillStyle = "rgba(180, 155, 115, 0.28)";
  ctx.beginPath(); ctx.arc(cx, cy, 14.5, 0, Math.PI * 2); ctx.fill();

  // Recessed well cup
  const fills = { old: "#e2e8f0", targetOld: "#dcfce7", new: "#f97316", nm: "#ef4444", dim: "#f1f5f9" };
  const strokes = { old: "#64748b", targetOld: "#16a34a", new: "#9a3412", nm: "#991b1b", dim: "#cbd5e1" };
  const texts = { old: "#334155", targetOld: "#166534", new: "#ffffff", nm: "#ffffff", dim: "#94a3b8" };
  ctx.fillStyle = fills[style];
  ctx.strokeStyle = strokes[style];
  ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.arc(cx, cy, 11.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

  // Inner subtle depth ring
  ctx.strokeStyle = "rgba(255,255,255,0.45)";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(cx, cy, 9.2, 0, Math.PI * 2); ctx.stroke();

  ctx.fillStyle = texts[style];
  ctx.font = "700 10.5px -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(lbl, cx, cy + 3.8);

  // Flying sand specks while digging
  if (digProgress > 0 && digProgress < 1) {
    for (let k = 0; k < 6; k++) {
      const ang = (k / 6) * Math.PI * 2 + timeSec * 5;
      const dist = 10 + ((timeSec * 28 + k * 5) % 11);
      ctx.fillStyle = "#d97706";
      ctx.fillRect(cx + Math.cos(ang) * dist, cy + Math.sin(ang) * dist, 2.2, 2.2);
    }
  }
  ctx.restore();
}

function drawTseThoughtBubble(ctx, x, y, text, color, bg) {
  ctx.save();
  ctx.font = "700 10px -apple-system, sans-serif";
  const tw = Math.max(40, ctx.measureText(text).width + 14);
  const bx = x - tw / 2, by = y - 22;
  ctx.fillStyle = bg || "#ffffff";
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(bx, by, tw, 18, 6);
  else ctx.rect(bx, by, tw, 18);
  ctx.fill();
  ctx.stroke();
  ctx.beginPath(); ctx.arc(x, by + 20.5, 2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.fillText(text, x, by + 12.5);
  ctx.restore();
}

function drawTseLandmarks(ctx, bx, by, bw, bh, isNovel) {
  ctx.save();
  if (!isNovel) {
    // Familiar Arena landmarks: Blue Triangle, Blue Square, Wall Banner
    ctx.fillStyle = "#60a5fa"; ctx.strokeStyle = "#1d4ed8"; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(bx + 12, by + 20); ctx.lineTo(bx + 21, by + 6); ctx.lineTo(bx + 30, by + 20); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#93c5fd";
    ctx.fillRect(bx + bw - 26, by + 7, 14, 12); ctx.strokeRect(bx + bw - 26, by + 7, 14, 12);
    ctx.fillStyle = "#bfdbfe";
    ctx.fillRect(bx + bw - 10, by + bh * 0.45, 7, 22);
    ctx.strokeRect(bx + bw - 10, by + bh * 0.45, 7, 22);
  } else {
    // Novel Room landmarks: Red Diamond, Cross, Arch
    ctx.fillStyle = "#fca5a5"; ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(bx + 20, by + 6); ctx.lineTo(bx + 28, by + 14); ctx.lineTo(bx + 20, by + 22); ctx.lineTo(bx + 12, by + 14); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(bx + bw - 25, by + 8); ctx.lineTo(bx + bw - 13, by + 20);
    ctx.moveTo(bx + bw - 13, by + 8); ctx.lineTo(bx + bw - 25, by + 20);
    ctx.stroke();
    ctx.fillStyle = "#fecaca";
    ctx.beginPath(); ctx.arc(bx + bw - 8, by + bh * 0.52, 6, Math.PI * 0.5, Math.PI * 1.5); ctx.fill(); ctx.stroke();
  }
  ctx.restore();
}

function drawTseStartBox(ctx, cx, by, cueText, cueColor, bgColor, gateOpen) {
  const sw = 124, sh = 26;
  ctx.save();
  ctx.fillStyle = bgColor;
  ctx.strokeStyle = cueColor;
  ctx.lineWidth = 1.6;
  ctx.fillRect(cx - sw / 2, by, sw, sh);
  ctx.strokeRect(cx - sw / 2, by, sw, sh);
  if (gateOpen) {
    ctx.fillStyle = "#faf4e6";
    ctx.fillRect(cx - 14, by - 2, 28, 4);
  } else {
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(cx - 14, by); ctx.lineTo(cx + 14, by); ctx.stroke();
  }
  ctx.fillStyle = cueColor;
  ctx.font = "700 10px -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(cueText, cx, by + 16.5);
  ctx.restore();
}

function interpPath(pts, t) {
  if (t <= 0) return { x: pts[0][0], y: pts[0][1], angle: -Math.PI / 2 };
  const segs = pts.length - 1;
  if (segs === 1) {
    const f = Math.min(1, t);
    const sf = f * f * (3 - 2 * f);
    const x = pts[0][0] + (pts[1][0] - pts[0][0]) * sf;
    const y = pts[0][1] + (pts[1][1] - pts[0][1]) * sf;
    return { x, y, angle: Math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0]) };
  }
  const scaled = Math.min(segs - 0.0001, Math.max(0, t) * segs);
  const i = Math.floor(scaled);
  const u = scaled - i;
  const p0 = pts[Math.max(0, i - 1)];
  const p1 = pts[i];
  const p2 = pts[Math.min(segs, i + 1)];
  const p3 = pts[Math.min(segs, i + 2)];
  const u2 = u * u, u3 = u2 * u;
  const x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * u + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * u2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * u3);
  const y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * u + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * u2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * u3);
  const dx = 0.5 * ((-p0[0] + p2[0]) + 2 * (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * u + 3 * (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * u2);
  const dy = 0.5 * ((-p0[1] + p2[1]) + 2 * (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * u + 3 * (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * u2);
  return { x, y, angle: Math.atan2(dy, dx) };
}

function drawPawprints(ctx, pts, runT, color) {
  ctx.save();
  ctx.fillStyle = color;
  for (let t = 0.06; t < runT - 0.04; t += 0.085) {
    const pt = interpPath(pts, t);
    const nx = -Math.sin(pt.angle) * 3.5;
    const ny = Math.cos(pt.angle) * 3.5;
    const side = (Math.floor(t * 20) % 2 === 0) ? 1 : -1;
    ctx.beginPath();
    ctx.arc(pt.x + nx * side, pt.y + ny * side, 1.6, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function renderTseCanvas() {
  const canvas = document.getElementById("tse-canvas");
  if (!canvas || canvas.offsetParent === null) return;
  const { ctx, w, h } = setupHiDPI(canvas, 368);
  ctx.clearRect(0, 0, w, h);

  const nowSec = performance.now() / 1000;
  const st = TSE_STAGES[tseState.stage];
  const p = tseState.phase;
  const isTasting = p < 0.18;
  const runT = p < 0.18 ? 0 : Math.min(1, (p - 0.18) / 0.62);
  const isRunning = p >= 0.18 && p < 0.80;
  const isDigging = p >= 0.80;
  const digProg = isDigging ? (p - 0.80) / 0.20 : 0;

  const halfW = w / 2;
  const boxW = Math.min(256, halfW - 26);
  const boxH = 176;
  const leftX = (halfW - boxW) / 2;
  const rightX = halfW + (halfW - boxW) / 2;
  const boxY = 36;

  // Panel headers
  ctx.font = "700 12px -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.fillStyle = "#1d4ed8";
  ctx.fillText(tseState.stage === 0 ? "Familiar Arena (Building OPA Schema)" : "Familiar Arena · 2 New Pairs (NPA)", leftX + boxW / 2, 22);
  ctx.fillStyle = tseState.stage === 0 ? "#94a3b8" : "#dc2626";
  ctx.fillText(tseState.stage === 0 ? "Novel Room (Introduced on Day 20)" : "Novel Room · 6 New Pairs (NM)", rightX + boxW / 2, 22);

  // Left Arena: Warm sand floor + speckles
  ctx.save();
  ctx.fillStyle = "#faf4e6";
  ctx.strokeStyle = "#1f77b4";
  ctx.lineWidth = 3.2;
  ctx.fillRect(leftX, boxY, boxW, boxH);
  ctx.strokeRect(leftX, boxY, boxW, boxH);
  ctx.strokeStyle = "rgba(180, 145, 95, 0.22)";
  ctx.lineWidth = 4;
  ctx.strokeRect(leftX + 3, boxY + 3, boxW - 6, boxH - 6);
  ctx.fillStyle = "rgba(180, 150, 105, 0.26)";
  tseState.sandSeeds.forEach(s => {
    ctx.beginPath(); ctx.arc(leftX + s.rx * boxW, boxY + s.ry * boxH, s.r, 0, Math.PI * 2); ctx.fill();
  });
  ctx.restore();
  drawTseLandmarks(ctx, leftX, boxY, boxW, boxH, false);

  // Right Arena: Cool novel room
  ctx.save();
  ctx.fillStyle = tseState.stage === 0 ? "#f8fafc" : "#fdf2f4";
  ctx.strokeStyle = tseState.stage === 0 ? "#cbd5e1" : "#dc2626";
  ctx.lineWidth = 2.6;
  ctx.setLineDash([6, 4]);
  ctx.fillRect(rightX, boxY, boxW, boxH);
  ctx.strokeRect(rightX, boxY, boxW, boxH);
  ctx.setLineDash([]);
  if (tseState.stage >= 1) {
    ctx.fillStyle = "rgba(220, 38, 38, 0.10)";
    tseState.sandSeeds.forEach(s => {
      ctx.beginPath(); ctx.arc(rightX + s.rx * boxW, boxY + s.ry * boxH, s.r, 0, Math.PI * 2); ctx.fill();
    });
  }
  ctx.restore();
  if (tseState.stage >= 1) drawTseLandmarks(ctx, rightX, boxY, boxW, boxH, true);

  // Left Wells
  const lWells = [
    { rx: 0.22, ry: 0.34, lbl: "1", style: "old" },
    { rx: 0.52, ry: 0.28, lbl: tseState.stage === 0 ? "2" : "7", style: tseState.stage === 0 ? "targetOld" : "new" },
    { rx: 0.80, ry: 0.38, lbl: "3", style: "old" },
    { rx: 0.26, ry: 0.72, lbl: "4", style: "old" },
    { rx: 0.56, ry: 0.74, lbl: tseState.stage === 0 ? "5" : "8", style: tseState.stage === 0 ? "old" : "new" },
    { rx: 0.80, ry: 0.70, lbl: "6", style: "old" },
  ];
  lWells.forEach((wl, idx) => {
    const cx = leftX + wl.rx * boxW, cy = boxY + wl.ry * boxH;
    const lArrived = !isTasting && (runT * 1.65 >= 1); drawTseWell(ctx, cx, cy, wl.lbl, wl.style, (idx === 1 && lArrived) ? Math.min(1, (runT * 1.65 - 1) * 1.5 + 0.15) : 0, nowSec);
  });

  // Left Start Box & Rat
  const lStartX = leftX + boxW * 0.5, lStartY = boxY + boxH;
  const lFlavorNum = tseState.stage === 0 ? "2" : "7";
  const lCueCol = tseState.stage === 0 ? "#15803d" : "#c2410c";
  const lCueBg = tseState.stage === 0 ? "#f0fdf4" : "#fff7ed";
  drawTseStartBox(ctx, lStartX, lStartY - 1, `Start · Cue: Flavor ${lFlavorNum}`, lCueCol, lCueBg, !isTasting);

  // Laser-straight beeline from Start Box directly to target Well 2 / 7
  const lPath = [
    [lStartX, lStartY + 4],
    [leftX + boxW * 0.52, boxY + boxH * 0.28 + 16],
  ];
  // Left rat arrives fast and starts digging while Right rat is still wandering!
  const lRunT = isTasting ? 0 : Math.min(1, runT * 1.65);
  const lIsRunning = !isTasting && lRunT < 1;
  const lIsDigging = !isTasting && lRunT >= 1;
  const lDigProg = lIsDigging ? Math.min(1, (runT - 0.60) / 0.40 + (isDigging ? 0.4 : 0)) : 0;

  if (!isTasting) {
    // Crisp straight dashed guide line + neat pawprints
    ctx.save();
    ctx.strokeStyle = tseState.stage === 0 ? "rgba(21,128,61,0.28)" : "rgba(194,65,12,0.32)";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 4]);
    const lEnd = interpPath(lPath, lRunT);
    ctx.beginPath(); ctx.moveTo(lPath[0][0], lPath[0][1] - 10); ctx.lineTo(lEnd.x, lEnd.y); ctx.stroke();
    ctx.restore();
    drawPawprints(ctx, lPath, lRunT, tseState.stage === 0 ? "rgba(21,128,61,0.45)" : "rgba(194,65,12,0.48)");
  }
  const lRat = isTasting ? { x: lStartX, y: lStartY + 10, angle: -Math.PI / 2 } : interpPath(lPath, lRunT);
  drawTseRat(ctx, lRat.x, lRat.y, lRat.angle, "#ffffff", nowSec, lIsRunning, lIsDigging);

  if (isTasting) {
    drawTseThoughtBubble(ctx, lRat.x, lRat.y - 12, `Taste #${lFlavorNum}!`, lCueCol, "#ffffff");
  } else if (lIsDigging) {
    const okTxt = tseState.stage === 0 ? "✓ Direct to Well 2!" : "✓ Beeline to Well 7!";
    drawTseThoughtBubble(ctx, leftX + boxW * 0.52, boxY + boxH * 0.28 - 10, okTxt, lCueCol, lCueBg);
  }

  // Right Arena Wells & Rat
  const rWells = [
    { rx: 0.20, ry: 0.44, lbl: "A" }, { rx: 0.48, ry: 0.26, lbl: "B" },
    { rx: 0.78, ry: 0.34, lbl: "C" }, { rx: 0.28, ry: 0.74, lbl: "D" },
    { rx: 0.62, ry: 0.60, lbl: "E" }, { rx: 0.82, ry: 0.76, lbl: "F" },
  ];
  if (tseState.stage === 0) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 12px -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Not used during Weeks 1–6", rightX + boxW / 2, boxY + boxH / 2 - 4);
    ctx.font = "11px -apple-system, sans-serif";
    ctx.fillText("(Control room introduced on Day 20)", rightX + boxW / 2, boxY + boxH / 2 + 15);
  } else {
    rWells.forEach((wl, idx) => {
      drawTseWell(ctx, rightX + wl.rx * boxW, boxY + wl.ry * boxH, wl.lbl, "nm", (tseState.stage === 1 && idx === 1) ? digProg : 0, nowSec);
    });
    const rStartX = rightX + boxW * 0.5, rStartY = boxY + boxH;
    drawTseStartBox(ctx, rStartX, rStartY - 1, "Start · Cue: Flavor B", "#dc2626", "#fef2f2", !isTasting);

    // Exaggerated contrast: wide exploratory meander on Day 20; chaotic multi-well zigzag at 48h test!
    const rPath = tseState.stage === 1
      ? [
          [rStartX, rStartY + 4],
          [rightX + boxW * 0.72, boxY + boxH * 0.78],
          [rightX + boxW * 0.76, boxY + boxH * 0.46],
          [rightX + boxW * 0.44, boxY + boxH * 0.52],
          [rightX + boxW * 0.26, boxY + boxH * 0.36],
          [rightX + boxW * 0.48, boxY + boxH * 0.26 + 16],
        ]
      : [
          [rStartX, rStartY + 4],
          [rightX + boxW * 0.76, boxY + boxH * 0.76],
          [rightX + boxW * 0.80, boxY + boxH * 0.38],
          [rightX + boxW * 0.58, boxY + boxH * 0.58],
          [rightX + boxW * 0.28, boxY + boxH * 0.72],
          [rightX + boxW * 0.20, boxY + boxH * 0.44],
          [rightX + boxW * 0.46, boxY + boxH * 0.54],
        ];
    if (!isTasting) {
      // Draw chaotic scribbled trail so the contrast with Left's straight line pops immediately
      ctx.save();
      ctx.strokeStyle = "rgba(220, 38, 38, 0.35)";
      ctx.lineWidth = 1.9;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      for (let t = 0; t <= runT; t += 0.015) {
        const pt = interpPath(rPath, t);
        if (t === 0) ctx.moveTo(pt.x, pt.y); else ctx.lineTo(pt.x, pt.y);
      }
      ctx.stroke();
      ctx.restore();
      drawPawprints(ctx, rPath, runT, "rgba(220,38,38,0.38)");
    }
    const rRat = isTasting ? { x: rStartX, y: rStartY + 10, angle: -Math.PI / 2 } : interpPath(rPath, runT);
    drawTseRat(ctx, rRat.x, rRat.y, rRat.angle, "#ffe4e6", nowSec, isRunning, isDigging && tseState.stage === 1);

    if (isTasting) {
      drawTseThoughtBubble(ctx, rRat.x, rRat.y - 12, "Taste B!", "#dc2626", "#ffffff");
    } else if (tseState.stage === 1 && isDigging) {
      drawTseThoughtBubble(ctx, rightX + boxW * 0.48, boxY + boxH * 0.26 - 10, "Finally found B", "#b91c1c", "#fef2f2");
    } else if (tseState.stage === 2) {
      if (runT > 0.22) drawTseThoughtBubble(ctx, rightX + boxW * 0.82, boxY + boxH * 0.76 - 8, "?", "#b91c1c", "#fef2f2");
      if (runT > 0.42) drawTseThoughtBubble(ctx, rightX + boxW * 0.28, boxY + boxH * 0.74 - 8, "? Empty", "#b91c1c", "#fef2f2");
      if (runT > 0.62) drawTseThoughtBubble(ctx, rightX + boxW * 0.78, boxY + boxH * 0.34 - 8, "?", "#b91c1c", "#fef2f2");
      if (runT > 0.80) drawTseThoughtBubble(ctx, rightX + boxW * 0.20, boxY + boxH * 0.44 - 8, "? Empty", "#b91c1c", "#fef2f2");
      if (isDigging) drawTseThoughtBubble(ctx, rRat.x, rRat.y - 14, "✗ Totally lost!", "#991b1b", "#fee2e2");
    }
  }

  // Clean, spacious Phase Progress Bar (1. Taste Cue -> 2. Search Arena -> 3. Dig & Result)
  const progY = boxY + boxH + 46;
  const progW = Math.min(460, w - 48);
  const progX = (w - progW) / 2;
  // Track
  ctx.fillStyle = "#e2e8f0";
  ctx.fillRect(progX, progY, progW, 5);
  ctx.fillStyle = "#1f77b4";
  ctx.fillRect(progX, progY, progW * p, 5);
  // 3 Milestone dots
  [
    { frac: 0.0, done: true },
    { frac: 0.5, done: !isTasting },
    { frac: 1.0, done: isDigging },
  ].forEach(m => {
    ctx.fillStyle = m.done ? "#1f77b4" : "#cbd5e1";
    ctx.beginPath(); ctx.arc(progX + progW * m.frac, progY + 2.5, 4.2, 0, Math.PI * 2); ctx.fill();
  });
  ctx.font = "600 10px -apple-system, sans-serif";
  ctx.fillStyle = isTasting ? "#1d4ed8" : "#64748b";
  ctx.textAlign = "left"; ctx.fillText("1. Taste Cue", progX, progY + 18);
  ctx.fillStyle = isRunning ? "#1d4ed8" : "#64748b";
  ctx.textAlign = "center"; ctx.fillText("2. Search Arena", progX + progW * 0.5, progY + 18);
  ctx.fillStyle = isDigging ? "#15803d" : "#64748b";
  ctx.textAlign = "right"; ctx.fillText("3. Dig & Result", progX + progW, progY + 18);

  // Bottom Cortical Plasticity (IEG) Bars with clean header labels above bars
  const barY = progY + 44;
  const barFillFactor = 0.30 + 0.70 * Math.min(1, p * 1.15);

  ctx.textAlign = "left";
  ctx.font = "600 10px -apple-system, sans-serif";
  ctx.fillStyle = "#334155";
  ctx.fillText("Cortical Plasticity (IEG)", leftX, barY - 5);
  ctx.textAlign = "right";
  ctx.fillStyle = "#1d4ed8";
  ctx.font = "700 10px -apple-system, sans-serif";
  ctx.fillText(st.iegNPALbl, leftX + boxW, barY - 5);
  ctx.fillStyle = "#e2e8f0"; ctx.fillRect(leftX, barY, boxW, 10);
  ctx.fillStyle = "#1f77b4"; ctx.fillRect(leftX, barY, boxW * st.iegNPA * barFillFactor, 10);

  if (tseState.stage >= 1) {
    ctx.textAlign = "left";
    ctx.font = "600 10px -apple-system, sans-serif";
    ctx.fillStyle = "#334155";
    ctx.fillText("Cortical Plasticity (IEG)", rightX, barY - 5);
    ctx.textAlign = "right";
    ctx.fillStyle = "#dc2626";
    ctx.font = "700 10px -apple-system, sans-serif";
    ctx.fillText(st.iegNMLbl, rightX + boxW, barY - 5);
    ctx.fillStyle = "#e2e8f0"; ctx.fillRect(rightX, barY, boxW, 10);
    ctx.fillStyle = "#dc2626"; ctx.fillRect(rightX, barY, boxW * st.iegNM * barFillFactor, 10);
  }

  document.getElementById("tse-readout").innerHTML = `<strong>${st.title}</strong> — ${st.text}`;
}

function setTseStage(idx) {
  tseState.stage = idx;
  tseState.phase = 0;
  tseState.playing = true;
  tseState.lastTs = 0;
  document.getElementById("tse-play-btn").textContent = "❚❚ Pause";
  document.querySelectorAll("#tse-stage-btns button").forEach((b, k) => b.classList.toggle("active", k === idx));
  startTseLoop();
}

function startTseLoop() {
  if (tseState.rafId) return;
  function tick(ts) {
    tseState.rafId = null;
    if (tseState.playing) {
      if (!tseState.lastTs) tseState.lastTs = ts;
      const dt = Math.min(0.05, (ts - tseState.lastTs) / 1000);
      tseState.lastTs = ts;
      tseState.phase += dt * 0.13;
      if (tseState.phase >= 1.0) {
        tseState.phase = 1.0;
        tseState.playing = false;
        document.getElementById("tse-play-btn").textContent = "↻ Replay";
      }
    }
    renderTseCanvas();
    if (tseState.playing && currentView === "intro" && !document.hidden) {
      tseState.rafId = requestAnimationFrame(tick);
    }
  }
  tseState.rafId = requestAnimationFrame(tick);
}

document.querySelectorAll("#tse-stage-btns button").forEach((btn) => {
  btn.addEventListener("click", () => setTseStage(Number(btn.dataset.stage)));
});
document.getElementById("tse-play-btn").addEventListener("click", () => {
  if (tseState.playing) {
    tseState.playing = false;
    document.getElementById("tse-play-btn").textContent = "▷ Play Animation";
  } else {
    if (tseState.phase >= 0.99) tseState.phase = 0;
    tseState.playing = true;
    tseState.lastTs = 0;
    document.getElementById("tse-play-btn").textContent = "❚❚ Pause";
    startTseLoop();
  }
});
document.getElementById("tse-reset-btn").addEventListener("click", () => setTseStage(0));
// Animation starts only after the reader presses Play.

/* ============================================================
   Live Rumelhart Engine (JS)
   ============================================================ */
const OUT_IDX = {};
MODEL_DATA.output_units.forEach((u, i) => { OUT_IDX[u] = i; });
const NAME_MASK = MODEL_DATA.output_units.map((_, i) => (i >= 7 && i <= 14 ? 0 : 1));
function makeTarget(attrs) {
  const t = new Float64Array(36);
  for (const a of attrs) t[OUT_IDX[a]] = 1.0;
  return t;
}
const BASE_PATS = [];
MODEL_DATA.base_items.forEach((item, i) => {
  MODEL_DATA.relations.forEach((rel, r) => {
    BASE_PATS.push({ item: i, rel: r, target: makeTarget(MODEL_DATA.base_facts[item][rel]), mask: null });
  });
});
const KNOWN_ANIMAL_PATS = [];
["robin", "canary", "sunfish", "salmon"].forEach((item) => {
  const i = MODEL_DATA.base_items.indexOf(item);
  ["ISA", "CAN"].forEach((rel) => {
    const r = MODEL_DATA.relations.indexOf(rel);
    KNOWN_ANIMAL_PATS.push({ item: i, rel: r, target: makeTarget(MODEL_DATA.base_facts[item][rel]), mask: null });
  });
});

function cloneBaseNet() {
  const w = MODEL_DATA.weights;
  return {
    W_i2r: w.W_i2r.map((row) => Float64Array.from(row)),
    b_r: Float64Array.from(w.b_r),
    W_r2h: w.W_r2h.map((row) => Float64Array.from(row)),
    W_rel2h: w.W_rel2h.map((row) => Float64Array.from(row)),
    b_h: Float64Array.from(w.b_h),
    W_h2o: w.W_h2o.map((row) => Float64Array.from(row)),
    b_o: Float64Array.from(w.b_o || new Array(36).fill(-2.0)),
  };
}
function forwardNet(net, itemIdx, relIdx) {
  const rep = new Float64Array(8);
  const wRow = net.W_i2r[itemIdx];
  for (let j = 0; j < 8; j++) rep[j] = sigmoid(wRow[j] + net.b_r[j]);
  const hid = new Float64Array(15);
  const wRel = net.W_rel2h[relIdx];
  for (let k = 0; k < 15; k++) {
    let s = wRel[k] + net.b_h[k];
    for (let j = 0; j < 8; j++) s += rep[j] * net.W_r2h[j][k];
    hid[k] = sigmoid(s);
  }
  const out = new Float64Array(36);
  for (let m = 0; m < 36; m++) {
    let s = net.b_o[m];
    for (let k = 0; k < 15; k++) s += hid[k] * net.W_h2o[k][m];
    out[m] = sigmoid(s);
  }
  return { rep, hid, out };
}
function trainPattern(net, pat, lr) {
  const { rep, hid, out } = forwardNet(net, pat.item, pat.rel);
  const deltaO = new Float64Array(36);
  for (let m = 0; m < 36; m++) {
    let err = pat.target[m] - out[m];
    if (pat.mask) err *= pat.mask[m];
    deltaO[m] = err * out[m] * (1 - out[m]);
  }
  const deltaH = new Float64Array(15);
  for (let k = 0; k < 15; k++) {
    let s = 0; const row = net.W_h2o[k];
    for (let m = 0; m < 36; m++) s += deltaO[m] * row[m];
    deltaH[k] = s * hid[k] * (1 - hid[k]);
  }
  const deltaR = new Float64Array(8);
  for (let j = 0; j < 8; j++) {
    let s = 0; const row = net.W_r2h[j];
    for (let k = 0; k < 15; k++) s += deltaH[k] * row[k];
    deltaR[j] = s * rep[j] * (1 - rep[j]);
  }
  for (let k = 0; k < 15; k++) {
    const row = net.W_h2o[k]; const hk = lr * hid[k];
    for (let m = 0; m < 36; m++) row[m] += hk * deltaO[m];
  }
  for (let j = 0; j < 8; j++) {
    const row = net.W_r2h[j]; const rj = lr * rep[j];
    for (let k = 0; k < 15; k++) row[k] += rj * deltaH[k];
  }
  const wRel = net.W_rel2h[pat.rel];
  for (let k = 0; k < 15; k++) { wRel[k] += lr * deltaH[k]; net.b_h[k] += lr * deltaH[k]; }
  const wItem = net.W_i2r[pat.item];
  for (let j = 0; j < 8; j++) { wItem[j] += lr * deltaR[j]; net.b_r[j] += lr * deltaR[j]; }
}
function evalCritError(net, pats) {
  let total = 0;
  for (const p of pats) {
    const { out } = forwardNet(net, p.item, p.rel);
    let s = 0;
    for (const ci of MODEL_DATA.critical_sim1) s += Math.abs(out[ci] - p.target[ci]);
    total += s;
  }
  return total / pats.length;
}
function projectPCA(rep) {
  const mean = MODEL_DATA.pca.mean, basis = MODEL_DATA.pca.basis || MODEL_DATA.pca.components, b0 = basis[0], b1 = basis[1];
  let x = 0, y = 0;
  for (let j = 0; j < 8; j++) { const d = rep[j] - mean[j]; x += d * b0[j]; y += d * b1[j]; }
  return [x, y];
}

/* ============================================================
   SECTION 1: Probe with Private Entryway vs Shared Circuit
   ============================================================ */
let probeItem = 5, probeRel = 2;
const baseNetReadOnly = cloneBaseNet();

function initProbeControls() {
  const itemBox = document.getElementById("probe-item-btns");
  MODEL_DATA.base_items.forEach((name, idx) => {
    const b = document.createElement("button");
    b.className = "sketch-btn" + (idx === probeItem ? " active" : "");
    b.textContent = name;
    b.addEventListener("click", () => {
      probeItem = idx;
      itemBox.querySelectorAll("button").forEach((el, k) => el.classList.toggle("active", k === idx));
      renderProbe();
    });
    itemBox.appendChild(b);
  });
  const relBox = document.getElementById("probe-rel-btns");
  MODEL_DATA.relations.forEach((rel, idx) => {
    const b = document.createElement("button");
    b.className = "sketch-btn" + (idx === probeRel ? " active-orange" : "");
    b.textContent = rel;
    b.addEventListener("click", () => {
      probeRel = idx;
      relBox.querySelectorAll("button").forEach((el, k) => el.classList.toggle("active-orange", k === idx));
      renderProbe();
    });
    relBox.appendChild(b);
  });
}

function renderProbe() {
  const { rep, hid, out } = forwardNet(baseNetReadOnly, probeItem, probeRel);
  const itemName = MODEL_DATA.base_items[probeItem];
  const relName = MODEL_DATA.relations[probeRel];

  let svg = `<defs><marker id="ar1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1L10 5L0 9z" fill="#64748b"/></marker></defs>`;
  // Two-stage dashed grouping boxes!
  svg += `<rect x="6" y="4" width="292" height="202" rx="8" fill="rgba(31,119,180,0.03)" stroke="#1f77b4" stroke-width="1.3" stroke-dasharray="5,3"/>`;
  svg += `<text x="152" y="19" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1f77b4">PART 1: PRIVATE ENTRYWAY (Item-Specific W_i2r)</text>`;

  svg += `<rect x="314" y="4" width="370" height="202" rx="8" fill="rgba(44,160,44,0.03)" stroke="#2ca02c" stroke-width="1.3" stroke-dasharray="5,3"/>`;
  svg += `<text x="499" y="19" text-anchor="middle" font-size="10.5" font-weight="700" fill="#2ca02c">PART 2: SHARED KNOWLEDGE CIRCUIT (All Items Share)</text>`;

  svg += `<rect x="16" y="34" width="108" height="82" rx="6" fill="#ebf5fb" stroke="#1f77b4" stroke-width="1.6"/>`;
  svg += `<text x="70" y="54" text-anchor="middle" font-size="11" font-weight="600" fill="#1a365d">Item Input</text>`;
  svg += `<text x="70" y="76" text-anchor="middle" font-size="13" font-weight="700" fill="#1f77b4">${itemName}</text>`;
  svg += `<text x="70" y="96" text-anchor="middle" font-size="9.5" fill="#64748b">1-hot (unshared)</text>`;

  svg += `<rect x="16" y="132" width="108" height="58" rx="6" fill="#fef5e7" stroke="#e67e22" stroke-width="1.6"/>`;
  svg += `<text x="70" y="154" text-anchor="middle" font-size="11" font-weight="600" fill="#9c4221">Relation</text>`;
  svg += `<text x="70" y="174" text-anchor="middle" font-size="12.5" font-weight="700" fill="#e67e22">${relName}</text>`;

  svg += `<rect x="170" y="34" width="118" height="156" rx="6" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>`;
  svg += `<text x="229" y="52" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2d3748">Representation</text>`;
  svg += `<text x="229" y="65" text-anchor="middle" font-size="9" fill="#64748b">("Category Drawers")</text>`;
  for (let j = 0; j < 8; j++) {
    const cx = 198 + (j % 2) * 62, cy = 84 + Math.floor(j / 2) * 27;
    const alpha = (0.12 + 0.88 * rep[j]).toFixed(2);
    svg += `<circle cx="${cx}" cy="${cy}" r="9" fill="rgba(31,119,180,${alpha})" stroke="#1f77b4" stroke-width="1.2"/>`;
    svg += `<text x="${cx}" y="${cy + 3}" text-anchor="middle" font-size="8.5" fill="${rep[j] > 0.55 ? '#fff' : '#334155'}">${rep[j].toFixed(1)}</text>`;
  }

  svg += `<rect x="334" y="34" width="132" height="156" rx="6" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>`;
  svg += `<text x="400" y="52" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2d3748">Hidden (15)</text>`;
  svg += `<text x="400" y="65" text-anchor="middle" font-size="9" fill="#64748b">(Item × Relation)</text>`;
  for (let k = 0; k < 15; k++) {
    const cx = 356 + (k % 3) * 44, cy = 82 + Math.floor(k / 3) * 22;
    const alpha = (0.10 + 0.90 * hid[k]).toFixed(2);
    svg += `<circle cx="${cx}" cy="${cy}" r="7.2" fill="rgba(44,160,44,${alpha})" stroke="#2ca02c" stroke-width="1"/>`;
  }

  svg += `<rect x="520" y="34" width="152" height="156" rx="6" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>`;
  svg += `<text x="596" y="52" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2d3748">Attribute Output</text>`;
  svg += `<text x="596" y="66" text-anchor="middle" font-size="9" fill="#64748b">36 units · bias = −2.0</text>`;
  const activeNames = [];
  for (let m = 0; m < 36; m++) if (out[m] >= 0.5) activeNames.push({ name: MODEL_DATA.output_units[m], val: out[m] });
  activeNames.slice(0, 5).forEach((a, idx) => {
    svg += `<rect x="532" y="${78 + idx * 20}" width="128" height="16" rx="3" fill="#ebf5fb"/>`;
    svg += `<text x="538" y="${90 + idx * 20}" font-size="10" font-weight="600" fill="#1f77b4">${a.name}</text>`;
    svg += `<text x="654" y="${90 + idx * 20}" text-anchor="end" font-size="9.5" fill="#4a5568">${a.val.toFixed(2)}</text>`;
  });

  svg += `<line x1="124" y1="75" x2="166" y2="95" stroke="#1f77b4" stroke-width="2" marker-end="url(#ar1)"/>`;
  svg += `<line x1="124" y1="162" x2="330" y2="146" stroke="#e67e22" stroke-width="1.8" stroke-dasharray="4,2" marker-end="url(#ar1)"/>`;
  svg += `<line x1="288" y1="112" x2="330" y2="112" stroke="#64748b" stroke-width="1.8" marker-end="url(#ar1)"/>`;
  svg += `<line x1="466" y1="112" x2="516" y2="112" stroke="#64748b" stroke-width="1.8" marker-end="url(#ar1)"/>`;
  document.getElementById("rumelhart-svg").innerHTML = svg;

  const grid = document.getElementById("probe-attr-grid");
  grid.innerHTML = "";
  MODEL_DATA.output_units.forEach((u, m) => {
    const on = out[m] >= 0.5;
    if (!on && out[m] < 0.08) return;
    const chip = document.createElement("span");
    chip.className = "attr-chip" + (on ? " on" : "");
    chip.textContent = `${u.replace("_", " ")} (${out[m].toFixed(2)})`;
    grid.appendChild(chip);
  });

  const targetAttrs = MODEL_DATA.base_facts[itemName][relName];
  document.getElementById("probe-readout").innerHTML =
    `Query <strong>${itemName} ${relName}</strong> → activates <strong>{${activeNames.map((a) => a.name).join(", ")}}</strong> &nbsp;|&nbsp; Ground truth: {${targetAttrs.join(", ")}}`;
}

/* ============================================================
   SECTION 2: Simulation 1
   ============================================================ */
let s1State = { item: "trout", mode: "focused", lr: 0.10, epoch: 20, playing: false, timer: null };
let s1Cache = null;

function computeSim1() {
  const net = cloneBaseNet();
  const facts = MODEL_DATA.new_facts[s1State.item];
  const newPats = [
    { item: 8, rel: 0, target: makeTarget(facts.ISA), mask: NAME_MASK },
    { item: 8, rel: 2, target: makeTarget(facts.CAN), mask: NAME_MASK },
  ];
  const trainPats = s1State.mode === "focused" ? newPats : newPats.concat(BASE_PATS);
  const rng = mulberry32(100);
  const newErr = [evalCritError(net, newPats)];
  const oldErr = [evalCritError(net, KNOWN_ANIMAL_PATS)];
  const traj = [projectPCA(forwardNet(net, 8, 0).rep)];
  for (let ep = 0; ep < 40; ep++) {
    const order = permute(trainPats.length, rng);
    for (const idx of order) trainPattern(net, trainPats[idx], s1State.lr);
    newErr.push(evalCritError(net, newPats));
    oldErr.push(evalCritError(net, KNOWN_ANIMAL_PATS));
    traj.push(projectPCA(forwardNet(net, 8, 0).rep));
  }
  s1Cache = { newErr, oldErr, traj };
}

let pcaHoverPt = null;

function drawCategoryHalo(ctx, pts, fill, stroke, label, labelDy) {
  if (!pts.length) return;
  let cx = 0, cy = 0;
  pts.forEach(([x, y]) => { cx += x; cy += y; });
  cx /= pts.length; cy /= pts.length;
  let rx = 26, ry = 22;
  pts.forEach(([x, y]) => {
    rx = Math.max(rx, Math.abs(x - cx) + 22);
    ry = Math.max(ry, Math.abs(y - cy) + 18);
  });
  ctx.save();
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = stroke;
  ctx.font = "700 9px -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(label, cx, cy + (labelDy || (-ry - 4)));
  ctx.restore();
}

function drawArrowHead(ctx, x1, y1, x2, y2, color) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const len = 6.5;
  ctx.save();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - len * Math.cos(ang - 0.45), y2 - len * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - len * Math.cos(ang + 0.45), y2 - len * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function renderSim1Plots() {
  if (!s1Cache) computeSim1();
  const ep = s1State.epoch;
  document.getElementById("s1-epoch-label").textContent = `Epoch ${ep} / 40`;

  // ---- LEFT: 32-Seed Mean ± SD Shaded Band + Live Trajectory ----
  const { ctx, w, h } = setupHiDPI(document.getElementById("s1-curve-canvas"), 275);
  const pad = { l: 44, r: 14, t: 30, b: 36 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b, maxY = 1.65;
  const sx = (e) => pad.l + (e / 40) * pw;
  const sy = (v) => pad.t + ph * (1 - Math.min(maxY, Math.max(0, v)) / maxY);

  ctx.clearRect(0, 0, w, h);
  // Subtle horizontal gridlines
  ctx.strokeStyle = "#f1f5f9"; ctx.lineWidth = 1;
  [0.4, 0.8, 1.2, 1.6].forEach((v) => {
    ctx.beginPath(); ctx.moveTo(pad.l, sy(v)); ctx.lineTo(pad.l + pw, sy(v)); ctx.stroke();
  });
  ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, pad.t + ph); ctx.lineTo(pad.l + pw, pad.t + ph); ctx.stroke();

  // 32-seed Mean ± 1 SD shaded confidence bands (when lr ≈ 0.10)
  const aggKey = `${s1State.item}_${s1State.mode}`;
  const agg = MODEL_DATA.sim1_32seeds && MODEL_DATA.sim1_32seeds[aggKey];
  if (agg && Math.abs(s1State.lr - 0.10) < 0.005) {
    const idxs = agg.epochs.map((e, i) => e <= 40 ? i : -1).filter(i => i >= 0);
    function drawBand(means, sds, fill) {
      ctx.save();
      ctx.fillStyle = fill;
      ctx.beginPath();
      idxs.forEach((i, k) => {
        const x = sx(agg.epochs[i]), y = sy(means[i] + sds[i]);
        if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      for (let k = idxs.length - 1; k >= 0; k--) {
        const i = idxs[k];
        ctx.lineTo(sx(agg.epochs[i]), sy(Math.max(0, means[i] - sds[i])));
      }
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
    drawBand(agg.new_mean, agg.new_sd, "rgba(31, 119, 180, 0.16)");
    drawBand(agg.old_mean, agg.old_sd, "rgba(214, 39, 40, 0.14)");
  }

  // Baseline reference
  ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = "#94a3b8";
  ctx.beginPath(); ctx.moveTo(pad.l, sy(MODEL_DATA.baseline_err)); ctx.lineTo(pad.l + pw, sy(MODEL_DATA.baseline_err)); ctx.stroke(); ctx.restore();

  // Current epoch cursor
  ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = "#e67e22"; ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.moveTo(sx(ep), pad.t); ctx.lineTo(sx(ep), pad.t + ph); ctx.stroke(); ctx.restore();

  function drawLine(arr, color, dashed) {
    ctx.save(); if (dashed) ctx.setLineDash([5, 3]);
    ctx.strokeStyle = color; ctx.lineWidth = 2.3;
    ctx.beginPath(); arr.forEach((v, i) => { if (i === 0) ctx.moveTo(sx(i), sy(v)); else ctx.lineTo(sx(i), sy(v)); });
    ctx.stroke(); ctx.restore();
    ctx.fillStyle = color; ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(sx(ep), sy(arr[ep]), 4.6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }
  drawLine(s1Cache.newErr, "#1f77b4", false);
  drawLine(s1Cache.oldErr, "#d62728", true);

  ctx.fillStyle = "#4a5568"; ctx.font = "10.5px -apple-system, sans-serif"; ctx.textAlign = "center";
  [0, 10, 20, 30, 40].forEach((t) => ctx.fillText(String(t), sx(t), pad.t + ph + 15));
  ctx.fillText("Training Epochs", pad.l + pw / 2, h - 5);
  ctx.textAlign = "right";
  [0, 0.4, 0.8, 1.2, 1.6].forEach((v) => ctx.fillText(v.toFixed(1), pad.l - 6, sy(v) + 3.5));

  // Header legend + 32-seed badge
  ctx.textAlign = "left"; ctx.font = "600 11px -apple-system, sans-serif";
  ctx.fillStyle = "#1f77b4"; ctx.fillText("● New error", pad.l, 15);
  ctx.fillStyle = "#d62728"; ctx.fillText("● Interference", pad.l + 80, 15);
  if (Math.abs(s1State.lr - 0.10) < 0.005) {
    ctx.textAlign = "right"; ctx.fillStyle = "#64748b"; ctx.font = "600 9.5px -apple-system, sans-serif";
    ctx.fillText("Shaded: 32-seed Mean ± SD", pad.l + pw, 15);
  }

  // ---- RIGHT: Upgraded Publication-Grade 2D PCA Semantic Space ----
  const pcaCanvas = document.getElementById("s1-pca-canvas");
  const p = setupHiDPI(pcaCanvas, 275);
  const pctx = p.ctx, pw2 = p.w, ph2 = p.h, ppad = { l: 34, r: 18, t: 30, b: 34 };
  const baseCoords = MODEL_DATA.pca.base_coords || MODEL_DATA.pca.base_2d;
  const allPts = baseCoords.concat(s1Cache.traj);
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY2 = -Infinity;
  allPts.forEach(([x, y]) => {
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY2) maxY2 = y;
  });
  const mx = (maxX - minX) * 0.24 || 0.5, my = (maxY2 - minY) * 0.24 || 0.5;
  minX -= mx; maxX += mx; minY -= my; maxY2 += my;
  const px = (x) => ppad.l + ((x - minX) / (maxX - minX)) * (pw2 - ppad.l - ppad.r);
  const py = (y) => ppad.t + (1 - (y - minY) / (maxY2 - minY)) * (ph2 - ppad.t - ppad.b);

  pctx.clearRect(0, 0, pw2, ph2);
  // Subtle plot background + frame
  pctx.fillStyle = "#fcfdff";
  pctx.fillRect(ppad.l, ppad.t, pw2 - ppad.l - ppad.r, ph2 - ppad.t - ppad.b);
  pctx.strokeStyle = "#cbd5e1"; pctx.lineWidth = 1;
  pctx.strokeRect(ppad.l, ppad.t, pw2 - ppad.l - ppad.r, ph2 - ppad.t - ppad.b);

  // Dashed origin crosshairs (PC1=0, PC2=0)
  pctx.save();
  pctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
  pctx.setLineDash([3, 3]);
  if (minX < 0 && maxX > 0) {
    pctx.beginPath(); pctx.moveTo(px(0), ppad.t); pctx.lineTo(px(0), ph2 - ppad.b); pctx.stroke();
  }
  if (minY < 0 && maxY2 > 0) {
    pctx.beginPath(); pctx.moveTo(ppad.l, py(0)); pctx.lineTo(pw2 - ppad.r, py(0)); pctx.stroke();
  }
  pctx.restore();

  // Category territory halos (Trees, Flowers, Birds, Fish)
  const screenBase = baseCoords.map(([bx, by]) => [px(bx), py(by)]);
  drawCategoryHalo(pctx, screenBase.slice(0, 2), "rgba(34, 197, 94, 0.09)", "#16a34a", "TREES", -22);
  drawCategoryHalo(pctx, screenBase.slice(2, 4), "rgba(168, 85, 247, 0.08)", "#9333ea", "FLOWERS", 28);
  drawCategoryHalo(pctx, screenBase.slice(4, 6), "rgba(59, 130, 246, 0.10)", "#2563eb", "BIRDS", 28);
  drawCategoryHalo(pctx, screenBase.slice(6, 8), "rgba(14, 165, 233, 0.11)", "#0284c7", "FISH", -22);

  // Axis & variance explained labels
  const ve = MODEL_DATA.pca.var_explained || [40, 34];
  pctx.fillStyle = "#334155"; pctx.font = "700 11px -apple-system, sans-serif"; pctx.textAlign = "left";
  pctx.fillText("Semantic Space (2D PCA)", ppad.l, 15);
  pctx.textAlign = "right"; pctx.fillStyle = "#64748b"; pctx.font = "600 9.5px -apple-system, sans-serif";
  pctx.fillText(`Total var: ${(ve[0] + ve[1]).toFixed(1)}%`, pw2 - ppad.r, 15);
  pctx.textAlign = "center"; pctx.font = "600 10px -apple-system, sans-serif"; pctx.fillStyle = "#475569";
  pctx.fillText(`PC1 (${ve[0]}% var · Plants ↔ Animals)`, ppad.l + (pw2 - ppad.l - ppad.r) / 2, ph2 - 7);
  pctx.save();
  pctx.translate(12, ppad.t + (ph2 - ppad.t - ppad.b) / 2);
  pctx.rotate(-Math.PI / 2);
  pctx.fillText(`PC2 (${ve[1]}%)`, 0, 0);
  pctx.restore();

  // Store clickable/hoverable nodes for tooltip
  pcaCanvas._nodes = [];

  // Draw base items with distinct category glyphs
  MODEL_DATA.base_items.forEach((name, idx) => {
    const [bx, by] = baseCoords[idx];
    const x = px(bx), y = py(by);
    const cat = idx < 2 ? "Tree" : (idx < 4 ? "Flower" : (idx < 6 ? "Bird" : "Fish"));
    const col = idx < 2 ? "#16a34a" : (idx < 4 ? "#9333ea" : (idx < 6 ? "#2563eb" : "#0284c7"));
    pctx.fillStyle = col; pctx.strokeStyle = "#ffffff"; pctx.lineWidth = 1.2;
    if (idx < 4) {
      pctx.fillRect(x - 4, y - 4, 8, 8); pctx.strokeRect(x - 4, y - 4, 8, 8);
    } else if (idx < 6) {
      pctx.beginPath(); pctx.moveTo(x, y - 5.5); pctx.lineTo(x + 5.5, y); pctx.lineTo(x, y + 5.5); pctx.lineTo(x - 5.5, y); pctx.closePath(); pctx.fill(); pctx.stroke();
    } else {
      pctx.beginPath(); pctx.arc(x, y, 4.8, 0, Math.PI * 2); pctx.fill(); pctx.stroke();
    }
    pctx.font = "600 10px -apple-system, sans-serif"; pctx.fillStyle = "#1e293b";
    pctx.textAlign = x > pw2 - 68 ? "right" : "left";
    pctx.fillText(name, x > pw2 - 68 ? x - 7 : x + 7, y + 3.5);
    pcaCanvas._nodes.push({ x, y, label: `${name} (${cat})`, detail: `PC1=${bx.toFixed(2)}, PC2=${by.toFixed(2)}` });
  });

  // Draw color-graded trajectory ribbon + velocity arrowheads
  const trajCol = s1State.item === "penguin" ? "#dc2626" : "#ea580c";
  if (ep > 0) {
    for (let i = 1; i <= ep; i++) {
      const [x1, y1] = s1Cache.traj[i - 1], [x2, y2] = s1Cache.traj[i];
      const frac = i / Math.max(1, ep);
      pctx.strokeStyle = s1State.item === "penguin"
        ? `rgba(220, 38, 38, ${0.30 + 0.70 * frac})`
        : `rgba(234, 88, 12, ${0.30 + 0.70 * frac})`;
      pctx.lineWidth = 1.6 + 1.4 * frac;
      pctx.beginPath(); pctx.moveTo(px(x1), py(y1)); pctx.lineTo(px(x2), py(y2)); pctx.stroke();
      if (i === Math.floor(ep * 0.45) || i === Math.floor(ep * 0.85)) {
        const dist = Math.hypot(px(x2) - px(x1), py(y2) - py(y1));
        if (dist > 3) drawArrowHead(pctx, px(x1), py(y1), px(x2), py(y2), trajCol);
      }
    }
  }

  // Hollow start ring at Epoch 0
  const [sx0, sy0] = s1Cache.traj[0];
  pctx.fillStyle = "#ffffff"; pctx.strokeStyle = "#64748b"; pctx.lineWidth = 1.6;
  pctx.beginPath(); pctx.arc(px(sx0), py(sy0), 4, 0, Math.PI * 2); pctx.fill(); pctx.stroke();
  pctx.fillStyle = "#64748b"; pctx.font = "600 9px -apple-system, sans-serif"; pctx.textAlign = "left";
  pctx.fillText("Ep 0", px(sx0) + 6, py(sy0) + 3);

  // Active new item pulsing node
  const [cx, cy] = s1Cache.traj[ep];
  const nX = px(cx), nY = py(cy);
  pctx.fillStyle = s1State.item === "penguin" ? "rgba(220,38,38,0.22)" : "rgba(234,88,12,0.22)";
  pctx.beginPath(); pctx.arc(nX, nY, 10.5, 0, Math.PI * 2); pctx.fill();
  pctx.fillStyle = trajCol; pctx.strokeStyle = "#ffffff"; pctx.lineWidth = 1.8;
  pctx.beginPath(); pctx.arc(nX, nY, 6, 0, Math.PI * 2); pctx.fill(); pctx.stroke();
  pctx.fillStyle = s1State.item === "penguin" ? "#991b1b" : "#9a3412";
  pctx.font = "700 11px -apple-system, sans-serif";
  pctx.textAlign = nX > pw2 - 72 ? "right" : "left";
  pctx.fillText(`${s1State.item} (Ep ${ep})`, nX > pw2 - 72 ? nX - 9 : nX + 9, nY - 6);
  pcaCanvas._nodes.push({ x: nX, y: nY, label: `${s1State.item} · Epoch ${ep}`, detail: `PC1=${cx.toFixed(2)}, PC2=${cy.toFixed(2)}` });

  // Nearest-neighbor semantic badge inside bottom-left of PCA
  let bestDist = Infinity, bestName = "";
  baseCoords.forEach(([bx, by], idx) => {
    const d = Math.hypot(cx - bx, cy - by);
    if (d < bestDist) { bestDist = d; bestName = MODEL_DATA.base_items[idx]; }
  });
  pctx.fillStyle = "rgba(255,255,255,0.9)";
  pctx.fillRect(ppad.l + 6, ph2 - ppad.b - 20, 128, 16);
  pctx.fillStyle = "#334155"; pctx.font = "600 9.5px -apple-system, sans-serif"; pctx.textAlign = "left";
  pctx.fillText(`Nearest: ${bestName} (d=${bestDist.toFixed(2)})`, ppad.l + 10, ph2 - ppad.b - 9);

  // Hover tooltip if mouse is over a node
  if (pcaHoverPt) {
    const tip = `${pcaHoverPt.label} · ${pcaHoverPt.detail}`;
    pctx.font = "600 9.5px -apple-system, sans-serif";
    const tw = pctx.measureText(tip).width + 12;
    const tx = Math.min(pw2 - tw - 6, Math.max(6, pcaHoverPt.x - tw / 2));
    const ty = Math.max(ppad.t + 4, pcaHoverPt.y - 28);
    pctx.fillStyle = "rgba(15, 23, 42, 0.92)";
    pctx.fillRect(tx, ty, tw, 18);
    pctx.fillStyle = "#f8fafc"; pctx.textAlign = "left";
    pctx.fillText(tip, tx + 6, ty + 12.5);
  }

  const curNew = s1Cache.newErr[ep], curOld = s1Cache.oldErr[ep], deltaOld = curOld - MODEL_DATA.baseline_err;
  const rd = document.getElementById("s1-readout");
  rd.className = "readout-bar" + (deltaOld > 0.14 ? " warn" : "");
  rd.innerHTML = `<strong>${s1State.item}</strong> (${s1State.mode}, η=${s1State.lr.toFixed(2)}) at Epoch ${ep}: New-item error = <strong>${curNew.toFixed(3)}</strong> · Known-animal error = <strong>${curOld.toFixed(3)}</strong> (Δ = ${deltaOld >= 0 ? "+" : ""}${deltaOld.toFixed(3)}). Nearest concept in PCA space: <strong>${bestName}</strong>.`;
}

document.getElementById("s1-pca-canvas").addEventListener("mousemove", (e) => {
  const c = e.currentTarget;
  if (!c._nodes) return;
  const rect = c.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let found = null;
  for (const n of c._nodes) {
    if (Math.hypot(mx - n.x, my - n.y) < 13) { found = n; break; }
  }
  if (found !== pcaHoverPt) { pcaHoverPt = found; renderSim1Plots(); }
});
document.getElementById("s1-pca-canvas").addEventListener("mouseleave", () => {
  if (pcaHoverPt) { pcaHoverPt = null; renderSim1Plots(); }
});

document.querySelectorAll("[data-s1-item]").forEach((btn) => {
  btn.addEventListener("click", () => {
    s1State.item = btn.dataset.s1Item;
    document.querySelectorAll("[data-s1-item]").forEach((b) => {
      b.classList.remove("active", "active-crimson");
      if (b.dataset.s1Item === s1State.item) b.classList.add(s1State.item === "penguin" ? "active-crimson" : "active");
    });
    computeSim1(); renderSim1Plots();
  });
});
document.querySelectorAll("[data-s1-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    s1State.mode = btn.dataset.s1Mode;
    document.querySelectorAll("[data-s1-mode]").forEach((b) => b.classList.toggle("active-orange", b.dataset.s1Mode === s1State.mode));
    computeSim1(); renderSim1Plots();
  });
});
document.getElementById("s1-lr-slider").addEventListener("input", (e) => {
  s1State.lr = parseFloat(e.target.value);
  document.getElementById("s1-lr-val").textContent = s1State.lr.toFixed(2);
  computeSim1(); renderSim1Plots();
});
document.getElementById("s1-epoch-slider").addEventListener("input", (e) => {
  s1State.epoch = parseInt(e.target.value, 10); renderSim1Plots();
});
document.getElementById("s1-play-btn").addEventListener("click", () => {
  const btn = document.getElementById("s1-play-btn");
  if (s1State.playing) { clearInterval(s1State.timer); s1State.playing = false; btn.textContent = "▷"; }
  else {
    if (s1State.epoch >= 40) s1State.epoch = 0;
    s1State.playing = true; btn.textContent = "❚❚";
    s1State.timer = setInterval(() => {
      s1State.epoch += 1; document.getElementById("s1-epoch-slider").value = s1State.epoch; renderSim1Plots();
      if (s1State.epoch >= 40) { clearInterval(s1State.timer); s1State.playing = false; btn.textContent = "▷"; }
    }, 110);
  }
});
document.getElementById("s1-reset-btn").addEventListener("click", () => {
  if (s1State.playing) { clearInterval(s1State.timer); s1State.playing = false; document.getElementById("s1-play-btn").textContent = "▷"; }
  s1State.item = "trout"; s1State.mode = "focused"; s1State.lr = 0.10; s1State.epoch = 20;
  document.getElementById("s1-lr-slider").value = 0.10; document.getElementById("s1-lr-val").textContent = "0.10";
  document.getElementById("s1-epoch-slider").value = 20;
  document.querySelectorAll("[data-s1-item]").forEach((b) => { b.classList.remove("active", "active-crimson"); if (b.dataset.s1Item === "trout") b.classList.add("active"); });
  document.querySelectorAll("[data-s1-mode]").forEach((b) => b.classList.toggle("active-orange", b.dataset.s1Mode === "focused"));
  computeSim1(); renderSim1Plots();
});

/* ============================================================
   SECTION 3: PLAYABLE 2D RETRO SOKOBAN (CO-OP vs. RIVAL)
   ============================================================ */
const SOKO_COLS = 13;
const SOKO_ROWS = 7;
const SOKO_START = { c: 5, r: 3 };
const SOKO_GOAL  = { c: 10, r: 3 };
const SOKO_PILLARS = new Set(["4,1", "4,5", "8,1", "8,5"]);
const SOKO_TORCHES = [{ c: 3, r: 0 }, { c: 9, r: 0 }];

let sfxCtx = null;
function playSfx(type) {
  if (!pxState.sfx) return;
  try {
    if (!sfxCtx) sfxCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (sfxCtx.state === "suspended") sfxCtx.resume();
    const t = sfxCtx.currentTime;
    const osc = sfxCtx.createOscillator();
    const gain = sfxCtx.createGain();
    osc.connect(gain); gain.connect(sfxCtx.destination);
    if (type === "step") {
      osc.type = "triangle"; osc.frequency.setValueAtTime(190, t); osc.frequency.exponentialRampToValueAtTime(110, t + 0.045);
      gain.gain.setValueAtTime(0.06, t); gain.gain.exponentialRampToValueAtTime(0.001, t + 0.05);
      osc.start(t); osc.stop(t + 0.05);
    } else if (type === "push") {
      osc.type = "square"; osc.frequency.setValueAtTime(160, t); osc.frequency.exponentialRampToValueAtTime(280, t + 0.08);
      gain.gain.setValueAtTime(0.07, t); gain.gain.exponentialRampToValueAtTime(0.001, t + 0.09);
      osc.start(t); osc.stop(t + 0.09);
    } else if (type === "boost") {
      osc.type = "square"; osc.frequency.setValueAtTime(330, t); osc.frequency.setValueAtTime(495, t + 0.06);
      gain.gain.setValueAtTime(0.07, t); gain.gain.exponentialRampToValueAtTime(0.001, t + 0.14);
      osc.start(t); osc.stop(t + 0.14);
    } else if (type === "bonk") {
      osc.type = "sawtooth"; osc.frequency.setValueAtTime(180, t); osc.frequency.exponentialRampToValueAtTime(75, t + 0.15);
      gain.gain.setValueAtTime(0.09, t); gain.gain.exponentialRampToValueAtTime(0.001, t + 0.16);
      osc.start(t); osc.stop(t + 0.16);
    } else if (type === "win") {
      const notes = [523.25, 659.25, 783.99, 1046.5];
      notes.forEach((freq, idx) => {
        const o = sfxCtx.createOscillator(), g = sfxCtx.createGain();
        o.type = "square"; o.connect(g); g.connect(sfxCtx.destination);
        o.frequency.setValueAtTime(freq, t + idx * 0.09);
        g.gain.setValueAtTime(0.08, t + idx * 0.09);
        g.gain.exponentialRampToValueAtTime(0.001, t + idx * 0.09 + 0.18);
        o.start(t + idx * 0.09); o.stop(t + idx * 0.09 + 0.18);
      });
    }
  } catch (e) {}
}

let pxState = {
  mode: "npa",
  sfx: true,
  player: { c: 3, r: 3, dc: 3, dr: 3, dir: "right", walkStep: 0 },
  partner: { c: 3, r: 2, dc: 3, dr: 2, dir: "right", hop: 0 },
  crate: { c: SOKO_START.c, r: SOKO_START.r, dc: SOKO_START.c, dr: SOKO_START.r },
  sc: 0,
  solved: false,
  shake: 0,
  particles: [],
  bubbles: [],
  pendingTimer: null,
  autoTimer: null,
  lastFrame: 0,
  loopRunning: false,
};

function isBlocked(c, r) {
  if (c <= 0 || c >= SOKO_COLS - 1 || r <= 0 || r >= SOKO_ROWS - 1) return true;
  return SOKO_PILLARS.has(`${c},${r}`);
}

function spawnDust(c, r, color, count) {
  for (let i = 0; i < count; i++) {
    pxState.particles.push({
      x: c + 0.5 + (Math.random() - 0.5) * 0.4,
      y: r + 0.72 + (Math.random() - 0.5) * 0.25,
      vx: (Math.random() - 0.5) * 1.8,
      vy: -0.6 - Math.random() * 1.4,
      size: 2.5 + Math.random() * 2.5,
      color,
      life: 0.45 + Math.random() * 0.25,
      maxLife: 0.7,
      gravity: 2.6,
    });
  }
}

function spawnConfetti(c, r) {
  const cols = ["#4ade80", "#facc15", "#38bdf8", "#fb7185", "#c084fc", "#ffffff"];
  for (let i = 0; i < 36; i++) {
    const ang = Math.random() * Math.PI * 2;
    const spd = 1.4 + Math.random() * 3.8;
    pxState.particles.push({
      x: c + 0.5, y: r + 0.5,
      vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd - 2.2,
      size: 3 + Math.random() * 3,
      color: cols[i % cols.length],
      life: 1.1 + Math.random() * 0.6,
      maxLife: 1.7,
      gravity: 4.5,
    });
  }
}

function addBubble(c, r, text, color, bg) {
  pxState.bubbles.push({ c, r, text, color, bg: bg || "rgba(15,23,42,0.92)", life: 1.15, maxLife: 1.15 });
}

function drawBrickTile(ctx, x, y, s, isPillar) {
  ctx.fillStyle = isPillar ? "#374151" : "#3b4252";
  ctx.fillRect(x, y, s, s);
  ctx.fillStyle = isPillar ? "#64748b" : "#5e6a82";
  const bh = Math.floor(s / 2) - 2;
  ctx.fillRect(x + 2, y + 2, s - 4, bh);
  ctx.fillRect(x + 2, y + bh + 4, Math.floor(s / 2) - 3, s - bh - 6);
  ctx.fillRect(x + Math.floor(s / 2) + 1, y + bh + 4, s - Math.floor(s / 2) - 3, s - bh - 6);
  ctx.fillStyle = isPillar ? "#94a3b8" : "#8896b3";
  ctx.fillRect(x + 2, y + 2, s - 4, 2);
  if (isPillar) {
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 2;
    ctx.strokeRect(x + 1, y + 1, s - 2, s - 2);
  }
}

function drawTorch(ctx, x, y, s, now) {
  const cx = x + s / 2, cy = y + s * 0.68;
  const flick = Math.sin(now * 0.018 + x) * 1.8;
  // Warm glow halo
  const grd = ctx.createRadialGradient(cx, cy - 4, 2, cx, cy - 4, s * 1.45);
  grd.addColorStop(0, "rgba(251, 191, 36, 0.34)");
  grd.addColorStop(1, "rgba(251, 191, 36, 0)");
  ctx.fillStyle = grd;
  ctx.fillRect(cx - s * 1.5, cy - s * 1.5, s * 3, s * 3);
  // Torch bracket
  ctx.fillStyle = "#78350f";
  ctx.fillRect(cx - 2, cy - 2, 4, 9);
  // Flame
  ctx.fillStyle = "#f97316";
  ctx.fillRect(cx - 4, cy - 9 + flick * 0.4, 8, 7);
  ctx.fillStyle = "#fde047";
  ctx.fillRect(cx - 2, cy - 7 + flick * 0.25, 4, 5);
}

function drawFloorTile(ctx, x, y, s, alt) {
  ctx.fillStyle = alt ? "#262d44" : "#21273b";
  ctx.fillRect(x, y, s, s);
  ctx.strokeStyle = "rgba(255,255,255,0.035)";
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, s - 1, s - 1);
}

function drawGoalTile(ctx, x, y, s, solved, now) {
  const pulse = 0.5 + 0.5 * Math.sin(now * 0.006);
  ctx.fillStyle = solved ? "rgba(74, 222, 128, 0.30)" : `rgba(56, 189, 248, ${0.14 + pulse * 0.12})`;
  ctx.fillRect(x + 2, y + 2, s - 4, s - 4);
  ctx.strokeStyle = solved ? "#4ade80" : "#38bdf8";
  ctx.lineWidth = 2;
  ctx.strokeRect(x + 4, y + 4, s - 8, s - 8);
  const cx = x + s / 2, cy = y + s / 2, r = s * (solved ? 0.23 : 0.17 + pulse * 0.04);
  ctx.fillStyle = solved ? "#4ade80" : "#7dd3fc";
  ctx.beginPath();
  ctx.moveTo(cx, cy - r); ctx.lineTo(cx + r, cy); ctx.lineTo(cx, cy + r); ctx.lineTo(cx - r, cy);
  ctx.closePath();
  ctx.fill();
}

function drawCrateTile(ctx, x, y, s, solved) {
  const m = 3;
  const bx = x + m, by = y + m, bs = s - m * 2;
  ctx.fillStyle = "rgba(0,0,0,0.45)";
  ctx.fillRect(bx + 2, by + 4, bs, bs);
  ctx.fillStyle = solved ? "#15803d" : "#78350f";
  ctx.fillRect(bx, by, bs, bs);
  ctx.fillStyle = solved ? "#4ade80" : "#d97706";
  ctx.fillRect(bx + 3, by + 3, bs - 6, bs - 6);
  ctx.fillStyle = solved ? "#86efac" : "#f59e0b";
  ctx.fillRect(bx + 5, by + 5, bs - 10, bs - 10);
  // Plank grooves + X brace
  ctx.strokeStyle = solved ? "#166534" : "#92400e";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.moveTo(bx + 5, by + 5); ctx.lineTo(bx + bs - 5, by + bs - 5);
  ctx.moveTo(bx + bs - 5, by + 5); ctx.lineTo(bx + 5, by + bs - 5);
  ctx.stroke();
  // Highlight edge & corner rivets
  ctx.fillStyle = solved ? "#dcfce7" : "#fef3c7";
  ctx.fillRect(bx + 3, by + 3, bs - 6, 2);
  ctx.fillStyle = "#1e293b";
  [[4, 4], [bs - 6, 4], [4, bs - 6], [bs - 6, bs - 6]].forEach(([dx, dy]) => {
    ctx.fillRect(bx + dx, by + dy, 2, 2);
  });
  // Center weight emblem
  ctx.fillStyle = solved ? "#14532d" : "#451a03";
  ctx.font = "bold 9px 'Courier New', monospace";
  ctx.textAlign = "center";
  ctx.fillText(solved ? "✓" : "W", x + s / 2, y + s / 2 + 3);
}

function drawSokobanPlayer(ctx, x, y, s, shirt, hat, label, dir, walkStep, hopOffset) {
  const u = Math.max(2, Math.floor(s / 14));
  const ox = Math.round(x + (s - u * 10) / 2);
  const oy = Math.round(y + (s - u * 12) / 2) - Math.round(hopOffset || 0);
  const facingLeft = dir === "left";

  // Shadow
  ctx.fillStyle = "rgba(0,0,0,0.38)";
  ctx.fillRect(ox + u, Math.round(y + (s - u * 12) / 2) + u * 11, u * 8, u);
  // Boots (animated walk stride)
  const stride = (walkStep % 2 === 1) ? 1 : 0;
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(ox + u * 2, oy + u * (9 - stride), u * 2, u * 2);
  ctx.fillRect(ox + u * 6, oy + u * (9 + stride - 1), u * 2, u * 2);
  // Overalls / shirt
  ctx.fillStyle = shirt;
  ctx.fillRect(ox + u * 2, oy + u * 5, u * 6, u * 4);
  // Arms
  ctx.fillStyle = "#fde68a";
  if (dir === "right") ctx.fillRect(ox + u * 8, oy + u * 6, u * 2, u * 2);
  else if (dir === "left") ctx.fillRect(ox, oy + u * 6, u * 2, u * 2);
  else {
    ctx.fillRect(ox + u, oy + u * 6, u, u * 2);
    ctx.fillRect(ox + u * 8, oy + u * 6, u, u * 2);
  }
  // Head
  ctx.fillStyle = "#fde68a";
  ctx.fillRect(ox + u * 2, oy + u * 2, u * 6, u * 3);
  // Eyes
  ctx.fillStyle = "#0f172a";
  if (dir === "up") {
    // back of head
  } else if (dir === "down") {
    ctx.fillRect(ox + u * 3, oy + u * 3, u, u);
    ctx.fillRect(ox + u * 6, oy + u * 3, u, u);
  } else {
    ctx.fillRect(facingLeft ? ox + u * 3 : ox + u * 6, oy + u * 3, u, u);
  }
  // Cap
  ctx.fillStyle = hat;
  ctx.fillRect(ox + u, oy + u, u * 8, u * 1.5);
  ctx.fillRect(ox + u * 2, oy, u * 6, u);

  // Crisp tag below/above head
  ctx.fillStyle = "rgba(15,23,42,0.88)";
  ctx.fillRect(x + 3, y - 13, s - 6, 12);
  ctx.fillStyle = hat;
  ctx.font = "bold 9px 'Courier New', monospace";
  ctx.textAlign = "center";
  ctx.fillText(label, x + s / 2, y - 4);
}

function updateSokoHud() {
  const dx = pxState.crate.c - SOKO_START.c;
  const dy = pxState.crate.r - SOKO_START.r;
  const tc = Math.hypot(dx, dy);
  const sc = pxState.sc;
  const ei = sc > 0 ? tc / sc : null;
  document.getElementById("px-sc").textContent = `${sc} tile${sc === 1 ? "" : "s"}`;
  document.getElementById("px-tc").textContent = `${tc.toFixed(tc % 1 === 0 ? 0 : 1)} tile${tc === 1 ? "" : "s"}`;
  const eiEl = document.getElementById("px-ei");
  eiEl.textContent = ei === null ? "—" : ei.toFixed(2);
  eiEl.className = "val " + (ei === null ? "" : (ei >= 0.7 ? "good" : "warn"));
}

function checkWin() {
  if (!pxState.solved && pxState.crate.c === SOKO_GOAL.c && pxState.crate.r === SOKO_GOAL.r) {
    pxState.solved = true;
    spawnConfetti(SOKO_GOAL.c, SOKO_GOAL.r);
    addBubble(SOKO_GOAL.c, SOKO_GOAL.r - 0.6, "LOCKED IN!", "#4ade80", "rgba(20,83,45,0.95)");
    playSfx("win");
    document.getElementById("px-note").textContent =
      "★ STAGE CLEAR! You and your CAN partner pushed coherently into the Fish Drawer (EI ≈ 1.00; in the supplied 32-seed network results, mean EI ≈ 0.89). Now try Stage 2 (NM Rival)!";
  }
}

function partnerCoopBoost() {
  if (pxState.solved || pxState.mode !== "npa") return;
  const nc = pxState.crate.c + 1;
  const nr = pxState.crate.r;
  if (!isBlocked(nc, nr) && !(pxState.player.c === nc && pxState.player.r === nr)) {
    // Move partner behind crate and boost 1 tile RIGHT
    pxState.partner.c = Math.max(1, pxState.crate.c - 1);
    pxState.partner.r = pxState.crate.r === 1 ? 2 : pxState.crate.r - 1;
    pxState.partner.dir = "right";
    pxState.partner.hop = 7;
    pxState.crate.c = nc;
    pxState.sc += 1;
    spawnDust(nc - 0.4, nr, "#7dd3fc", 7);
    addBubble(pxState.partner.c, pxState.partner.r - 0.5, "CAN: +1 SWIM!", "#fde047");
    playSfx("boost");
    checkWin();
    updateSokoHud();
  }
}

function partnerRivalUndo(pushDc, pushDr) {
  if (pxState.mode !== "nm") return;
  // Rival pushes back opposite to player's push (or LEFT away from goal)
  let rdc = pushDc !== 0 ? -pushDc : -1;
  let rdr = pushDr !== 0 ? -pushDr : 0;
  let tc = pxState.crate.c + rdc;
  let tr = pxState.crate.r + rdr;
  // If player is standing on target tile, push player back 1 tile too (comedic shove!)
  if (tc === pxState.player.c && tr === pxState.player.r) {
    const pc2 = pxState.player.c + rdc, pr2 = pxState.player.r + rdr;
    if (!isBlocked(pc2, pr2)) {
      pxState.player.c = pc2; pxState.player.r = pr2;
    } else {
      // Fallback: push up or down away from goal
      const alt = [[-1, 0], [0, -1], [0, 1]].find(([ac, ar]) => !isBlocked(pxState.crate.c + ac, pxState.crate.r + ar) && !(pxState.crate.c + ac === pxState.player.c && pxState.crate.r + ar === pxState.player.r));
      if (!alt) return;
      rdc = alt[0]; rdr = alt[1];
      tc = pxState.crate.c + rdc; tr = pxState.crate.r + rdr;
    }
  }
  if (isBlocked(tc, tr)) return;
  // Position rival on the opposite side of the crate
  const oppC = pxState.crate.c - rdc, oppR = pxState.crate.r - rdr;
  if (!isBlocked(oppC, oppR)) { pxState.partner.c = oppC; pxState.partner.r = oppR; }
  pxState.partner.dir = rdc < 0 ? "left" : (rdc > 0 ? "right" : (rdr < 0 ? "up" : "down"));
  pxState.partner.hop = 6;
  pxState.crate.c = tc;
  pxState.crate.r = tr;
  pxState.sc += 1;
  pxState.shake = 5.5;
  spawnDust(tc + 0.3, tr, "#fb7185", 10);
  const quips = ["NOPE! ←", "CONFLICT!", "CAN: UNDO!", "TUG-OF-WAR!"];
  addBubble(pxState.partner.c, pxState.partner.r - 0.5, quips[pxState.sc % quips.length], "#fca5a5", "rgba(127,29,29,0.95)");
  playSfx("bonk");
  document.getElementById("px-note").textContent =
    "NM (xyzzx): Your CAN rival ('move-sing') immediately shoves the crate back! Notice Total Effort (SC) climbing while Net Progress (TC) stays near 0 → EI collapses!";
  updateSokoHud();
}

function tryMovePlayer(dc, dr) {
  if (pxState.solved) return;
  const dir = dc > 0 ? "right" : (dc < 0 ? "left" : (dr < 0 ? "up" : "down"));
  pxState.player.dir = dir;
  const nc = pxState.player.c + dc;
  const nr = pxState.player.r + dr;
  if (isBlocked(nc, nr)) {
    pxState.shake = 2;
    return;
  }
  // Check if walking into crate
  if (nc === pxState.crate.c && nr === pxState.crate.r) {
    const cc = pxState.crate.c + dc;
    const cr = pxState.crate.r + dr;
    if (isBlocked(cc, cr)) {
      pxState.shake = 3;
      addBubble(pxState.crate.c, pxState.crate.r - 0.5, "BLOCKED!", "#fcd34d");
      playSfx("bonk");
      return;
    }
    // Push crate 1 tile!
    pxState.player.c = nc; pxState.player.r = nr; pxState.player.walkStep += 1;
    pxState.crate.c = cc; pxState.crate.r = cr;
    pxState.sc += 1;
    spawnDust(cc, cr, "#fcd34d", 6);
    playSfx("push");
    if (pxState.mode === "npa") {
      addBubble(pxState.player.c, pxState.player.r - 0.5, "ISA: FISH!", "#7dd3fc");
      checkWin();
      updateSokoHud();
      if (!pxState.solved && dc > 0 && pxState.crate.c < SOKO_GOAL.c) {
        if (pxState.pendingTimer) clearTimeout(pxState.pendingTimer);
        pxState.pendingTimer = setTimeout(() => partnerCoopBoost(), 210);
      }
      if (!pxState.solved) {
        document.getElementById("px-note").textContent =
          dc > 0
            ? "NPA (Trout): You pushed RIGHT and your CAN partner ('swim') boosted it in the exact same direction! Coherent gradients = rapid progress."
            : "NPA (Trout): Keep pushing the crate RIGHT toward the glowing Fish Drawer!";
      }
    } else {
      addBubble(pxState.player.c, pxState.player.r - 0.5, "ISA: PUSH!", "#7dd3fc");
      updateSokoHud();
      if (pxState.pendingTimer) clearTimeout(pxState.pendingTimer);
      pxState.pendingTimer = setTimeout(() => partnerRivalUndo(dc, dr), 230);
    }
  } else {
    // Normal walk step
    pxState.player.c = nc; pxState.player.r = nr; pxState.player.walkStep += 1;
    playSfx("step");
  }
}

function renderPixelGame(now) {
  const canvas = document.getElementById("pixel-game-canvas");
  if (!canvas || canvas.offsetParent === null) return;
  const { ctx, w, h } = setupHiDPI(canvas, 285);
  ctx.clearRect(0, 0, w, h);

  // Smooth interpolation
  const dt = Math.min(0.05, ((now || performance.now()) - (pxState.lastFrame || performance.now())) / 1000);
  pxState.lastFrame = now || performance.now();
  const lerp = Math.min(1, dt * 18);
  pxState.player.dc += (pxState.player.c - pxState.player.dc) * lerp;
  pxState.player.dr += (pxState.player.r - pxState.player.dr) * lerp;
  pxState.partner.dc += (pxState.partner.c - pxState.partner.dc) * lerp;
  pxState.partner.dr += (pxState.partner.r - pxState.partner.dr) * lerp;
  pxState.crate.dc += (pxState.crate.c - pxState.crate.dc) * lerp;
  pxState.crate.dr += (pxState.crate.r - pxState.crate.dr) * lerp;
  if (pxState.partner.hop > 0) pxState.partner.hop = Math.max(0, pxState.partner.hop - dt * 28);
  if (pxState.shake > 0) pxState.shake = Math.max(0, pxState.shake - dt * 24);

  const tile = Math.floor(Math.min((w - 24) / SOKO_COLS, (h - 26) / SOKO_ROWS));
  const gridW = tile * SOKO_COLS;
  const gridH = tile * SOKO_ROWS;
  const shx = pxState.shake > 0 ? (Math.random() - 0.5) * pxState.shake * 2 : 0;
  const shy = pxState.shake > 0 ? (Math.random() - 0.5) * pxState.shake * 2 : 0;
  const ox = Math.floor((w - gridW) / 2 + shx);
  const oy = Math.floor((h - gridH) / 2 + 10 + shy);

  // 1. Draw 13x7 Dungeon Room
  for (let r = 0; r < SOKO_ROWS; r++) {
    for (let c = 0; c < SOKO_COLS; c++) {
      const tx = ox + c * tile, ty = oy + r * tile;
      const isOuter = r === 0 || r === SOKO_ROWS - 1 || c === 0 || c === SOKO_COLS - 1;
      const isPillar = SOKO_PILLARS.has(`${c},${r}`);
      if (isOuter || isPillar) drawBrickTile(ctx, tx, ty, tile, isPillar);
      else drawFloorTile(ctx, tx, ty, tile, (r + c) % 2 === 0);
    }
  }

  // Flickering wall torches
  SOKO_TORCHES.forEach(t => drawTorch(ctx, ox + t.c * tile, oy + t.r * tile, tile, pxState.lastFrame));

  // Start tile marker
  const stX = ox + SOKO_START.c * tile, stY = oy + SOKO_START.r * tile;
  ctx.strokeStyle = "rgba(148,163,184,0.32)";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([3, 3]);
  ctx.strokeRect(stX + 3, stY + 3, tile - 6, tile - 6);
  ctx.setLineDash([]);

  // Goal tile
  drawGoalTile(ctx, ox + SOKO_GOAL.c * tile, oy + SOKO_GOAL.r * tile, tile, pxState.solved, pxState.lastFrame);
  ctx.fillStyle = pxState.solved ? "#4ade80" : "#7dd3fc";
  ctx.font = "bold 9.5px 'Courier New', monospace";
  ctx.textAlign = "center";
  ctx.fillText(pxState.mode === "npa" ? "FISH DRAWER" : "GOAL", ox + (SOKO_GOAL.c + 0.5) * tile, oy + SOKO_GOAL.r * tile - 5);

  // Subtle guiding chevron trail in NPA
  if (pxState.mode === "npa" && !pxState.solved && pxState.crate.r === SOKO_GOAL.r) {
    ctx.font = "bold 12px monospace";
    ctx.fillStyle = "rgba(125, 211, 252, 0.25)";
    for (let c = Math.ceil(pxState.crate.c) + 1; c < SOKO_GOAL.c; c++) {
      ctx.fillText("»", ox + (c + 0.5) * tile, oy + (SOKO_GOAL.r + 0.62) * tile);
    }
  }

  // 2. Draw Crate, Partner, and Player (Y-sorted)
  const entities = [
    { y: pxState.crate.dr, draw: () => drawCrateTile(ctx, ox + pxState.crate.dc * tile, oy + pxState.crate.dr * tile, tile, pxState.solved) },
    { y: pxState.partner.dr, draw: () => drawSokobanPlayer(ctx, ox + pxState.partner.dc * tile, oy + pxState.partner.dr * tile, tile, pxState.mode === "npa" ? "#ea580c" : "#dc2626", pxState.mode === "npa" ? "#fde047" : "#fca5a5", pxState.mode === "npa" ? "CAN★" : "CAN!", pxState.partner.dir, 0, pxState.partner.hop) },
    { y: pxState.player.dr, draw: () => drawSokobanPlayer(ctx, ox + pxState.player.dc * tile, oy + pxState.player.dr * tile, tile, "#2563eb", "#7dd3fc", "YOU", pxState.player.dir, pxState.player.walkStep, 0) },
  ];
  entities.sort((a, b) => a.y - b.y).forEach(e => e.draw());

  // 3. Particles (dust & confetti)
  pxState.particles = pxState.particles.filter(pt => {
    pt.life -= dt;
    if (pt.life <= 0) return false;
    pt.vy += pt.gravity * dt;
    pt.x += pt.vx * dt;
    pt.y += pt.vy * dt;
    ctx.globalAlpha = Math.max(0, pt.life / pt.maxLife);
    ctx.fillStyle = pt.color;
    ctx.fillRect(ox + pt.x * tile, oy + pt.y * tile, pt.size, pt.size);
    ctx.globalAlpha = 1;
    return true;
  });

  // 4. Floating pixel speech bubbles
  pxState.bubbles = pxState.bubbles.filter(b => {
    b.life -= dt;
    if (b.life <= 0) return false;
    const progress = 1 - b.life / b.maxLife;
    const bx = ox + (b.c + 0.5) * tile;
    const by = oy + (b.r + 0.1) * tile - progress * 16;
    ctx.save();
    ctx.globalAlpha = b.life < 0.25 ? b.life / 0.25 : 1;
    ctx.font = "bold 9.5px 'Courier New', monospace";
    const tw = ctx.measureText(b.text).width + 10;
    ctx.fillStyle = b.bg;
    ctx.fillRect(bx - tw / 2, by - 12, tw, 15);
    ctx.strokeStyle = b.color;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(bx - tw / 2, by - 12, tw, 15);
    ctx.fillStyle = b.color;
    ctx.textAlign = "center";
    ctx.fillText(b.text, bx, by - 1.5);
    ctx.restore();
    return true;
  });

  // 5. Top status bar
  ctx.textAlign = "left";
  ctx.font = "bold 11px 'Courier New', monospace";
  ctx.fillStyle = pxState.solved ? "#4ade80" : "#e2e8f0";
  const banner = pxState.solved
    ? "★ STAGE CLEAR! Coherent ISA + CAN pushes locked into Fish Drawer!"
    : (pxState.mode === "npa"
        ? "STAGE 1 · NPA (CO-OP): Push crate RIGHT — CAN partner boosts you!"
        : "STAGE 2 · NM (RIVAL): Try reaching GOAL — CAN rival shoves back!");
  ctx.fillText(banner, ox, oy - 7);
}

function startSokoLoop() {
  if (pxState.loopRunning || currentView !== 'model' || document.hidden) return;
  pxState.loopRunning = true;
  function frame(now) {
    if (currentView !== 'model' || document.hidden) {pxState.loopRunning=false;return;}
    renderPixelGame(now);
    pxState.rafId = requestAnimationFrame(frame);
  }
  pxState.rafId = requestAnimationFrame(frame);
}

function resetPixelGame() {
  if (pxState.autoTimer) { clearInterval(pxState.autoTimer); pxState.autoTimer = null; }
  if (pxState.pendingTimer) { clearTimeout(pxState.pendingTimer); pxState.pendingTimer = null; }
  pxState.player = { c: 3, r: 3, dc: 3, dr: 3, dir: "right", walkStep: 0 };
  pxState.partner = pxState.mode === "npa"
    ? { c: 3, r: 2, dc: 3, dr: 2, dir: "right", hop: 0 }
    : { c: 7, r: 3, dc: 7, dr: 3, dir: "left", hop: 0 };
  pxState.crate = { c: SOKO_START.c, r: SOKO_START.r, dc: SOKO_START.c, dr: SOKO_START.r };
  pxState.sc = 0;
  pxState.solved = false;
  pxState.shake = 0;
  pxState.particles = [];
  pxState.bubbles = [];
  document.getElementById("px-note").textContent = pxState.mode === "npa"
    ? "Stage 1 (NPA · Trout): Walk your blue ISA worker into the wooden crate to push it RIGHT into the Fish Drawer. Your orange CAN partner will boost you in the same direction!"
    : "Stage 2 (NM · xyzzx): Try walking into the crate to push it toward GOAL — your red CAN rival immediately shoves it back! Watch Total Effort (SC) rise while EI collapses.";
  updateSokoHud();
  startSokoLoop();
}

document.getElementById("px-mode-npa").addEventListener("click", () => {
  pxState.mode = "npa";
  document.getElementById("px-mode-npa").classList.add("active-npa");
  document.getElementById("px-mode-nm").classList.remove("active-nm");
  resetPixelGame();
});
document.getElementById("px-mode-nm").addEventListener("click", () => {
  pxState.mode = "nm";
  document.getElementById("px-mode-nm").classList.add("active-nm");
  document.getElementById("px-mode-npa").classList.remove("active-npa");
  resetPixelGame();
});
document.getElementById("dpad-up").addEventListener("click", () => tryMovePlayer(0, -1));
document.getElementById("dpad-down").addEventListener("click", () => tryMovePlayer(0, 1));
document.getElementById("dpad-left").addEventListener("click", () => tryMovePlayer(-1, 0));
document.getElementById("dpad-right").addEventListener("click", () => tryMovePlayer(1, 0));
document.getElementById("px-push-can").addEventListener("click", () => {
  if (pxState.mode === "npa") partnerCoopBoost();
  else partnerRivalUndo(1, 0);
});
document.getElementById("px-reset-btn").addEventListener("click", resetPixelGame);
document.getElementById("px-sfx-btn").addEventListener("click", (e) => {
  pxState.sfx = !pxState.sfx;
  e.target.textContent = pxState.sfx ? "🔊 SFX" : "🔇 Mute";
});
document.getElementById("px-auto-btn").addEventListener("click", () => {
  resetPixelGame();
  const steps = pxState.mode === "npa"
    ? [[1,0],[1,0],[1,0],[1,0],[1,0]]
    : [[1,0],[1,0],[1,0],[1,0],[1,0],[1,0]];
  let idx = 0;
  pxState.autoTimer = setInterval(() => {
    if (idx >= steps.length || pxState.solved) {
      clearInterval(pxState.autoTimer); pxState.autoTimer = null; return;
    }
    const [dc, dr] = steps[idx++];
    // In NM, after rival shoves crate back, walk right into it again
    if (pxState.mode === "nm" && pxState.player.c < pxState.crate.c - 1) {
      tryMovePlayer(1, 0);
    } else {
      tryMovePlayer(dc, dr);
    }
  }, 480);
});

// Keyboard WASD / Arrow Keys when canvas or soko-box is focused
window.addEventListener("keydown", (e) => {
  const sokoCanvas = document.getElementById("pixel-game-canvas");
  if (!sokoCanvas || sokoCanvas.offsetParent === null) return;
  const active = document.activeElement;
  const sokoBox = document.getElementById("soko-box");
  if (!sokoBox.contains(active) && active !== document.body) return;
  const keyMap = {
    ArrowUp: [0, -1], KeyW: [0, -1],
    ArrowDown: [0, 1], KeyS: [0, 1],
    ArrowLeft: [-1, 0], KeyA: [-1, 0],
    ArrowRight: [1, 0], KeyD: [1, 0],
  };
  if (keyMap[e.code]) {
    // Only hijack arrows/WASD when user is on Model Lab view & focused or scrolled near Sokoban
    const rect = sokoCanvas.getBoundingClientRect();
    if (rect.top < window.innerHeight && rect.bottom > 0) {
      e.preventDefault();
      tryMovePlayer(keyMap[e.code][0], keyMap[e.code][1]);
    }
  } else if (e.code === "KeyR" && sokoBox.contains(active)) {
    resetPixelGame();
  }
});

/* ============================================================
   SECTION 3B: Simulation 2 & 2' Bar Chart
   ============================================================ */
function renderSim2Plots() {
  const mode = document.getElementById("s2-view-select").value;
  const { ctx, w, h } = setupHiDPI(document.getElementById("s2-bar-canvas"), 260);
  ctx.clearRect(0, 0, w, h);

  if (mode === "freeze" && MODEL_DATA.freezing_32seeds) {
    const pad = { l: 82, r: 24, t: 32, b: 30 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    const items = [
      { key: "trout",    label: "trout (NPA)",    col: "#1f77b4" },
      { key: "cardinal", label: "cardinal (NPA)", col: "#0284c7" },
      { key: "penguin",  label: "penguin (Inc.)", col: "#e67e22" },
      { key: "xyzzx",    label: "xyzzx (NM)",     col: "#dc2626" },
      { key: "yzxxy",    label: "yzxxy (NM)",     col: "#dc2626" },
      { key: "zxyyz",    label: "zxyyz (NM)",     col: "#dc2626" },
    ];
    const rowH = ph / items.length;
    ctx.font = "600 11px -apple-system, sans-serif"; ctx.textAlign = "left";
    ctx.fillStyle = "#1e293b"; ctx.fillText("Freezing All Shared Weights (Only 8 Entryway Weights Unfrozen · 32 Seeds)", pad.l, 16);

    items.forEach((it, idx) => {
      const fr = MODEL_DATA.freezing_32seeds[it.key];
      const cy = pad.t + idx * rowH + rowH * 0.5;
      ctx.textAlign = "right"; ctx.fillStyle = "#334155"; ctx.font = "600 11px -apple-system, sans-serif";
      ctx.fillText(it.label, pad.l - 10, cy + 4);
      // Draw 32 seed dots (filled = sustained 100% by Ep100, dark ring = Ep20 already 100%)
      const stepX = Math.min(14, (pw - 95) / 32);
      for (let s = 0; s < 32; s++) {
        const dx = pad.l + s * stepX + 5;
        const ok20 = s < fr.ep20_correct;
        const ok100 = s < fr.sustained_100;
        ctx.fillStyle = ok20 ? it.col : (ok100 ? "rgba(31,119,180,0.38)" : "#e2e8f0");
        ctx.beginPath(); ctx.arc(dx, cy, 4.2, 0, Math.PI * 2); ctx.fill();
      }
      ctx.textAlign = "left"; ctx.fillStyle = "#475569"; ctx.font = "600 10px -apple-system, sans-serif";
      ctx.fillText(`Ep20: ${fr.ep20_correct}/32 · Ep100: ${fr.sustained_100}/32`, pad.l + 32 * stepX + 8, cy + 3.5);
    });
    ctx.textAlign = "left"; ctx.fillStyle = "#64748b"; ctx.font = "10px -apple-system, sans-serif";
    ctx.fillText("● Solid dot = 100% correct by Epoch 20   ◐ Light dot = sustained 100% by Epoch 100   ○ Gray = did not converge", pad.l, h - 8);

    const rd = document.getElementById("s2-readout");
    rd.className = "readout-bar";
    rd.innerHTML = `<strong>32-Seed Freezing Test:</strong> Freezing every shared weight in the network and training <em>only</em> the 8 entryway weights (<code>W_i2r</code>) lets <strong>trout (32/32)</strong> and <strong>cardinal (32/32)</strong> reach 100% accuracy across all 56 scored outputs, while <strong>NM items fail 0/32</strong>!`;
    return;
  }

  const conds = mode === "sim2"
    ? [
        { key: "OPA", color: "#cbd5e1" },
        { key: "NPA", color: "#1f77b4" },
        { key: "NM",  color: "#dc2626" },
      ]
    : [
        { key: "NPA", color: "#1f77b4" },
        { key: "NN",  color: "#e67e22" },
        { key: "NU",  color: "#8e44ad" },
      ];

  const pad = { l: 48, r: 16, t: 32, b: 36 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const maxY = mode === "sim2" ? 0.34 : 0.80;
  const layers = ["rep", "hid", "out"];
  const layerNames = ["Into Representation (Entryway)", "Into Hidden (Shared)", "Into Output (Shared)"];

  // Horizontal gridlines
  ctx.strokeStyle = "#f1f5f9"; ctx.lineWidth = 1;
  [0.25, 0.5, 0.75, 1.0].forEach(f => {
    const gy = pad.t + ph * (1 - f);
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
  });
  ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, pad.t + ph); ctx.lineTo(pad.l + pw, pad.t + ph); ctx.stroke();

  const groupW = pw / 3, barW = Math.min(36, groupW * 0.24);
  layers.forEach((lk, gi) => {
    const cx = pad.l + groupW * (gi + 0.5);
    conds.forEach((c, ci) => {
      const val = MODEL_DATA.sim2[c.key][lk];
      const sd = MODEL_DATA.sim2[c.key][lk + "_sd"] || 0;
      const bh = (Math.min(maxY, val) / maxY) * ph;
      const bx = cx + (ci - 1) * (barW + 5) - barW / 2;
      const by = pad.t + ph - bh;
      ctx.fillStyle = c.color; ctx.fillRect(bx, by, barW, bh);
      ctx.strokeStyle = "#334155"; ctx.lineWidth = 0.8; ctx.strokeRect(bx, by, barW, bh);

      // 32-seed ±1 SD error bar with T-caps
      if (sd > 0) {
        const yTop = pad.t + ph * (1 - Math.min(maxY, val + sd) / maxY);
        const yBot = pad.t + ph * (1 - Math.max(0, val - sd) / maxY);
        const midX = bx + barW / 2;
        ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(midX, yTop); ctx.lineTo(midX, yBot);
        ctx.moveTo(midX - 4, yTop); ctx.lineTo(midX + 4, yTop);
        ctx.moveTo(midX - 4, yBot); ctx.lineTo(midX + 4, yBot);
        ctx.stroke();
      }
    });
    ctx.fillStyle = "#334155"; ctx.font = "600 11px -apple-system, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(layerNames[gi], cx, pad.t + ph + 18);
  });

  ctx.textAlign = "right"; ctx.fillStyle = "#64748b"; ctx.font = "10.5px -apple-system, sans-serif";
  [0, maxY * 0.5, maxY].forEach((v) => ctx.fillText(v.toFixed(2), pad.l - 6, pad.t + ph * (1 - v / maxY) + 3.5));

  ctx.textAlign = "left"; ctx.font = "600 11px -apple-system, sans-serif";
  let lx = pad.l;
  conds.forEach((c) => {
    ctx.fillStyle = c.color; ctx.fillRect(lx, 8, 11, 11);
    ctx.strokeStyle = "#334155"; ctx.strokeRect(lx, 8, 11, 11);
    ctx.fillStyle = "#334155"; ctx.fillText(c.key, lx + 15, 17);
    lx += 64;
  });
  ctx.textAlign = "right"; ctx.fillStyle = "#64748b"; ctx.font = "600 10px -apple-system, sans-serif";
  ctx.fillText("32 Independent Seeds · Mean ± 1 SD", pad.l + pw, 17);

  const rd = document.getElementById("s2-readout");
  if (mode === "sim2") {
    const nWin = MODEL_DATA.sim2.npa_gt_nm_seeds || 25;
    rd.className = "readout-bar";
    rd.innerHTML = `<strong>32-Seed Simulation 2 (Mean ± SD):</strong> Into-Rep SSD = <strong>${MODEL_DATA.sim2.NPA.rep.toFixed(3)} ± ${MODEL_DATA.sim2.NPA.rep_sd.toFixed(3)}</strong> (NPA, EI = <strong>${MODEL_DATA.sim2.NPA.ei.toFixed(3)} ± ${MODEL_DATA.sim2.NPA.ei_sd.toFixed(3)}</strong>) vs. <strong>${MODEL_DATA.sim2.NM.rep.toFixed(3)} ± ${MODEL_DATA.sim2.NM.rep_sd.toFixed(3)}</strong> (NM, EI = <strong>${MODEL_DATA.sim2.NM.ei.toFixed(3)} ± ${MODEL_DATA.sim2.NM.ei_sd.toFixed(3)}</strong>) — NPA &gt; NM in <strong>${nWin}/32 seeds</strong>.`;
  } else {
    rd.className = "readout-bar orange";
    rd.innerHTML = `<strong>32-Seed Simulation 2' (NN &amp; NU):</strong> Into-Rep stays tiny (NN=${MODEL_DATA.sim2.NN.rep.toFixed(4)}, NU=${MODEL_DATA.sim2.NU.rep.toFixed(4)}), but backprop still produces huge <strong>Into-Output</strong> changes (NN=${MODEL_DATA.sim2.NN.out.toFixed(3)} ± ${MODEL_DATA.sim2.NN.out_sd.toFixed(3)}, NU=${MODEL_DATA.sim2.NU.out.toFixed(3)} ± ${MODEL_DATA.sim2.NU.out_sd.toFixed(3)}).`;
  }
}
document.getElementById("s2-view-select").addEventListener("change", renderSim2Plots);

/* ============================================================
   SECTION 4: Simulation 3 (Competitive Learning)
   ============================================================ */
let s3State = { gamma: 1.7, C: 4.0, eps: 0.10, epoch: 105, playing: false, timer: null };
let s3Cache = null;

function computeSim3() {
  const rng = mulberry32(42);
  const W = Array.from({ length: 5 }, () => {
    const row = Float64Array.from({ length: 25 }, () => rng());
    let s = 0; for (let j = 0; j < 25; j++) s += row[j];
    for (let j = 0; j < 25; j++) row[j] /= s;
    return row;
  });
  const b = new Float64Array(5);
  const rows = Array.from({ length: 5 }, (_, k) => { const x = new Float64Array(25); for (let c = 0; c < 5; c++) x[k * 5 + c] = 1; return x; });
  const cols = Array.from({ length: 5 }, (_, k) => { const x = new Float64Array(25); for (let r = 0; r < 5; r++) x[r * 5 + k] = 1; return x; });

  const { gamma, C, eps } = s3State;
  const eC = Math.exp(C), cStep = 0.005;
  function hedgedAct(x) {
    const net = new Float64Array(5), ex = new Float64Array(5);
    let sumEx = eC;
    for (let i = 0; i < 5; i++) {
      let s = b[i]; const wi = W[i];
      for (let j = 0; j < 25; j++) s += wi[j] * x[j];
      net[i] = s;
      const ev = Math.exp(Math.max(-50, Math.min(50, gamma * s)));
      ex[i] = ev; sumEx += ev;
    }
    const a = new Float64Array(5);
    for (let i = 0; i < 5; i++) a[i] = ex[i] / sumEx;
    return { net, a };
  }

  const dw = new Float64Array(200), rowAct = new Float64Array(200), colAct = new Float64Array(200), W_hist = new Array(200);
  for (let ep = 0; ep < 200; ep++) {
    const pats = ep < 100 ? rows : cols;
    const Wprev = W.map((r) => Float64Array.from(r));
    for (let i = 0; i < 5; i++) b[i] += cStep;
    const order = permute(5, rng);
    for (const idx of order) {
      const x = pats[idx];
      const { net, a } = hedgedAct(x);
      let win = 0; for (let i = 1; i < 5; i++) if (net[i] > net[win]) win = i;
      const wi = W[win], step = eps * a[win];
      for (let j = 0; j < 25; j++) wi[j] += step * (x[j] - wi[j]);
      b[win] -= cStep;
    }
    let change = 0;
    for (let i = 0; i < 5; i++) for (let j = 0; j < 25; j++) change += Math.abs(W[i][j] - Wprev[i][j]);
    dw[ep] = change;
    rowAct[ep] = Math.max(...hedgedAct(rows[0]).a);
    colAct[ep] = Math.max(...hedgedAct(cols[0]).a);
    W_hist[ep] = W.map((r) => Float64Array.from(r));
  }
  s3Cache = { dw, rowAct, colAct, W_hist };
}

function renderSim3Plots() {
  if (!s3Cache) computeSim3();
  const ep = s3State.epoch;
  document.getElementById("s3-epoch-label").textContent = `Epoch ${ep} / 199`;

  const hmWrap = document.getElementById("s3-heatmaps");
  hmWrap.innerHTML = "";
  const W_ep = s3Cache.W_hist[ep];
  for (let u = 0; u < 5; u++) {
    const card = document.createElement("div");
    card.className = "cl-unit-card";
    card.innerHTML = `<div class="cl-unit-title">Unit ${u + 1}</div>`;
    const c = document.createElement("canvas");
    c.width = 75; c.height = 75;
    c.style.width = "100%"; c.style.maxWidth = "86px"; c.style.display = "block"; c.style.margin = "0 auto";
    const g = c.getContext("2d");
    for (let r = 0; r < 5; r++) {
      for (let col = 0; col < 5; col++) {
        const val = Math.min(1, Math.max(0, W_ep[u][r * 5 + col] / 1.0));
        g.fillStyle = ep < 100
          ? `rgba(44, 160, 44, ${(0.06 + 0.94 * val).toFixed(2)})`
          : `rgba(31, 119, 180, ${(0.06 + 0.94 * val).toFixed(2)})`;
        g.fillRect(col * 15, r * 15, 14, 14);
      }
    }
    card.appendChild(c);
    hmWrap.appendChild(card);
  }

  const { ctx, w, h } = setupHiDPI(document.getElementById("s3-curve-canvas"), 255);
  const pad = { l: 46, r: 16, t: 18, b: 30 };
  const pw = w - pad.l - pad.r, topH = 90, gap = 26, botTop = pad.t + topH + gap, botH = h - botTop - pad.b;
  const sx = (e) => pad.l + (e / 199) * pw;

  ctx.clearRect(0, 0, w, h);
  const maxDW = Math.max(0.05, ...s3Cache.dw) * 1.1;
  const syTop = (v) => pad.t + topH * (1 - v / maxDW);
  ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, pad.t + topH); ctx.lineTo(pad.l + pw, pad.t + topH); ctx.stroke();

  ctx.strokeStyle = "#1f77b4"; ctx.lineWidth = 2; ctx.beginPath();
  for (let i = 0; i < 200; i++) { if (i === 0) ctx.moveTo(sx(i), syTop(s3Cache.dw[i])); else ctx.lineTo(sx(i), syTop(s3Cache.dw[i])); }
  ctx.stroke();

  const syBot = (v) => botTop + botH * (1 - v / 1.08);
  ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, botTop); ctx.lineTo(pad.l, botTop + botH); ctx.lineTo(pad.l + pw, botTop + botH); ctx.stroke();

  function drawAct(arr, color, dashed) {
    ctx.save(); if (dashed) ctx.setLineDash([5, 3]);
    ctx.strokeStyle = color; ctx.lineWidth = 2.1; ctx.beginPath();
    for (let i = 0; i < 200; i++) { if (i === 0) ctx.moveTo(sx(i), syBot(arr[i])); else ctx.lineTo(sx(i), syBot(arr[i])); }
    ctx.stroke(); ctx.restore();
  }
  drawAct(s3Cache.rowAct, "#2ca02c", false);
  drawAct(s3Cache.colAct, "#d62728", true);

  ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = "#e67e22"; ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.moveTo(sx(100), pad.t); ctx.lineTo(sx(100), botTop + botH); ctx.stroke(); ctx.restore();

  ctx.strokeStyle = "#334155"; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(sx(ep), pad.t); ctx.lineTo(sx(ep), botTop + botH); ctx.stroke();

  ctx.fillStyle = "#4a5568"; ctx.font = "600 10.5px -apple-system, sans-serif"; ctx.textAlign = "left";
  ctx.fillText("Effective Learning Rate (Σ|Δw|)", pad.l + 4, pad.t - 4);
  ctx.fillStyle = "#e67e22"; ctx.fillText("Switch: Rows → Cols (Ep 100)", sx(100) + 5, pad.t + 11);
  ctx.fillStyle = "#2ca02c"; ctx.fillText("● Row activation (Env 1)", pad.l + 4, botTop - 5);
  ctx.fillStyle = "#d62728"; ctx.fillText("● Column activation (Env 2)", pad.l + 150, botTop - 5);

  ctx.fillStyle = "#64748b"; ctx.font = "10.5px -apple-system, sans-serif"; ctx.textAlign = "center";
  [0, 50, 100, 150, 199].forEach((t) => ctx.fillText(String(t), sx(t), botTop + botH + 15));
  ctx.fillText("Training Epochs", pad.l + pw / 2, h - 2);
  ctx.textAlign = "right";
  ctx.fillText(maxDW.toFixed(2), pad.l - 5, pad.t + 8); ctx.fillText("0.00", pad.l - 5, pad.t + topH + 3);
  ctx.fillText("1.0", pad.l - 5, syBot(1.0) + 3); ctx.fillText("0.0", pad.l - 5, syBot(0.0) + 3);

  const phase = ep < 100 ? "Env 1 (Rows)" : "Env 2 (Columns)";
  document.getElementById("s3-readout").innerHTML =
    `<strong>Epoch ${ep} (${phase})</strong>: Σ|Δw| = <strong>${s3Cache.dw[ep].toFixed(4)}</strong> · Row activation = <strong>${s3Cache.rowAct[ep].toFixed(3)}</strong> · Column activation = <strong>${s3Cache.colAct[ep].toFixed(3)}</strong>.`;
}

["gamma", "c", "eps"].forEach((key) => {
  document.getElementById(`s3-${key}-slider`).addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    if (key === "gamma") { s3State.gamma = val; document.getElementById("s3-gamma-val").textContent = val.toFixed(1); }
    if (key === "c")     { s3State.C = val;     document.getElementById("s3-c-val").textContent = val.toFixed(1); }
    if (key === "eps")   { s3State.eps = val;   document.getElementById("s3-eps-val").textContent = val.toFixed(2); }
    computeSim3(); renderSim3Plots();
  });
});
document.getElementById("s3-epoch-slider").addEventListener("input", (e) => { s3State.epoch = parseInt(e.target.value, 10); renderSim3Plots(); });
document.getElementById("s3-play-btn").addEventListener("click", () => {
  const btn = document.getElementById("s3-play-btn");
  if (s3State.playing) { clearInterval(s3State.timer); s3State.playing = false; btn.textContent = "▷"; }
  else {
    if (s3State.epoch >= 199) s3State.epoch = 0;
    s3State.playing = true; btn.textContent = "❚❚";
    s3State.timer = setInterval(() => {
      s3State.epoch = Math.min(199, s3State.epoch + 2);
      document.getElementById("s3-epoch-slider").value = s3State.epoch; renderSim3Plots();
      if (s3State.epoch >= 199) { clearInterval(s3State.timer); s3State.playing = false; btn.textContent = "▷"; }
    }, 60);
  }
});
document.getElementById("s3-reset-btn").addEventListener("click", () => {
  if (s3State.playing) { clearInterval(s3State.timer); s3State.playing = false; document.getElementById("s3-play-btn").textContent = "▷"; }
  s3State.gamma = 1.7; s3State.C = 4.0; s3State.eps = 0.10; s3State.epoch = 105;
  document.getElementById("s3-gamma-slider").value = 1.7; document.getElementById("s3-gamma-val").textContent = "1.7";
  document.getElementById("s3-c-slider").value = 4.0; document.getElementById("s3-c-val").textContent = "4.0";
  document.getElementById("s3-eps-slider").value = 0.10; document.getElementById("s3-eps-val").textContent = "0.10";
  document.getElementById("s3-epoch-slider").value = 105;
  computeSim3(); renderSim3Plots();
});

window.addEventListener("resize", () => {
  if (currentView === "intro") renderTseCanvas();
  else { renderSim1Plots(); renderPixelGame(); renderSim2Plots(); renderSim3Plots(); }
});

/* Boot */
initProbeControls();
renderProbe();
computeSim1();
computeSim3();
renderTseCanvas();

applyRoute();
