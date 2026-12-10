"use strict";
(function () {
const D = window.EOL, L = D.lot, U = D.units, V = D.verification;
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const f = (x, d = 2) => (x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
const fs = (x, d = 2) => (x == null || Number.isNaN(x) ? "–" : (x >= 0 ? "+" : "") + Number(x).toFixed(d));
const LABEL = {PP_OFFSET: "Objectif décentré", TANGENTIAL: "Distorsion tangentielle", FOCAL: "Focale hors tolérance",
  K1: "Distorsion k1", K2: "Distorsion k2", ASPECT: "Pixels non carrés", SHARPNESS: "Image floue", SHADING: "Vignettage",
  BLEMISH: "Tache sur le capteur", HOT_PIXELS: "Pixels chauds", VIEWS: "Trop peu de vues", COVERAGE: "Couverture insuffisante",
  SIGMA_F: "Incertitude focale", SIGMA_PP: "Incertitude centre", REPROJ: "Reprojection", HOLDOUT: "Validation",
  GLARE: "reflet", MOTION_BLUR: "flou de bougé", TOO_FEW_CORNERS: "mire non lue", BLUR_OUTLIER: "plus floue que les autres"};
const VERD = {PASS: "Conforme", FAIL: "Rejeté", RETEST: "À reprendre"};
const S = {sel: null, filter: "all", reveal: false, res: true, dfield: false, cov: false};
const nom = L.nominal, lim = L.limits;

function marginal(u) { return (u.checks || []).some((c) => c.marginal); }

// ------------------------------------------------------------------------------------------ header
function meta() {
  const items = [["Produit", L.product], ["Lot", L.lot], ["Station", L.station], ["Logiciel", L.software],
    ["Limites", (L.limits_sha256 || "").slice(0, 10)], ["Date", (L.timestamp || "").replace("T", " ").replace("+00:00", " UTC")]];
  $("#meta").innerHTML = items.map(([k, v]) => `<span>${k} <b>${esc(v)}</b></span>`).join("");
}

function kpis() {
  const s = L.summary || {n: 0, pass: 0, fail: 0, retest: 0, first_pass_yield: 0, cycle_mean_s: 0, frames_retaken: 0, cycle_p95_s: 0};
  const k = [["Modules testés", s.n, ""], ["Conformes", s.pass, `<span class="sub">${f(100 * s.pass / Math.max(1, s.n), 0)} %</span>`],
    ["Rejetés", s.fail, ""], ["À reprendre", s.retest, ""], ["Rendement 1er passage", f(100 * s.first_pass_yield, 0) + " %", ""],
    ["Cycle moyen", f(s.cycle_mean_s, 1) + " s", `<span class="sub">p95 ${f(s.cycle_p95_s, 1)} s</span>`],
    ["Images reprises", s.frames_retaken, `<span class="sub">reflet, bougé, mire mal lue</span>`]];
  $("#kpis").innerHTML = k.map(([a, b, c]) => `<div class="kpi"><small>${a}</small><div>${b} ${c}</div></div>`).join("");
}

// ------------------------------------------------------------------------------------------ truth
function truthCard() {
  const el = $("#truthcard");
  if (!V) { el.innerHTML = `<h2>Vérification</h2><p class="muted">Pas de vérité terrain pour ce lot (mode production).</p>`; return; }
  const c = V.confusion, a = V.accuracy, nDef = c.defective_rejected + c.defective_missed + (c.retest_defective || 0);
  const head = `<div class="cardhead"><h2>Test à l'aveugle</h2><button class="btn reveal ${S.reveal ? "on" : ""}" id="rv">${S.reveal ? "Vérité révélée" : "Révéler la vérité"}</button></div>
  <div class="muted">Les défauts ont été cachés dans le lot avant le passage, puis la vérité a été scellée : son empreinte
  <span class="mono">sha256 ${esc(V.truth_sha256.slice(0, 16))}…</span> est écrite dans <span class="mono">lot.json</span> avant le premier verdict.
  Le code de la station ne la lit jamais : il ne reçoit que des images, par l'interface caméra (frontière vérifiée par un test). ${V.truth_sealed_ok ? '<span class="pill ok">sceau intact</span>' : '<span class="pill ko">sceau rompu</span>'}</div>`;
  if (!S.reveal) { el.innerHTML = head + `<p class="dim" style="margin-top:12px">Source des défauts : <span class="mono">${esc(L.truth_source)}</span>. Clique pour comparer les verdicts à la vérité.</p>`; bindReveal(); return; }
  const z2 = (p) => a[p] && a[p].within_2sigma != null ? f(100 * a[p].within_2sigma, 0) + " %" : "–";
  el.innerHTML = head + `<div class="conf">
    <div><b style="color:var(--pass)">${c.defective_rejected - c.rejected_wrong_cause}/${nDef}</b><small>défauts rejetés pour la bonne cause</small></div>
    <div><b style="color:${c.defective_missed ? "var(--fail)" : "var(--pass)"}">${c.defective_missed}</b><small>défauts laissés passer</small></div>
    <div><b style="color:${c.good_rejected ? "var(--fail)" : "var(--pass)"}">${c.good_rejected}</b><small>bons modules rejetés</small></div>
    <div><b style="color:${c.retest ? "var(--retest)" : "var(--pass)"}">${c.retest}</b><small>mesures jugées non fiables (à reprendre)${c.retest_defective ? ", dont " + c.retest_defective + " défectueux" : ""}</small></div></div>
    ${c.injected_but_in_spec ? `<p class="dim" style="font-size:12px;margin:8px 0 0">${c.injected_but_in_spec} défaut(s) injecté(s) trop faiblement pour sortir le vrai module de ses tolérances : la station n'avait pas à les rejeter, ils ne comptent ni comme trouvés ni comme manqués.</p>` : ""}
    <h3>Précision contre la vérité (modules mesurés)</h3>
    <table><tr><th>Paramètre</th><th class="n">Erreur moyenne</th><th class="n">Erreur RMS</th><th class="n">Pire cas</th><th class="n">|erreur| ≤ 2σ annoncé</th></tr>
    ${["fx", "fy", "cx", "cy", "k1", "k2"].map((p) => a[p] ? `<tr><td>${p}</td><td class="n">${fs(a[p].mean, p[0] === "k" ? 5 : 3)}</td><td class="n">${f(a[p].rms, p[0] === "k" ? 5 : 3)}</td><td class="n">${f(a[p].max_abs, p[0] === "k" ? 5 : 3)}</td><td class="n">${z2(p)}</td></tr>` : "").join("")}
    </table><p class="dim" style="font-size:12px;margin:8px 0 0">Dernière colonne : si les incertitudes annoncées sont honnêtes, environ 95 % des erreurs réelles tombent sous 2σ. Un logiciel trop sûr de lui est plus dangereux qu'un logiciel imprécis.</p>`;
  bindReveal();
}
function bindReveal() { const b = $("#rv"); if (b) b.onclick = () => { S.reveal = !S.reveal; truthCard(); benchCard(); grid(); unit(); }; }

function benchCard() {
  const g = L.golden, be = V && V.bench_events, sh = L.shift;
  let h = `<h2>Santé du banc</h2>`;
  h += sh ? `<p class="muted" style="margin:6px 0">Prise de poste passée à <b class="mono">${esc((sh.timestamp || "").slice(11, 16))} UTC</b>${sh.operator ? " par " + esc(sh.operator) : ""} : environnement, intégrité du code (<span class="mono">${esc((sh.code_sha256 || "").slice(0, 12))}</span>), limites, autotest de la détection, étalon. ${sh.dev ? '<span class="pill marg">code modifié, accepté en mode dev</span>' : sh.code_verified ? '<span class="pill ok">code identique au commit</span>' : '<span class="pill marg">code non vérifiable (pas de git)</span>'}</p>`
    : `<p class="muted" style="margin:6px 0"><span class="pill marg">lot passé sans prise de poste (mode développement)</span></p>`;
  if (g) {
    h += `<p class="muted" style="margin:6px 0">Module étalon <span class="mono">${esc(g.serial || "")}</span> mesuré en début de poste. S'il sort de ses limites de contrôle, c'est le banc qui a dérivé : la ligne s'arrête avant de juger un seul module.</p>
    <table><tr><th>Paramètre</th><th class="n">Écart à la référence</th><th class="n">Limite</th><th></th></tr>
    ${(g.deltas || []).map((d) => `<tr class="${d.ok ? "" : "ko"}"><td>${d.param}</td><td class="n">${fs(d.delta, d.param === "k1" ? 5 : 3)}</td><td class="n">± ${d.limit}</td><td>${d.ok ? '<span class="pill ok">OK</span>' : '<span class="pill ko">hors limite</span>'}</td></tr>`).join("")}
    </table><p style="margin:8px 0 0">${g.ok ? '<span class="pill ok">Banc validé</span>' : '<span class="pill ko">Banc verrouillé : ' + esc(g.reason) + "</span>"}</p>`;
  }
  if (be && S.reveal) {
    const gr = V.confusion.good_rejected;
    h += `<h3>Incidents du banc (vérité du simulateur)</h3><p class="muted" style="margin:0">${be.occurred} incidents réels (reflets, robot pas encore immobile) :
    <b class="mono">${be.frames_refused}</b> images refusées et reprises, <b class="mono">${be.tolerated}</b> passées inaperçues (flou ou reflet trop faibles pour franchir les seuils).
    ${be.refused_without_event ? `<b class="mono">${be.refused_without_event}</b> image(s) refusée(s) sans incident du banc (mire mal lue, souvent sur un module flou). ` : ""}
    ${gr ? `<b style="color:var(--fail)">${gr} bon(s) module(s) rejeté(s).</b>` : "Aucun bon module rejeté."}</p>`;
  } else if (be) {
    h += `<h3>Incidents du banc</h3><p class="muted" style="margin:0">${L.summary ? L.summary.frames_retaken : 0} images refusées puis reprises automatiquement (reflet, bougé). Détail réel visible après révélation.</p>`;
  }
  $("#benchcard").innerHTML = h;
}

// ------------------------------------------------------------------------------------------ fleet
function grid() {
  const fl = [["all", "Tous"], ["FAIL", "Rejetés"], ["RETEST", "À reprendre"], ["marg", "Marginaux"]];
  $("#filters").innerHTML = fl.map(([k, l]) => `<button data-f="${k}" class="${S.filter === k ? "on" : ""}">${l}</button>`).join("");
  document.querySelectorAll("#filters button").forEach((b) => (b.onclick = () => { S.filter = b.dataset.f; grid(); }));
  $("#grid").innerHTML = U.map((u, i) => {
    const show = S.filter === "all" || u.verdict === S.filter || (S.filter === "marg" && marginal(u));
    const t = S.reveal && u.truth && u.truth.defects.length ? `<span class="t">✱</span>` : "";
    return `<div class="tile ${u.verdict} ${show ? "" : "dim"} ${S.sel === i ? "sel" : ""}" data-i="${i}" title="${esc(u.serial)} ${VERD[u.verdict]}${u.failures.length ? " : " + u.failures.map((c) => LABEL[c] || c).join(", ") : ""}">${u.serial.split("-").pop().replace(/^0+/, "")}${marginal(u) ? '<span class="m"></span>' : ""}${t}</div>`;
  }).join("");
  document.querySelectorAll(".tile").forEach((t) => (t.onclick = () => { S.sel = +t.dataset.i; grid(); unit(); }));
  const cnt = {};
  U.forEach((u) => u.failures.forEach((c) => (cnt[c] = (cnt[c] || 0) + 1)));
  const mx = Math.max(1, ...Object.values(cnt));
  $("#failbars").innerHTML = Object.keys(cnt).length ? `<h3>Causes de rejet</h3>` + Object.entries(cnt).sort((a, b) => b[1] - a[1]).map(([c, n]) => `<div class="bar"><span>${LABEL[c] || c}</span><i style="width:${(100 * n) / mx}%"></i><span class="mono">${n}</span></div>`).join("") : "";
}

// ------------------------------------------------------------------------------------------ unit
function overlay(u) {
  let s = "";
  if (S.cov && u.grid) {
    const r = u.grid.length, c = u.grid[0].length, w = nom.width / c, h = nom.height / r;
    u.grid.forEach((row, y) => row.forEach((v, x) => { s += `<rect x="${x * w}" y="${y * h}" width="${w}" height="${h}" fill="${v ? "rgba(53,201,138,.10)" : "rgba(255,90,95,.28)"}" stroke="rgba(255,255,255,.12)"/>`; }));
  }
  if (S.dfield && u.dfield) {
    u.dfield.forEach(([x, y, dx, dy]) => { s += `<line x1="${x - dx}" y1="${y - dy}" x2="${x}" y2="${y}" stroke="#5cc8ff" stroke-width="2.2" marker-end="url(#ah)"/>`; });
  }
  if (S.res && u.hero) {
    const k = 300;
    u.hero.forEach(([x, y, dx, dy]) => {
      const m = Math.hypot(dx, dy), col = m > 0.25 ? "#ff5a5f" : m > 0.12 ? "#f2b33d" : "#35c98a";
      s += `<circle cx="${x}" cy="${y}" r="3" fill="none" stroke="${col}" stroke-width="1.6"/><line x1="${x}" y1="${y}" x2="${x + dx * k}" y2="${y + dy * k}" stroke="${col}" stroke-width="2"/>`;
    });
  }
  return `<svg viewBox="0 0 ${nom.width} ${nom.height}" preserveAspectRatio="none"><defs><marker id="ah" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="#5cc8ff"/></marker></defs>${s}</svg>`;
}

// Image path of a module: relative to the lot folder, or already an inline data URI (single-file export).
function upath(u, p) { return p.startsWith("units/") || p.startsWith("data:") ? p : "units/" + u.serial + "/" + p; }

function unit() {
  const el = $("#unit");
  if (S.sel == null) { el.innerHTML = `<h2>Module</h2><p class="muted">Choisis un module dans le lot.</p>`; return; }
  const u = U[S.sel];
  const cause = u.failures.length ? u.failures.map((c) => LABEL[c] || c).join(" · ")
    : u.verdict === "RETEST" ? "Mesure non valide : " + u.checks.filter((c) => !c.ok).map((c) => LABEL[c.code] || c.code).join(", ")
    : "Tous les critères respectés" + (marginal(u) ? " (au moins un paramètre près d'une limite)" : "");
  let truth = "";
  if (S.reveal && u.truth) {
    const t = u.truth, good = ["REJET JUSTE", "BON ACCEPTÉ", "DANS LA TOLÉRANCE, ACCEPTÉ"].includes(t.outcome);
    truth = `<div class="truthbox"><b>Vérité :</b> ${t.defects.length ? t.defects.map((d) => `${esc(d.label)} <span class="dim">(${esc(d.detail)})</span>`).join(", ") : "module sain"}
      &nbsp; <span class="pill ${good ? "ok" : t.outcome === "RETEST" ? "marg" : "ko"}">${esc(t.outcome.toLowerCase())}</span>
      ${t.bench.length ? `<div class="dim" style="margin-top:4px">Incidents du banc sur ce module : ${t.bench.map((e) => `${esc(e.pose)} ${esc(e.events.join(", "))} → ${e.refused ? "image refusée (" + e.reasons.map((r) => LABEL[r] || r).join(", ") + ")" : "toléré"}`).join(" ; ")}</div>` : ""}</div>`;
  }
  const params = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"];
  const ptab = u.intr ? `<table><tr><th>Paramètre</th><th class="n">Mesuré</th><th class="n">± σ</th>${S.reveal && u.truth ? '<th class="n">Écart à la vérité</th><th class="n">écart/σ</th>' : ""}</tr>
    ${params.map((p) => { const d = p[0] === "f" || p[0] === "c" ? 3 : 5, e = u.truth && u.truth.err[p], sg = u.sigma[p];
      return `<tr><td>${p}</td><td class="n">${f(u.intr[p], d)}</td><td class="n">${f(sg, d)}</td>${S.reveal && u.truth ? `<td class="n">${fs(e, d)}</td><td class="n">${sg ? f(Math.abs(e) / sg, 1) : "–"}</td>` : ""}</tr>`; }).join("")}</table>` : `<p class="muted">Pas de calibration.</p>`;
  const row = (c) => `<tr class="${c.ok ? "" : "ko"} ${c.marginal ? "mg" : ""}"><td>${esc(c.label)}</td><td class="n">${Number.isInteger(c.value) ? c.value : f(c.value, Math.abs(c.value) < 0.1 && c.value !== 0 ? 4 : 2)}${c.unit ? " " + c.unit : ""}</td><td class="n">${esc(c.limit)}</td><td>${c.ok ? (c.marginal ? '<span class="pill marg">marginal</span>' : '<span class="pill ok">OK</span>') : '<span class="pill ko">NOK</span>'}</td></tr>`;
  const checks = `<table><tr><th colspan="4">Validité de la mesure</th></tr>${u.checks.filter((c) => c.group === "validity").map(row).join("")}
    <tr><th colspan="4">Produit</th></tr>${u.checks.filter((c) => c.group === "product").map(row).join("")}</table>`;
  const thumbs = u.views.flatMap((v) => v.attempts.map((a) => ({v, a}))).map(({v, a}) =>
    `<div class="th ${a.ok ? (v.holdout ? "hold" : "") : "ko"}" data-src="${esc(upath(u, a.file))}" data-cap="${esc(v.label)} · ${a.ok ? (v.holdout ? "validation" : "retenue") : "refusée : " + a.reasons.map((r) => LABEL[r] || r).join(", ")} · ${a.corners} coins"><img loading="lazy" src="${esc(upath(u, a.file))}" alt=""><span>${a.ok ? (v.holdout ? "valid." : esc(v.label)) : a.reasons.map((r) => LABEL[r] || r).join(", ")}</span></div>`).join("");
  const fl = u.flat, sx = 640 / nom.width;
  const flat = `<div class="imgbox"><img src="${esc(u.flat_img)}" alt="champ plat normalisé"><svg viewBox="0 0 ${nom.width} ${nom.height}">${(fl.blemishes || []).map(([x, y, a]) => `<circle cx="${x}" cy="${y}" r="${Math.max(16, Math.sqrt(a) * 2.2)}" fill="none" stroke="#ff5a5f" stroke-width="3"/>`).join("")}${(fl.hot_pixel_list || []).map(([x, y]) => `<rect x="${x - 5}" y="${y - 5}" width="10" height="10" fill="none" stroke="#f2b33d" stroke-width="2"/>`).join("")}</svg></div>
    <p class="dim" style="font-size:12px;margin:6px 0 0">Champ plat divisé par son propre ombrage, contraste ×8. Éclairement des coins ${f(fl.relative_illumination, 2)}, ${fl.blemishes.length} tache(s), ${fl.hot_pixels} pixel(s) chaud(s).</p>`;
  el.innerHTML = `<div class="unithead"><div><div class="sn">${esc(u.serial)} <span class="pill ${u.verdict}">${VERD[u.verdict]}</span></div><div class="cause">${esc(cause)}</div><button class="btn play" id="play">▶ Rejouer le passage en station</button></div>
    <div class="muted" style="text-align:right;font-size:12px">cycle <b class="mono" style="color:var(--text)">${f(u.cycle, 1)} s</b> dont calcul ${f(u.compute, 1)} s<br>certificat <span class="mono">${esc((u.cert_sha || "").slice(0, 12))}</span></div></div>
    ${truth}
    <div class="cols"><div>
      ${u.hero_img ? `<div class="imgbox"><img src="${esc(u.hero_img)}" alt="vue de la mire">${overlay(u)}</div>
      <div class="toggles"><button class="btn ${S.res ? "on" : ""}" data-t="res">Résidus ×300</button><button class="btn ${S.dfield ? "on" : ""}" data-t="dfield">Distorsion mesurée</button><button class="btn ${S.cov ? "on" : ""}" data-t="cov">Couverture</button>
      <span class="dim" style="font-size:12px;align-self:center">vue « coin haut gauche » : chaque trait relie un coin détecté à sa position prédite par le modèle</span></div>` : ""}
      <h3>Toutes les prises (${u.views.reduce((n, v) => n + v.attempts.length, 0)})</h3><div class="strip">${thumbs}</div>
      <h3>Champ plat</h3>${flat}
    </div><div>
      <h3>Critères</h3>${checks}
      <h3>Modèle mesuré</h3>${ptab}
      <p class="dim" style="font-size:12px">Netteté : largeur de bord ${f(u.sharp.edge_width_px, 2)} px, FTM50 ≈ ${f(u.sharp.mtf50_cpp, 3)} cycle/px. Reprojection ${f(u.rms, 3)} px, validation ${f(u.holdout, 3)} px.${u.dropped.length ? " Vues écartées par le solveur : " + u.dropped.join(", ") : ""}</p>
      <h3>Journal</h3><div class="events">${u.events.map((e) => `<div class="${e.level}"><span class="t">${f(e.t, 1)} s</span><span>${esc(e.step)}</span><span>${esc(e.msg)}</span></div>`).join("")}</div>
      <h3>Fichiers</h3><div class="mono" style="font-size:12px">${Object.values(u.files).map((p) => `<a style="color:var(--acc)" href="${esc("units/" + u.serial + "/" + p)}">${esc(p)}</a>`).join(" · ")}</div>
    </div></div>`;
  el.querySelectorAll(".toggles .btn").forEach((b) => (b.onclick = () => { S[b.dataset.t] = !S[b.dataset.t]; unit(); }));
  el.querySelectorAll(".th").forEach((t) => (t.onclick = () => zoom(t.dataset.src, t.dataset.cap)));
  $("#play").onclick = () => play(u);
}

// ------------------------------------------------------------------------------------------ replay
// Replays one module's pass through the station from its own records: same images, same decisions, same order.
function play(u) {
  const src = (p) => upath(u, p);
  const shots = u.views.flatMap((v) => v.attempts.map((a) => ({v, a})));
  const steps = ["Identification", "Champ plat", `Prises de vue (${shots.length})`, "Calibration", "Critères", "Verdict"];
  const box = document.createElement("div");
  box.className = "rp";
  box.innerHTML = `<div class="rp-box"><div class="rp-head"><span class="mono">EOL-CAM-01 · ${esc(u.serial)}</span>
    <span class="mono rp-clock">t = 0.0 s</span><button class="btn" id="rpx">Fermer ✕</button></div>
    <div class="rp-body"><div class="rp-screen"><img alt=""><svg viewBox="0 0 ${nom.width} ${nom.height}" preserveAspectRatio="none"></svg>
      <div class="rp-tag"></div><div class="rp-stamp"></div></div>
      <div class="rp-side"><ol class="rp-steps">${steps.map((s) => `<li>${s}</li>`).join("")}</ol><div class="rp-log"></div></div></div>
    <div class="rp-bar"><i></i></div></div>`;
  document.body.appendChild(box);
  const img = box.querySelector(".rp-screen img"), svg = box.querySelector("svg"), tag = box.querySelector(".rp-tag"),
    stamp = box.querySelector(".rp-stamp"), log = box.querySelector(".rp-log"), bar = box.querySelector(".rp-bar i"),
    clock = box.querySelector(".rp-clock"), lis = box.querySelectorAll(".rp-steps li");
  const timers = [];
  const close = () => { timers.forEach(clearTimeout); box.remove(); document.removeEventListener("keydown", key); };
  const key = (e) => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", key);
  box.querySelector("#rpx").onclick = close;
  const step = (k) => lis.forEach((li, i) => (li.className = i < k ? "done" : i === k ? "now" : ""));
  const say = (cls, html) => { const d = document.createElement("div"); d.className = cls; d.innerHTML = html; log.prepend(d); };
  const show = (p, t, cls) => { img.src = p; svg.innerHTML = ""; tag.className = "rp-tag " + (cls || ""); tag.innerHTML = t; };
  const ev = (k) => (u.events.find((e) => e.step === k) || {}).t;
  const frames = [];
  const at = (dur, t, fn) => frames.push({dur, t, fn});
  at(700, 0, () => { step(0); img.removeAttribute("src"); svg.innerHTML = ""; tag.className = "rp-tag"; tag.innerHTML = `Lecture du numéro de série : <b>${esc(u.serial)}</b>`; say("", "Module identifié, résolution conforme"); });
  const fl = u.flat;
  at(600, ev("flat"), () => { step(1); show(u.flat_img, "Panneau diffus : recherche de taches, pixels chauds, vignettage"); });
  at(1100, ev("flat"), () => {
    svg.innerHTML = (fl.blemishes || []).map(([x, y, a]) => `<circle class="pop" cx="${x}" cy="${y}" r="${Math.max(30, Math.sqrt(a) * 2.6)}" fill="rgba(255,90,95,.12)" stroke="#ff5a5f" stroke-width="9"/>`).join("") +
      (fl.hot_pixel_list || []).map(([x, y]) => `<rect class="pop" x="${x - 8}" y="${y - 8}" width="16" height="16" fill="none" stroke="#f2b33d" stroke-width="6"/>`).join("");
    const bad = u.checks.some((c) => ["BLEMISH", "HOT_PIXELS", "SHADING"].includes(c.code) && !c.ok);
    tag.innerHTML = `${fl.blemishes.length} tache(s) · ${fl.hot_pixels} pixel(s) chaud(s) · coins éclairés à ${f(fl.relative_illumination * 100, 0)} %`;
    say(bad ? "ko" : "ok", `Champ plat : ${fl.blemishes.length} tache(s), ${fl.hot_pixels} pixel(s) chaud(s)`);
  });
  shots.forEach(({v, a}, i) => at(a.ok ? 230 : 650, null, () => {
    step(2);
    const why = a.reasons.map((r) => LABEL[r] || r).join(", ");
    show(src(a.file), a.ok ? `${esc(v.label)} · ${a.corners} coins · ${v.holdout ? "réservée à la validation" : "retenue"}` : `${esc(v.label)} · <b>refusée</b> : ${esc(why)} → nouvelle prise`, a.ok ? (v.holdout ? "hold" : "ok") : "ko");
    if (!a.ok) say("ko", `${esc(v.label)} refusée (${esc(why)})`);
    lis[2].textContent = `Prises de vue (${i + 1}/${shots.length})`;
  }));
  at(1600, ev("calibrate"), () => {
    step(3);
    if (u.hero_img) {
      show(u.hero_img, `Zhang + Levenberg-Marquardt · reprojection <b>${f(u.rms, 3)} px</b> · validation sur vues jamais vues <b>${f(u.holdout, 3)} px</b>`);
      svg.innerHTML = (u.hero || []).map(([x, y, dx, dy]) => { const m = Math.hypot(dx, dy), c = m > 0.25 ? "#ff5a5f" : m > 0.12 ? "#f2b33d" : "#35c98a";
        return `<circle class="pop" cx="${x}" cy="${y}" r="4" fill="none" stroke="${c}" stroke-width="2"/><line class="pop" x1="${x}" y1="${y}" x2="${x + dx * 300}" y2="${y + dy * 300}" stroke="${c}" stroke-width="2.5"/>`; }).join("");
    } else { tag.innerHTML = "Calibration impossible : trop peu de vues exploitables"; }
    say(u.intr ? "ok" : "ko", u.intr ? `fx ${f(u.intr.fx, 2)} ± ${f(u.sigma.fx, 2)} px · cx ${f(u.intr.cx, 1)} · cy ${f(u.intr.cy, 1)} · k1 ${f(u.intr.k1, 4)}` : "Pas de calibration");
  });
  u.checks.forEach((c) => at(c.ok ? 110 : 500, null, () => {
    step(4);
    const v = Number.isInteger(c.value) ? c.value : f(c.value, Math.abs(c.value) < 0.1 && c.value !== 0 ? 4 : 2);
    say(c.ok ? (c.marginal ? "mg" : "ok") : "ko", `${c.ok ? "✓" : "✗"} ${esc(c.label)} <span class="mono">${v}${c.unit ? " " + c.unit : ""}</span> <span class="dim">${esc(c.limit)}</span>`);
  }));
  at(4000, u.cycle, () => {
    step(5);
    stamp.className = "rp-stamp on " + u.verdict;
    stamp.innerHTML = `${VERD[u.verdict]}<small>${u.failures.length ? esc(u.failures.map((c) => LABEL[c] || c).join(" · ")) : u.verdict === "RETEST" ? "mesure non fiable : on ne jette pas une pièce sur une mesure douteuse" : "calibration écrite dans le module, relue, identique"}</small>`;
    say(u.verdict === "PASS" ? "ok" : "ko", u.verdict === "PASS" ? "Calibration écrite dans le module, relue et comparée, certificat signé par son empreinte" : "Calibration effacée du module : il ne repart pas avec une valeur fausse");
    lis.forEach((li) => (li.className = "done"));
  });
  const total = frames.reduce((n, fr) => n + fr.dur, 0);
  let t0 = 0, lastT = 0;
  frames.forEach((fr) => {
    const start = t0;
    timers.push(setTimeout(() => {
      fr.fn();
      if (fr.t != null) lastT = fr.t;
      else lastT = Math.min(u.cycle, lastT + u.cycle * fr.dur / total);
      clock.textContent = `t = ${f(lastT, 1)} s (station)`;
      bar.style.width = `${(100 * (start + fr.dur)) / total}%`;
    }, start));
    t0 += fr.dur;
  });
}

function zoom(src, cap) {
  const z = document.createElement("div");
  z.className = "zoom";
  z.innerHTML = `<img src="${esc(src)}" alt=""><div>${esc(cap)}</div>`;
  z.onclick = () => z.remove();
  document.body.appendChild(z);
}

// ------------------------------------------------------------------------------------------ charts
function hist(vals, lo, hi, opt) {
  const W = 360, H = 150, P = {l: 8, r: 8, t: 10, b: 22};
  const all = vals.concat([lo, hi].filter((x) => x != null));
  let a = Math.min(...all), b = Math.max(...all);
  const pad = (b - a) * 0.08 || 1; a -= pad; b += pad;
  const n = 28, bw = (b - a) / n, bins = new Array(n).fill(0), cls = new Array(n).fill(0);
  vals.forEach((v, i) => { const k = Math.min(n - 1, Math.max(0, Math.floor((v - a) / bw))); bins[k]++; if (opt.fail && opt.fail[i]) cls[k]++; });
  const mx = Math.max(1, ...bins), X = (v) => P.l + ((v - a) / (b - a)) * (W - P.l - P.r), Y = (c) => H - P.b - (c / mx) * (H - P.t - P.b);
  let s = "";
  bins.forEach((c, k) => { if (!c) return; const x = X(a + k * bw) + 1, w = Math.max(1, X(a + (k + 1) * bw) - X(a + k * bw) - 2);
    s += `<rect x="${x}" y="${Y(c)}" width="${w}" height="${H - P.b - Y(c)}" fill="#5d6875"/>`;
    if (cls[k]) s += `<rect x="${x}" y="${Y(cls[k])}" width="${w}" height="${H - P.b - Y(cls[k])}" fill="#ff5a5f"/>`; });
  [lo, hi].forEach((v) => { if (v != null) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${P.t}" y2="${H - P.b}" stroke="#f2b33d" stroke-dasharray="4 3" stroke-width="1.5"/>`; });
  if (opt.nominal != null) s += `<line x1="${X(opt.nominal)}" x2="${X(opt.nominal)}" y1="${P.t}" y2="${H - P.b}" stroke="#8b97a4" stroke-width="1"/>`;
  s += `<line x1="${P.l}" x2="${W - P.r}" y1="${H - P.b}" y2="${H - P.b}" stroke="#2e3843"/>`;
  s += `<text x="${P.l}" y="${H - 6}" fill="#8b97a4" font-size="10">${f(a, opt.d)}</text><text x="${W - P.r}" y="${H - 6}" fill="#8b97a4" font-size="10" text-anchor="end">${f(b, opt.d)}</text>`;
  return `<div class="chart"><div class="ct"><span>${opt.title}</span><span class="mono">${opt.extra || ""}</span></div><svg viewBox="0 0 ${W} ${H}">${s}</svg></div>`;
}

function scatterPP() {
  const W = 360, H = 220, r = lim.principal_point_tol_px, span = r * 2.6;
  const X = (v) => W / 2 + ((v - nom.cx) / span) * (W / 2 - 10), Y = (v) => H / 2 + ((v - nom.cy) / span) * (W / 2 - 10);
  let s = `<circle cx="${W / 2}" cy="${H / 2}" r="${(r / span) * (W / 2 - 10)}" fill="rgba(53,201,138,.06)" stroke="#f2b33d" stroke-dasharray="4 3"/>`;
  s += `<line x1="${W / 2}" x2="${W / 2}" y1="0" y2="${H}" stroke="#2e3843"/><line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" stroke="#2e3843"/>`;
  U.forEach((u, i) => { if (!u.intr) return; const bad = u.failures.includes("PP_OFFSET");
    s += `<circle cx="${X(u.intr.cx)}" cy="${Y(u.intr.cy)}" r="${bad ? 4.5 : 3.2}" fill="${bad ? "#ff5a5f" : u.verdict === "PASS" ? "#35c98a" : "#8b97a4"}" opacity=".9" style="cursor:pointer" data-i="${i}"><title>${esc(u.serial)}</title></circle>`; });
  return `<div class="chart"><div class="ct"><span>Centre optique (cx, cy)</span><span class="mono">tolérance ${r} px</span></div><svg viewBox="0 0 ${W} ${H}" id="ppsvg">${s}</svg></div>`;
}

// Individuals chart (I-MR): fx in production order. Control limits from the conforming modules,
// sigma estimated from the average moving range (MR/1.128), the standard estimator for one value per part.
function controlChart() {
  const pts = U.map((u, i) => ({i, u, v: u.intr ? u.intr.fx : null})).filter((p) => p.v != null);
  const ok = pts.filter((p) => p.u.verdict === "PASS").map((p) => p.v);
  if (ok.length < 8) return "";
  const mean = ok.reduce((a, b) => a + b, 0) / ok.length;
  const mr = ok.slice(1).map((v, k) => Math.abs(v - ok[k])), sig = mr.reduce((a, b) => a + b, 0) / mr.length / 1.128;
  const ucl = mean + 3 * sig, lcl = mean - 3 * sig, lsl = nom.fx * (1 - lim.focal_rel_tol), usl = nom.fx * (1 + lim.focal_rel_tol);
  const W = 1100, H = 210, P = {l: 52, r: 120, t: 12, b: 24};
  const vals = pts.map((p) => p.v).concat([lsl, usl]);
  const a = Math.min(...vals) - 1, b = Math.max(...vals) + 1;
  const X = (i) => P.l + (i / Math.max(1, U.length - 1)) * (W - P.l - P.r), Y = (v) => P.t + (1 - (v - a) / (b - a)) * (H - P.t - P.b);
  const hl = (v, col, dash, lab) => `<line x1="${P.l}" x2="${W - P.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${col}" ${dash ? `stroke-dasharray="${dash}"` : ""} stroke-width="1.3"/><text x="${W - P.r + 6}" y="${Y(v) + 4}" fill="${col}" font-size="11">${lab} ${f(v, 1)}</text>`;
  let s = `<rect x="${P.l}" y="${Y(ucl)}" width="${W - P.l - P.r}" height="${Y(lcl) - Y(ucl)}" fill="rgba(53,201,138,.06)"/>`;
  s += hl(usl, "#f2b33d", "5 4", "tolérance") + hl(lsl, "#f2b33d", "5 4", "tolérance") + hl(ucl, "#5cc8ff", "2 3", "LSC") + hl(lcl, "#5cc8ff", "2 3", "LIC") + hl(mean, "#8b97a4", "", "moyenne");
  s += `<polyline fill="none" stroke="#3a4652" stroke-width="1.2" points="${pts.map((p) => `${X(p.i)},${Y(p.v)}`).join(" ")}"/>`;
  let ooc = 0;
  pts.forEach((p) => { const bad = p.u.verdict === "FAIL", out = !bad && (p.v > ucl || p.v < lcl); if (out) ooc++;
    s += `<circle cx="${X(p.i)}" cy="${Y(p.v)}" r="${bad ? 4.5 : 3.4}" fill="${bad ? "#ff5a5f" : out ? "#b08cff" : "#35c98a"}" data-i="${p.i}" style="cursor:pointer"><title>${esc(p.u.serial)} fx ${f(p.v, 2)}</title></circle>`; });
  s += `<text x="${P.l}" y="${H - 6}" fill="#8b97a4" font-size="11">${esc(U[0].serial)}</text><text x="${W - P.r}" y="${H - 6}" fill="#8b97a4" font-size="11" text-anchor="end">${esc(U[U.length - 1].serial)} · ordre de production →</text>`;
  return `<div class="chart wide"><div class="ct"><span>Carte de contrôle de la focale fx (valeurs individuelles, ordre de production)</span><span class="mono">σ procédé ${f(sig, 2)} px · ${ooc} point(s) conforme(s) hors limites de contrôle</span></div><svg viewBox="0 0 ${W} ${H}" id="spcsvg">${s}</svg>
    <div class="dim" style="font-size:11.5px;margin-top:4px">Limites de contrôle = moyenne ± 3σ du procédé (étendue mobile / 1,128, modules conformes). Elles disent ce que le procédé fait d'habitude ; les tolérances, ce que le client accepte. Un point violet est conforme mais inhabituel : le procédé a bougé avant de produire des rebuts.</div></div>`;
}

function stats() {
  const m = U.filter((u) => u.intr);
  const fail = (code) => m.map((u) => u.failures.includes(code));
  const sm = L.summary || {}, cpk = sm.cpk || {};
  const cp = (p) => (cpk[p] && cpk[p].cpk != null ? "Cpk " + f(cpk[p].cpk, 2) : "");
  $("#stats").innerHTML = `<div class="cardhead"><h2>Statistiques du lot</h2><span class="muted" style="font-size:12px">rouge : modules rejetés pour ce critère · tirets : limites · Cpk indicatif, calculé sur les seuls modules conformes (échantillon tronqué, donc optimiste) · <a style="color:var(--acc)" href="lot.csv" download>lot.csv</a></span></div>
  <div class="charts">
    ${controlChart()}
    ${hist(m.map((u) => u.intr.fx), nom.fx * (1 - lim.focal_rel_tol), nom.fx * (1 + lim.focal_rel_tol), {title: "Focale fx (px)", d: 1, fail: fail("FOCAL"), nominal: nom.fx, extra: cp("fx")})}
    ${scatterPP()}
    ${hist(m.map((u) => u.intr.k1), lim.k1_min, lim.k1_max, {title: "Distorsion k1", d: 3, fail: fail("K1"), nominal: nom.k1, extra: cp("k1")})}
    ${hist(U.map((u) => u.sharp.edge_width_px).filter((x) => x != null), null, lim.edge_width_max_px, {title: "Largeur de bord 10-90 % (px)", d: 2, fail: U.map((u) => u.failures.includes("SHARPNESS"))})}
    ${hist(m.map((u) => Math.hypot(u.intr.p1, u.intr.p2)), null, lim.tangential_max, {title: "Distorsion tangentielle √(p1² + p2²)", d: 4, fail: fail("TANGENTIAL")})}
    ${hist(m.map((u) => u.rms), null, lim.reproj_rms_max_px, {title: "Erreur de reprojection (px)", d: 3, extra: "validation ≤ " + lim.holdout_rms_max_px})}
  </div>`;
  document.querySelectorAll("#ppsvg circle[data-i], #spcsvg circle[data-i]").forEach((c) => (c.onclick = () => { S.sel = +c.dataset.i; grid(); unit(); $("#unit").scrollIntoView({behavior: "smooth"}); }));
}

function repeat() {
  const R = D.repeatability;
  if (!R) { $("#repeat").style.display = "none"; return; }
  const rows = Object.entries(R.params).map(([p, s]) => `<tr><td>${p}</td><td class="n">${f(s.std, p[0] === "k" ? 5 : 3)}</td><td class="n">${fs(s.bias, p[0] === "k" ? 5 : 3)}</td><td class="n">${f(s.tolerance, p[0] === "k" ? 3 : 1)}</td>
    <td class="n" style="color:${s.cg >= 1.33 ? "var(--pass)" : "var(--fail)"}">${f(s.cg, 2)}</td><td class="n" style="color:${s.cgk >= 1.33 ? "var(--pass)" : "var(--fail)"}">${f(s.cgk, 2)}</td></tr>`).join("");
  $("#repeat").innerHTML = `<div class="cardhead"><h2>Capabilité du moyen de mesure (étude type 1)</h2><span class="muted" style="font-size:12px">${R.valid_runs || R.runs} passages valides du même module (sur ${R.runs}), nouveau bruit et nouveau positionnement à chaque fois</span></div>
  <table><tr><th>Paramètre</th><th class="n">Écart-type</th><th class="n">Biais / vérité</th><th class="n">Tolérance</th><th class="n">Cg</th><th class="n">Cgk</th></tr>${rows}</table>
  <p class="dim" style="font-size:12px;margin:8px 0 0">Cg = 0,2·T / 6s et Cgk = (0,1·T − |biais|) / 3s (VDA 5) ; exigence usuelle ≥ 1,33 sur au moins 25 passages. Ici le biais est mesuré contre la vérité du simulateur ; sur un vrai banc, contre la valeur de référence de l'étalon. Un banc qui ne passe pas ce test ne peut pas juger des pièces, quelle que soit la qualité de son code.</p>`;
}

function real() {
  const R = [
    ["Flou de bougé, robot pas immobile", "Coins étalés, calibration bruitée sans alerte", "Contrôle d'anisotropie des bords et comparaison à la netteté médiane du module : image refusée et reprise. Démontré ici."],
    ["Reflet de l'éclairage sur la mire", "Coins saturés, détection faussée", "Pixels saturés comptés dans l'enveloppe de la mire : image refusée et reprise. Sur le vrai banc : mire mate, éclairage diffus et croisé."],
    ["Défaut de mise au point", "Module conforme en géométrie, flou sur le terrain", "Netteté mesurée sur les bords de la mire elle-même (fonction d'étalement de bord) : critère produit séparé de la géométrie."],
    ["Poussière sur le capteur ou le filtre", "Tache fixe dans l'image, fausses détections en vol", "Champ plat (panneau diffus) normalisé par son propre ombrage : taches et pixels chauds comptés avant toute calibration."],
    ["Plan de poses trop pauvre (de face)", "Reprojection excellente, focale fausse", "Critères de validité : couverture de l'image, incertitude des paramètres, vues de validation jamais vues par le solveur. Mesure refusée plutôt que fausse."],
    ["Dérive du banc (mire abîmée, support desserré)", "Tous les modules biaisés de la même façon", "Module étalon en début de poste, limites de contrôle : ligne verrouillée avant le premier module (commande golden --stretch)."],
    ["Mauvais fichier dans le mauvais drone", "Navigation visuelle faussée, introuvable ensuite", "Numéro de série lu sur le module, calibration écrite puis relue et comparée (sha256), certificat portant l'empreinte (sha256) des limites et des fichiers."],
    ["Mire mal imprimée (échelle non uniforme)", "Biais sur fx/fy", "Mire certifiée, contrôle au pied à coulisse documenté, détectable par l'étalon."],
    ["Dilatation thermique de l'objectif", "Focale et mise au point qui bougent en vol", "À traiter : calibration à température stabilisée, contrôle sur échantillon à deux températures. Non simulé ici."],
    ["Obturateur déroulant (rolling shutter)", "Géométrie fausse en mouvement", "Capteur global shutter retenu pour la navigation ; si rolling shutter, prises uniquement à l'arrêt (déjà imposé par la séquence)."],
    ["Calage caméra-IMU (position et décalage temporel)", "Navigation sans GPS qui dérive", "Étape suivante : mouvement d'excitation devant la mire et outil Kalibr (format camchain déjà produit par la station)."]];
  $("#real").innerHTML = `<div class="cardhead"><h2>Du simulé au réel</h2><span class="muted" style="font-size:12px">ce qui casse sur une vraie ligne, et la parade</span></div>
  <table class="realtab"><tr><th>Problème</th><th>Effet</th><th>Parade dans la station</th></tr>${R.map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("")}</table>`;
}

function replay() {
  $("#replay").innerHTML = `<div class="cardhead"><h2>Rejouer et piéger la station</h2></div>
  <div class="cmd">pip install -r requirements.txt
python -m cameraeol                                   # le parcours, avec ce qui est déjà fait
python -m cameraeol demarrer                          # prise de poste : sans elle, la station refuse de tester
python -m cameraeol code                              # carte du code, ordre de lecture
python -m cameraeol pieges                            # écrit mes_pieges.toml : tu caches tes défauts
python -m cameraeol lot --blind mes_pieges.toml --out runs/AVEUGLE
python tests/run_tests.py                             # les tests (pytest marche aussi)
python tools/sabotage.py                              # chaque erreur plantée doit faire échouer un test
python -m cameraeol golden --stretch 1.008 1.0        # mire déformée : le banc doit se bloquer
python -m cameraeol.realcam target                    # une vraie webcam, mire affichée à l'écran</div>
  <p class="dim" style="font-size:12px;margin:8px 0 0">Le code de la station (station.py, calibrate.py, qc.py) n'importe jamais le simulateur : un test d'architecture le vérifie. Seuls les pilotes de hal.py changent pour du vrai matériel ; la commande live les utilise avec une caméra USB et une mire présentée à la main.</p>`;
}

function code() {
  const C = D.code;
  if (!C) { $("#code").style.display = "none"; return; }
  const total = C.groups.reduce((n, g) => n + g.files.reduce((m, f) => m + f.lines, 0), 0);
  $("#code").innerHTML = `<div class="cardhead"><h2>Le code</h2><span class="muted" style="font-size:12px">${total} lignes · généré depuis le code lui-même</span></div>
  ${C.groups.map((g) => `<h3>${esc(g.group)}</h3><table>${g.files.map((f) => `<tr><td class="mono" style="white-space:nowrap">${esc(f.file)}</td><td class="n">${f.lines}</td><td>${esc(f.role)}</td></tr>`).join("")}</table>`).join("")}
  <p style="margin:10px 0 0">${C.violations.length ? '<span class="pill ko">frontière violée : ' + esc(C.violations.join("; ")) + "</span>" : '<span class="pill ok">aucun fichier de la station n\'importe le simulateur</span>'}</p>
  <p class="dim" style="font-size:12px;margin:6px 0 0">Commencer par <span class="mono">cameraeol/station.py</span>, méthode <span class="mono">run_unit</span> : elle se lit comme la gamme de test. <span class="mono">python -m cameraeol code --detail</span> liste chaque fonction.</p>`;
}

function sabotage() {
  const S2 = D.sabotage;
  if (!S2) { $("#sabotage").innerHTML = `<h2>Sabotage</h2><p class="muted">Pas encore lancé : <span class="mono">python tools/sabotage.py</span></p>`; return; }
  $("#sabotage").innerHTML = `<div class="cardhead"><h2>Les tests servent-ils à quelque chose ?</h2><span class="pill ${S2.caught === S2.total ? "ok" : "ko"}">${S2.caught}/${S2.total} sabotages attrapés</span></div>
  <p class="muted" style="margin:0 0 8px">Chaque ligne est une vraie erreur plantée dans une copie du code de la station. Si aucun test ne la voit, c'est un trou dans les tests.</p>
  <table><tr><th>Erreur plantée</th><th>Fichier</th><th>Attrapée par</th></tr>${S2.results.map((r) => `<tr class="${r.status === "ATTRAPÉ" ? "" : "ko"}"><td>${esc(r.what)}</td><td class="mono">${esc(r.file)}</td><td class="mono" style="font-size:11px">${r.status === "ATTRAPÉ" ? esc(r.caught_by.split("  ")[0]) : esc(r.status)}</td></tr>`).join("")}</table>`;
}

meta(); kpis(); truthCard(); benchCard(); grid(); stats(); repeat(); real(); code(); sabotage(); replay();
const firstFail = U.findIndex((u) => u.verdict === "FAIL");
S.sel = firstFail >= 0 ? firstFail : 0;
grid(); unit();

// ------------------------------------------------------------------------------------------ guided tour
const TOUR = [
  ["#kpis", "Le lot", "Cinquante modules passés dans la station. Trois verdicts séparés exprès : conforme, rejeté (mesure fiable, produit hors tolérance) et à reprendre (la mesure elle-même n'est pas fiable : on ne jette pas une pièce sur une mesure douteuse)."],
  ["#truthcard", "Le test à l'aveugle", "Des défauts ont été cachés dans le lot avant le passage, puis la vérité a été scellée par son empreinte sha256. La station ne la lit jamais. « Révéler la vérité » compare chaque verdict à ce qui avait été caché."],
  ["#benchcard", "Avant de juger des pièces, le banc se juge lui-même", "Prise de poste : environnement, empreinte du code, limites, autotest de la détection, module étalon. Si l'étalon dérive, la ligne s'arrête. En bas, les incidents du banc (reflets, robot pas immobile) et ce que la station en a fait."],
  ["#grid", "Chaque case est un module", "Vert : conforme. Rouge : rejeté. Les filtres isolent les rejetés, les reprises et les valeurs proches d'une limite."],
  ["#unit", "Un module, en entier", "Le premier rejeté est déjà ouvert. Résidus de chaque coin ×300, distorsion mesurée, couverture, toutes les prises (y compris les refusées), champ plat, critères, modèle ± σ, journal horodaté, fichiers livrés. Le bouton bleu « Rejouer le passage en station » rejoue ses vraies images et ses vraies décisions."],
  ["#stats", "Le lot comme population", "Distributions contre les limites : un procédé qui dérive se voit ici avant de produire des rebuts."],
  ["#repeat", "Le moyen de mesure est-il capable ?", "Étude type 1 : le même module mesuré de nombreuses fois. Cg et Cgk contre l'exigence usuelle de 1,33."],
  ["#code", "Le code se lit", "Ordre de lecture, rôle de chaque fichier, frontière station / simulateur vérifiée par un test. « python -m cameraeol code » donne la même carte dans le terminal."],
  ["#sabotage", "Les tests testent-ils quelque chose ?", "Des erreurs plantées une à une dans une copie du code : chacune doit faire échouer un test. Et chacun peut écrire les siennes avec --patch."],
  ["#replay", "Tout se rejoue", "Les commandes pour refaire ce lot, ou passer un lot dont toi seul connais les défauts."],
];
function tour(k) {
  document.querySelectorAll(".tour-spot,.tour-card").forEach((e) => e.remove());
  if (k < 0 || k >= TOUR.length) return;
  const [sel, title, text] = TOUR[k], el = $(sel);
  el.scrollIntoView({behavior: "smooth", block: el.offsetHeight > innerHeight * 0.7 ? "start" : "center"});
  const spot = document.createElement("div"), card = document.createElement("div");
  spot.className = "tour-spot";
  card.className = "tour-card";
  card.innerHTML = `<div class="dim mono" style="font-size:11px">${k + 1} / ${TOUR.length}</div><b>${title}</b><p>${text}</p>
    <div class="tour-nav"><button class="btn" data-k="${k - 1}" ${k ? "" : "disabled"}>←</button><button class="btn" data-k="-9">Quitter</button><button class="btn on" data-k="${k + 1 < TOUR.length ? k + 1 : -9}">${k + 1 < TOUR.length ? "Suivant →" : "Terminer"}</button></div>`;
  document.body.append(spot, card);
  const place = () => { const r = el.getBoundingClientRect(); Object.assign(spot.style, {top: `${r.top + scrollY - 6}px`, left: `${r.left - 6}px`, width: `${r.width + 12}px`, height: `${Math.min(r.height, innerHeight - 40) + 12}px`}); };
  place();
  setTimeout(place, 450);
  card.querySelectorAll("button").forEach((b) => (b.onclick = () => tour(+b.dataset.k)));
}
const tb = document.createElement("button");
tb.className = "btn tour-btn";
tb.textContent = "Visite guidée · 2 min";
tb.onclick = () => tour(0);
document.querySelector(".top").appendChild(tb);
document.addEventListener("keydown", (e) => {
  const c = document.querySelector(".tour-card");
  if (!c) return;
  if (e.key === "Escape") tour(-9);
  if (e.key === "ArrowRight" || e.key === "Enter") c.querySelector(".btn.on").click();
  if (e.key === "ArrowLeft") c.querySelector("[data-k]").click();
});
if (location.hash === "#visite") tour(0);
{ // #module=DEMO-041 opens a module, #rejouer=DEMO-041 replays it: links that can be sent
  const m = location.hash.match(/^#(module|rejouer)=(.+)$/);
  const i = m ? U.findIndex((u) => u.serial === decodeURIComponent(m[2])) : -1;
  if (i >= 0) { S.sel = i; grid(); unit(); if (m[1] === "rejouer") play(U[i]); else $("#unit").scrollIntoView({block: "start"}); }
}
})();
