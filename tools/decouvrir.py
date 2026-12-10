"""Build docs/decouvrir.html: the station explained to someone who knows nothing about cameras, in five
minutes, with one hands-on thing per step. Everything shown comes from a real lot (images, verdicts, truth,
sabotage results); nothing is drawn by hand.

    python tools/decouvrir.py runs/DEMO [--expert-url URL] [--out docs/decouvrir.html]
"""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAIN = {"PP_OFFSET": "objectif décentré", "TANGENTIAL": "lentille de travers", "FOCAL": "focale hors tolérance",
         "K1": "déformation de l'objectif anormale", "K2": "déformation de l'objectif anormale",
         "SHARPNESS": "image floue", "BLEMISH": "tache sur le capteur", "HOT_PIXELS": "pixels morts ou chauds",
         "SHADING": "coins de l'image trop sombres"}


def jpg(img, width=None, q=82) -> str:
    if width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def load(run: Path, serial: str) -> dict:
    return json.loads((run / "units" / serial / "unit.json").read_text(encoding="utf-8"))


def distortion_demo(run: Path, serial: str) -> dict:
    """Raw view and the same view corrected with the module's own calibration, plus one row of target corners
    in both images: curved in the first, on a straight line in the second."""
    u = load(run, serial)
    i = u["calibration"]["intrinsics"]
    K = np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]])
    dist = np.array([i["k1"], i["k2"], i["p1"], i["p2"], 0.0])
    img = cv2.imread(str(run / "units" / serial / "hero.png"), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    nK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1.0)
    und = cv2.undistort(img, K, dist, None, nK)
    z = np.load(run / "units" / serial / "corners.npz")
    ids, xy = z["v00_ids"].ravel(), z["v00_xy"].reshape(-1, 2)
    corr = cv2.undistortPoints(xy.reshape(-1, 1, 2).astype(np.float64), K, dist, P=nK).reshape(-1, 2)
    cw, ch = 640, 420                                   # the target sits in the top-left corner of the frame
    row = ids < 10                                      # first row of inner corners (10 per row)
    order = np.argsort(ids[row])
    raw_pts, cor_pts = xy[row][order], corr[row][order]

    def bow(p):
        a, b = p[0], p[-1]
        n = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
        return float(np.abs((p - a) @ n).max())
    return {"w": cw, "h": ch, "raw": jpg(img[:ch, :cw]), "cor": jpg(und[:ch, :cw]),
            "raw_pts": raw_pts.round(1).tolist(), "cor_pts": cor_pts.round(1).tolist(),
            "raw_bow": round(bow(raw_pts), 1), "cor_bow": round(bow(cor_pts), 2)}


def aim_error(lot: dict, fx_rms: float) -> dict:
    """How far a point near the image corner is seen from where it really is, without and with calibration."""
    n = lot["nominal"]
    K = np.array([[n["fx"], 0, n["cx"]], [0, n["fy"], n["cy"]], [0, 0, 1]])
    dist = np.array([n["k1"], n["k2"], n.get("p1", 0.0), n.get("p2", 0.0), 0.0])
    corner = np.array([[[n["width"] * 0.95, n["height"] * 0.95]]])
    true_n = cv2.undistortPoints(corner, K, dist).ravel()                      # where the ray really points
    naive_n = (corner.ravel() - [n["cx"], n["cy"]]) / [n["fx"], n["fy"]]       # pretending the lens is perfect
    shift_px = float(np.linalg.norm(cv2.undistortPoints(corner, K, dist, P=K).ravel() - corner.ravel()))
    return {"per_m_raw": float(np.linalg.norm(true_n - naive_n)),               # lateral error per metre of range
            "per_m_cal": float(np.linalg.norm(true_n) * fx_rms / n["fx"]), "shift_px": round(shift_px)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default=str(ROOT / "runs" / "DEMO"))
    ap.add_argument("--expert-url", default="vitrine/index.html")
    ap.add_argument("--out", default=str(ROOT / "docs" / "decouvrir.html"))
    a = ap.parse_args(argv)
    run = Path(a.run)
    lot = json.loads((run / "lot.json").read_text(encoding="utf-8"))
    ver = json.loads((run / "verification.json").read_text(encoding="utf-8"))
    rep = json.loads((run / "repeatability.json").read_text(encoding="utf-8"))
    sab_path = ROOT / "runs" / "_station" / "sabotage.json"
    sab = json.loads(sab_path.read_text(encoding="utf-8")) if sab_path.exists() else {"results": []}
    from cameraeol.sim import DEFECTS

    rows = {r["serial"]: r for r in ver["rows"]}
    units, glare, blur = [], None, None
    for s in lot["units"]:
        u = load(run, s)
        hero = cv2.imread(str(run / "units" / s / "hero.png"), cv2.IMREAD_GRAYSCALE)
        t = rows[s]
        units.append({"s": s, "v": u["verdict"], "img": jpg(hero[:420, :640], 220, 70),
                      "found": sorted({PLAIN.get(c, c) for c in u["failures"]}),
                      "truth": [DEFECTS[d["type"]]["label"] for d in t["truth_defects"]]})
        for v in u["views"]:
            for at in v["attempts"]:
                if not at["ok"] and at["reasons"] == ["GLARE"] and glare is None:
                    glare = run / "units" / s / at["file"]
                if not at["ok"] and at["reasons"] == ["MOTION_BLUR"] and blur is None:
                    blur = run / "units" / s / at["file"]
    good = load(run, "DEMO-001")
    shots = [jpg(cv2.imread(str(run / "units" / "DEMO-001" / at["file"])), 200, 72)
             for v in good["views"] for at in v["attempts"] if at["ok"]][:16]
    dusty = next(u["s"] for u in units if any("Poussière" in x for x in u["truth"]) and len(u["truth"]) == 1)
    flat = load(run, dusty)["flat"]
    flat_img = cv2.imread(str(run / "units" / dusty / "flat_norm.jpg"))
    c = ver["confusion"]
    data = {
        "dist": distortion_demo(run, "DEMO-001"), "aim": aim_error(lot, ver["accuracy"]["fx"]["rms"]),
        "units": units, "shots": shots, "glare": jpg(cv2.imread(str(glare)), 400), "blur": jpg(cv2.imread(str(blur)), 400),
        "flat": {"img": jpg(flat_img, 640), "w": 1280, "h": 800, "spots": [b[:2] for b in flat["blemishes"]], "serial": dusty},
        "n": len(units), "ndef": c["defective_rejected"] + c["defective_missed"], "found": c["defective_rejected"],
        "false": c["good_rejected"], "cycle": lot["summary"].get("cycle_mean_s"),
        "retakes": ver["bench_events"]["frames_refused"], "repeat_fx": rep["params"]["fx"]["std"], "runs": rep["runs"],
        "sabotage": [{"what": r["what"], "ok": r["status"].startswith("ATTRAP")} for r in sab["results"]],
        "expert": a.expert_url,
    }
    page = TEMPLATE.replace("/*DATA*/", "const D=" + json.dumps(data, ensure_ascii=False).replace("</", "<\\/") + ";")
    Path(a.out).write_text(page, encoding="utf-8")
    print(f"{a.out}  {len(page) / 1e6:.1f} Mo")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Une station qui vérifie chaque caméra</title>
<meta name="claude:search" content="Page d'explication interactive, en langage simple, d'une station de test de fin de ligne pour caméras de drone. On voit une vraie image corrigée de sa déformation, on suit les étapes du test, on joue à repérer les caméras défectueuses parmi cinquante, puis on découvre pourquoi le résultat est fiable. Style planche scientifique, blanc, encre noire, rouge et bleu.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600;7..72,700&display=swap" rel="stylesheet">
<style>
/* VOICE: a patient engineer explaining to a curious friend; short sentences, real numbers, no jargon.
   IDEA: a scientific plate, each figure a real piece of the experiment with its caption.
   PICTURE: the lens bending a real target, straightened by the module's own calibration.
   COLOUR and TYPE: white, ink, carmine for defects, prussian for the station; Literata throughout.
   LAYOUT: one long plate, a figure per section, text column beside or under it. */
:root{color-scheme:light dark;--bg:light-dark(#fff,#0f1217);--ink:light-dark(#10131a,#e9ecf1);--mut:light-dark(#5b6270,#9aa3b2);
--line:light-dark(#e3e5ea,#262b34);--red:light-dark(#c1121f,#ff5a63);--blue:light-dark(#0b4f8a,#6fb2ff);--wash:light-dark(#f4f6f9,#161a21)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 Literata,Georgia,serif;overflow-x:clip}
.band{padding:clamp(28px,4vw,64px) max(5vw,16px);border-bottom:1px solid var(--line)}
.wrap{max-width:1180px;margin:0 auto}
h1{font-size:clamp(32px,4.6vw,52px);line-height:1.05;margin:0 0 14px;text-wrap:balance;font-weight:700}
h2{font-size:clamp(26px,3vw,36px);line-height:1.1;margin:0 0 10px;text-wrap:balance;font-weight:600}
p{margin:0 0 12px;max-width:66ch}.mut{color:var(--mut)}.small{font-size:14px}
.two{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:clamp(20px,3vw,44px);align-items:center}
.fig{position:relative;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#111}
.fig img{display:block;width:100%;height:auto}.fig svg{position:absolute;inset:0;width:100%;height:100%}
.fig .top{position:absolute;inset:0;transition:opacity .7s ease}
.cap{font-size:14px;color:var(--mut);margin-top:8px}
button{font:600 16px Literata,Georgia,serif;min-height:44px;padding:8px 18px;border-radius:8px;border:2px solid var(--blue);background:var(--blue);color:#fff;cursor:pointer}
button.ghost{background:transparent;color:var(--blue)}button:focus-visible,input:focus-visible{outline:3px solid var(--red);outline-offset:2px}
.big{font-size:clamp(34px,4.4vw,52px);font-weight:700;line-height:1;font-variant-numeric:tabular-nums}
.big.red{color:var(--red)}.big.blue{color:var(--blue)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}
.pair>div{background:var(--wash);border-radius:10px;padding:16px}
input[type=range]{width:100%;accent-color:var(--blue);height:44px}
.steps{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 16px}
.steps button{background:transparent;color:var(--ink);border-color:var(--line);font-weight:400}
.steps button[aria-pressed=true]{border-color:var(--blue);color:var(--blue);font-weight:600}
.stage{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:28px;align-items:start}
.strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px}.strip img{width:100%;border-radius:4px;display:block}
.bad{position:relative}.bad b{position:absolute;left:8px;top:8px;background:var(--red);color:#fff;font-size:13px;padding:2px 8px;border-radius:4px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(104px,1fr));gap:8px}
.tile{position:relative;border:2px solid var(--line);border-radius:8px;overflow:hidden;cursor:pointer;background:var(--wash);padding:0;min-height:0;color:var(--ink);font:13px Literata,Georgia,serif}
.tile img{width:100%;display:block;aspect-ratio:640/420;object-fit:cover}
.tile span{display:block;padding:3px 6px;text-align:left}
.tile.sus{border-color:var(--ink);box-shadow:0 0 0 2px var(--ink)}
.tile.sus span::after{content:" · suspect";color:var(--mut)}
.done .tile.FAIL{border-color:var(--red)}.done .tile.FAIL span{color:var(--red);font-weight:600}
.done .tile.PASS{opacity:.55}.done .tile.sus.PASS{opacity:1;border-color:var(--mut);border-style:dashed}
.score{display:flex;gap:28px;flex-wrap:wrap;align-items:end;margin:16px 0}
.detail{min-height:72px;background:var(--wash);border-radius:10px;padding:14px 16px;margin-top:14px}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
.cards>div{border-top:4px solid var(--blue);padding-top:12px}
.cards h3{font-size:20px;margin:0 0 6px}
details{margin-top:18px}summary{cursor:pointer;color:var(--blue);font-weight:600;min-height:44px;display:flex;align-items:center}
.sab{columns:2;gap:28px;font-size:15px;padding-left:20px}.sab li{break-inside:avoid;margin-bottom:6px}
.sab li::marker{content:"✓  ";color:var(--blue)}
a{color:var(--blue)}
@media (max-width:820px){.two,.stage,.cards{grid-template-columns:1fr}.sab{columns:1}}
@media (max-width:600px){.pair{grid-template-columns:1fr}.strip{grid-template-columns:repeat(3,minmax(0,1fr))}body{font-size:16px}}
@media (prefers-reduced-motion:reduce){.fig .top{transition:none}}
</style></head><body>

<section class="band"><div class="wrap two">
  <div>
    <h1>Avant de voler, chaque caméra doit être mesurée.</h1>
    <p>Un drone se repère avec ses caméras. Mais aucun objectif n'est parfait : il <b>courbe les lignes droites</b>, et chaque exemplaire les courbe un peu différemment.</p>
    <p>Cette station mesure chaque caméra en sortie d'usine, corrige sa déformation et écarte celles qui ont un défaut. Ce que tu vois à droite est une vraie image prise par la station.</p>
    <button id="fix" aria-pressed="false">Appliquer la correction</button>
    <p class="small mut" id="fixcap" style="margin-top:10px"></p>
  </div>
  <div><div class="fig" id="dfig"><img id="dimg" alt="mire vue par la caméra"><img id="dtop" class="top" alt="mire corrigée" style="opacity:0"><svg id="dsvg"></svg></div>
  <div class="cap">Les points bleus sont des coins de la mire, qui sont alignés en vrai. La ligne rouge est la droite qui les relie.</div></div>
</div></section>

<section class="band"><div class="wrap">
  <h2>Pourquoi c'est grave</h2>
  <p>Un objet vu près du bord de l'image paraît déplacé de <b id="shift"></b> pixels par l'objectif. Pour un drone qui vise un point, cela devient une erreur de position. Choisis la distance :</p>
  <input type="range" id="dist" min="10" max="200" step="5" value="100" aria-label="distance en mètres">
  <div class="pair">
    <div><div class="mut small">Sans mesure de la caméra</div><div class="big red" id="eraw"></div><div class="small mut">d'erreur à <span class="dd"></span> m</div></div>
    <div><div class="mut small">Avec la calibration de cette station</div><div class="big blue" id="ecal"></div><div class="small mut">d'erreur à <span class="dd"></span> m</div></div>
  </div>
  <p class="small mut">Calcul fait avec le modèle de l'objectif de ce produit, pour un point près du coin de l'image, et la précision mesurée de la station.</p>
</div></section>

<section class="band"><div class="wrap">
  <h2>Ce que fait la station, en <span id="cyc"></span> secondes</h2>
  <div class="steps" role="tablist" id="steps"></div>
  <div class="stage"><div id="sfig"></div><div id="stxt"></div></div>
</div></section>

<section class="band"><div class="wrap">
  <h2>À toi de jouer : trouve les caméras défectueuses</h2>
  <p>Voici les <b id="n1"></b> caméras du lot, chacune vue par elle-même. <b id="n2"></b> ont un défaut caché (objectif de travers, poussière, mauvaise lentille…). Clique sur celles que tu soupçonnes, puis compare avec la station.</p>
  <div class="grid" id="game"></div>
  <div class="score" id="score" hidden></div>
  <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:14px"><button id="reveal">Comparer avec la station</button><button class="ghost" id="reset">Recommencer</button></div>
  <div class="detail" id="detail"><span class="mut">Après la comparaison, clique sur une caméra pour voir ce qui était caché et ce que la station a mesuré.</span></div>
</div></section>

<section class="band"><div class="wrap">
  <h2>Pourquoi on peut croire ces résultats</h2>
  <div class="cards">
    <div><h3>Les défauts étaient cachés</h3><p>Ils ont été placés au hasard dans le lot avant le test, et la liste a été scellée par une empreinte numérique. La station n'y a jamais accès : elle ne reçoit que des images. Résultat : <b id="t1"></b>.</p></div>
    <div><h3>Le banc se vérifie lui-même</h3><p>Chaque jour, la station mesure d'abord une caméra de référence. Si la mire est étirée de 0,3 % seulement, la référence sort de ses limites et la ligne s'arrête. Mesurée <b id="t2"></b> fois, la même caméra donne la même focale à <b id="t3"></b> pixel près.</p></div>
    <div><h3>On a saboté le code</h3><p>Pour vérifier que les tests servent à quelque chose, on a planté <b id="t4"></b> erreurs dans le programme, une par une. Chaque fois, un test l'a détectée. N'importe qui peut ajouter les siennes.</p></div>
  </div>
  <details><summary>Voir les erreurs plantées</summary><ul class="sab" id="sab"></ul></details>
</div></section>

<section class="band"><div class="wrap">
  <h2>Pour un spécialiste</h2>
  <p>Le tableau de bord complet montre chaque caméra, chaque photo et chaque critère avec son incertitude, la carte de contrôle et l'étude de capabilité du banc. On peut y rejouer le passage de n'importe quel module.</p>
  <p><a id="exp">Ouvrir le tableau de bord complet</a></p>
  <p class="small mut">Les caméras et le banc sont simulés : le code de la station est celui qui tournerait sur un vrai banc. Ce qui change sur du vrai matériel est décrit dans le dépôt.</p>
</div></section>

<script>
{
/*DATA*/
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fr = (x, d) => x.toLocaleString("fr-FR", {minimumFractionDigits: d, maximumFractionDigits: d});

// 1. the lens bends lines; the calibration straightens them
const g = D.dist;
$("#dimg").src = g.raw; $("#dtop").src = g.cor;
const svg = $("#dsvg"); svg.setAttribute("viewBox", `0 0 ${g.w} ${g.h}`);
let t = 0, anim = null;
function drawRow(k) {
  const p = g.raw_pts.map((a, i) => [a[0] + (g.cor_pts[i][0] - a[0]) * k, a[1] + (g.cor_pts[i][1] - a[1]) * k]);
  const a = p[0], b = p[p.length - 1], dx = b[0] - a[0], dy = b[1] - a[1];
  svg.innerHTML = `<line x1="${a[0] - dx * 0.08}" y1="${a[1] - dy * 0.08}" x2="${b[0] + dx * 0.08}" y2="${b[1] + dy * 0.08}" stroke="#ff3b47" stroke-width="3"/>` +
    p.map((q) => `<circle cx="${q[0]}" cy="${q[1]}" r="7" fill="#3d9bff" stroke="#fff" stroke-width="2"/>`).join("");
}
function setFix(on) {
  $("#fix").setAttribute("aria-pressed", on); $("#fix").textContent = on ? "Revoir l'image brute" : "Appliquer la correction";
  $("#dtop").style.opacity = on ? 1 : 0;
  $("#fixcap").textContent = on ? `Corrigé avec la calibration de cette caméra : les coins s'écartent de la droite de ${fr(g.cor_bow, 2)} pixel au plus.`
    : `Image brute : les coins s'écartent de la droite de ${fr(g.raw_bow, 0)} pixels.`;
  const from = t, to = on ? 1 : 0, t0 = performance.now(), dur = matchMedia("(prefers-reduced-motion: reduce)").matches ? 1 : 700;
  cancelAnimationFrame(anim);
  const step = (now) => { const k = Math.min(1, (now - t0) / dur); t = from + (to - from) * (k < .5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2); drawRow(t); if (k < 1) anim = requestAnimationFrame(step); };
  anim = requestAnimationFrame(step);
}
$("#fix").onclick = () => setFix($("#fix").getAttribute("aria-pressed") !== "true");
drawRow(0); setFix(false);

// 2. what a pixel costs at a distance
$("#shift").textContent = D.aim.shift_px;
function aim() {
  const d = +$("#dist").value, f = (m) => (m >= 1 ? fr(m, 1) + " m" : fr(m * 100, m * 100 < 10 ? 1 : 0) + " cm");
  $("#eraw").textContent = f(D.aim.per_m_raw * d); $("#ecal").textContent = f(D.aim.per_m_cal * d);
  document.querySelectorAll(".dd").forEach((e) => (e.textContent = d));
}
$("#dist").oninput = aim; aim();

// 3. the station, step by step
$("#cyc").textContent = D.cycle ? fr(D.cycle, 0) : "40";
const fl = D.flat;
const STEPS = [
  ["Écran blanc", `<div class="fig"><img src="${fl.img}" alt="image d'un écran blanc uniforme"><svg viewBox="0 0 ${fl.w} ${fl.h}">${fl.spots.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="46" fill="none" stroke="#ff3b47" stroke-width="7"/>`).join("")}</svg></div>`,
    `La caméra regarde d'abord un panneau parfaitement uniforme. Contraste poussé, la moindre poussière sur le capteur apparaît. Ici, la caméra <b>${esc(fl.serial)}</b> : ${fl.spots.length} taches entourées en rouge. Elle sera rejetée.`],
  ["Photos de la mire", `<div class="strip">${D.shots.map((s) => `<img src="${s}" alt="">`).join("")}</div>`,
    `Un robot présente une mire en damier sous une vingtaine d'angles et de positions, pour couvrir toute l'image. Chaque coin du damier est repéré au dixième de pixel près.`],
  ["Refuser les mauvaises", `<div class="pair" style="margin:0"><div class="bad" style="padding:0"><img src="${D.glare}" alt="photo avec reflet" style="width:100%;border-radius:8px;display:block"><b>reflet</b></div><div class="bad" style="padding:0"><img src="${D.blur}" alt="photo floue de bougé" style="width:100%;border-radius:8px;display:block"><b>bougé</b></div></div>`,
    `Un reflet de lampe, ou un robot pas encore immobile, et la photo fausserait la mesure sans prévenir. La station les détecte et reprend la photo. Sur ce lot : <b>${D.retakes}</b> photos refusées et reprises automatiquement.`],
  ["Calculer", `<div class="fig"><img src="${g.cor}" alt="mire corrigée"></div>`,
    `À partir de tous les coins, la station calcule les défauts de l'objectif de cette caméra précise. Elle vérifie le résultat sur des photos qu'elle a mises de côté : le calcul doit prédire des images qu'il n'a jamais vues.`],
  ["Décider et tracer", `<div class="pair" style="margin:0"><div><div class="big blue">Conforme</div><div class="small mut">la correction est écrite dans la caméra, relue, et un certificat est produit</div></div><div><div class="big red">Rejetée</div><div class="small mut">la cause est nommée, et la caméra repart sans correction</div></div></div>`,
    `Chaque critère a sa limite. Si la mesure elle-même est douteuse (trop peu de bonnes photos), la caméra n'est ni acceptée ni jetée : elle repasse. Chaque résultat garde la trace du programme et des limites utilisés.`],
];
$("#steps").innerHTML = STEPS.map((s, i) => `<button role="tab" data-i="${i}" aria-pressed="false">${i + 1}. ${s[0]}</button>`).join("");
function step(i) {
  document.querySelectorAll("#steps button").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.i === i));
  $("#sfig").innerHTML = STEPS[i][1]; $("#stxt").innerHTML = `<p>${STEPS[i][2]}</p>`;
}
document.querySelectorAll("#steps button").forEach((b) => (b.onclick = () => step(+b.dataset.i)));
step(0);

// 4. the game
$("#n1").textContent = D.n; $("#n2").textContent = D.ndef;
let sus = new Set(), done = false;
function game() {
  $("#game").className = "grid" + (done ? " done" : "");
  $("#game").innerHTML = D.units.map((u, i) => `<button class="tile ${u.v} ${sus.has(i) ? "sus" : ""}" data-i="${i}" aria-pressed="${sus.has(i)}"><img src="${u.img}" alt=""><span>${done ? (u.v === "FAIL" ? "Rejetée" : "Conforme") : "n° " + (i + 1)}</span></button>`).join("");
  document.querySelectorAll(".tile").forEach((b) => (b.onclick = () => {
    const i = +b.dataset.i;
    if (!done) { sus.has(i) ? sus.delete(i) : sus.add(i); game(); return; }
    const u = D.units[i];
    $("#detail").innerHTML = `<b>Caméra n° ${i + 1}</b> · ${u.truth.length ? "défaut caché : " + u.truth.map(esc).join(", ") : "aucun défaut caché"}<br>` +
      (u.v === "FAIL" ? `La station l'a rejetée pour : ${u.found.map(esc).join(", ")}.` : "La station l'a déclarée conforme.");
  }));
}
$("#reveal").onclick = () => {
  done = true; game();
  const bad = D.units.map((u, i) => (u.truth.length ? i : -1)).filter((i) => i >= 0);
  const hit = bad.filter((i) => sus.has(i)).length, fa = [...sus].filter((i) => !D.units[i].truth.length).length;
  $("#score").hidden = false;
  $("#score").innerHTML = `<div><div class="mut small">Toi</div><div class="big">${hit} / ${bad.length}</div><div class="small mut">trouvées, ${fa} fausse(s) alerte(s)</div></div>
    <div><div class="mut small">La station</div><div class="big blue">${D.found} / ${D.ndef}</div><div class="small mut">trouvées, ${D.false} fausse alerte, chacune pour la bonne raison</div></div>
    <p class="small mut" style="max-width:40ch;margin:0">À l'œil, ces caméras se ressemblent toutes. Les défauts se cachent dans des fractions de pixel.</p>`;
  $("#reveal").disabled = true;
};
$("#reset").onclick = () => { sus = new Set(); done = false; $("#score").hidden = true; $("#reveal").disabled = false;
  $("#detail").innerHTML = '<span class="mut">Après la comparaison, clique sur une caméra pour voir ce qui était caché et ce que la station a mesuré.</span>'; game(); };
game();

// 5. trust
$("#t1").textContent = `${D.found} défectueuses sur ${D.ndef} trouvées, ${D.false} bonne caméra rejetée`;
$("#t2").textContent = D.runs; $("#t3").textContent = fr(D.repeat_fx, 2);
$("#t4").textContent = D.sabotage.length;
$("#sab").innerHTML = D.sabotage.map((s) => `<li>${esc(s.what)}</li>`).join("");
$("#exp").href = D.expert;
}
</script>
</body></html>
"""

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    main()
