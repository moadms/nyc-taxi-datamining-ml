"""Interactive vector motion animations (Problem -> Solution) for Streamlit & Datashow presentation."""

from __future__ import annotations

import streamlit.components.v1 as components


def _wrap_motion_iframe(inner_html: str, height: int) -> None:
    """Render an isolated HTML5/SVG motion scene cleanly inside Streamlit."""
    components.html(inner_html, height=height, scrolling=False)


def build_intro_problem_solution_svg() -> str:
    """Return a pure self-contained SVG+CSS animated Problem->Solution banner for HTML exports & Diaporama."""
    return """
    <div style="font-family:'Plus Jakarta Sans','Segoe UI',sans-serif;background:linear-gradient(135deg,#082014 0%,#0E3A23 55%,#144D2E 100%);border-radius:16px;padding:18px 22px;color:#fff;border:2px solid #C59B27;box-shadow:0 12px 30px rgba(8,32,20,0.22);margin:10px 0 18px 0;">
      <style>
        @keyframes moveCab { 0% { transform: translateX(0px); } 50% { transform: translateX(48px); } 100% { transform: translateX(0px); } }
        @keyframes pulseAlert { 0%,100% { opacity:0.55; transform:scale(0.98); } 50% { opacity:1; transform:scale(1.03); } }
        @keyframes dashFlow { to { stroke-dashoffset: -36; } }
        @keyframes popCard { 0%,100% { transform: translateY(0px); } 50% { transform: translateY(-4px); } }
        .cab-anim { animation: moveCab 3.6s ease-in-out infinite; }
        .alert-anim { animation: pulseAlert 2.1s ease-in-out infinite; transform-origin:center; }
        .flow-line { stroke-dasharray: 8 6; animation: dashFlow 1.2s linear infinite; }
        .card-bob { animation: popCard 3s ease-in-out infinite; }
      </style>
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
        <span style="background:#C59B27;color:#082014;font-weight:800;padding:4px 12px;border-radius:999px;font-size:12px;letter-spacing:0.5px;">🎬 PROBLÉMATIQUE → ARCHITECTURE SOLUTION KDD</span>
        <span style="color:#C8E6C9;font-size:13px;font-weight:600;">3 475 226 courses NYC · Sans fuite de données (Anti-Leakage)</span>
      </div>
      <svg viewBox="0 0 980 190" width="100%" height="175" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Animation Problème vers Solution NYC Taxi">
        <!-- Zone 1: Le Probleme -->
        <rect x="8" y="12" width="295" height="166" rx="14" fill="#1F2937" stroke="#F59E0B" stroke-width="2"/>
        <text x="24" y="38" fill="#FCD34D" font-size="14" font-weight="800">⚠️ 1. LE PROBLÈME BRUT</text>
        <text x="24" y="58" fill="#E5E7EB" font-size="12">Masse : 3,47M courses · Bruit &amp; Fuites</text>
        <g class="cab-anim">
          <rect x="28" y="74" width="66" height="28" rx="7" fill="#FACC15" stroke="#FEF08A" stroke-width="1.5"/>
          <rect x="44" y="67" width="28" height="9" rx="3" fill="#FEF08A"/>
          <circle cx="42" cy="103" r="6" fill="#111827" stroke="#9CA3AF" stroke-width="2"/>
          <circle cx="80" cy="103" r="6" fill="#111827" stroke="#9CA3AF" stroke-width="2"/>
          <text x="48" y="92" fill="#111827" font-size="10" font-weight="800">TAXI</text>
        </g>
        <g class="alert-anim">
          <rect x="22" y="122" width="84" height="22" rx="6" fill="#7F1D1D" stroke="#F87171"/>
          <text x="31" y="137" fill="#FECACA" font-size="11" font-weight="700">Durée ≤ 0</text>
          <rect x="114" y="122" width="86" height="22" rx="6" fill="#78350F" stroke="#FBBF24"/>
          <text x="122" y="137" fill="#FDE68A" font-size="11" font-weight="700">15.5% MNAR</text>
          <rect x="208" y="122" width="84" height="22" rx="6" fill="#7F1D1D" stroke="#F87171"/>
          <text x="215" y="137" fill="#FECACA" font-size="11" font-weight="700">Fuite Test</text>
        </g>
        <text x="24" y="165" fill="#9CA3AF" font-size="11">❓ Quels profils 24h ? De quoi dépend la durée ?</text>

        <!-- Flow 1 -> 2 -->
        <line x1="305" y1="95" x2="342" y2="95" stroke="#FBBF24" stroke-width="3.5" class="flow-line"/>
        <polygon points="342,88 355,95 342,102" fill="#FBBF24"/>

        <!-- Zone 2: La Solution Pipeline KDD -->
        <rect x="357" y="12" width="305" height="166" rx="14" fill="#0B3B24" stroke="#34D399" stroke-width="2"/>
        <text x="373" y="38" fill="#6EE7B7" font-size="14" font-weight="800">⚙️ 2. SOLUTION KDD SÉQUENTIELLE</text>
        <rect x="373" y="52" width="130" height="34" rx="8" fill="#134E31" stroke="#34D399"/>
        <text x="383" y="73" fill="#FFFFFF" font-size="11.5" font-weight="700">📥 Audit &amp; Seuils %</text>
        <rect x="515" y="52" width="132" height="34" rx="8" fill="#134E31" stroke="#34D399"/>
        <text x="523" y="73" fill="#FFFFFF" font-size="11.5" font-weight="700">🎲 Tirage Stratifié MAD</text>
        <rect x="373" y="98" width="130" height="34" rx="8" fill="#134E31" stroke="#FBBF24"/>
        <text x="382" y="119" fill="#FEF3C7" font-size="11.5" font-weight="700">🛡️ Split Anti-Fuite</text>
        <rect x="515" y="98" width="132" height="34" rx="8" fill="#134E31" stroke="#34D399"/>
        <text x="523" y="119" fill="#FFFFFF" font-size="11.5" font-weight="700">🤖 Clustering + ML</text>
        <text x="373" y="160" fill="#A7F3D0" font-size="11" font-weight="600">✅ Fit Médiane / IQR / Scaler uniquement sur Train</text>

        <!-- Flow 2 -> 3 -->
        <line x1="664" y1="95" x2="700" y2="95" stroke="#34D399" stroke-width="3.5" class="flow-line"/>
        <polygon points="700,88 713,95 700,102" fill="#34D399"/>

        <!-- Zone 3: Resultats -->
        <rect x="715" y="12" width="256" height="166" rx="14" fill="#062E1B" stroke="#C59B27" stroke-width="2.5"/>
        <text x="731" y="38" fill="#FDE68A" font-size="14" font-weight="800">🎯 3. RÉPONSES VISUELLES</text>
        <g class="card-bob">
          <rect x="731" y="52" width="224" height="50" rx="9" fill="#0F4C2E" stroke="#6EE7B7"/>
          <text x="742" y="72" fill="#FFFFFF" font-size="12" font-weight="800">🗺️ Profils Zones 24h (Ch. 6)</text>
          <text x="742" y="90" fill="#A7F3D0" font-size="11">Matin pendulaire vs Soir / Aéroports</text>
        </g>
        <rect x="731" y="112" width="224" height="52" rx="9" fill="#0F4C2E" stroke="#FBBF24"/>
        <text x="742" y="133" fill="#FFFFFF" font-size="12" font-weight="800">⏱️ Durée Pré-Trajet Sans Fuite</text>
        <text x="742" y="151" fill="#FDE68A" font-size="11">MAE ≈ 3.9 min vs 7.5 min Baseline</text>
      </svg>
    </div>
    """


def render_intro_problem_solution_video(height: int = 410) -> None:
    """Interactive animated explainer player (Problem -> Method -> Result) placed BEFORE pipeline start."""
    html = """
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8"/>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif; background: transparent; color: #F8FAFC; }
  .stage-shell {
    background: linear-gradient(135deg, #071D12 0%, #0D3821 52%, #134A2D 100%);
    border: 2px solid #C59B27;
    border-radius: 18px;
    padding: 16px 20px 14px 20px;
    box-shadow: 0 14px 36px rgba(7, 29, 18, 0.25);
  }
  .top-bar { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
  .pill { background: #C59B27; color: #071D12; font-weight: 800; font-size: 12px; padding: 5px 13px; border-radius: 999px; letter-spacing: 0.4px; }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button.ctrl {
    background: rgba(255,255,255,0.12); color: #fff; border: 1px solid rgba(255,255,255,0.28);
    border-radius: 8px; padding: 6px 12px; font-size: 12.5px; font-weight: 700; cursor: pointer;
    transition: all .2s ease;
  }
  button.ctrl:hover { background: #C59B27; color: #071D12; border-color: #C59B27; }
  button.ctrl.active { background: #34D399; color: #071D12; border-color: #34D399; }
  .viewport {
    position: relative; background: rgba(4, 15, 9, 0.65); border: 1px solid rgba(52, 211, 153, 0.25);
    border-radius: 14px; padding: 14px; min-height: 235px; overflow: hidden;
  }
  .scene { display: none; animation: slideFade .45s ease-out; }
  .scene.active { display: grid; grid-template-columns: 1.25fr 1fr; gap: 18px; align-items: center; }
  @keyframes slideFade { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
  @keyframes roadScroll { from { stroke-dashoffset: 0; } to { stroke-dashoffset: -48; } }
  @keyframes cabBob { 0%,100% { transform: translateY(0px); } 50% { transform: translateY(-4px); } }
  @keyframes ping { 0% { transform: scale(0.95); opacity: 0.7; } 50% { transform: scale(1.06); opacity: 1; } 100% { transform: scale(0.95); opacity: 0.7; } }
  @keyframes growBar { from { width: 8%; } to { width: var(--w); } }
  .road-dash { stroke-dasharray: 12 12; animation: roadScroll .9s linear infinite; }
  .cab-group { animation: cabBob 1.5s ease-in-out infinite; }
  .pulse-badge { animation: ping 1.8s ease-in-out infinite; transform-origin: center; }
  .bar-fill { animation: growBar 1.1s ease-out forwards; }
  .story h3 { font-size: 20px; font-weight: 800; margin-bottom: 8px; color: #FDE68A; }
  .story p { font-size: 14.5px; line-height: 1.5; color: #E2E8F0; margin-bottom: 10px; }
  .tags { display: flex; gap: 8px; flex-wrap: wrap; }
  .tag { font-size: 12.5px; font-weight: 700; padding: 5px 10px; border-radius: 8px; }
  .tag-warn { background: rgba(239, 68, 68, 0.2); border: 1px solid #F87171; color: #FECACA; }
  .tag-ok { background: rgba(16, 185, 129, 0.22); border: 1px solid #34D399; color: #A7F3D0; }
  .tag-gold { background: rgba(245, 158, 11, 0.22); border: 1px solid #FBBF24; color: #FEF3C7; }
  .progress-track { height: 6px; background: rgba(255,255,255,0.12); border-radius: 999px; margin-top: 12px; overflow: hidden; }
  .progress-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #FBBF24, #34D399); transition: width .2s linear; }
  .caption-bar { display: flex; justify-content: space-between; font-size: 12px; color: #A7F3D0; margin-top: 6px; }
</style>
</head>
<body>
<div class="stage-shell">
  <div class="top-bar">
    <span class="pill">🎬 ANIMATION INTRODUCTIVE · PROBLÈME → SOLUTION KDD</span>
    <div class="controls">
      <button class="ctrl active" id="btn-0" onclick="jumpTo(0)">1. 🚨 Le Problème</button>
      <button class="ctrl" id="btn-1" onclick="jumpTo(1)">2. ⚙️ Solution KDD</button>
      <button class="ctrl" id="btn-2" onclick="jumpTo(2)">3. 🎯 Résultats</button>
      <button class="ctrl" id="btn-play" onclick="togglePlay()">⏸ Pause</button>
      <button class="ctrl" onclick="restartAll()">🔄 Rejouer</button>
    </div>
  </div>

  <div class="viewport">
    <!-- ACTE 1: PROBLEME -->
    <div class="scene active" id="scene-0">
      <div class="story">
        <h3>🚨 Acte 1 : Le Problème sur 3,47 Millions de Trajets</h3>
        <p>Les données brutes NYC TLC arrivent en masse avec des <b>erreurs de capteurs</b>, <b>540k courses Flex Fare incomplètes (MNAR)</b>, une forte asymétrie et un risque majeur de <b>fuite de données (Data Leakage)</b>.</p>
        <div class="tags">
          <span class="tag tag-warn">❌ Durées ≤ 0 / Vitesses &gt; 80 mph</span>
          <span class="tag tag-warn">⚠️ 15.5% MNAR + Outliers IQR</span>
          <span class="tag tag-gold">⏱️ RAM saturée sur 3.47M lignes</span>
        </div>
      </div>
      <svg viewBox="0 0 380 200" width="100%" height="190">
        <rect x="6" y="8" width="368" height="184" rx="12" fill="#0F172A" stroke="#F59E0B" stroke-width="1.5"/>
        <line x1="20" y1="138" x2="360" y2="138" stroke="#64748B" stroke-width="3"/>
        <line x1="20" y1="138" x2="360" y2="138" stroke="#FACC15" stroke-width="2" class="road-dash"/>
        <g class="cab-group">
          <rect x="44" y="96" width="96" height="36" rx="9" fill="#FACC15" stroke="#FEF08A" stroke-width="2"/>
          <rect x="68" y="84" width="44" height="14" rx="4" fill="#FEF08A"/>
          <text x="69" y="119" fill="#0F172A" font-size="13" font-weight="900">NYC TAXI</text>
          <circle cx="66" cy="133" r="8" fill="#1E293B" stroke="#E2E8F0" stroke-width="2.5"/>
          <circle cx="118" cy="133" r="8" fill="#1E293B" stroke="#E2E8F0" stroke-width="2.5"/>
        </g>
        <g class="pulse-badge">
          <rect x="176" y="28" width="182" height="32" rx="8" fill="#7F1D1D" stroke="#F87171"/>
          <text x="188" y="48" fill="#FECACA" font-size="12.5" font-weight="800">⚠️ Distance=0 · Fare=95$</text>
          <rect x="196" y="68" width="162" height="32" rx="8" fill="#78350F" stroke="#FBBF24"/>
          <text x="208" y="88" fill="#FDE68A" font-size="12.5" font-weight="800">🕳️ 5 Colonnes Null (MNAR)</text>
        </g>
        <text x="22" y="172" fill="#94A3B8" font-size="12" font-weight="700">Objectif : Structurer et modéliser sans biaiser !</text>
      </svg>
    </div>

    <!-- ACTE 2: SOLUTION -->
    <div class="scene" id="scene-1">
      <div class="story">
        <h3>⚙️ Acte 2 : Notre Architecture Solution KDD (7 Étapes)</h3>
        <p>Un pipeline <b>100% paramétrable et séquentiel</b> : Audit Polars → Nettoyage à seuils <code>%</code> → Tirage stratifié justifié par <b>MAD</b> → Mur strict <b>Split 80/20 avant calcul de Moyenne/Médiane/IQR</b>.</p>
        <div class="tags">
          <span class="tag tag-ok">🛡️ Zéro Data Leakage</span>
          <span class="tag tag-ok">📊 Auto Moyenne / Médiane / Seuils %</span>
          <span class="tag tag-gold">🔒 Validation étape par étape</span>
        </div>
      </div>
      <svg viewBox="0 0 380 200" width="100%" height="190">
        <rect x="6" y="8" width="368" height="184" rx="12" fill="#052E16" stroke="#34D399" stroke-width="1.5"/>
        <rect x="22" y="26" width="150" height="40" rx="9" fill="#065F46" stroke="#6EE7B7"/>
        <text x="34" y="51" fill="#fff" font-size="12.5" font-weight="800">1–2. Audit &amp; Nettoyage %</text>
        <rect x="206" y="26" width="152" height="40" rx="9" fill="#065F46" stroke="#6EE7B7"/>
        <text x="218" y="51" fill="#fff" font-size="12.5" font-weight="800">3. Stratifié (MAD &lt;0.05)</text>
        <line x1="190" y1="76" x2="190" y2="180" stroke="#FBBF24" stroke-width="4" class="road-dash"/>
        <rect x="22" y="88" width="154" height="82" rx="10" fill="#064E3B" stroke="#34D399"/>
        <text x="35" y="112" fill="#6EE7B7" font-size="12.5" font-weight="800">X_train (80% FIT)</text>
        <text x="35" y="132" fill="#E2E8F0" font-size="11.5">• Médiane / Moyenne</text>
        <text x="35" y="150" fill="#E2E8F0" font-size="11.5">• IQR &amp; TargetEncoder</text>
        <rect x="206" y="88" width="152" height="82" rx="10" fill="#0F172A" stroke="#94A3B8"/>
        <text x="218" y="112" fill="#FDE68A" font-size="12.5" font-weight="800">X_test (20% INTACT)</text>
        <text x="218" y="132" fill="#CBD5E1" font-size="11.5">• .transform() seul</text>
        <text x="218" y="150" fill="#34D399" font-size="11.5">• Score réel honnête ✅</text>
      </svg>
    </div>

    <!-- ACTE 3: RESULTATS -->
    <div class="scene" id="scene-2">
      <div class="story">
        <h3>🎯 Acte 3 : Clustering 24h &amp; Prédiction Durée Expliquée</h3>
        <p>Réponse directe à la problématique : <b>regroupement des zones par profil horaire</b> (K-Means, CAH, DBSCAN, GMM + ARI) et <b>modélisation de la durée</b> comparée à tous les modèles du cours.</p>
        <div class="tags">
          <span class="tag tag-ok">🗺️ Clusters Matin vs Soir / Aéroports</span>
          <span class="tag tag-gold">🤖 8 Modèles Régression &amp; Classification</span>
        </div>
      </div>
      <svg viewBox="0 0 380 200" width="100%" height="190">
        <rect x="6" y="8" width="368" height="184" rx="12" fill="#062817" stroke="#C59B27" stroke-width="1.5"/>
        <text x="24" y="34" fill="#FDE68A" font-size="13" font-weight="800">🗺️ Profils Horaires 24h &amp; Erreur Durée (MAE)</text>
        <path d="M 24 95 Q 75 38 130 78 T 230 62 T 350 88" fill="none" stroke="#34D399" stroke-width="3"/>
        <path d="M 24 102 Q 85 88 145 96 T 255 44 T 350 68" fill="none" stroke="#FBBF24" stroke-width="3"/>
        <text x="24" y="128" fill="#CBD5E1" font-size="11.5" font-weight="700">Baseline Médiane : 7.46 min</text>
        <rect x="24" y="134" width="310" height="12" rx="6" fill="#334155"/>
        <rect x="24" y="134" width="310" height="12" rx="6" fill="#EF4444" style="--w:82%;" class="bar-fill"/>
        <text x="24" y="164" fill="#6EE7B7" font-size="11.5" font-weight="800">HistGradientBoosting (Pre-Trip) : ~3.93 min ✅ (-47% erreur)</text>
        <rect x="24" y="170" width="310" height="12" rx="6" fill="#334155"/>
        <rect x="24" y="170" width="165" height="12" rx="6" fill="#34D399" style="--w:44%;" class="bar-fill"/>
      </svg>
    </div>
  </div>

  <div class="progress-track"><div class="progress-fill" id="prog"></div></div>
  <div class="caption-bar">
    <span id="scene-caption">Scène 1 / 3 · Pourquoi nettoyer et structurer les données NYC ?</span>
    <span>Lecture interactive pour Soutenance / Datashow</span>
  </div>
</div>

<script>
  const captions = [
    "Scène 1 / 3 · Identification du Problème (Masse 3,47M, Bruit, MNAR & Risque de Fuite)",
    "Scène 2 / 3 · Pipeline KDD Paramétrable Anti-Fuite (Polars → MAD → Split Train/Test)",
    "Scène 3 / 3 · Profils Horaires des Zones (Ch. 6) & Modélisation de la Durée (Ch. 5 & 4)"
  ];
  let idx = 0, playing = true, tick = 0;
  const DURATION_TICKS = 45; // ~4.5s par scene

  function showScene(i) {
    idx = i % 3;
    document.querySelectorAll('.scene').forEach((el, k) => el.classList.toggle('active', k === idx));
    document.querySelectorAll('.controls button.ctrl').forEach((el, k) => {
      if (k < 3) el.classList.toggle('active', k === idx);
    });
    document.getElementById('scene-caption').textContent = captions[idx];
  }
  function jumpTo(i) { tick = 0; showScene(i); updateBar(); }
  function togglePlay() {
    playing = !playing;
    document.getElementById('btn-play').textContent = playing ? "⏸ Pause" : "▶ Lecture";
  }
  function restartAll() { playing = true; tick = 0; document.getElementById('btn-play').textContent = "⏸ Pause"; showScene(0); updateBar(); }
  function updateBar() {
    const totalPct = ((idx * DURATION_TICKS + tick) / (3 * DURATION_TICKS)) * 100;
    document.getElementById('prog').style.width = Math.min(100, totalPct) + "%";
  }
  setInterval(() => {
    if (!playing) return;
    tick++;
    if (tick >= DURATION_TICKS) { tick = 0; showScene((idx + 1) % 3); }
    updateBar();
  }, 100);
</script>
</body>
</html>
"""
    _wrap_motion_iframe(html, height=height)


_STEP_ANIMATION_META = {
    1: {
        "title": "Animation Étape 1 · Collecte & Audit des 6 Dimensions Qualité",
        "prob": "3,47M courses brutes : doublons, MNAR et erreurs cachées.",
        "mid": "Scan Polars Paquets & Contrat Schéma",
        "res": "Diagnostic Chiffré 6 Dimensions",
        "color": "#0EA5E9",
        "icon_left": "📦",
        "icon_mid": "🔍",
        "icon_right": "📐",
    },
    2: {
        "title": "Animation Étape 2 · Filtrage Déterministe & Seuils % Manquants",
        "prob": "Anomalies (durée ≤ 0, vitesse > 80) et colonnes vides ≥ X%.",
        "mid": "Entonnoir Règles Fixes + Dropna %",
        "res": "93%+ Base Saine Sans Fuite",
        "color": "#10B981",
        "icon_left": "🚨",
        "icon_mid": "🧹",
        "icon_right": "💎",
    },
    3: {
        "title": "Animation Étape 3 · Échantillonnage Justifié (Critère MAD)",
        "prob": "3,23M lignes trop lourdes pour k-NN / SVR / RF en RAM.",
        "mid": "Strates (Heure × Jour) Proportionnelles",
        "res": "30k fidèles (MAD Heures < 0.05%)",
        "color": "#F59E0B",
        "icon_left": "🐘",
        "icon_mid": "🎲",
        "icon_right": "⚖️",
    },
    4: {
        "title": "Animation Étape 4 · Bouclier Anti-Fuite & Prétraitement",
        "prob": "Calculer Moyenne/Médiane/IQR avant split = modèle qui triche.",
        "mid": "Mur Split 80/20 → Fit sur Train seul",
        "res": "Matrice Propre 0 NaN & 0 Fuite",
        "color": "#EAB308",
        "icon_left": "🕳️",
        "icon_mid": "🛡️",
        "icon_right": "✅",
    },
    5: {
        "title": "Animation Étape 5 · Clustering Profils Horaires 24h (Ch. 6)",
        "prob": "260+ zones NYC : identifier les quartiers aux rythmes similaires.",
        "mid": "Profils h00–h23 + K-Means/CAH/DBSCAN/GMM",
        "res": "Groupes Matin vs Soir + Stabilité ARI",
        "color": "#14B8A6",
        "icon_left": "🗽",
        "icon_mid": "🗺️",
        "icon_right": "📊",
    },
    6: {
        "title": "Animation Étape 6 · Modèles ML du Cours (Ch. 5 & Ch. 4)",
        "prob": "Prédire la durée dès le départ (ou classer ≥20 min) sans fuite.",
        "mid": "8 Algorithmes + SMOTE/Rééquilibrage",
        "res": "Comparatif Multi-Métriques (MAE/R²/F1)",
        "color": "#22C55E",
        "icon_left": "⏱️",
        "icon_mid": "🤖",
        "icon_right": "🏆",
    },
    7: {
        "title": "Animation Étape 7 · Validation Temporelle, Déterminants & Déploiement",
        "prob": "Valider la robustesse et comprendre de quoi dépend la durée.",
        "mid": "Chrono J1–24→J25–31 + Permutation Imp.",
        "res": "Simulateur Live, Limites & Exports",
        "color": "#8B5CF6",
        "icon_left": "📅",
        "icon_mid": "🔎",
        "icon_right": "🔮",
    },
}


def render_step_motion_video(step_num: int, height: int = 165) -> None:
    """Compact animated Problem -> Action -> Solution motion strip tailored to step 1..7."""
    meta = _STEP_ANIMATION_META.get(step_num)
    if not meta:
        return

    html = f"""
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif; background: transparent; }}
  .strip {{
    background: linear-gradient(90deg, #0A2417 0%, #103A24 55%, #0D2F1D 100%);
    border: 1.5px solid #C59B27;
    border-radius: 14px;
    padding: 12px 18px;
    color: #fff;
    box-shadow: 0 8px 22px rgba(10, 36, 23, 0.16);
  }}
  .hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }}
  .hdr-title {{ font-size: 13px; font-weight: 800; color: #FDE68A; letter-spacing: 0.3px; }}
  .hdr-tag {{ font-size: 11px; background: rgba(52,211,153,0.18); color: #6EE7B7; border:1px solid #34D399; padding: 2px 9px; border-radius:999px; font-weight:700; }}
  .flow {{ display: grid; grid-template-columns: 1fr 44px 1fr 44px 1fr; align-items: center; gap: 6px; }}
  .node {{
    background: rgba(255,255,255,0.07);
    border-radius: 10px; padding: 10px 12px;
    border: 1px solid rgba(255,255,255,0.16);
    animation: fadeSlide .55s ease-out;
  }}
  .node.prob {{ border-left: 4px solid #F59E0B; }}
  .node.mid {{ border-left: 4px solid {meta['color']}; background: rgba(16,185,129,0.12); }}
  .node.res {{ border-left: 4px solid #34D399; }}
  .n-top {{ font-size: 12.5px; font-weight: 800; color: #F8FAFC; display:flex; align-items:center; gap:6px; margin-bottom: 4px; }}
  .n-sub {{ font-size: 12px; color: #CBD5E1; line-height: 1.35; }}
  .arrow-box {{ display:flex; justify-content:center; align-items:center; }}
  @keyframes fadeSlide {{ from {{ opacity:0; transform: translateX(-8px); }} to {{ opacity:1; transform: translateX(0); }} }}
  @keyframes packetMove {{ 0% {{ transform: translateX(-6px); opacity:0.35; }} 50% {{ transform: translateX(4px); opacity:1; }} 100% {{ transform: translateX(-6px); opacity:0.35; }} }}
  .pkt {{ animation: packetMove 1.5s ease-in-out infinite; }}
</style>
</head>
<body>
<div class="strip">
  <div class="hdr">
    <span class="hdr-title">🎬 {meta['title']}</span>
    <span class="hdr-tag">FLUX ANIMÉ PROBLÈME → SOLUTION</span>
  </div>
  <div class="flow">
    <div class="node prob">
      <div class="n-top"><span>{meta['icon_left']}</span> Problème Observé</div>
      <div class="n-sub">{meta['prob']}</div>
    </div>
    <div class="arrow-box">
      <svg class="pkt" viewBox="0 0 36 20" width="36" height="20">
        <line x1="2" y1="10" x2="26" y2="10" stroke="#FBBF24" stroke-width="3" stroke-linecap="round"/>
        <polygon points="24,4 35,10 24,16" fill="#FBBF24"/>
      </svg>
    </div>
    <div class="node mid">
      <div class="n-top"><span>{meta['icon_mid']}</span> Technique Appliquée</div>
      <div class="n-sub">{meta['mid']}</div>
    </div>
    <div class="arrow-box">
      <svg class="pkt" viewBox="0 0 36 20" width="36" height="20">
        <line x1="2" y1="10" x2="26" y2="10" stroke="#34D399" stroke-width="3" stroke-linecap="round"/>
        <polygon points="24,4 35,10 24,16" fill="#34D399"/>
      </svg>
    </div>
    <div class="node res">
      <div class="n-top"><span>{meta['icon_right']}</span> Résultat Obtenu</div>
      <div class="n-sub">{meta['res']}</div>
    </div>
  </div>
</div>
</body>
</html>
"""
    _wrap_motion_iframe(html, height=height)
