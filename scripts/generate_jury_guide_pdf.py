"""Generate the EMSI Équipe 10 Jury Defense Guide PDF (simple explanations, dataset issues/fixes, graph walkthroughs & model examples)."""

from __future__ import annotations

from pathlib import Path

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures_color"
OUT_PDF = ROOT / "reports" / "Guide_Soutenance_Jury_Equipe10_NYC_Taxi.pdf"

EMERALD = colors.HexColor("#0D5C34")
EMERALD_LIGHT = colors.HexColor("#ECFDF5")
EMERALD_BORDER = colors.HexColor("#10B981")
GOLD = colors.HexColor("#D97706")
GOLD_LIGHT = colors.HexColor("#FFFBEB")
SLATE = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#475569")
LIGHT_GRAY = colors.HexColor("#F8FAFC")
BORDER_GRAY = colors.HexColor("#CBD5E1")


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    w, h = A4
    if doc.page > 1:
        canvas.setStrokeColor(EMERALD)
        canvas.setLineWidth(1.2)
        canvas.line(1.6 * cm, h - 1.35 * cm, w - 1.6 * cm, h - 1.35 * cm)
        canvas.setFont("Helvetica-Bold", 8.5)
        canvas.setFillColor(EMERALD)
        canvas.drawString(1.6 * cm, h - 1.15 * cm, "Équipe 10 · Guide de Soutenance Jury — Taxis de New York (Data Mining)")
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(w - 1.6 * cm, h - 1.15 * cm, "MOUSSAOUI MOAD & BENASSOU NOUSAIRE")

        canvas.setStrokeColor(BORDER_GRAY)
        canvas.setLineWidth(0.7)
        canvas.line(1.6 * cm, 1.3 * cm, w - 1.6 * cm, 1.3 * cm)
        canvas.drawString(1.6 * cm, 0.85 * cm, "5IIRK-DDSI G3 · Encadrante : Pr. Hiba El Balbali · 2026-2027")
        canvas.drawRightString(w - 1.6 * cm, 0.85 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _callout(title: str, body: str, bg=EMERALD_LIGHT, border=EMERALD_BORDER, title_color=EMERALD) -> Table:
    st_t = ParagraphStyle("ct", fontName="Helvetica-Bold", fontSize=10, textColor=title_color, leading=13, spaceAfter=3)
    st_b = ParagraphStyle("cb", fontName="Helvetica", fontSize=9.4, textColor=SLATE, leading=13.5)
    t = Table([[Paragraph(title, st_t)], [Paragraph(body, st_b)]], colWidths=[17.6 * cm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("BOX", (0, 0), (-1, -1), 0.9, border),
                ("LINEBEFORE", (0, 0), (0, -1), 4.0, border),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return t


def _styled_table(rows: list[list], col_widths: list[float]) -> Table:
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), EMERALD),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.8),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return t


def _embed_figure(filename: str, caption: str, width_cm: float = 17.4) -> list:
    path = FIG_DIR / filename
    items = []
    if path.exists():
        img = Image(str(path), width=width_cm * cm, height=(width_cm * 0.42) * cm)
        items.append(img)
        cap_style = ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=8.5, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=6)
        items.append(Paragraph(caption, cap_style))
    return items


def _arrow(d: Drawing, x1: float, y1: float, x2: float, y2: float, color=EMERALD) -> None:
    d.add(Line(x1, y1, x2 - 4, y2, strokeColor=color, strokeWidth=1.5))
    d.add(Polygon([x2 - 5, y2 + 3.5, x2, y2, x2 - 5, y2 - 3.5], fillColor=color, strokeColor=color))


def _box(d: Drawing, x: float, y: float, w: float, h: float, title: str, sub: str, fill=EMERALD_LIGHT, border=EMERALD, title_c=EMERALD) -> None:
    d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=fill, strokeColor=border, strokeWidth=1.2))
    d.add(String(x + w / 2, y + h - 13, title, fontName="Helvetica-Bold", fontSize=7.8, fillColor=title_c, textAnchor="middle"))
    d.add(String(x + w / 2, y + 6, sub, fontName="Helvetica", fontSize=6.9, fillColor=SLATE, textAnchor="middle"))


def _schema_leo_example() -> Drawing:
    """Visual flowchart of Leo's Midtown -> JFK example (18h15 vs 03h30)."""
    d = Drawing(17.6 * cm, 2.55 * cm)
    w_tot = 17.6 * cm
    d.add(Rect(0, 0, w_tot, 2.5 * cm, rx=6, ry=6, fillColor=LIGHT_GRAY, strokeColor=BORDER_GRAY, strokeWidth=0.8))
    _box(d, 10, 18, 128, 36, "Départ : Midtown -> JFK", "Infos connues avant départ", fill=colors.white, border=EMERALD)
    # Top branch
    d.add(Line(138, 42, 168, 52, strokeColor=GOLD, strokeWidth=1.3))
    _box(d, 170, 38, 175, 28, "Vendredi 18h15 (Pointe)", "Bouchons + forte demande", fill=GOLD_LIGHT, border=GOLD, title_c=GOLD)
    _arrow(d, 345, 52, 372, 52, color=GOLD)
    _box(d, 374, 38, 114, 28, "Prédiction : ~45 min", "Modèle ML (Zéro fuite)", fill=GOLD_LIGHT, border=GOLD, title_c=GOLD)
    # Bottom branch
    d.add(Line(138, 30, 168, 19, strokeColor=EMERALD, strokeWidth=1.3))
    _box(d, 170, 5, 175, 28, "Dimanche 03h30 (Fluide)", "Même chemin, routes vides", fill=EMERALD_LIGHT, border=EMERALD)
    _arrow(d, 345, 19, 372, 19, color=EMERALD)
    _box(d, 374, 5, 114, 28, "Prédiction : ~22 min", "Sans trip_distance !", fill=EMERALD_LIGHT, border=EMERALD)
    return d


def _schema_pipeline_kdd() -> Drawing:
    """7-step KDD pipeline schema with Train/Test anti-leakage barrier."""
    d = Drawing(17.6 * cm, 3.05 * cm)
    steps = [
        ("1. Collecte", "3,47M bruts", colors.white, EMERALD),
        ("2. Nettoyage", "3,23M propres", colors.white, EMERALD),
        ("3. Échantillon", "30k (MAD 0,0027)", colors.white, EMERALD),
        ("4. Split 80/20", "Anti-Fuite !", GOLD_LIGHT, GOLD),
        ("5. Clustering", "Zones 24h", EMERALD_LIGHT, EMERALD),
        ("6. Modèles ML", "HGB 3,94 min", EMERALD_LIGHT, EMERALD),
        ("7. Jury & Démo", "Validation J25-31", EMERALD_LIGHT, EMERALD),
    ]
    bw, gap = 64, 7.5
    for i, (t, s, fl, br) in enumerate(steps):
        x = 4 + i * (bw + gap)
        _box(d, x, 36, bw, 38, t, s, fill=fl, border=br, title_c=br)
        if i < len(steps) - 1:
            _arrow(d, x + bw, 55, x + bw + gap, 55, color=EMERALD)
    # Anti-leakage bar under Step 4..7
    d.add(Rect(4 + 3 * (bw + gap), 6, 4 * bw + 3 * gap, 20, rx=4, ry=4, fillColor=GOLD_LIGHT, strokeColor=GOLD, strokeWidth=1))
    d.add(String(4 + 3 * (bw + gap) + (4 * bw + 3 * gap) / 2, 13, "Barrière Anti-Fuite : Médiane, IQR et Encodage appris UNIQUEMENT sur Train (80 %)", fontName="Helvetica-Bold", fontSize=7.2, fillColor=GOLD, textAnchor="middle"))
    return d


def _schema_mnar_vs_mcar() -> Drawing:
    """Visual comparison between MCAR (random holes) and MNAR (grouped block in NYC Taxi)."""
    d = Drawing(17.6 * cm, 3.1 * cm)
    # Left box: MCAR
    d.add(Rect(2, 4, 240, 80, rx=6, ry=6, fillColor=LIGHT_GRAY, strokeColor=BORDER_GRAY, strokeWidth=1))
    d.add(String(122, 71, "MCAR : Trous au hasard (comme une tache)", fontName="Helvetica-Bold", fontSize=8.0, fillColor=SLATE, textAnchor="middle"))
    for r in range(3):
        for c in range(5):
            is_hole = (r == 0 and c == 1) or (r == 2 and c == 3)
            d.add(Rect(18 + c * 42, 44 - r * 16, 36, 12, fillColor=(GOLD_LIGHT if is_hole else colors.white), strokeColor=(GOLD if is_hole else BORDER_GRAY)))
            d.add(String(36 + c * 42, 47 - r * 16, ("NaN" if is_hole else "OK"), fontName="Helvetica-Bold", fontSize=6.5, fillColor=(GOLD if is_hole else EMERALD), textAnchor="middle"))
    # Right box: MNAR
    d.add(Rect(256, 4, 240, 80, rx=6, ry=6, fillColor=EMERALD_LIGHT, strokeColor=EMERALD, strokeWidth=1.1))
    d.add(String(376, 71, "MNAR (NYC Taxi) : 5 colonnes vides ENSEMBLE", fontName="Helvetica-Bold", fontSize=8.0, fillColor=EMERALD, textAnchor="middle"))
    for r in range(3):
        for c in range(5):
            is_hole = (r == 1)  # whole block missing together!
            d.add(Rect(272 + c * 42, 44 - r * 16, 36, 12, fillColor=(GOLD_LIGHT if is_hole else colors.white), strokeColor=(GOLD if is_hole else BORDER_GRAY)))
            d.add(String(290 + c * 42, 47 - r * 16, ("NaN" if is_hole else "OK"), fontName="Helvetica-Bold", fontSize=6.5, fillColor=(GOLD if is_hole else EMERALD), textAnchor="middle"))
    d.add(String(376, 7, "On garde la ligne + indicateur mnar_missing=1 + imputation Train", fontName="Helvetica-Bold", fontSize=6.8, fillColor=EMERALD, textAnchor="middle"))
    return d


def _schema_clustering_vs_boosting() -> Drawing:
    """Visual explanation of K-Means 24h clustering vs HistGradientBoosting sequential correction."""
    d = Drawing(17.6 * cm, 3.25 * cm)
    # Left: Clustering 24h
    d.add(Rect(2, 4, 236, 84, rx=6, ry=6, fillColor=LIGHT_GRAY, strokeColor=EMERALD, strokeWidth=1))
    d.add(String(120, 75, "Clustering 24h (K-Means : 2 aimants)", fontName="Helvetica-Bold", fontSize=8.2, fillColor=EMERALD, textAnchor="middle"))
    _box(d, 10, 32, 66, 32, "261 Zones", "h00 .. h23 (%)", fill=colors.white, border=EMERALD)
    _arrow(d, 76, 54, 108, 60, color=EMERALD)
    _arrow(d, 76, 42, 108, 28, color=GOLD)
    _box(d, 110, 46, 120, 24, "Cluster 0 : Soirée/Urbain", "112 zones · pics 18h/22h", fill=EMERALD_LIGHT, border=EMERALD)
    _box(d, 110, 12, 120, 24, "Cluster 1 : Matinal", "112 zones · pic 7h-8h", fill=GOLD_LIGHT, border=GOLD, title_c=GOLD)
    # Right: HistGradientBoosting
    d.add(Rect(248, 4, 248, 84, rx=6, ry=6, fillColor=EMERALD_LIGHT, strokeColor=EMERALD, strokeWidth=1))
    d.add(String(372, 75, "HistGradientBoosting (Correction en chaîne)", fontName="Helvetica-Bold", fontSize=8.2, fillColor=EMERALD, textAnchor="middle"))
    _box(d, 256, 26, 68, 36, "Arbre 1", "Prédit 32 min", fill=colors.white, border=EMERALD)
    _arrow(d, 324, 44, 340, 44, color=EMERALD)
    _box(d, 342, 26, 68, 36, "+ Arbre 2", "Corrige +9 min", fill=colors.white, border=EMERALD)
    _arrow(d, 410, 44, 426, 44, color=EMERALD)
    _box(d, 428, 26, 60, 36, "= 44 min", "(Réel : 45m)", fill=GOLD_LIGHT, border=GOLD, title_c=GOLD)
    d.add(String(372, 10, "Chaque arbre corrige uniquement l'erreur laissée par le précédent", fontName="Helvetica", fontSize=7.0, fillColor=SLATE, textAnchor="middle"))
    return d


def build_pdf() -> Path:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.7 * cm,
        title="Guide de Soutenance Jury — Équipe 10 NYC Taxi Data Mining",
        author="MOUSSAOUI MOAD & BENASSOU NOUSAIRE",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=22, textColor=EMERALD, leading=26, spaceAfter=6)
    s_sub = ParagraphStyle("sub", fontName="Helvetica", fontSize=11.5, textColor=MUTED, leading=16, spaceAfter=12)
    s_h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, textColor=EMERALD, leading=18, spaceBefore=10, spaceAfter=6)
    s_h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.2, textColor=SLATE, leading=15, spaceBefore=7, spaceAfter=4)
    s_body = ParagraphStyle("b", fontName="Helvetica", fontSize=9.6, textColor=SLATE, leading=14, alignment=TA_JUSTIFY, spaceAfter=5)
    s_cell = ParagraphStyle("c", fontName="Helvetica", fontSize=8.7, textColor=SLATE, leading=12)
    s_cell_b = ParagraphStyle("cb2", fontName="Helvetica-Bold", fontSize=8.7, textColor=SLATE, leading=12)

    story = []

    # ---------------- COVER / PAGE 1 ----------------
    story.append(Spacer(1, 0.4 * cm))
    banner = Table(
        [[Paragraph("<font color='white'><b>GUIDE DE SOUTENANCE JURY · MODULE DATA MINING</b></font>", ParagraphStyle("bn", fontName="Helvetica-Bold", fontSize=10, alignment=TA_CENTER))]],
        colWidths=[17.6 * cm],
    )
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), EMERALD), ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(banner)
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Comment Présenter, Expliquer les Graphiques &amp; Convaincre le Jury", s_title))
    story.append(Paragraph("Sujet : Taxis de New York (NYC Yellow Taxi 2025-01) — Équipe 10 · Binôme : MOUSSAOUI MOAD &amp; BENASSOU NOUSAIRE · 5IIRK-DDSI G3 · Encadrante : Pr. Hiba El Balbali", s_sub))

    story.append(
        _callout(
            "🎯 1. L'ACCROCHE DES 30 PREMIÈRES SECONDES (Pour capter l'attention du jury)",
            "<b>Ne commencez pas par lire le code ou les colonnes !</b> Commencez par une image concrète :<br/>"
            "<i>« Imaginez New York en janvier 2025 : plus de <b>3,47 millions de courses de taxis</b> en un seul mois. "
            "Mais ces données brutes contiennent des erreurs cachées et sont trop lourdes pour être modélisées directement. "
            "Notre objectif est double : (1) repérer quels quartiers vivent au même rythme sur 24h, et (2) prédire dès le départ "
            "combien de minutes va durer un trajet, sans jamais tricher avec des données connues à l'arrivée. »</i>",
            bg=GOLD_LIGHT,
            border=GOLD,
            title_color=GOLD,
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("2. Fil Rouge Simple pour tout le Jury (Exemple Concret)", s_h1))
    story.append(
        Paragraph(
            "Gardez toujours ce même exemple simple en tête pendant les 15 slides pour que tout le monde comprenne sans effort : "
            "<b>Léo monte dans un taxi à Midtown (Manhattan) pour aller à l'aéroport JFK.</b> "
            "S'il part un <b>vendredi à 18h15</b> (heure de pointe), le trajet dure environ <b>45 min</b>. "
            "S'il fait exactement le même chemin un <b>dimanche à 03h30</b>, il met environ <b>22 min</b>. "
            "Notre projet répond à : <i>(1) Comment regrouper Midtown, JFK et les autres quartiers selon leur horaire ?</i> "
            "et <i>(2) Comment prédire 45 min vs 22 min avant même que le taxi démarre ?</i>",
            s_body,
        )
    )
    story.append(_schema_leo_example())
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("Schéma Global du Pipeline KDD (De la Donnée Brute à la Soutenance)", s_h2))
    story.append(_schema_pipeline_kdd())
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("3. Plan d'Enchaînement Rapide des 15 Slides (Binôme)", s_h1))
    plan_rows = [
        [Paragraph("Slides", s_cell_b), Paragraph("Rôle", s_cell_b), Paragraph("Ce qu'il faut faire passer en 1 phrase", s_cell_b)],
        [Paragraph("1 – 4", s_cell_b), Paragraph("Contexte &amp; Dataset", s_cell), Paragraph("Poser les 2 questions métier, la masse (3,47 M) et le MNAR (15,54 %).", s_cell)],
        [Paragraph("5 – 6", s_cell_b), Paragraph("Nettoyage &amp; Échantillon", s_cell), Paragraph("Prouver que les anomalies sont nettoyées et que l'échantillon 30k est fidèle (MAD = 0,0027).", s_cell)],
        [Paragraph("7 – 8", s_cell_b), Paragraph("Clustering 24h", s_cell), Paragraph("Montrer que NYC se sépare nettement en 2 profils (Soirée/Urbain vs Matinal/Pendulaire, ARI = 0,98).", s_cell)],
        [Paragraph("9 – 10", s_cell_b), Paragraph("Modèles ML &amp; Facteurs", s_cell), Paragraph("Montrer que HistGradientBoosting bat la Baseline (3,94 min vs 7,21 min) grâce à la paire OD et l'heure.", s_cell)],
        [Paragraph("11 – 12", s_cell_b), Paragraph("Colab &amp; Équilibrage", s_cell), Paragraph("Prouver la maîtrise des classifieurs (XGBoost ROC-AUC = 0,978) et des 11 techniques d'équilibrage.", s_cell)],
        [Paragraph("13 – 15", s_cell_b), Paragraph("Limites &amp; Démo Live", s_cell), Paragraph("Montrer la maturité scientifique (limites honnêtes) et conclure par la démo Streamlit en direct.", s_cell)],
    ]
    story.append(_styled_table(plan_rows, [2.2 * cm, 4.0 * cm, 11.4 * cm]))

    story.append(PageBreak())

    # ---------------- PAGE 2: DATASET PROBLEMS & FIXES + FIG 1 ----------------
    story.append(Paragraph("4. Problèmes Trouvés dans le Dataset &amp; Comment On Les a Corrigés (Slides 4 – 5)", s_h1))
    prob_rows = [
        [Paragraph("Problème détecté", s_cell_b), Paragraph("Exemple concret", s_cell_b), Paragraph("Correction appliquée (Pipeline)", s_cell_b)],
        [Paragraph("Volume massif (3 475 226 lignes)", s_cell_b), Paragraph("Trop lourd pour entraîner 8 modèles ML en direct.", s_cell), Paragraph("Moteur Polars rapide + échantillonnage stratifié 30k justifié par MAD.", s_cell)],
        [Paragraph("Durées &amp; distances impossibles", s_cell_b), Paragraph("Durées ≤ 0 min, distances ≤ 0, vitesses &gt; 80 mph (erreurs GPS).", s_cell), Paragraph("Règles physiques fixes : durée ]1;180] min, distance ]0;100] mi, vitesse ]0,5;80] mph.", s_cell)],
        [Paragraph("Codes sentinelles déguisés", s_cell_b), Paragraph("RatecodeID = 99 ou passenger_count = 0 (faux zéros).", s_cell), Paragraph("Conversion explicite en NaN propres avant l'étape d'imputation.", s_cell)],
        [Paragraph("Valeurs manquantes MNAR (15,54 %)", s_cell_b), Paragraph("~540 000 courses (payment_type=0) manquent ensemble sur 5 colonnes.", s_cell), Paragraph("On NE supprime PAS : création d'un indicateur MNAR + imputation sur Train seul.", s_cell)],
        [Paragraph("Valeurs extrêmes asymétriques", s_cell_b), Paragraph("Quelques trajets très longs tirent la moyenne vers le haut.", s_cell), Paragraph("Utilisation de la Médiane et capping IQR appris uniquement sur X_train.", s_cell)],
        [Paragraph("Risque de Data Leakage (Fuite)", s_cell_b), Paragraph("Utiliser trip_distance (connue à l'arrivée) pour prédire au départ.", s_cell), Paragraph("Split 80/20 AVANT toute statistique + séparation stricte Pré-départ vs A posteriori.", s_cell)],
    ]
    story.append(_styled_table(prob_rows, [4.6 * cm, 6.2 * cm, 6.8 * cm]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(_schema_mnar_vs_mcar())
    story.append(Spacer(1, 0.25 * cm))

    story.extend(_embed_figure("fig1_audit_nettoyage_color.png", "Slide 5 — Figure 1 : Audit Qualité 6 Dimensions (à gauche) et Entonnoir de Nettoyage Polars (à droite)."))
    story.append(
        _callout(
            "🗣️ Comment expliquer la Figure 1 au jury + Enchaînement vers Slide 6",
            "<b>1. Pointez le graphe A (à gauche) :</b> <i>« Avant de toucher aux données, nous auditons 6 dimensions qualité : l'unicité et l'actualité sont à 100 %, seule la complétude descend à 96,11 % à cause du bloc MNAR. »</i><br/>"
            "<b>2. Pointez le graphe B (à droite) :</b> <i>« Notre entonnoir Polars applique des filtres physiques reproductibles et conserve 3,23 millions de trajets propres, soit 93 % du jeu initial. »</i><br/>"
            "<b>3. Phrase de transition :</b> <i>« Maintenant, comment passer de 3,23 millions de courses à un échantillon exploitable sans perdre le rythme horaire de New York ? »</i>",
        )
    )

    story.append(PageBreak())

    # ---------------- PAGE 3: SAMPLING FIG 2 + CLUSTERING EXPLAINED ----------------
    story.append(Paragraph("5. Justifier l'Échantillonnage &amp; Comprendre la Figure 2 (Slide 6)", s_h1))
    story.extend(_embed_figure("fig2_echantillonnage_mad_color.png", "Slide 6 — Figure 2 : Comparaison de l'erreur temporelle MAD (A) et couverture des zones NYC (B)."))
    story.append(
        _callout(
            "🗣️ Comment expliquer la Figure 2 au jury + Enchaînement vers Slide 7",
            "<b>1. Définition simple de la MAD :</b> <i>« La MAD mesure l'écart moyen entre les heures de l'échantillon et les vraies heures de tout New York. Plus la barre est basse, plus c'est fidèle. »</i><br/>"
            "<b>2. Pointez la 3e paire de barres :</b> <i>« L'échantillonnage Stratifié (Heure × Jour) obtient une MAD quasi nulle (0,0027 pt %) tout en couvrant 86,5 % des zones de la ville (graphe B), alors que le tirage par grappes ne couvre que 16,5 % des zones. »</i><br/>"
            "<b>3. Phrase de transition :</b> <i>« Sur cette base saine et séparée 80/20 sans fuite, répondons d'abord à la Question 1 : quelles zones ont des profils horaires similaires ? »</i>",
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("6. Les 4 Modèles de Clustering Expliqués Simplement (Slide 7)", s_h1))
    story.append(Paragraph("Chaque quartier (≥ 30 courses) est résumé par <b>24 chiffres</b> : le % de ses départs à 00h, 01h, ..., 23h. Exemple : si Midtown a 10 % de ses taxis à 18h et 1 % à 4h, c'est sa « signature horaire ».", s_body))
    clust_rows = [
        [Paragraph("Algorithme", s_cell_b), Paragraph("Explication simple (comme à un débutant)", s_cell_b), Paragraph("Exemple concret &amp; rôle dans notre projet", s_cell_b)],
        [Paragraph("K-Means (Retenu)", s_cell_b), Paragraph("Place K « aimants » (centres) et regroupe chaque quartier autour du profil le plus proche.", s_cell), Paragraph("Sépare nettement Cluster 0 (Soirée/Urbain) et Cluster 1 (Matinal/Pendulaire). ARI = 0,98.", s_cell)],
        [Paragraph("CAH", s_cell_b), Paragraph("Fusionne les deux quartiers les plus ressemblants, puis les suivants, comme un arbre généalogique.", s_cell), Paragraph("Confirme via le dendrogramme que les quartiers forment bien 2 grandes familles.", s_cell)],
        [Paragraph("DBSCAN", s_cell_b), Paragraph("Regroupe les quartiers denses et met à part (bruit = -1) ceux qui ont un horaire vraiment bizarre.", s_cell), Paragraph("Détecte automatiquement les zones atypiques (ex. certaines zones d'aéroports ou périphériques).", s_cell)],
        [Paragraph("GMM", s_cell_b), Paragraph("Au lieu de dire « 100 % groupe A », donne un pourcentage d'appartenance (ex. 70 % A, 30 % B).", s_cell), Paragraph("Nuance les quartiers mixtes actifs autant en journée qu'en soirée.", s_cell)],
    ]
    story.append(_styled_table(clust_rows, [3.2 * cm, 7.2 * cm, 7.2 * cm]))

    story.append(PageBreak())

    # ---------------- PAGE 4: FIG 3 + ML MODELS EXPLAINED ----------------
    story.append(Paragraph("7. Expliquer les Courbes de Clustering — Figure 3 (Slide 8)", s_h1))
    story.extend(_embed_figure("fig3_clustering_zones_24h_color.png", "Slide 8 — Figure 3 : Profils horaires 24h des 2 clusters (A) et choix de K via Coude & Silhouette (B)."))
    story.append(
        _callout(
            "🗣️ Comment expliquer la Figure 3 au jury + Enchaînement vers Slide 9",
            "<b>1. Pointez la courbe orange (Cluster 1) :</b> <i>« Ces 112 zones ont un pic très fort le matin entre 6h et 9h (profil matinal/pendulaire, trajets plus longs de 31,1 min en moyenne). »</i><br/>"
            "<b>2. Pointez la courbe verte (Cluster 0) :</b> <i>« Ces 112 zones (3,12 M de courses) restent actives tout l'après-midi avec des pics à 15h, 18h et 22h (profil urbain/soirée, 19,1 min en moyenne). »</i><br/>"
            "<b>3. Pointez le graphe B :</b> <i>« Le Coude et la Silhouette confirment K=2 ou 3, avec une stabilité exceptionnelle (ARI = 0,98). Passons maintenant à la Question 2 : comment prédire la durée d'un trajet ? »</i>",
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("8. Les Modèles ML de Prédiction Expliqués avec Exemples (Slides 9 – 10)", s_h1))
    story.append(_schema_clustering_vs_boosting())
    story.append(Spacer(1, 0.2 * cm))
    ml_rows = [
        [Paragraph("Modèle", s_cell_b), Paragraph("Comment il réfléchit (image simple)", s_cell_b), Paragraph("Résultat observé &amp; intérêt", s_cell_b)],
        [Paragraph("Baseline Médiane", s_cell_b), Paragraph("Répond toujours la médiane (~12 min) sans regarder le trajet.", s_cell), Paragraph("MAE = 7,21 min. C'est le « niveau zéro » que nos modèles doivent battre.", s_cell)],
        [Paragraph("Linéaire / Ridge / Lasso", s_cell_b), Paragraph("Additionne des points : +X min si aéroport, +Y min si 18h. Ridge calme les excès, Lasso trie l'inutile.", s_cell), Paragraph("MAE = 4,56 min (Au départ). Rapide et simple mais rate les courbes non-linéaires.", s_cell)],
        [Paragraph("k-NN Régression", s_cell_b), Paragraph("Cherche les k trajets passés qui ressemblent le plus à celui de Léo et fait la moyenne.", s_cell), Paragraph("MAE = 3,83 min (A posteriori). Intuitif mais plus lent sur gros volumes.", s_cell)],
        [Paragraph("SVR (LinearSVR)", s_cell_b), Paragraph("Trace une ligne tolérante dans un couloir ±ε sans se laisser perturber par 2-3 gros bouchons.", s_cell), Paragraph("MAE = 3,65 min (A posteriori). Robuste aux valeurs extrêmes.", s_cell)],
        [Paragraph("Arbre de Régression", s_cell_b), Paragraph("Pose des questions Oui/Non : « Heure de pointe ? » → « Zone aéroport ? » → « 42 min ».", s_cell), Paragraph("MAE = 4,37 min (Au départ). Très lisible mais un seul arbre fait des erreurs.", s_cell)],
        [Paragraph("Random Forest", s_cell_b), Paragraph("Fait voter des dizaines d'arbres différents et prend leur moyenne.", s_cell), Paragraph("MAE = 3,11 min, R² = 0,790 (A posteriori). Très stable.", s_cell)],
        [Paragraph("HistGradientBoosting ★", s_cell_b), Paragraph("Un arbre fait une estimation, le 2e corrige ses erreurs, le 3e corrige le reste, etc.", s_cell), Paragraph("MEILLEUR : MAE = 3,94 min (R² = 0,693) au départ ; 3,03 min (R² = 0,799) avec distance.", s_cell)],
    ]
    story.append(_styled_table(ml_rows, [3.6 * cm, 7.6 * cm, 6.4 * cm]))

    story.append(PageBreak())

    # ---------------- PAGE 5: FIG 4 + FIG 6 + COLAB + Q&A ----------------
    story.append(Paragraph("9. Expliquer les Performances &amp; Facteurs Clés (Slides 10 – 13)", s_h1))
    story.extend(_embed_figure("fig4_modeles_duree_color.png", "Slide 10 — Figure 4 : Comparaison des modèles Au Départ (A, zéro fuite) et A Posteriori (B, 8 modèles)."))
    story.extend(_embed_figure("fig6_importance_variables_color.png", "Slide 11 — Figure 6 : Variables les plus utiles pour prédire la durée."))
    story.append(
        _callout(
            "🗣️ Comment expliquer Figures 4 &amp; 6 + Slides Colab (12 – 13) au jury",
            "<b>• Figure 4 (Modèles) :</b> <i>« Au départ (sans connaître la distance), HistGradientBoosting descend à 3,94 min d'erreur moyenne contre 7,21 min pour la baseline — soit près de 2× plus précis. Avec la distance (a posteriori), il atteint R² = 0,799 et MAE = 3,03 min. »</i><br/>"
            "<b>• Figure 6 (De quoi dépend la durée ?) :</b> <i>« Au départ, ce qui compte le plus est le fournisseur/tarif, la paire Origine–Destination (pu_do_pair_te), les zones et l'heure. Dès qu'on ajoute la distance, trip_distance passe naturellement n°1. »</i><br/>"
            "<b>• Slides 12–13 (Colab Classification 20 000 trajets) :</b> <i>« Sur la classification, XGBoost atteint ROC-AUC = 0,978 et PR-AUC = 0,803 (F1 = 82,9 %). Le benchmark des 11 techniques d'équilibrage montre que Tomek Links (F1 = 0,8204) égale le modèle sans équilibrage (0,8203) : inutile de sur-échantillonner artificiellement ici. »</i>",
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("10. Réponses Prêtes aux 4 Questions Pièges du Jury", s_h1))
    qa_rows = [
        [Paragraph("Question du jury", s_cell_b), Paragraph("Réponse courte et convaincante", s_cell_b)],
        [Paragraph("1. Pourquoi ne pas tout entraîner sur les 3,47 M de lignes ?", s_cell), Paragraph("Le sujet impose un échantillonnage justifié : 30 000 lignes stratifiées donnent MAD = 0,0027 pt % (fidélité quasi parfaite) tout en permettant de comparer 8 modèles en quelques secondes.", s_cell)],
        [Paragraph("2. Pourquoi enlever trip_distance dans le modèle principal ?", s_cell), Paragraph("Parce qu'au départ d'une course, on ne connaît pas encore la distance finale du compteur ! L'inclure serait une fuite de données (Data Leakage).", s_cell)],
        [Paragraph("3. C'est quoi le MNAR et pourquoi ne pas supprimer ces lignes ?", s_cell), Paragraph("Missing Not At Random : 540k courses manquent ensemble sur 5 colonnes pour une cause métier. Les supprimer biaiserait l'étude ; on garde un drapeau MNAR + imputation sur Train seul.", s_cell)],
        [Paragraph("4. Quelles sont les limites de votre travail ?", s_cell), Paragraph("Données limitées à un mois d'hiver (2025-01), sans météo ni trafic temps réel, et l'importance des variables mesure la prédiction, pas la causalité.", s_cell)],
    ]
    story.append(_styled_table(qa_rows, [6.2 * cm, 11.4 * cm]))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_pdf()
    print(f"Generated: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
