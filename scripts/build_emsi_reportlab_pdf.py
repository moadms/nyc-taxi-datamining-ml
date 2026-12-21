"""Generate the EMSI Fil Rouge multi-page academic PDF report using ReportLab Platypus."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.clustering import build_hourly_zone_profiles, compute_cluster_stability_ari, run_zone_clustering
from src.config import ARTIFACTS_DIR, PROJECT_META, resolve_parquet_path
from src.course_catalog import COURSE_SECTIONS
from src.data_engineering import compare_sampling_methods, load_clean_polars

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures_color"
OUT_PDF = REPORTS_DIR / "Rapport_Projet_Fil_Rouge_Equipe10.pdf"

EMSI_GREEN = colors.HexColor("#007A33")
EMSI_PASTEL = colors.HexColor("#E8F3EC")
EMSI_GRAY_BG = colors.HexColor("#F5F7F5")
EMSI_BORDER = colors.HexColor("#D1D5DB")
AMBER_BG = colors.HexColor("#FEF3C7")
AMBER_ACCENT = colors.HexColor("#D97706")
TEXT_DARK = colors.HexColor("#111111")
TEXT_MUTED = colors.HexColor("#555555")


def _draw_cover_canvas(canvas, doc):
    """Draw the exact EMSI cover page frame (left vertical green bar + pastel bottom band)."""
    canvas.saveState()
    w, h = A4
    # Left full-height green stripe
    canvas.setFillColor(EMSI_GREEN)
    canvas.rect(0, 0, 12 * mm, h, stroke=0, fill=1)
    # Bottom pastel band
    canvas.setFillColor(EMSI_PASTEL)
    canvas.rect(12 * mm, 0, w - 12 * mm, 28 * mm, stroke=0, fill=1)
    canvas.setFont("Helvetica-Bold", 11)
    canvas.setFillColor(EMSI_GREEN)
    canvas.drawCentredString((w + 12 * mm) / 2, 13 * mm, "Année universitaire 2026 – 2027")
    canvas.restoreState()


def _draw_body_canvas(canvas, doc):
    """Draw running EMSI header and footer on body pages."""
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(EMSI_BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(18 * mm, h - 16 * mm, w - 18 * mm, h - 16 * mm)
    canvas.line(18 * mm, 16 * mm, w - 18 * mm, 16 * mm)

    canvas.setFont("Helvetica-Bold", 8.5)
    canvas.setFillColor(EMSI_GREEN)
    canvas.drawString(18 * mm, h - 13 * mm, "EMSI · 5IIRK-DDSI G3")

    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawRightString(w - 18 * mm, h - 13 * mm, "Taxis de New York — Équipe 10")
    canvas.drawString(18 * mm, 11 * mm, "Data Mining · Équipe 10 · 2026–2027")
    canvas.drawRightString(w - 18 * mm, 11 * mm, f"Page {doc.page - 1}")
    canvas.restoreState()


def _make_table(headers: list[str], rows: list[list[str]], col_widths=None, style_cell=None) -> Table:
    cell_style = style_cell or ParagraphStyle(
        "tblcell", fontName="Helvetica", fontSize=8.5, leading=11, textColor=TEXT_DARK
    )
    hdr_style = ParagraphStyle(
        "tblhdr", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=colors.white
    )
    data = [[Paragraph(str(h), hdr_style) for h in headers]]
    for r in rows:
        data.append([Paragraph(str(c), cell_style) for c in r])

    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), EMSI_GREEN),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, EMSI_GRAY_BG]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, EMSI_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return t


def _callout_box(title: str, body_html: str, bg_color, border_color, title_color, s_body) -> Table:
    p_title = Paragraph(
        f"<b>{title}</b>",
        ParagraphStyle("ct", fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=title_color, spaceAfter=3),
    )
    p_body = Paragraph(body_html, s_body)
    t = Table([[p_title], [p_body]], colWidths=[174 * mm])
    t.setStyle(
        TableStyle(
            [
                ("NOSPLIT", (0, 0), (-1, -1)),
                ("BACKGROUND", (0, 0), (-1, -1), bg_color),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, border_color),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return t


def _diagram_crisp() -> Drawing:
    d = Drawing(490, 74)
    steps = [
        ("1", "Compréhension", "du sujet NYC"),
        ("2", "Collecte &", "Audit Qualité 6D"),
        ("3", "Nettoyage, MAD", "& Split 80/20"),
        ("4", "Clustering 24h", "& Modèles ML"),
        ("5", "Évaluation,", "Limites & Déploi."),
    ]
    x = 4
    for idx, (num, l1, l2) in enumerate(steps):
        d.add(Rect(x, 14, 84, 42, rx=4, ry=4, fillColor=colors.white, strokeColor=EMSI_GREEN, strokeWidth=1.5))
        d.add(Circle(x + 8, 56, 7.5, fillColor=EMSI_GREEN, strokeColor=EMSI_GREEN))
        d.add(String(x + 8, 52.5, num, textAnchor="middle", fontName="Helvetica-Bold", fontSize=8, fillColor=colors.white))
        d.add(String(x + 42, 38, l1, textAnchor="middle", fontName="Helvetica-Bold", fontSize=8, fillColor=TEXT_DARK))
        d.add(String(x + 42, 24, l2, textAnchor="middle", fontName="Helvetica", fontSize=7.5, fillColor=TEXT_MUTED))
        if idx < 4:
            ax = x + 85
            d.add(Line(ax, 35, ax + 11, 35, strokeColor=EMSI_GREEN, strokeWidth=1.5))
            d.add(Polygon([ax + 10, 32, ax + 15, 35, ax + 10, 38], fillColor=EMSI_GREEN, strokeColor=EMSI_GREEN))
        x += 100
    return d


def _diagram_pipeline() -> Drawing:
    d = Drawing(490, 92)
    d.add(Rect(4, 52, 102, 32, rx=4, ry=4, fillColor=EMSI_PASTEL, strokeColor=EMSI_GREEN, strokeWidth=1))
    d.add(String(55, 70, "Parquet TLC 2025-01", textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.8))
    d.add(String(55, 58, "3 475 226 × 20 col.", textAnchor="middle", fontName="Helvetica", fontSize=7))

    d.add(Rect(4, 10, 102, 32, rx=4, ry=4, fillColor=EMSI_PASTEL, strokeColor=EMSI_GREEN, strokeWidth=1))
    d.add(String(55, 28, "Lookup Zones TLC", textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.8))
    d.add(String(55, 16, "261+ quartiers NYC", textAnchor="middle", fontName="Helvetica", fontSize=7))

    d.add(Line(106, 68, 130, 48, strokeColor=EMSI_GREEN, strokeWidth=1.3))
    d.add(Line(106, 26, 130, 46, strokeColor=EMSI_GREEN, strokeWidth=1.3))

    d.add(Rect(132, 30, 100, 34, rx=4, ry=4, fillColor=EMSI_GREEN, strokeColor=EMSI_GREEN))
    d.add(String(182, 49, "Audit & Nettoyage %", textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.8, fillColor=colors.white))
    d.add(String(182, 37, "Polars (3,23M saines)", textAnchor="middle", fontName="Helvetica", fontSize=7, fillColor=EMSI_PASTEL))
    d.add(Line(232, 47, 252, 47, strokeColor=EMSI_GREEN, strokeWidth=1.5))

    d.add(Rect(254, 30, 100, 34, rx=4, ry=4, fillColor=EMSI_GREEN, strokeColor=EMSI_GREEN))
    d.add(String(304, 49, "MAD & Split 80/20", textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.8, fillColor=colors.white))
    d.add(String(304, 37, "Fit sur X_train seul", textAnchor="middle", fontName="Helvetica", fontSize=7, fillColor=EMSI_PASTEL))

    d.add(Line(354, 52, 378, 68, strokeColor=EMSI_GREEN, strokeWidth=1.3))
    d.add(Line(354, 42, 378, 26, strokeColor=EMSI_GREEN, strokeWidth=1.3))

    d.add(Rect(380, 52, 108, 32, rx=4, ry=4, fillColor=colors.white, strokeColor=TEXT_DARK, strokeWidth=1))
    d.add(String(434, 70, "Clustering 24h (Ch. 6)", textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.8))
    d.add(String(434, 58, "K-Means, CAH, DBSCAN, GMM", textAnchor="middle", fontName="Helvetica", fontSize=6.8))

    d.add(Rect(380, 10, 108, 32, rx=4, ry=4, fillColor=colors.white, strokeColor=TEXT_DARK, strokeWidth=1))
    d.add(String(434, 28, "Durée ML (Ch. 5 & 4)", textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.8))
    d.add(String(434, 16, "8 Modèles + Importance", textAnchor="middle", fontName="Helvetica", fontSize=6.8))
    return d


def build_pdf() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    audit = json.loads((ARTIFACTS_DIR / "data_quality_audit.json").read_text(encoding="utf-8"))
    pre_sum = json.loads((ARTIFACTS_DIR / "regression_duration_pretrip" / "summary.json").read_text(encoding="utf-8"))
    post_sum = json.loads((ARTIFACTS_DIR / "regression_duration_posttrip" / "summary.json").read_text(encoding="utf-8"))
    pq_path = resolve_parquet_path()
    if pq_path is None:
        raise FileNotFoundError("Dataset de référence introuvable.")

    df_pl, clean_log = load_clean_polars(pq_path, filter_credit_card=False)
    pop_sample_ref = df_pl.sample(n=min(100000, df_pl.height), seed=42).to_pandas()
    sampling_df = compare_sampling_methods(
        pop_sample_ref, pop_sample_ref["duration_min"], n_samples=20000, cluster_col="PULocationID", random_state=42
    )
    profiles_df, _ = build_hourly_zone_profiles(df_pl, min_trips=50, norm_mode="l1_pct")
    clust_res = run_zone_clustering(profiles_df, algorithm="kmeans", n_clusters=2, scale_method="standard")
    ari_rows = compute_cluster_stability_ari(df_pl, ref_threshold=30, alt_thresholds=(50, 100), n_clusters=2)
    del df_pl

    anom = audit["anomalies"]
    pre_m = pre_sum["metrics"]
    post_m = post_sum["metrics"]

    styles = getSampleStyleSheet()
    s_body = ParagraphStyle("BodyJ", parent=styles["Normal"], fontName="Times-Roman", fontSize=10.5, leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
    s_h1 = ParagraphStyle("ChapH1", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=TEXT_DARK, spaceAfter=6)
    s_h2 = ParagraphStyle("SecH2", fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=EMSI_GREEN, spaceBefore=10, spaceAfter=5)
    s_h3 = ParagraphStyle("SecH3", fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=TEXT_DARK, spaceBefore=7, spaceAfter=4)
    s_cap = ParagraphStyle("FigCap", fontName="Helvetica", fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=TEXT_MUTED, spaceAfter=10)
    s_badge = ParagraphStyle("ChapBadge", fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=colors.white)

    doc = BaseDocTemplate(str(OUT_PDF), pagesize=A4)
    cover_frame = Frame(24 * mm, 30 * mm, A4[0] - 42 * mm, A4[1] - 48 * mm, id="cover")
    body_frame = Frame(18 * mm, 20 * mm, A4[0] - 36 * mm, A4[1] - 40 * mm, id="body")
    doc.addPageTemplates(
        [
            PageTemplate(id="Cover", frames=[cover_frame], onPage=_draw_cover_canvas),
            PageTemplate(id="Body", frames=[body_frame], onPage=_draw_body_canvas),
        ]
    )

    def _chap_header(badge_txt: str, title_txt: str) -> list:
        badge_tbl = Table([[Paragraph(badge_txt, s_badge)]], colWidths=[28 * mm])
        badge_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), EMSI_GREEN),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        rule = Table([[""]], colWidths=[174 * mm], rowHeights=[1.5])
        rule.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1.8, EMSI_GREEN)]))
        return [badge_tbl, Spacer(1, 5), Paragraph(title_txt, s_h1), rule, Spacer(1, 8)]

    def _plain_header(title_txt: str) -> list:
        rule = Table([[""]], colWidths=[174 * mm], rowHeights=[1.5])
        rule.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1.8, EMSI_GREEN)]))
        return [Paragraph(title_txt, s_h1), rule, Spacer(1, 8)]

    story: list = []

    # --- COVER PAGE ---
    hdr_tbl = Table(
        [
            [
                Paragraph("<b><font color='#007A33' size=14>EMSI</font></b> &nbsp; <font color='#007A33' size=9><b>ÉCOLE MAROCAINE DES SCIENCES DE L'INGÉNIEUR</b></font><br/><font color='#666666' size=7.5><i>Membre de HONORIS UNITED UNIVERSITIES</i></font>", styles["Normal"]),
                Paragraph("<font color='#555555' size=8.5>École Marocaine des Sciences de l'Ingénieur<br/>Filière Ingénierie Informatique et Réseaux<br/><b>5<sup>e</sup> année · 5IIRK-DDSI G3</b></font>", ParagraphStyle("fr", alignment=TA_RIGHT)),
            ]
        ],
        colWidths=[102 * mm, 66 * mm],
    )
    story.append(hdr_tbl)
    story.append(Spacer(1, 24 * mm))
    story.append(Paragraph("<b><font color='#007A33' size=10>RAPPORT DE PROJET FIL ROUGE · MODULE DATA MINING</font></b>", styles["Normal"]))
    story.append(Spacer(1, 4))
    rule_cov = Table([[""]], colWidths=[168 * mm], rowHeights=[2])
    rule_cov.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 2.2, EMSI_GREEN)]))
    story.append(rule_cov)
    story.append(Spacer(1, 10))
    story.append(Paragraph(PROJECT_META["sujet"], ParagraphStyle("covT", fontName="Helvetica-Bold", fontSize=28, leading=32, textColor=TEXT_DARK)))
    story.append(Spacer(1, 8))
    story.append(Paragraph(PROJECT_META["descriptif"], ParagraphStyle("covS", fontName="Helvetica", fontSize=12, leading=16, textColor=TEXT_MUTED)))
    story.append(Spacer(1, 12))
    rule_thin = Table([[""]], colWidths=[168 * mm], rowHeights=[1])
    rule_thin.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.9, EMSI_GREEN)]))
    story.append(rule_thin)
    story.append(Spacer(1, 14 * mm))

    ppl_tbl = Table(
        [
            [
                Paragraph("<b><font color='#007A33' size=9>RÉALISÉ PAR</font></b><br/><br/><b>MOUSSAOUI MOAD</b><br/><b>BENASSOU NOUSAIRE</b><br/><font color='#666666' size=9>Équipe 10 · Binôme</font>", ParagraphStyle("p1", leading=14)),
                Paragraph("<b><font color='#007A33' size=9>ENCADRÉ PAR</font></b><br/><br/><b>Pr. Hiba El Balbali</b><br/><font color='#666666' size=9>Responsable du module Data Mining</font>", ParagraphStyle("p2", alignment=TA_RIGHT, leading=14)),
            ]
        ],
        colWidths=[84 * mm, 84 * mm],
    )
    story.append(ppl_tbl)
    story.append(Spacer(1, 30 * mm))
    story.append(Paragraph("<b>Sources de données :</b> NYC TLC Yellow Taxi Trip Records (<code>yellow_tripdata_2025-01</code>, 3,47M courses)", ParagraphStyle("cm1", fontName="Helvetica", fontSize=9, leading=13)))
    story.append(Paragraph("<b>Outils :</b> Python (Polars, pandas, scikit-learn), Streamlit, Google Colab, ReportLab", ParagraphStyle("cm2", fontName="Helvetica", fontSize=9, leading=13)))

    story.append(NextPageTemplate("Body"))
    story.append(PageBreak())

    # --- REMERCIEMENTS ---
    story += _plain_header("Remerciements")
    story.append(Paragraph("Nous tenons à exprimer notre sincère gratitude à <b>Pr. Hiba El Balbali</b>, responsable du module Data Mining, pour la qualité de son enseignement, la clarté du cadrage de ce projet fil rouge et la pertinence de ses orientations méthodologiques, notamment sur l'échantillonnage probabiliste et la prévention rigoureuse des fuites de données.", s_body))
    story.append(Paragraph("Nos remerciements s'adressent également à l'ensemble du corps professoral de la filière Ingénierie Informatique et Réseaux de l'<b>École Marocaine des Sciences de l'Ingénieur (EMSI)</b>, ainsi qu'à la <b>NYC Taxi &amp; Limousine Commission (TLC)</b> pour la mise à disposition ouverte des données de mobilité.", s_body))
    story.append(PageBreak())

    # --- RESUME & ABSTRACT ---
    story += _plain_header("Résumé")
    story.append(Paragraph("Ce projet examine comment exploiter un jeu de données massif de mobilité urbaine (<b>3 475 226</b> trajets de taxis jaunes à New York en janvier 2025) pour identifier des zones aux profils horaires similaires et modéliser la durée d'un trajet sans fuite de données.", s_body))
    story.append(Paragraph("L'audit qualité sous Polars met en évidence <b>2 051</b> durées ≤ 0 min, <b>90 893</b> distances ≤ 0, <b>66 619</b> codes sentinelles et <b>540 149</b> trajets Flex Fare (15,54 %) présentant cinq champs manquants structurés (MNAR). Après un nettoyage déterministe paramétrable conservant <b>3 232 342</b> courses (93,01 %), quatre tirages probabilistes sont comparés via l'écart MAD ; l'échantillonnage stratifié (heure × jour) obtient la meilleure fidélité temporelle (<b>0,0027</b> pt %).", s_body))
    story.append(Paragraph("Le regroupement non supervisé sur 24 heures (K-Means, CAH, DBSCAN, GMM) dégage deux profils urbains majeurs (Matinal pendulaire 6h–10h vs Soirée/Mixte 17h–23h) avec une stabilité <b>ARI = 0,9821</b>. Huit modèles supervisés du cours sont comparés après séparation stricte Train/Test : <code>HistGradientBoosting</code> atteint <b>MAE = 3,937 min</b> dès le départ (sans distance) et <b>3,028 min</b> a posteriori.", s_body))
    story.append(Paragraph("<b>Mots-clés :</b> taxis de New York · échantillonnage stratifié · MAD · qualité des données · clustering horaire 24h · modélisation de durée.", s_body))
    story.append(Spacer(1, 10))
    story += _plain_header("Abstract")
    story.append(Paragraph("This project investigates how large-scale open urban mobility records (<b>3,475,226</b> NYC Yellow Taxi trips in January 2025) can group city zones by hourly departure profiles and predict trip duration without data leakage. Full-volume Polars auditing detects <b>2,051</b> non-positive durations, <b>90,893</b> non-positive distances, <b>66,619</b> sentinel codes, and <b>540,149</b> structured MNAR Flex Fare rows (15.54%).", s_body))
    story.append(Paragraph("Deterministic cleaning retains <b>3,232,342</b> valid trips (93.01%). Stratified sampling (hour × weekday) outperforms simple random, systematic, and cluster sampling with a temporal MAD of <b>0.0027</b> percentage points. Unsupervised 24-hour zone clustering identifies morning commuter versus evening/mixed urban profiles (<b>ARI = 0.9821</b>), while eight leak-free ML models predict pre-trip duration down to <b>3.937 min MAE</b>.", s_body))
    story.append(PageBreak())

    # --- ABREVIATIONS & TABLE DES MATIERES ---
    story += _plain_header("Liste des abréviations")
    story.append(_make_table(["Sigle", "Signification"], [
        ["<b>ARI</b>", "Adjusted Rand Index (indice de stabilité entre partitions)"],
        ["<b>CAH</b>", "Classification Ascendante Hiérarchique (critère de Ward)"],
        ["<b>CRISP-DM / KDD</b>", "Cross-Industry Standard Process for Data Mining / Knowledge Discovery in Databases"],
        ["<b>DBSCAN</b>", "Density-Based Spatial Clustering of Applications with Noise"],
        ["<b>EMSI</b>", "École Marocaine des Sciences de l'Ingénieur"],
        ["<b>GMM</b>", "Gaussian Mixture Model (Mélange Gaussien, critère BIC)"],
        ["<b>HGB</b>", "HistGradientBoosting (arbres séquentiels basés sur histogrammes)"],
        ["<b>IQR</b>", "Interquartile Range (écart interquartile Q3 − Q1)"],
        ["<b>k-NN</b>", "k-Nearest Neighbors (k plus proches voisins)"],
        ["<b>MAD</b>", "Mean Absolute Difference (écart absolu moyen de représentativité)"],
        ["<b>MAE / RMSE</b>", "Mean Absolute Error / Root Mean Squared Error (en minutes)"],
        ["<b>MNAR</b>", "Missing Not At Random (absence structurée liée à une cause métier)"],
        ["<b>OD</b>", "Paire Origine–Destination (PULocationID_DOLocationID)"],
        ["<b>SMOTE / ADASYN</b>", "Techniques de suréchantillonnage synthétique des classes minoritaires"],
        ["<b>SVR / SVM</b>", "Support Vector Regression / Support Vector Machine"],
        ["<b>TLC</b>", "New York City Taxi &amp; Limousine Commission"],
    ], col_widths=[36 * mm, 138 * mm]))
    story.append(PageBreak())

    # --- INTRODUCTION GENERALE ---
    story += _plain_header("Introduction générale")
    story.append(Paragraph("Les métropoles modernes génèrent quotidiennement des millions de traces de mobilité qui éclairent l'organisation réelle de l'espace urbain. À New York, les taxis jaunes assurent plus de trois millions de trajets mensuels reliant quartiers d'affaires, zones résidentielles, pôles culturels et aéroports internationaux.", s_body))
    story.append(Paragraph("Ce rapport présente le projet fil rouge de l'<b>Équipe 10</b> du module Data Mining, consacré au sujet <b>« Taxis de New York »</b>, autour de la problématique suivante :", s_body))
    story.append(_callout_box("Problématique officielle", f"<i>{PROJECT_META['problematique']}</i>", EMSI_GRAY_BG, EMSI_GREEN, EMSI_GREEN, s_body))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Le rapport suit rigoureusement les étapes du processus KDD et s'organise en six chapitres : le <b>chapitre 1</b> fixe les objectifs et l'architecture ; le <b>chapitre 2</b> décrit le jeu de données de référence ; le <b>chapitre 3</b> expose le contrôle qualité et le nettoyage paramétrable ; le <b>chapitre 4</b> justifie l'échantillonnage par MAD et la méthodologie sans fuite ; le <b>chapitre 5</b> interprète les clusters horaires 24h et les modèles ML ; le <b>chapitre 6</b> discute les limites et recommandations.", s_body))
    story.append(PageBreak())

    # --- CHAPITRE 1 ---
    story += _chap_header("Chapitre 1", "Cadrage du projet")
    story.append(Paragraph("1.1 Objectifs", s_h2))
    story.append(_make_table(["N°", "Objectif", "Critère de réussite"], [
        ["O1", "Auditer et nettoyer le volume brut", "6 dimensions qualité mesurées ; règles fixes et seuils % traçables via Polars"],
        ["O2", "Justifier l'échantillonnage", "4 méthodes probabilistes comparées ; MAD temporelle < 0,01 pt % en stratifié"],
        ["O3", "Regrouper les zones par profil horaire", "Clusters 24h validés (Silhouette, Davies-Bouldin) et stables (ARI > 0,95)"],
        ["O4", "Modéliser la durée sans fuite", "Split 80/20 avant fit ; comparaison complète des modèles du cours (MAE, R²)"],
    ], col_widths=[14 * mm, 64 * mm, 96 * mm]))
    story.append(Paragraph("1.2 Démarche : KDD & CRISP-DM", s_h2))
    story.append(_diagram_crisp())
    story.append(Paragraph("<b>Figure 1.1.</b> Démarche KDD / CRISP-DM appliquée au projet Équipe 10.", s_cap))
    story.append(Paragraph("1.3 Chaîne de traitement", s_h2))
    story.append(_diagram_pipeline())
    story.append(Paragraph("<b>Figure 1.2.</b> Chaîne complète de traitement, des données brutes aux clusters 24h et modèles de durée.", s_cap))
    story.append(Paragraph("1.4 Livrables", s_h2))
    story.append(_make_table(["Livrable", "Contenu"], [
        ["app.py &amp; src/ui/*", "Plateforme Streamlit séquentielle (7 étapes validées + Mode Diaporama)"],
        ["notebooks/NYC_Taxi_2025_Colab_Training.ipynb", "Notebook complet exécutable sur Google Colab"],
        ["assets/intro_nyc_taxi_kdd.mp4", "Vidéo introductive (scènes NanoBanana + voix IA française) Problème → Solution"],
        ["reports/Rapport_Projet_Fil_Rouge_Equipe10.pdf", "Le présent rapport académique détaillé"],
        ["tests/test_pipeline.py", "Suite de 12 tests unitaires anti-fuite &amp; vérification E2E Streamlit"],
    ], col_widths=[68 * mm, 106 * mm]))
    story.append(Spacer(1, 6))
    story.append(_callout_box("Synthèse du chapitre", "Le cadrage fixe quatre objectifs vérifiables et une chaîne KDD séquentielle garantissant l'absence de fuite de données entre l'exploration et la prédiction.", EMSI_PASTEL, EMSI_GREEN, EMSI_GREEN, s_body))
    story.append(PageBreak())

    # --- CHAPITRE 2 ---
    story += _chap_header("Chapitre 2", "Données et intégration")
    story.append(Paragraph("2.1 Inventaire des sources", s_h2))
    story.append(_make_table(["Source", "Contenu", "Granularité"], [
        ["NYC TLC Yellow Taxi (2025-01)", "Horodatages, zones PU/DO, distance, passagers, codes tarifs, montants ($)", "3 475 226 trajets · 261 zones"],
        ["Table Lookup Zones TLC (optionnelle)", "Correspondance ID → Borough / Nom de quartier NYC", "265 zones officielles"],
    ], col_widths=[54 * mm, 78 * mm, 42 * mm]))
    story.append(Paragraph("2.2 Structure du jeu de mobilité & variables dérivées", s_h2))
    story.append(Paragraph(f"Le jeu principal (<code>{audit['file_name']}</code>) couvre la période du <code>{audit['pickup_min']}</code> au <code>{audit['pickup_max']}</code>. Afin de préparer le clustering et la modélisation sans fuite inter-lignes, des variables déterministes sont calculées ligne par ligne : <code>duration_min</code> (cible supervisée), <code>speed_mph</code> (contrôle physique ; exclue en pré-trajet), <code>pickup_hour</code>, <code>hour_sin</code>, <code>hour_cos</code>, <code>is_rush_hour</code>, <code>is_night</code>, <code>pu_do_pair</code>, <code>same_zone</code>, <code>is_airport_zone</code> et <code>is_flex_fare_missing</code>.", s_body))
    story.append(_callout_box("Synthèse du chapitre", "La table de référence rassemble 3,47 millions de trajets sur 261 zones NYC, enrichis par des attributs temporels et spatiaux purement déterministes.", EMSI_PASTEL, EMSI_GREEN, EMSI_GREEN, s_body))
    story.append(PageBreak())

    # --- CHAPITRE 3 ---
    story += _chap_header("Chapitre 3", "Contrôle et amélioration de la qualité")
    story.append(Paragraph("3.1 Grille de diagnostic (6 dimensions)", s_h2))
    story.append(_make_table(["Dimension", "Contrôle effectué", "Résultat", "Statut"], [
        ["Complétude", "Cellules renseignées (jeu complet)", f"{audit['quality_dimensions']['Complétude']:.2f} %", "✓"],
        ["Complétude", "Courses Flex Fare (payment_type=0, 5 champs nuls MNAR)", f"{anom['flex_fare_mnar_rows']:,} (15,54 %)", "!"],
        ["Unicité", "Doublons exacts sur les 20 colonnes", f"{audit['n_duplicates']:,}", "✓"],
        ["Exactitude", "Distances ≤ 0 miles", f"{anom['non_positive_distance']:,}", "×"],
        ["Validité", "Durées ≤ 0 min ou > 180 min", f"{anom['non_positive_duration'] + anom['extreme_duration_gt180']:,}", "×"],
        ["Validité", "Sentinelles RatecodeID=99 / passagers=0", f"{anom['ratecode_99'] + anom['zero_passengers']:,}", "×"],
        ["Cohérence", "Vitesses irréalistes > 80 mph", f"{anom['extreme_speed_gt80']:,}", "×"],
        ["Actualité", "Trajets du mois dominant (2025-01)", f"{audit['quality_dimensions']['Actualité']:.2f} %", "✓"],
    ], col_widths=[28 * mm, 88 * mm, 42 * mm, 16 * mm]))
    story.append(_callout_box("Point de vigilance — Manquants structurés MNAR (15,54 %)", "540 149 courses Flex Fare (payment_type == 0) présentent simultanément 5 valeurs nulles. Une suppression aveugle retirerait 15,5 % de l'activité réelle ; elles sont conservées et signalées par indicateur binaire avant imputation sur X_train.", AMBER_BG, AMBER_ACCENT, colors.HexColor("#92400E"), s_body))
    story.append(Paragraph("3.2 Règles de correction, seuils % & Moyenne vs Médiane", s_h2))
    story.append(_make_table(["Règle", "Condition", "Action &amp; Justification", "Lignes restantes"], [
        ["R0", "Chargement brut", "Lecture colonnaire Polars du Parquet", f"{clean_log[0]['lignes_restantes']:,}"],
        ["R1", "Doublons exacts", "Suppression des lignes identiques", f"{clean_log[1]['lignes_restantes']:,}"],
        ["R2", "Mois 2025-01 &amp; durée ∈ ]1, 180] min", "Écarte durées négatives, nulles et compteurs bloqués", f"{clean_log[2]['lignes_restantes']:,}"],
        ["R3", "Distance ∈ ]0, 100] mi &amp; tarifs > 0", "Écarte erreurs GPS et courses annulées", f"{clean_log[3]['lignes_restantes']:,}"],
        ["R4", "Vitesse ∈ ]0,5 ; 80] mph", "Cohérence physique distance / durée", f"{clean_log[4]['lignes_restantes']:,}"],
        ["R5", "Sentinelles → NaN", "Convertis sans suppression (imputés sur Train)", f"{clean_log[5]['lignes_restantes']:,}"],
    ], col_widths=[16 * mm, 52 * mm, 76 * mm, 30 * mm]))
    story.append(RLImage(str(FIGURES_DIR / "fig1_audit_nettoyage_color.png"), width=174 * mm, height=64 * mm))
    story.append(Paragraph("<b>Figure 3.1.</b> Scores des 6 dimensions qualité et entonnoir de nettoyage Polars (3,47M → 3,23M).", s_cap))
    story.append(PageBreak())

    # --- CHAPITRE 4 ---
    story += _chap_header("Chapitre 4", "Échantillonnage justifié et méthodologie")
    story.append(Paragraph("4.1 Échantillonnage probabiliste (Chapitre 03)", s_h2))
    story.append(_make_table(["Méthode (Ch. 03)", "Effectif", "MAD Heures (pts %)", "MAD Jours (pts %)", "Zones Couvertes", "Durée Moy."], [
        [str(r["Méthode"]), f"{r['Effectif']:,}", str(r["MAD Heures (pts %)"]), str(r["MAD Jours (pts %)"]), str(r["Zones Couvertes"]), f"{r['Durée Moy. (min)']} min"]
        for _, r in sampling_df.iterrows()
    ], col_widths=[48 * mm, 24 * mm, 26 * mm, 26 * mm, 26 * mm, 24 * mm]))
    story.append(RLImage(str(FIGURES_DIR / "fig2_echantillonnage_mad_color.png"), width=174 * mm, height=61 * mm))
    story.append(Paragraph("<b>Figure 4.1.</b> Erreur temporelle MAD et couverture spatiale des 4 méthodes d'échantillonnage.", s_cap))
    story.append(Paragraph("4.2 Prétraitement anti-fuite & sélection (Chapitre 02)", s_h2))
    story.append(_make_table(["Étape Pipeline", "Méthodes Paramétrables", "Garantie Anti-Fuite"], [
        ["Split Train / Test", "Aléatoire (stratifié si classification) ou Chronologique (J1–24 / J25–31)", "Exécuté AVANT tout calcul statistique"],
        ["Outliers", "Plafonnement IQR [Q1−k·IQR ; Q3+k·IQR] ou Z-Score (μ ± k·σ)", "Bornes apprises sur X_train seul"],
        ["Imputation Num.", "Médiane, Moyenne, Auto-Skew (|skew|), Mode, Constante, KNNImputer", "Statistiques apprises sur X_train seul"],
        ["Imputation Qual.", "Mode ou Constante « Inconnue » + MissingIndicator", "Mémorisé sur X_train seul"],
        ["Encodage &amp; Échelle", "TargetEncoder (PULocationID, DOLocationID, pu_do_pair), One-Hot, Scaler", "Fit sur X_train, transform sur X_test"],
    ], col_widths=[34 * mm, 88 * mm, 52 * mm]))
    story.append(_callout_box("Synthèse du chapitre", "L'échantillonnage stratifié (MAD = 0,0027 pt %) et le Pipeline scikit-learn ajusté sur X_train seul garantissent une évaluation rigoureuse et reproductible.", EMSI_PASTEL, EMSI_GREEN, EMSI_GREEN, s_body))
    story.append(PageBreak())

    # --- CHAPITRE 5 ---
    story += _chap_header("Chapitre 5", "Résultats et interprétation")
    story.append(Paragraph("5.1 Profils horaires de zones (Clustering 24h)", s_h2))
    story.append(_make_table(["Cluster", "Profil Interprété", "Nb Zones", "Total Courses", "Durée Moy.", "Top 3 Heures Pics"], [
        [str(r["Cluster"]), r["Interprétation Métier"], str(r["Nb Zones"]), f"{r['Total Courses']:,}", f"{r['Durée Moy. (min)']} min", r["Top 3 Heures Pics"]]
        for r in clust_res["cluster_summary"]
    ], col_widths=[20 * mm, 54 * mm, 16 * mm, 26 * mm, 20 * mm, 38 * mm]))
    story.append(_make_table(["Comparaison des Seuils", "Zones Communes", "Indice ARI (Stabilité)"], [
        [r["Comparaison Seuils"], str(r["Zones Communes"]), f"{r['ARI (Adjusted Rand Index)']:.4f}"] for r in ari_rows
    ], col_widths=[74 * mm, 50 * mm, 50 * mm]))
    story.append(RLImage(str(FIGURES_DIR / "fig3_clustering_zones_24h_color.png"), width=174 * mm, height=62 * mm))
    story.append(Paragraph(f"<b>Figure 5.1.</b> Profils horaires moyens 24h (K-Means, Silhouette = {clust_res['silhouette']:.3f}) et courbes Coude/Silhouette.", s_cap))
    story.append(_callout_box("Résultat 1 — Deux profils horaires urbains stables", "112 zones suivent un profil Soirée / Mixte Urbain (17h–23h, pic 18h à 6,08 %) et 112 zones suivent un profil Matinal / Pendulaire (6h–10h, pics 7h à 11,45 % et 8h à 10,64 %). La partition reste quasi identique entre 30, 50 et 100 courses (ARI = 0,9821).", EMSI_PASTEL, EMSI_GREEN, EMSI_GREEN, s_body))
    story.append(PageBreak())

    story.append(Paragraph("5.2 Modélisation de la durée de trajet", s_h2))
    story.append(_make_table(["Modèle", "Explication Simple", "Exemple Concret NYC Taxi"], [
        [f"<b>{it['Technique']}</b>", it["Définition Simple"], it["Exemple"]] for it in COURSE_SECTIONS["regression_models"]["items"]
    ], col_widths=[36 * mm, 68 * mm, 70 * mm]))
    story.append(Paragraph("Mode Au Départ (Pre-Trip — Zéro fuite : sans distance ni tarif)", s_h3))
    story.append(_make_table(["Modèle (Pre-Trip)", "MAE (min)", "RMSE (min)", "R²", "Médiane AE", "Train R²", "Écart Overfit"], [
        [m, f"{v['mae']:.3f}", f"{v['rmse']:.3f}", f"{v['r2']:.4f}", f"{v['median_ae']:.3f}", f"{v['train_r2']:.4f}", f"{v['overfit_gap_r2']:.4f}"]
        for m, v in sorted(pre_m.items(), key=lambda kv: kv[1]["mae"])
    ], col_widths=[48 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm]))
    story.append(Paragraph("Mode A Posteriori (Post-Trip — 8 modèles avec distance réelle)", s_h3))
    story.append(_make_table(["Modèle (Post-Trip)", "MAE (min)", "RMSE (min)", "R²", "Médiane AE", "Train R²", "Temps (s)"], [
        [m, f"{v['mae']:.3f}", f"{v['rmse']:.3f}", f"{v['r2']:.4f}", f"{v['median_ae']:.3f}", f"{v['train_r2']:.4f}", f"{v['train_time_s']:.2f}"]
        for m, v in sorted(post_m.items(), key=lambda kv: kv[1]["mae"])
    ], col_widths=[48 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm, 21 * mm]))
    story.append(RLImage(str(FIGURES_DIR / "fig4_modeles_duree_color.png"), width=174 * mm, height=64 * mm))
    story.append(Paragraph("<b>Figure 5.2.</b> Comparatif MAE et R² des modèles en modes Pre-Trip et Post-Trip.", s_cap))
    story.append(RLImage(str(FIGURES_DIR / "fig5_overfit_temps_color.png"), width=174 * mm, height=62 * mm))
    story.append(Paragraph("<b>Figure 5.3.</b> Contrôle du surapprentissage (R² Train vs Test) et temps d'entraînement.", s_cap))
    story.append(Paragraph("5.3 Déterminants de la durée", s_h2))
    story.append(RLImage(str(FIGURES_DIR / "fig6_importance_variables_color.png"), width=174 * mm, height=62 * mm))
    story.append(Paragraph("<b>Figure 5.4.</b> Importance des variables en modes Pre-Trip et Post-Trip.", s_cap))
    story.append(PageBreak())

    # --- CHAPITRE 6 ---
    story += _chap_header("Chapitre 6", "Discussion et limites")
    story.append(Paragraph("6.1 Réponse à la problématique", s_h2))
    story.append(Paragraph("La réponse est positive sur les deux volets : les zones NYC se regroupent de manière stable (ARI = 0,982) en profils matinaux pendulaires vs profils soirée/mixtes, et la durée d'un trajet est modélisable dès le départ (MAE = 3,94 min) grâce aux paires Origine–Destination et aux cycles horaires.", s_body))
    story.append(Paragraph("6.2 Bilan des objectifs", s_h2))
    story.append(_make_table(["N°", "Objectif", "Statut", "Commentaire"], [
        ["O1", "Qualité &amp; Nettoyage", "✓", "6 dimensions auditées ; 3 232 342 trajets propres (93,01 %)"],
        ["O2", "Échantillonnage MAD", "✓", "4 méthodes comparées ; MAD Stratifié = 0,0027 pt %"],
        ["O3", "Clustering Zones 24h", "✓", "K-Means, CAH, DBSCAN, GMM ; stabilité ARI = 0,9821"],
        ["O4", "Modèles Durée", "✓", "8 modèles du cours sans fuite (MAE = 3,94 min au départ ; 3,03 min a posteriori)"],
    ], col_widths=[14 * mm, 44 * mm, 16 * mm, 100 * mm]))
    story.append(Paragraph("6.3 Limites & Recommandations", s_h2))
    story.append(Paragraph("• <b>Horizon mensuel unique (janvier 2025) :</b> étendre la collecte sur plusieurs mois pour valider la stabilité saisonnière.<br/>• <b>Variables exogènes absentes :</b> intégrer météo (NOAA), chantiers et trafic temps réel.<br/>• <b>Corrélation ≠ Causalité :</b> l'importance par permutation quantifie une utilité prédictive, non un effet causal isolé.", s_body))
    story.append(PageBreak())

    # --- CONCLUSION & BIBLIOGRAPHIE ---
    story += _plain_header("Conclusion générale et perspectives")
    story.append(Paragraph("Ce projet a mis en œuvre une chaîne KDD complète, paramétrable et sans fuite de données sur 3,47 millions de trajets de taxis new-yorkais. Il démontre l'importance d'un audit qualité rigoureux (gestion MNAR et seuils %), la supériorité de l'échantillonnage stratifié par critère MAD, la stabilité des profils horaires 24h des zones (ARI = 0,982) et la performance des modèles d'ensemble sur la durée de trajet.", s_body))
    story.append(Spacer(1, 10))
    story += _plain_header("Bibliographie")
    for ref in [
        "1. Pr. Hiba El Balbali. Cours Data Mining — Chapitres 01 à 06. EMSI 5IIRK-DDSI, 2026–2027.",
        "2. NYC Taxi &amp; Limousine Commission (TLC). Yellow Taxi Trip Records, January 2025.",
        "3. P. Chapman et al. CRISP-DM 1.0 : Step-by-step data mining guide. SPSS, 2000.",
        "4. J. MacQueen (1967) ; J. H. Ward (1963) ; M. Ester et al. DBSCAN (KDD 1996).",
        "5. P. J. Rousseeuw (1987) ; L. Hubert &amp; P. Arabie ARI (1985) ; F. Pedregosa et al. Scikit-learn (JMLR 2011).",
    ]:
        story.append(Paragraph(ref, s_body))
    story.append(PageBreak())

    # --- ANNEXE B (DICTIONNAIRE DES VARIABLES) ---
    story += _chap_header("Annexe B", "Dictionnaire des variables")
    story.append(_make_table(["Variable", "Type Polars", "Manquants (%)", "Rôle KDD"], [
        [v["Colonne"], v["Type Polars"], f"{v['Manquants (%)']} %", v["Rôle KDD"]] for v in audit["variable_roles"]
    ], col_widths=[42 * mm, 48 * mm, 24 * mm, 60 * mm]))

    doc.build(story)
    print(f"[EMSI PDF READY] {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")
    return OUT_PDF


if __name__ == "__main__":
    build_pdf()
