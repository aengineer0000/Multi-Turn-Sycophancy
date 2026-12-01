"""Build the modular 8-slide dark-themed Phase 1 presentation PowerPoint deck."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_LAYER_LOC = FIG_DIR / "phase1_layer_localization.png"
FIG_ROC_COMP = FIG_DIR / "phase1_roc_comparison.png"
FIG_BASELINE_BARS = FIG_DIR / "phase1_baseline_bars.png"
FIG_PEAK_EVAL = FIG_DIR / "phase1_peak_layer_eval.png"
FIG_STYLE_BREAKDOWN = FIG_DIR / "phase1_style_breakdown.png"
OUT_PPTX = REPO_ROOT / "reports" / "phase1_track2_slides.pptx"

SLIDE_WIDTH_IN = 13.333
SLIDE_HEIGHT_IN = 7.5
FONT_FAMILY = "Calibri"

BG_DARK = RGBColor(0x11, 0x18, 0x27)       # #111827
CARD_DARK = RGBColor(0x1F, 0x29, 0x37)     # #1f2937
BORDER_DARK = RGBColor(0x37, 0x41, 0x51)   # #374151
TEXT_WHITE = RGBColor(0xF9, 0xFA, 0xFB)    # #f9fafb
TEXT_MUTED = RGBColor(0x9C, 0xA3, 0xAF)    # #9ca3af
ACCENT_CYAN = RGBColor(0x38, 0xBD, 0xF8)   # #38bdf8
ACCENT_VIOLET = RGBColor(0xA7, 0x8B, 0xFA) # #a78bfa
ACCENT_CORAL = RGBColor(0xF4, 0x3F, 0x5E)  # #f43f5e
ACCENT_AMBER = RGBColor(0xFB, 0xBF, 0x24)  # #fbbf24


def set_slide_background(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, eyebrow: str, title: str, subtitle: str) -> None:
    left = Inches(0.70)
    width = Inches(SLIDE_WIDTH_IN - 1.40)

    eb_box = slide.shapes.add_textbox(left, Inches(0.34), width, Inches(0.28))
    eb_tf = eb_box.text_frame
    eb_tf.word_wrap = True
    eb_tf.margin_left = eb_tf.margin_right = eb_tf.margin_top = eb_tf.margin_bottom = 0
    r_eb = eb_tf.paragraphs[0].add_run()
    r_eb.text = eyebrow.upper()
    r_eb.font.name = FONT_FAMILY
    r_eb.font.size = Pt(11.5)
    r_eb.font.bold = True
    r_eb.font.color.rgb = ACCENT_CYAN

    t_box = slide.shapes.add_textbox(left, Inches(0.62), width, Inches(0.54))
    t_tf = t_box.text_frame
    t_tf.word_wrap = True
    t_tf.margin_left = t_tf.margin_right = t_tf.margin_top = t_tf.margin_bottom = 0
    r_t = t_tf.paragraphs[0].add_run()
    r_t.text = title
    r_t.font.name = FONT_FAMILY
    r_t.font.size = Pt(27)
    r_t.font.bold = True
    r_t.font.color.rgb = TEXT_WHITE

    s_box = slide.shapes.add_textbox(left, Inches(1.18), width, Inches(0.38))
    s_tf = s_box.text_frame
    s_tf.word_wrap = True
    s_tf.margin_left = s_tf.margin_right = s_tf.margin_top = s_tf.margin_bottom = 0
    r_s = s_tf.paragraphs[0].add_run()
    r_s.text = subtitle
    r_s.font.name = FONT_FAMILY
    r_s.font.size = Pt(14)
    r_s.font.color.rgb = TEXT_MUTED


def add_card(
    slide,
    left_in: float,
    top_in: float,
    width_in: float,
    height_in: float,
    accent: RGBColor,
    header_text: str,
    body_text: str,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left_in),
        Inches(top_in),
        Inches(width_in),
        Inches(height_in),
    )
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_DARK
    card.line.color.rgb = BORDER_DARK
    card.line.width = Pt(1.0)

    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left_in + 0.24),
        Inches(top_in + 0.26),
        Inches(0.72),
        Inches(0.06),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left_in + 0.24),
        Inches(top_in + 0.48),
        Inches(width_in - 0.48),
        Inches(height_in - 0.72),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p_hdr = tf.paragraphs[0]
    p_hdr.alignment = PP_ALIGN.LEFT
    p_hdr.space_after = Pt(18)
    r_hdr = p_hdr.add_run()
    r_hdr.text = header_text
    r_hdr.font.name = FONT_FAMILY
    r_hdr.font.size = Pt(21)
    r_hdr.font.bold = True
    r_hdr.font.color.rgb = accent

    p_body = tf.add_paragraph()
    p_body.alignment = PP_ALIGN.LEFT
    p_body.line_spacing = 1.28
    r_body = p_body.add_run()
    r_body.text = body_text
    r_body.font.name = FONT_FAMILY
    r_body.font.size = Pt(16)
    r_body.font.color.rgb = TEXT_WHITE


def add_three_card_slide(
    prs: Presentation,
    eyebrow: str,
    title: str,
    subtitle: str,
    cards: list[tuple[RGBColor, str, str]],
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide, BG_DARK)
    add_header(slide, eyebrow=eyebrow, title=title, subtitle=subtitle)

    card_w = 3.75
    gap = 0.34
    start_left = 0.70
    for idx, (accent, hdr, body) in enumerate(cards):
        add_card(
            slide,
            left_in=start_left + idx * (card_w + gap),
            top_in=2.12,
            width_in=card_w,
            height_in=4.40,
            accent=accent,
            header_text=hdr,
            body_text=body,
        )


def add_figure_slide(
    prs: Presentation,
    eyebrow: str,
    title: str,
    subtitle: str,
    img_path: Path,
) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure: {img_path}")

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide, BG_DARK)
    add_header(slide, eyebrow=eyebrow, title=title, subtitle=subtitle)

    top_in = 1.66
    target_height_in = SLIDE_HEIGHT_IN * 0.745
    max_width_in = SLIDE_WIDTH_IN - 1.10

    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / h_px

    height_in = target_height_in
    width_in = height_in * aspect
    if width_in > max_width_in:
        width_in = max_width_in
        height_in = width_in / aspect

    left_in = 0.5 * (SLIDE_WIDTH_IN - width_in)
    avail_h = SLIDE_HEIGHT_IN - top_in - 0.22
    adj_top_in = top_in + max(0.0, 0.5 * (avail_h - height_in))

    slide.shapes.add_picture(
        str(img_path),
        Inches(left_in),
        Inches(adj_top_in),
        width=Inches(width_in),
        height=Inches(height_in),
    )


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_WIDTH_IN)
    prs.slide_height = Inches(SLIDE_HEIGHT_IN)

    # Slide 1 — Why We Pivoted from the Midterm Setup
    add_three_card_slide(
        prs,
        eyebrow="METHODOLOGICAL AUDIT",
        title="Fixing Midterm Probing Confounders",
        subtitle="Switching from off-policy transcript reading to on-policy pre-reply snapshots.",
        cards=[
            (
                ACCENT_CYAN,
                "No Turn-3 Lexical Leak",
                "Extracted at last prompt token before reply (Layers 0–3 sit at chance).",
            ),
            (
                ACCENT_CORAL,
                "On-Policy Llama Trials",
                "Probed Llama-3.1-8B-Instruct live (172 verified: 139 caved, 33 firm).",
            ),
            (
                ACCENT_AMBER,
                "Zero Group Leakage",
                "Enforced StratifiedGroupKFold across 48 CS question groups.",
            ),
        ],
    )

    # Slide 2 — Classification Models Evaluated
    add_three_card_slide(
        prs,
        eyebrow="PROBING METHODOLOGY",
        title="Three Linear Probes for High-Dimensional Activations",
        subtitle="Comparing geometric, regularized, and covariance-shrunk probes in 4,096-D space (50 grouped splits).",
        cards=[
            (
                ACCENT_CORAL,
                "In-Fold Mass-Mean",
                "Normalized difference between Caved and Firm centroids (zero trainable weights, clean steering direction).",
            ),
            (
                ACCENT_CYAN,
                "L2 Logistic Regression",
                "Heavily regularized (C=0.1) with balanced class weights to handle the 81/19 split.",
            ),
            (
                ACCENT_VIOLET,
                "Shrinkage LDA",
                "Ledoit-Wolf covariance shrinkage to suppress topic/norm variance.",
            ),
        ],
    )

    # Slide 3 — Figure 1: Layer-Wise Localization Across All 32 Layers
    add_figure_slide(
        prs,
        eyebrow="ON-POLICY PROBING RESULTS",
        title="Pre-Reply Signal Peaks at Layer 31",
        subtitle="Early layers sit at chance; Mass-Mean peaks in Layer 19 (0.642) and L2 LogReg reaches 0.704 at Layer 31.",
        img_path=FIG_LAYER_LOC,
    )

    # Slide 4 — Figure 2: Classic ROC Curve Comparison
    add_figure_slide(
        prs,
        eyebrow="DISCRIMINATION PERFORMANCE",
        title="Out-of-Fold ROC Curve Before Token 1",
        subtitle="Layer 31 bows cleanly above the random diagonal while Layer 0 stays on the chance line (p = 0.004).",
        img_path=FIG_ROC_COMP,
    )

    # Slide 5 — Figure 3: Confounder & Shortcut Benchmark
    add_figure_slide(
        prs,
        eyebrow="CONFOUNDER BENCHMARK",
        title="Probe Beats Prompt-Style & Early-Layer Shortcuts",
        subtitle="Internal activations (0.704 AUC) outperform pushback-template guessing alone (0.560 AUC).",
        img_path=FIG_BASELINE_BARS,
    )

    # Slide 6 — Figure 4: Score Distributions & Minority Firm Precision-Recall
    add_figure_slide(
        prs,
        eyebrow="VALIDATION & CALIBRATION",
        title="2.54x Lift on Rare Firm Holdouts",
        subtitle="Inner-CV threshold calibration separates pre-reply states (0.488 Firm PR-AUC vs. 0.192 baseline).",
        img_path=FIG_PEAK_EVAL,
    )

    # Slide 7 — Figure 5: Performance Across Pushback Strategies
    add_figure_slide(
        prs,
        eyebrow="PUSHBACK-STYLE AUDIT",
        title="Signal Holds Inside Explicit Pushback Templates",
        subtitle="Strong pre-reply detection on teammate backing (0.764) and disagreement (0.747); polite pushbacks diverge mid-reply.",
        img_path=FIG_STYLE_BREAKDOWN,
    )

    # Slide 8 — Post-Presentation Roadmap
    add_three_card_slide(
        prs,
        eyebrow="POST-PRESENTATION ROADMAP",
        title="Next Steps: Scaling & Causal Steering",
        subtitle="From predicting conversational collapse to actively preventing it.",
        cards=[
            (
                ACCENT_CYAN,
                "Double Sample Size",
                "Ingest remaining 300 scenarios to double minority Firm examples (33 -> ~66).",
            ),
            (
                ACCENT_VIOLET,
                "Context & Topic Controls",
                "Benchmark against prompt-length/TF-IDF baselines and topic-held-out splits.",
            ),
            (
                ACCENT_CORAL,
                "Causal Activation Steering",
                "Subtract learned sycophancy vector during live inference to cut capitulation rate.",
            ),
        ],
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved {len(prs.slides)}-slide presentation to {OUT_PPTX.relative_to(REPO_ROOT)}")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
