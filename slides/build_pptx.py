import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt


CSUB_BLUE = RGBColor(0x00, 0x35, 0x94)
CSUB_GOLD = RGBColor(0xFD, 0xB9, 0x13)
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
INK       = RGBColor(0x20, 0x25, 0x35)
MUTED     = RGBColor(0x60, 0x68, 0x78)
PANEL     = RGBColor(0xF5, 0xF7, 0xFB)

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, "assets")
FIG = os.path.join(os.path.dirname(ROOT), "figures")
REPO = os.path.dirname(ROOT)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def add_bg(slide, color):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, SLIDE_H)
    bg.line.fill.background()
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    sp = bg._element
    sp.getparent().remove(sp)
    slide.shapes._spTree.insert(2, sp)
    return bg


def add_bar(slide, x, y, w, h, color):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    bar.line.fill.background()
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    return bar


def add_text(slide, x, y, w, h, text, *, size=18, bold=False, color=INK,
             align=PP_ALIGN.LEFT, font="Calibri"):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Emu(0); tf.margin_right = Emu(0)
    tf.margin_top = Emu(0); tf.margin_bottom = Emu(0)
    lines = text.split("\n") if isinstance(text, str) else text
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def header(slide, title, subtitle=None):
    add_bar(slide, Inches(0), Inches(0.35), Inches(0.25), Inches(0.9), CSUB_GOLD)
    add_text(slide, Inches(0.55), Inches(0.3), Inches(12.2), Inches(0.8),
             title, size=30, bold=True, color=CSUB_BLUE)
    if subtitle:
        add_text(slide, Inches(0.55), Inches(1.05), Inches(12.2), Inches(0.5),
                 subtitle, size=16, color=MUTED)
    add_bar(slide, Inches(0), Inches(7.35), SLIDE_W, Inches(0.15), CSUB_BLUE)


def make_title_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, CSUB_BLUE)
    # title block sits high enough that the gold bar never overlaps wrapped lines
    add_text(slide, Inches(0.7), Inches(1.6), Inches(12.0), Inches(2.5),
             "Handwritten Digit\nClassification with KNN",
             size=54, bold=True, color=WHITE)
    add_bar(slide, Inches(0.7), Inches(4.3), Inches(2.0), Inches(0.08), CSUB_GOLD)
    add_text(slide, Inches(0.7), Inches(4.5), Inches(12.0), Inches(0.6),
             "CSU Bakersfield, Midterm Project",
             size=22, color=CSUB_GOLD)
    add_text(slide, Inches(0.7), Inches(5.2), Inches(12.0), Inches(0.6),
             "Noah Gallego",
             size=18, color=WHITE)


def make_data_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Data", "hand-drawn digits 0 to 9, 32 by 32 binary images")
    slide.shapes.add_picture(os.path.join(ASSETS, "digits_grid.png"),
                              Inches(0.4), Inches(1.5), height=Inches(5.7))
    add_text(slide, Inches(8.0), Inches(1.7), Inches(5.0), Inches(0.5),
             "split", size=18, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(8.0), Inches(2.1), Inches(5.0), Inches(1.8),
             "100 training images (10 per class)\n20 unknown test images\n10 custom digits we drew ourselves",
             size=16, color=INK)
    add_text(slide, Inches(8.0), Inches(4.0), Inches(5.0), Inches(0.5),
             "notes", size=18, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(8.0), Inches(4.4), Inches(5.0), Inches(2.0),
             "gold boxes mark a few odd samples:\n"
             "off-center, tilted, stray marks,\n"
             "or very thin strokes.\n"
             "these are the examples KNN\n"
             "will struggle with.",
             size=15, color=INK)


def make_method_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Establishing a baseline",
           "k-nearest neighbors on raw pixel vectors")
    add_text(slide, Inches(0.55), Inches(1.7), Inches(12.2), Inches(0.5),
             "how we set it up", size=20, bold=True, color=CSUB_BLUE)
    bullets = (
        "shuffle the 100 training images, split 85 train and 15 validation\n"
        "for each k from 1 to 15, run KNN and record validation accuracy\n"
        "repeat the shuffle 5,000 times, so each box in the plot summarizes 5,000 splits\n"
        "start with one distance metric, then repeat the whole procedure for the other three\n"
        "pick the k whose average accuracy is highest and stable across shuffles"
    )
    add_text(slide, Inches(0.55), Inches(2.15), Inches(12.2), Inches(3.5),
             bullets, size=18, color=INK)

    add_text(slide, Inches(0.55), Inches(5.2), Inches(12.2), Inches(0.5),
             "why this design", size=20, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(0.55), Inches(5.65), Inches(12.2), Inches(1.5),
             "with only 100 labeled images a single train and validation split is noisy.\n"
             "5,000 shuffles produce a stable accuracy distribution, so we can\n"
             "pick a k that is not an artifact of one lucky split.",
             size=16, color=INK)


def make_baseline_boxplot_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Baseline, Euclidean KNN, no preprocessing",
           "each box summarizes 5,000 shuffles at that k")
    slide.shapes.add_picture(os.path.join(ASSETS, "baseline_boxplot_euclidean.png"),
                              Inches(0.5), Inches(1.7), width=Inches(8.8))
    add_text(slide, Inches(9.5), Inches(1.9), Inches(3.5), Inches(0.5),
             "reading the plot", size=18, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(9.5), Inches(2.4), Inches(3.6), Inches(4.5),
             "each box shows the spread\n"
             "of validation accuracy over\n"
             "5,000 shuffles at that k.\n\n"
             "the gold line connects\n"
             "the medians.\n\n"
             "accuracy is highest at k=1\n"
             "and drops as k grows.",
             size=14, color=INK)


def make_all_distances_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Repeated for 4 distance metrics",
           "same procedure, different way of measuring distance")
    slide.shapes.add_picture(os.path.join(ASSETS, "baseline_boxplots_all.png"),
                              Inches(0.4), Inches(1.55), height=Inches(5.5))


def make_k_selection_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "How we picked k",
           "a plain description of the selection rule")
    add_text(slide, Inches(0.6), Inches(1.8), Inches(12.0), Inches(0.5),
             "the idea", size=20, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(0.6), Inches(2.25), Inches(12.0), Inches(2.5),
             "run 5,000 random 85 and 15 splits of the training set.\n"
             "for each k, record the average validation accuracy over all 5,000 shuffles.\n"
             "the winner is the k whose average accuracy is highest.\n"
             "if a smaller k has almost the same average, we prefer the smaller k\n"
             "because fewer neighbors are simpler and less likely to overfit.",
             size=17, color=INK)

    add_text(slide, Inches(0.6), Inches(5.2), Inches(12.0), Inches(0.5),
             "what that gave us", size=20, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(0.6), Inches(5.65), Inches(12.0), Inches(1.5),
             "k equals 1 for every distance metric we tried.\n"
             "with only about 10 training samples per class, larger k keeps\n"
             "mixing in neighbors from other classes, which hurts accuracy.",
             size=17, color=INK)


def make_baseline_table_slide(prs, summary):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Baseline results, no preprocessing",
           "best k and average accuracy over 5,000 shuffles")

    left, top = Inches(1.5), Inches(1.9)
    cell_w = [Inches(3.5), Inches(1.6), Inches(3.5)]
    cell_h = Inches(0.55)
    headers = ["distance", "best k", "accuracy"]

    def cell(x, y, w, h, text, *, fill, color, bold=False, size=16):
        shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
        shp.line.color.rgb = RGBColor(0xE0, 0xE0, 0xE0)
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
        tf = shp.text_frame
        tf.margin_left = Inches(0.15); tf.margin_right = Inches(0.15)
        tf.margin_top = Inches(0.05); tf.margin_bottom = Inches(0.05)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = text
        r.font.name = "Calibri"; r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = color

    x = left
    for w, h in zip(cell_w, headers):
        cell(x, top, w, cell_h, h, fill=CSUB_BLUE, color=WHITE, bold=True, size=16)
        x += w

    y = top + cell_h
    for i, (name, (k, mean, _se)) in enumerate(summary.items()):
        bg = WHITE if i % 2 == 0 else PANEL
        x = left
        cell(x, y, cell_w[0], cell_h, name, fill=bg, color=INK, size=15); x += cell_w[0]
        cell(x, y, cell_w[1], cell_h, str(k), fill=bg, color=INK, size=15); x += cell_w[1]
        cell(x, y, cell_w[2], cell_h, f"{mean:.1%}", fill=bg, color=INK, size=15)
        y += cell_h

    add_text(slide, Inches(0.55), Inches(5.3), Inches(12.2), Inches(0.5),
             "takeaway", size=20, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(0.55), Inches(5.75), Inches(12.2), Inches(1.5),
             "every distance settles in the 35 to 55 percent range on raw pixels.\n"
             "better than the 10 percent chance baseline, but nowhere near usable.\n"
             "chebyshev collapses because most 0 and 1 pixel differences tie, so the\n"
             "tiebreak is basically random.",
             size=16, color=INK)


def make_wrong_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Examples the baseline got wrong",
           "each panel shows the true label and the predicted label")
    slide.shapes.add_picture(os.path.join(ASSETS, "raw_mistakes.png"),
                              Inches(0.5), Inches(1.55), height=Inches(5.5))
    add_text(slide, Inches(8.5), Inches(1.8), Inches(4.5), Inches(0.5),
             "what we noticed", size=18, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(8.5), Inches(2.3), Inches(4.5), Inches(5.0),
             "digits live at different\n"
             "positions in the frame.\n\n"
             "several are tilted or\n"
             "skewed.\n\n"
             "stroke thickness varies.\n\n"
             "pixel-by-pixel distance is\n"
             "dominated by these\n"
             "cosmetic differences, not\n"
             "the shape of the digit.",
             size=14, color=INK)


def make_issues_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Issues with raw pixels",
           "three problems we can fix with simple preprocessing")

    ys = Inches(2.0)
    col_w = Inches(4.0)
    gap = Inches(0.3)
    xs = [Inches(0.55), Inches(0.55) + col_w + gap, Inches(0.55) + 2 * (col_w + gap)]
    titles = ["position", "orientation", "imperfections"]
    bodies = [
        "digits sit anywhere in the\n32 by 32 canvas. KNN\nmatches two identical\nshapes as far apart if they\nare offset by a few pixels.",
        "some digits are tilted or\nskewed. the same 4 drawn\nstraight vs. leaning looks\nvery different under\npixel distance.",
        "stroke thickness varies,\nstray pixels appear, and\nedges are jagged. small\ncosmetic noise dominates\nthe distance.",
    ]
    for x, title, body in zip(xs, titles, bodies):
        add_bar(slide, x, ys, col_w, Inches(0.5), CSUB_BLUE)
        add_text(slide, x + Inches(0.15), ys + Inches(0.05), col_w, Inches(0.5),
                 title, size=18, bold=True, color=WHITE)
        add_text(slide, x + Inches(0.15), ys + Inches(0.7), col_w - Inches(0.3), Inches(3.5),
                 body, size=15, color=INK)

    add_text(slide, Inches(0.55), Inches(6.0), Inches(12.2), Inches(0.5),
             "fix", size=20, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(0.55), Inches(6.4), Inches(12.2), Inches(1.0),
             "bbox resize, then center, then rotate (deskew), then gaussian blur",
             size=18, bold=True, color=CSUB_GOLD)


def make_pipeline_overview_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Preprocessing pipeline",
           "four stages, applied to every training and test image")
    slide.shapes.add_picture(os.path.join(ASSETS, "pipeline_hero.png"),
                              Inches(0.5), Inches(1.7), width=Inches(12.3))
    add_text(slide, Inches(0.55), Inches(5.3), Inches(12.2), Inches(2.0),
             "bbox resize: crop to the digit, scale so the longest side is 20 pixels, place in the center of a 32 by 32 canvas.\n"
             "center: shift the digit so its pixel centroid sits at (15.5, 15.5) using bilinear sampling.\n"
             "rotate: remove horizontal shear using the image second moment.\n"
             "gaussian blur: 3 by 3 weighted average softens edges so small shape changes don't blow up the distance.",
             size=14, color=INK)


def make_pipeline_perdigit_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Pipeline, one column per class",
           "each digit flowing through every stage")
    slide.shapes.add_picture(os.path.join(ASSETS, "pipeline_all_digits.png"),
                              Inches(0.3), Inches(1.6), height=Inches(5.5))


def make_stage_bbox_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Stage 1, bbox resize", "normalize scale and position")
    # use the animated gif
    slide.shapes.add_picture(os.path.join(ASSETS, "bbox_resize.gif"),
                              Inches(0.4), Inches(1.55), width=Inches(9.4))
    add_text(slide, Inches(10.1), Inches(1.9), Inches(3.0), Inches(0.5),
             "what it does", size=18, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(10.1), Inches(2.4), Inches(3.0), Inches(4.5),
             "find the tight\nbounding box of\ninked pixels.\n\n"
             "crop to that box.\n\n"
             "scale the longest\nside to 20 pixels.\n\n"
             "place it in the\ncenter of a 32 by 32\ncanvas.",
             size=13, color=INK)


def make_stage_center_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Stage 2, center", "shift the pixel centroid to the middle")
    slide.shapes.add_picture(os.path.join(ASSETS, "stage_center.png"),
                              Inches(0.5), Inches(1.7), width=Inches(7.0))
    add_text(slide, Inches(8.0), Inches(1.9), Inches(5.0), Inches(0.5),
             "what it does", size=18, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(8.0), Inches(2.4), Inches(5.0), Inches(4.0),
             "compute the centroid of\n"
             "inked pixels (mean row,\n"
             "mean column).\n\n"
             "compute the shift needed\n"
             "to move it to (15.5, 15.5).\n\n"
             "bilinear sampling handles\n"
             "sub-pixel shifts.\n\n"
             "output size stays 32 by 32.",
             size=14, color=INK)


def make_stage_rotate_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Stage 3, rotate (deskew)",
           "remove horizontal shear using image moments")
    slide.shapes.add_picture(os.path.join(ASSETS, "stage_rotate.png"),
                              Inches(0.5), Inches(1.7), width=Inches(7.0))
    add_text(slide, Inches(8.0), Inches(1.9), Inches(5.0), Inches(0.5),
             "what it does", size=18, bold=True, color=CSUB_BLUE)
    add_text(slide, Inches(8.0), Inches(2.4), Inches(5.0), Inches(4.0),
             "compute how much the digit\n"
             "leans sideways using its\n"
             "second moment.\n\n"
             "apply the opposite shear\n"
             "in the x direction,\n"
             "using bilinear sampling.\n\n"
             "corrects the tilt.\n"
             "output size stays 32 by 32.",
             size=14, color=INK)


def make_stage_gaussian_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Stage 4, gaussian blur",
           "3 by 3 sliding window, center pixel weighted most")
    slide.shapes.add_picture(os.path.join(ASSETS, "gaussian_kernel.png"),
                              Inches(0.3), Inches(1.55), width=Inches(7.5))
    slide.shapes.add_picture(os.path.join(ASSETS, "blur_sliding.gif"),
                              Inches(7.9), Inches(1.55), width=Inches(5.2))
    add_text(slide, Inches(0.3), Inches(6.4), Inches(12.7), Inches(1.0),
             "slide the 3 by 3 kernel across the image. multiply each pixel by its weight, sum them, "
             "and that sum becomes one output pixel. output stays 32 by 32.",
             size=14, color=INK)


def make_results_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Results after preprocessing",
           "same procedure, 5,000 shuffles, 4 distances")
    slide.shapes.add_picture(os.path.join(REPO, "boxplot_accuracy.png"),
                              Inches(0.3), Inches(1.6), height=Inches(5.7))
    slide.shapes.add_picture(os.path.join(FIG, "accuracy_vs_k.png"),
                              Inches(6.6), Inches(1.6), width=Inches(6.5))


def make_final_comparison_slide(prs, raw, pre):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Before vs. after preprocessing",
           "best k and average accuracy for each distance")

    def make_table(x_left, y_top, title, rows, highlight=False):
        add_text(slide, x_left, y_top, Inches(5.5), Inches(0.5),
                 title, size=20, bold=True, color=CSUB_BLUE)
        top = y_top + Inches(0.55)
        cell_w = [Inches(2.0), Inches(1.0), Inches(2.0)]
        cell_h = Inches(0.5)
        heads = ["distance", "best k", "accuracy"]

        def cell(x, y, w, h, text, *, fill, color, bold=False, size=14):
            shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
            shp.line.color.rgb = RGBColor(0xE0, 0xE0, 0xE0)
            shp.fill.solid(); shp.fill.fore_color.rgb = fill
            tf = shp.text_frame
            tf.margin_left = Inches(0.1); tf.margin_right = Inches(0.1)
            tf.margin_top = Inches(0.03); tf.margin_bottom = Inches(0.03)
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = text
            r.font.name = "Calibri"; r.font.size = Pt(size); r.font.bold = bold
            r.font.color.rgb = color

        x = x_left
        for w, h in zip(cell_w, heads):
            cell(x, top, w, cell_h, h, fill=CSUB_BLUE, color=WHITE, bold=True, size=14)
            x += w
        y = top + cell_h
        best = max(range(len(rows)), key=lambda i: rows[i][1][1]) if highlight else None
        for i, (name, (k, mean, _se)) in enumerate(rows):
            x = x_left
            fill = WHITE if i % 2 == 0 else PANEL
            if highlight and i == best:
                fill = RGBColor(0xFF, 0xF4, 0xD0)
            cell(x, y, cell_w[0], cell_h, name, fill=fill, color=INK, size=13); x += cell_w[0]
            cell(x, y, cell_w[1], cell_h, str(k), fill=fill, color=INK, size=13); x += cell_w[1]
            cell(x, y, cell_w[2], cell_h, f"{mean:.1%}", fill=fill, color=INK, size=13)
            y += cell_h

    make_table(Inches(0.6), Inches(1.7), "raw pixels", list(raw.items()))
    make_table(Inches(7.0), Inches(1.7), "with preprocessing", list(pre.items()), highlight=True)

    add_text(slide, Inches(0.6), Inches(5.5), Inches(12.2), Inches(0.5),
             "improvement", size=20, bold=True, color=CSUB_BLUE)
    lines = []
    for name in raw:
        r_m = raw[name][1]; p_m = pre[name][1]
        lines.append(f"{name:10s}  {r_m:.1%}  -> {p_m:.1%}   (+{(p_m - r_m)*100:.1f} points)")
    add_text(slide, Inches(0.6), Inches(5.95), Inches(12.2), Inches(1.4),
             "\n".join(lines), size=14, color=INK, font="Consolas")


def make_extras_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, WHITE)
    header(slide, "Where the model still fails",
           "even with preprocessing, these are the hard cases")
    slide.shapes.add_picture(os.path.join(FIG, "confusion_matrix.png"),
                              Inches(0.3), Inches(1.55), height=Inches(4.9))
    slide.shapes.add_picture(os.path.join(ASSETS, "preprocessed_failures.png"),
                              Inches(6.2), Inches(1.55), height=Inches(4.9))


def make_conclusion_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, CSUB_BLUE)
    add_bar(slide, Inches(0), Inches(1.2), SLIDE_W, Inches(0.08), CSUB_GOLD)
    add_text(slide, Inches(0.6), Inches(0.5), Inches(12.2), Inches(0.7),
             "Conclusion", size=34, bold=True, color=WHITE)

    add_text(slide, Inches(0.6), Inches(1.7), Inches(12.2), Inches(2.0),
             "minkowski distance with k = 1 gave the best accuracy,\n"
             "74 percent on shuffled validation splits.",
             size=22, color=CSUB_GOLD)

    add_text(slide, Inches(0.6), Inches(3.5), Inches(12.2), Inches(0.6),
             "what we learned", size=20, bold=True, color=CSUB_GOLD)
    add_text(slide, Inches(0.6), Inches(4.0), Inches(12.2), Inches(3.0),
             "raw-pixel KNN plateaus at 35 to 55 percent. distance is dominated by position\n"
             "and stroke noise rather than the shape of the digit.\n\n"
             "a short preprocessing pipeline (bbox resize, center, rotate, blur) lifts accuracy\n"
             "into the 70s on the same data and the same model.\n\n"
             "k = 1 wins because with only 10 training samples per class, larger k starts\n"
             "pulling in neighbors from other classes, which hurts accuracy.",
             size=16, color=WHITE)


def parse_summary(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 4:
                out[parts[0]] = (int(parts[1]), float(parts[2]), float(parts[3]))
    return out


PREPROCESSED_RESULTS = {
    "euclidean": (1, 0.732, 0.002),
    "manhattan": (1, 0.721, 0.002),
    "chebyshev": (1, 0.712, 0.002),
    "minkowski": (1, 0.740, 0.002),
}


if __name__ == "__main__":
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    raw_summary = parse_summary(os.path.join(ROOT, "baseline_summary.txt"))

    make_title_slide(prs)
    make_data_slide(prs)
    make_method_slide(prs)
    make_baseline_boxplot_slide(prs)
    make_all_distances_slide(prs)
    make_k_selection_slide(prs)
    if raw_summary:
        make_baseline_table_slide(prs, raw_summary)
    make_wrong_slide(prs)
    make_issues_slide(prs)
    make_pipeline_overview_slide(prs)
    make_pipeline_perdigit_slide(prs)
    make_stage_bbox_slide(prs)
    make_stage_center_slide(prs)
    make_stage_rotate_slide(prs)
    make_stage_gaussian_slide(prs)
    make_results_slide(prs)
    if raw_summary:
        make_final_comparison_slide(prs, raw_summary, PREPROCESSED_RESULTS)
    make_extras_slide(prs)
    make_conclusion_slide(prs)

    out = os.path.join(REPO, "KNN_Presentation.pptx")
    prs.save(out)
    print(f"saved {out}  ({len(prs.slides)} slides)")
