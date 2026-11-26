"""Shared English PDF helpers: paginated flowable reports and 16:9 canvas slides."""
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (BaseDocTemplate, Frame, Image, LongTable, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Table, TableStyle)

PAGE = landscape(A4)
MARGIN = 38
WIDTH = PAGE[0] - 2*MARGIN
COLUMN = (WIDTH-16)/2
NAVY = colors.HexColor("#16324F")
TEAL = colors.HexColor("#087E8B")
PALE = colors.HexColor("#EDF3F8")

STYLES = getSampleStyleSheet()
STYLES.add(ParagraphStyle("ReportTitle", fontName="Helvetica-Bold", fontSize=24, leading=28, textColor=NAVY, spaceAfter=10))
STYLES.add(ParagraphStyle("ReportHeading", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=NAVY, spaceBefore=3, spaceAfter=9, keepWithNext=True))
STYLES.add(ParagraphStyle("ReportBody", fontName="Helvetica", fontSize=9, leading=12, spaceAfter=7, textColor=colors.HexColor("#263445")))
STYLES.add(ParagraphStyle("ReportSmall", parent=STYLES["ReportBody"], fontSize=7.6, leading=10, spaceAfter=3))
STYLES.add(ParagraphStyle("ReportCell", fontName="Helvetica", fontSize=8, leading=10, textColor=colors.HexColor("#263445")))
STYLES.add(ParagraphStyle("ReportCaption", parent=STYLES["ReportCell"], fontSize=7.5, leading=9.5, alignment=TA_CENTER))


# ---------------------------------------------------------------- flowable reports
def p(text, style="ReportBody"):
    return Paragraph(text, STYLES[style])


def plain(text):
    return escape(str(text))


def heading(text):
    item = p(plain(text), "ReportHeading")
    item.bookmark_title = text
    return item


class ReportDocument(BaseDocTemplate):
    def __init__(self, path, title, kind):
        super().__init__(str(path), pagesize=PAGE, leftMargin=MARGIN, rightMargin=MARGIN,
                         topMargin=58, bottomMargin=36, title=title, author="hand_test", pageCompression=1)
        self.report_kind = kind
        self.section = "Summary"
        self.bookmark_count = 0
        height = PAGE[1]-58-36
        main = Frame(MARGIN, 36, WIDTH, height, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        left = Frame(MARGIN, 36, COLUMN, height, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        right = Frame(MARGIN+COLUMN+16, 36, COLUMN, height, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate(id="main", frames=[main], onPage=self._page, onPageEnd=self._footer),
                               PageTemplate(id="appendix", frames=[left, right], onPage=self._page, onPageEnd=self._footer)])

    def _page(self, canvas, doc):
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(MARGIN, PAGE[1]-26, self.report_kind.upper())
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(PAGE[0]-MARGIN, PAGE[1]-26, "hand_test | Frozen ResNet18 | A-Z")
        canvas.setStrokeColor(colors.HexColor("#CAD7E4"))
        canvas.line(MARGIN, PAGE[1]-36, PAGE[0]-MARGIN, PAGE[1]-36)
        canvas.restoreState()

    def _footer(self, canvas, doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#576677"))
        canvas.setFont("Helvetica", 7)
        canvas.drawString(MARGIN, 19, self.section)
        canvas.drawRightString(PAGE[0]-MARGIN, 19, f"Page {doc.page}")
        canvas.restoreState()

    def afterFlowable(self, item):
        if hasattr(item, "bookmark_title"):
            self.section = item.bookmark_title
            key = "section_" + str(self.bookmark_count)
            self.bookmark_count += 1
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(item.bookmark_title, key, 0, False)


def table(rows, widths=None, *, font_size=8, row_height=None, repeat=1):
    result = LongTable(rows, colWidths=widths, repeatRows=repeat, hAlign="LEFT",
                       rowHeights=row_height, splitByRow=1)
    result.setStyle(TableStyle([
        ("FONTNAME", (0,0), (-1,-1), "Helvetica"), ("FONTSIZE", (0,0), (-1,-1), font_size),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("BACKGROUND", (0,0), (-1,0), NAVY),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, PALE]),
        ("LINEBELOW", (0,0), (-1,0), 0.5, NAVY),
    ]))
    return result


def image(path, max_width=WIDTH, max_height=420):
    from PIL import Image as PILImage
    with PILImage.open(path) as source:
        width, height = source.size
    scale = min(max_width/width, max_height/height)
    return Image(str(path), width=width*scale, height=height*scale)


def matrix_story(title, values, classes, *, normalized=False):
    values = np.asarray(values)
    rows = [[""]+list(classes)]
    for i, label in enumerate(classes):
        rows.append([label]+[(f"{v:.3f}" if normalized else str(int(v))) if v else "" for v in values[i]])
    width = WIDTH/(len(classes)+1)
    item = Table(rows, colWidths=[width]*(len(classes)+1), rowHeights=14.5)
    commands = [("FONTNAME",(0,0),(-1,-1),"Helvetica"),("FONTSIZE",(0,0),(-1,-1),7.2),
        ("ALIGN",(0,0),(-1,-1),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),
        ("BACKGROUND",(0,0),(-1,0),NAVY),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("BACKGROUND",(0,1),(0,-1),PALE),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0)]
    maximum = 1.0 if normalized else float(values.max()) or 1.0
    for r in range(len(classes)):
        for c in range(len(classes)):
            fraction = float(values[r,c])/maximum
            background = colors.Color(1-0.9*fraction, 1-0.76*fraction, 1-0.58*fraction)
            commands.append(("BACKGROUND",(c+1,r+1),(c+1,r+1),background))
            if fraction > 0.58:
                commands.append(("TEXTCOLOR",(c+1,r+1),(c+1,r+1),colors.white))
    item.setStyle(TableStyle(commands))
    return [PageBreak(), heading(title), p("Rows: target labels. Columns: classifier predictions. Blank cells are zero. " +
            ("Values are normalized within each target class." if normalized else "Values are sample counts.")), item]


def append_records(story, title, rows, widths, legend):
    story.extend([NextPageTemplate("appendix"), PageBreak(), heading(title), p(legend, "ReportSmall")])
    values = table(rows, widths, font_size=7.4, row_height=12.2)
    values.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),3),("RIGHTPADDING",(0,0),(-1,-1),3),
                                ("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0)]))
    story.append(values)


def build(path, story, title, kind):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pdf")
    document = ReportDocument(temporary, title, kind)
    document.build(story)
    temporary.replace(path)
    return path


# ---------------------------------------------------------------- canvas slides
def slide_text(canvas, x, y, value, size=15, *, bold=False, color=colors.black, align="left"):
    canvas.setFillColor(color)
    canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    {"left": canvas.drawString, "center": canvas.drawCentredString,
     "right": canvas.drawRightString}[align](x, y, str(value))


def slide_paragraph(canvas, value, x, top, width, size=15, *, color=colors.black, leading=1.35):
    """Draw ReportLab-markup text whose top edge is at ``top``; return its height."""
    style = ParagraphStyle("slide", fontName="Helvetica", fontSize=size, leading=size*leading, textColor=color)
    block = Paragraph(value, style)
    _, height = block.wrap(width, 700)
    block.drawOn(canvas, x, top-height)
    return height


def slide_table(canvas, rows, widths, top, row_height, size, *, header, ink, pale, x=48,
                center_columns=False, left_padding=10, right_padding=6, header_rule=False):
    """Header-row table with alternating row backgrounds; top edge at ``top``; return its height."""
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), size), ("BACKGROUND", (0, 0), (-1, 0), header),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("TEXTCOLOR", (0, 1), (-1, -1), ink),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, pale]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), left_padding), ("RIGHTPADDING", (0, 0), (-1, -1), right_padding),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]
    if center_columns:
        commands.append(("ALIGN", (1, 0), (-1, -1), "CENTER"))
    if header_rule:
        commands.append(("LINEBELOW", (0, 0), (-1, 0), 1, header))
    item = Table(rows, colWidths=widths, rowHeights=row_height)
    item.setStyle(TableStyle(commands))
    _, height = item.wrap(sum(widths), 650)
    item.drawOn(canvas, x, top-height)
    return height


def slide_image(canvas, source, x, y, width, height, *, border=None):
    """Draw a PIL image or path at (x, y) with an optional border colour."""
    from reportlab.lib.utils import ImageReader
    canvas.drawImage(ImageReader(source), x, y, width, height, mask="auto")
    if border is not None:
        canvas.setStrokeColor(border)
        canvas.rect(x, y, width, height, stroke=1, fill=0)
