from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

OUT = r"C:\Users\Liu Chenhao\Desktop\OOD-baseline\EEGOOD\method_editable.pptx"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Theme colors
BLUE = RGBColor(28, 96, 214)
ORANGE = RGBColor(230, 95, 0)
PURPLE = RGBColor(108, 44, 176)
GREEN = RGBColor(40, 140, 60)
RED = RGBColor(196, 40, 40)
DARK = RGBColor(25, 25, 25)
GRAY_BG = RGBColor(245, 245, 245)

def set_line(shape, color, w=1.75):
    shape.line.color.rgb = color
    shape.line.width = Pt(w)

def set_fill(shape, color=None):
    if color is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = color

def add_text(shape, text, size=14, bold=False, color=DARK, align=PP_ALIGN.CENTER):
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    p.alignment = align

def rr(slide, x,y,w,h, line=DARK, fill=None, rad=True):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rad else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    set_line(shp, line)
    set_fill(shp, fill)
    return shp

def arrow(slide, x1,y1,x2,y2, color=DARK, w=2):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    set_line(ln, color, w)
    ln.line.end_arrowhead = True
    return ln

# Slide 1: Overall pipeline
s1 = prs.slides.add_slide(prs.slide_layouts[6])
bg = rr(s1, 0.1,0.1,13.1,7.3, line=RGBColor(220,220,220), fill=GRAY_BG, rad=False)

# Header
tag = rr(s1, 0.2,0.2,0.35,0.35, line=RGBColor(10,31,86), fill=RGBColor(10,31,86))
add_text(tag, "A", 18, True, RGBColor(255,255,255))
add_text(rr(s1,0.62,0.18,2.8,0.42,line=GRAY_BG,fill=GRAY_BG), "Overall pipeline", 24, True, DARK, PP_ALIGN.LEFT)

# Left sequence block
seq = rr(s1,0.2,1.35,2.2,1.0,line=RGBColor(120,120,120),fill=RGBColor(250,250,250))
add_text(rr(s1,0.35,1.0,1.9,0.28,line=GRAY_BG,fill=GRAY_BG), "Temporal input sequence", 12, True)
for i,lab in enumerate(["x(t-2)","x(t-1)","x(t)"]):
    b = rr(s1,0.3+i*0.68,1.48,0.55,0.55,line=RGBColor(80,80,80),fill=RGBColor(230,236,246))
    add_text(b, "frame", 9)
    add_text(rr(s1,0.35+i*0.68,2.07,0.45,0.22,line=GRAY_BG,fill=GRAY_BG), lab, 12, True)
arrow(s1,2.45,1.85,2.85,1.85)

# Backbone
back = rr(s1,2.9,0.95,1.45,1.8,line=RGBColor(130,130,130),fill=RGBColor(240,240,240))
add_text(back, "Backbone\nmodel f(.)", 18, True)

# top blue path
logits = rr(s1,4.95,0.75,1.15,0.7,line=BLUE,fill=RGBColor(238,245,255))
add_text(logits,"logits\nz_t in R^C",13,True,BLUE)
energy = rr(s1,6.2,0.55,2.4,0.95,line=BLUE,fill=RGBColor(238,245,255))
add_text(energy,"Energy score\nE_t = T log sum exp(z_t,i / T)",13,True,BLUE)
clsz = rr(s1,8.95,0.55,1.55,0.95,line=BLUE,fill=RGBColor(238,245,255))
add_text(clsz,"z-score norm\ncls_z=(E_t-mu)/sigma",12,True,BLUE)
pred = rr(s1,5.9,1.72,1.75,0.45,line=BLUE,fill=RGBColor(250,252,255))
add_text(pred,"Prediction: argmax softmax(z_t)",11,True,BLUE)
add_text(rr(s1,6.9,0.2,2.2,0.28,line=GRAY_BG,fill=GRAY_BG),"classification confidence",12,True,BLUE)
arrow(s1,4.35,1.05,4.95,1.05,BLUE)
arrow(s1,6.1,1.05,6.2,1.05,BLUE)
arrow(s1,8.6,1.05,8.95,1.05,BLUE)

# bottom orange path
fe = rr(s1,3.4,3.15,2.05,1.1,line=ORANGE,fill=RGBColor(255,246,236))
add_text(fe,"feature embeddings\nh_{t-2}  h_{t-1}  h_t in R^d",12,True,ORANGE)
core = rr(s1,5.7,2.5,1.8,1.5,line=ORANGE,fill=RGBColor(255,246,236))
add_text(core,"Temporal consistency\n(core innovation)\nΔ²h_t = h_t -2h_{t-1}+h_{t-2}",12,True,ORANGE)
tid = rr(s1,7.75,2.58,1.1,1.35,line=ORANGE,fill=RGBColor(255,246,236))
add_text(tid,"temporal ID\nS_t = φ(Δ²h_t)",11,True,ORANGE)
tempz = rr(s1,8.98,2.58,0.95,1.35,line=ORANGE,fill=RGBColor(255,246,236))
add_text(tempz,"z-score\n temp_z\n= S_t/σ",11,True,ORANGE)
arrow(s1,4.35,2.85,3.4,2.85,ORANGE)
arrow(s1,5.45,3.7,5.7,3.2,ORANGE)
arrow(s1,7.5,3.25,7.75,3.25,ORANGE)
arrow(s1,8.85,3.25,8.98,3.25,ORANGE)

# fusion and output
fusion = rr(s1,10.1,1.75,1.8,1.0,line=PURPLE,fill=RGBColor(247,240,255))
add_text(fusion,"ID score fusion\nID_t = α·cls_z + γ·temp_z",12,True,PURPLE)
ood = rr(s1,12.2,2.0,0.95,0.65,line=PURPLE,fill=RGBColor(250,245,255))
add_text(ood,"OOD score\nOOD_t=-ID_t",12,True,PURPLE)
arrow(s1,10.5,1.5,10.5,1.75,BLUE)
arrow(s1,9.93,3.25,10.45,2.75,ORANGE)
arrow(s1,11.9,2.28,12.2,2.28,PURPLE)

note = rr(s1,10.35,3.45,2.6,0.75,line=RGBColor(80,80,80),fill=RGBColor(250,250,250),rad=False)
note.line.dash_style = 2
add_text(note,"μ and σ are estimated on\ntraining ID data during fit()",11)

# Slide 2: why second-order difference helps
s2 = prs.slides.add_slide(prs.slide_layouts[6])
bg2 = rr(s2,0.1,0.1,13.1,7.3, line=RGBColor(220,220,220), fill=GRAY_BG, rad=False)

tag2 = rr(s2,0.2,0.2,0.35,0.35, line=RGBColor(10,31,86), fill=RGBColor(10,31,86))
add_text(tag2, "B", 18, True, RGBColor(255,255,255))
add_text(rr(s2,0.62,0.18,7.5,0.42,line=GRAY_BG,fill=GRAY_BG), "Why second-order temporal difference helps", 22, True, DARK, PP_ALIGN.LEFT)

left = rr(s2,0.35,1.1,4.15,4.8,line=GREEN,fill=RGBColor(240,250,242))
add_text(rr(s2,0.8,1.25,3.2,0.35,line=RGBColor(240,250,242),fill=RGBColor(240,250,242)),"In-distribution / temporally smooth",16,True,GREEN)
add_text(rr(s2,0.7,5.35,3.4,0.45,line=RGBColor(225,245,230),fill=RGBColor(225,245,230)),"small |Δ²h_t|  ->  high ID score",16,True,GREEN)

mid = rr(s2,5.1,0.95,2.5,5.0,line=ORANGE,fill=RGBColor(255,250,245))
add_text(mid,"TemporalMethod compares\ncurrent feature with\nprevious two samples.\n\nΔ²h_t = h_t - 2h_{t-1} + h_{t-2}",15,True,DARK)

right = rr(s2,8.2,1.1,4.45,4.8,line=RED,fill=RGBColor(255,245,245))
add_text(rr(s2,9.1,0.75,3.1,0.35,line=GRAY_BG,fill=GRAY_BG),"OOD / temporally inconsistent",16,True,RED)
add_text(rr(s2,8.7,5.35,3.5,0.45,line=RGBColor(255,236,236),fill=RGBColor(255,236,236)),"large |Δ²h_t|  ->  low ID / high OOD",16,True,RED)

# simple trend lines / dots
arrow(s2,0.85,4.85,3.85,4.85,DARK,1.5)
arrow(s2,0.85,4.85,0.85,1.65,DARK,1.5)
for x,y,c in [(1.2,4.2,GREEN),(1.95,4.0,GREEN),(2.7,3.85,GREEN),(3.45,3.6,GREEN),(3.95,3.35,GREEN)]:
    d=s2.shapes.add_shape(MSO_SHAPE.OVAL,Inches(x),Inches(y),Inches(0.12),Inches(0.12));set_fill(d,c);set_line(d,c,1)

arrow(s2,8.55,4.85,11.9,4.85,DARK,1.5)
arrow(s2,8.55,4.85,8.55,1.55,DARK,1.5)
for x,y,c in [(8.9,4.15,RGBColor(240,150,150)),(9.7,4.2,RGBColor(240,150,150)),(10.4,4.3,RGBColor(240,150,150)),(11.2,3.25,RED)]:
    d=s2.shapes.add_shape(MSO_SHAPE.OVAL,Inches(x),Inches(y),Inches(0.12),Inches(0.12));set_fill(d,c);set_line(d,c,1)

# dashed connectors to center
c1 = s2.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(4.5), Inches(2.9), Inches(5.1), Inches(2.5))
set_line(c1, GREEN, 1.5); c1.line.dash_style = 2
c2 = s2.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(7.6), Inches(2.5), Inches(8.2), Inches(2.9))
set_line(c2, RED, 1.5); c2.line.dash_style = 2

prs.save(OUT)
print(OUT)
