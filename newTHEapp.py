"""
╔══════════════════════════════════════════════════════════════════╗
║         GRAPHOLOGY — Complete Web App                            ║
║         CNN Model + Feature Extraction + Auto Conclusions        ║
╠══════════════════════════════════════════════════════════════════╣
║  FOLDER STRUCTURE:                                               ║
║    my_project/                                                   ║
║    ├── app.py                    ← this file                     ║
║    ├── best_graphology_model.keras  ← trained model              ║
║    ├── conclusions.py            ← auto conclusions              ║
║    └── requirements.txt                                          ║
║                                                                  ║
║  RUN:  streamlit run app.py                                      ║
╚══════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io, os, time
from PIL import Image

st.set_page_config(
    page_title="Graphology AI",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════════
#  SECTION 1 — CONFIGURATION
# ══════════════════════════════════════════════════════════════════

MODEL_PATH  = "best_graphology_model.keras"   # put .keras file in same folder as app.py
IMG_H       = 64
IMG_W       = 256
TPD_WINDOWS = 5

FEATURE_NAMES = [
    "baseline_score","baseline_regularity","slant_score",
    "tbar_score","tbar_length","fbar_score","fbar_length",
    "zbar_score","letter_size_score","letter_size_norm",
    "letter_spacing_score","word_spacing_score",
    "left_margin_score","right_margin_score",
    "ink_density","component_count_norm",
]
NUM_HC = len(FEATURE_NAMES)

TRAIT_NAMES = [
    "Openness", "Conscientiousness", "Extraversion",
    "Agreeableness", "Neuroticism", "Optimism", "Self-Esteem"
]

TRAIT_COLORS = [
    "#4ecca3","#4e9bcc","#e0b04e",
    "#a04ecc","#e94560","#4ecc4e","#cc9b4e"
]

TRAIT_DESCRIPTIONS = {
    "Openness"         : "Creativity, curiosity, openness to experience.",
    "Conscientiousness": "Organisation, discipline, reliability.",
    "Extraversion"     : "Sociability, assertiveness, positive energy.",
    "Agreeableness"    : "Cooperation, empathy, friendliness.",
    "Neuroticism"      : "Emotional instability, anxiety tendency.",
    "Optimism"         : "Positive outlook, forward-thinking attitude.",
    "Self-Esteem"      : "Confidence, self-worth, belief in abilities.",
}

# Personality weight matrix (7 traits × 16 features)
PERSONALITY_WEIGHTS = np.array([
    [0.1,0.0,0.4,0.3,0.2,0.3,0.3,-0.2,0.4,0.3,0.3,0.3,0.1,0.2,0.1,0.0],
    [0.2,0.6,0.0,0.5,0.4,0.3,0.1, 0.5,0.0,-0.1,-0.2,0.1,0.3,0.1,0.1,0.2],
    [0.2,0.1,0.5,0.2,0.3,0.1,0.2, 0.0,0.6,0.4,0.3,0.2,-0.3,-0.2,0.2,0.3],
    [0.3,0.4,0.1,0.2,0.2,0.2,0.3, 0.3,0.1,0.1,0.2,0.2,0.2,0.2,0.0,0.1],
    [-0.4,-0.5,0.1,-0.4,-0.1,-0.2,-0.1,-0.3,0.1,0.1,0.2,0.1,0.0,0.1,0.1,-0.1],
    [0.9,0.3,0.2,0.2,0.1,0.1,0.1,0.1,0.1,0.0,0.1,0.1,0.0,0.1,0.0,0.0],
    [0.1,0.3,0.2,0.9,0.4,0.2,0.1,0.2,0.2,0.0,0.1,0.2,0.2,0.2,0.0,0.1],
], dtype=np.float32)


# ══════════════════════════════════════════════════════════════════
#  SECTION 2 — MODEL LOADING
# ══════════════════════════════════════════════════════════════════

@st.cache_resource
def load_model():
    """Load trained .keras model once and cache it for the session."""
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        return None


def predict_personality(model, norm_img, hc_vec):
    """
    Run personality prediction.
    If model is loaded  → CNN inference (dual-stream).
    If model is missing → rule-based fallback using weight matrix.

    Returns: dict {trait_name: score_0_to_1}
    """
    if model is not None:
        try:
            img_in = np.expand_dims(norm_img, axis=(0, -1)).astype(np.float32)
            hc_in  = hc_vec.reshape(1, -1).astype(np.float32)
            _, per = model.predict(
                {"image_input": img_in, "hc_input": hc_in},
                verbose=0
            )
            return {t: round(float(v), 3) for t, v in zip(TRAIT_NAMES, per[0])}
        except Exception:
            pass   # fall through to rule-based

    # Rule-based fallback
    raw    = PERSONALITY_WEIGHTS @ hc_vec
    scores = 1 / (1 + np.exp(-(raw * 2 - 1.5)))
    return {t: round(float(s), 3) for t, s in zip(TRAIT_NAMES, scores)}


# ══════════════════════════════════════════════════════════════════
#  SECTION 3 — CSS
# ══════════════════════════════════════════════════════════════════

def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

    :root {
        --bg:      #080c14;
        --panel:   #0d1520;
        --card:    #111c2e;
        --card2:   #152035;
        --border:  #1a2a40;
        --border2: #203048;
        --green:   #4ecca3;
        --blue:    #378add;
        --amber:   #e0b04e;
        --red:     #e94560;
        --purple:  #a04ecc;
        --text:    #dde2ec;
        --muted:   #5a6880;
        --muted2:  #364458;
    }

    html,body,[data-testid="stAppViewContainer"] {
        background:var(--bg)!important;
        color:var(--text)!important;
        font-family:'DM Mono',monospace!important;
    }
    [data-testid="stHeader"],[data-testid="stToolbar"],
    [data-testid="stSidebar"],footer,#MainMenu { display:none!important; }
    .main .block-container { padding:0!important;max-width:100%!important; }

    .hero {
        background:var(--panel);border-bottom:1px solid var(--border);
        padding:1.8rem 3rem 1.4rem;
    }
    .hero-title {
        font-family:'Syne',sans-serif;font-size:2.2rem;font-weight:800;
        letter-spacing:-.03em;margin:0;color:var(--text);
    }
    .hero-title span { color:var(--green); }
    .hero-sub {
        font-size:.7rem;letter-spacing:.14em;text-transform:uppercase;
        color:var(--muted);margin-top:.35rem;
    }

    .card {
        background:var(--card);border:1px solid var(--border);
        border-radius:8px;padding:1.3rem;margin-bottom:1rem;
    }
    .card-title {
        font-size:.58rem;letter-spacing:.22em;text-transform:uppercase;
        color:var(--muted);border-bottom:1px solid var(--border);
        padding-bottom:.45rem;margin-bottom:.9rem;
    }

    /* Feature rows */
    .fblock { margin-bottom:.9rem;padding-bottom:.9rem;border-bottom:1px solid var(--border2); }
    .fblock:last-child { border-bottom:none;margin-bottom:0;padding-bottom:0; }
    .fhead { display:grid;grid-template-columns:160px 140px 1fr;gap:.6rem;align-items:start; }
    .f-label  { font-size:.65rem;color:var(--muted);line-height:1.4; }
    .f-value  { font-family:'Syne',sans-serif;font-size:.9rem;font-weight:700; }
    .f-raw    { font-size:.6rem;color:var(--muted2);margin-top:2px; }
    .sbar-bg  { height:3px;background:var(--border2);border-radius:2px;margin-top:5px; }
    .sbar-fill{ height:100%;border-radius:2px; }

    /* Trait bars */
    .trait-row {
        display:flex;align-items:center;gap:.8rem;margin-bottom:.6rem;
    }
    .trait-name  { font-size:.68rem;color:var(--muted);width:145px;flex-shrink:0; }
    .trait-bar-bg{ flex:1;height:5px;background:var(--border2);border-radius:3px;overflow:hidden; }
    .trait-bar-fill { height:100%;border-radius:3px; }
    .trait-score { font-size:.68rem;color:var(--text);width:36px;text-align:right;flex-shrink:0; }
    .trait-desc  { font-size:.58rem;color:var(--muted2);margin:-0.3rem 0 0.4rem 153px;line-height:1.3; }

    /* Conclusion */
    .conclusion-box {
        background:var(--card2);border:1.5px solid var(--green);
        border-radius:10px;padding:1.8rem;margin-top:1rem;
    }
    .conclusion-author {
        font-size:.6rem;letter-spacing:.2em;text-transform:uppercase;
        color:var(--green);margin-bottom:.6rem;
    }
    .conclusion-text {
        font-family:'Syne',sans-serif;font-size:1rem;font-weight:600;
        color:var(--text);line-height:1.75;white-space:pre-wrap;
    }

    /* f-conclusion tag */
    .f-conclusion {
        background:var(--card2);border-left:2px solid var(--green);
        border-radius:0 5px 5px 0;padding:.5rem .85rem;margin-top:.5rem;
        font-size:.67rem;color:var(--text);line-height:1.6;
    }
    .f-rule {
        font-size:.57rem;color:var(--muted2);margin-top:.22rem;
        font-style:italic;line-height:1.4;
    }

    /* TPD */
    .tpd-row {
        display:grid;grid-template-columns:140px 1fr 80px;
        gap:.6rem;align-items:start;padding:.4rem 0;
        border-bottom:1px solid var(--border2);
    }
    .tpd-label { font-size:.63rem;color:var(--muted); }

    /* Pill */
    .pill {
        display:inline-block;padding:.15rem .55rem;border-radius:100px;
        font-size:.58rem;letter-spacing:.1em;text-transform:uppercase;font-weight:500;
    }
    .pg { background:rgba(78,204,163,.12);color:#4ecca3;border:1px solid rgba(78,204,163,.25); }
    .pb { background:rgba(55,138,221,.12);color:#378add;border:1px solid rgba(55,138,221,.25); }
    .pr { background:rgba(233,69,96,.12); color:#e94560;border:1px solid rgba(233,69,96,.25); }
    .pa { background:rgba(224,176,78,.12);color:#e0b04e;border:1px solid rgba(224,176,78,.25); }
    .pp { background:rgba(160,78,204,.12);color:#a04ecc;border:1px solid rgba(160,78,204,.25); }

    /* Streamlit overrides */
    [data-testid="stFileUploadDropzone"] {
        background:var(--card)!important;
        border:1.5px dashed var(--border2)!important;
        border-radius:8px!important;color:var(--muted)!important;
    }
    [data-testid="stFileUploadDropzone"]:hover { border-color:var(--green)!important; }
    .stButton button {
        background:var(--green)!important;color:#080c14!important;border:none!important;
        border-radius:4px!important;font-family:'Syne',sans-serif!important;
        font-weight:700!important;font-size:.74rem!important;
        letter-spacing:.14em!important;text-transform:uppercase!important;
        padding:.55rem 1.2rem!important;width:100%!important;
    }
    .stButton button:hover { opacity:.85!important; }
    textarea {
        background:var(--card2)!important;border:1px solid var(--border2)!important;
        color:var(--text)!important;border-radius:6px!important;
        font-family:'DM Mono',monospace!important;font-size:.78rem!important;
    }
    textarea:focus { border-color:var(--green)!important;outline:none!important; }
    label { color:var(--muted)!important;font-size:.66rem!important; }
    div[data-testid="stImage"] img { border-radius:6px;border:1px solid var(--border); }
    ::-webkit-scrollbar { width:4px; }
    ::-webkit-scrollbar-thumb { background:var(--border2);border-radius:2px; }

    @keyframes fadeUp {
        from{opacity:0;transform:translateY(10px)}
        to  {opacity:1;transform:translateY(0)}
    }
    .anim { animation:fadeUp .4s ease forwards; }
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  SECTION 4 — IMAGE PREPROCESSING
# ══════════════════════════════════════════════════════════════════

def full_preprocess(img_gray):
    d    = cv2.GaussianBlur(img_gray, (3,3), sigmaX=0.8)
    cl   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enh  = cl.apply(d)
    bin_ = cv2.adaptiveThreshold(enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 15, 8)
    c    = np.column_stack(np.where(bin_ > 0))
    if len(c) >= 50:
        a = cv2.minAreaRect(c)[-1]
        a = -(90+a) if a < -45 else -a
        if abs(a) > 0.5:
            h, w = bin_.shape
            M    = cv2.getRotationMatrix2D((w//2, h//2), a, 1.0)
            bin_ = cv2.warpAffine(bin_, M, (w,h), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
    k    = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    bin_ = cv2.morphologyEx(bin_, cv2.MORPH_OPEN, k)
    norm = cv2.resize(enh, (IMG_W, IMG_H)).astype(np.float32) / 255.0
    return enh, bin_, norm


# ══════════════════════════════════════════════════════════════════
#  SECTION 5 — FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════

def detect_letters(binary):
    ih, iw = binary.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = []
    for i in range(1, len(stats)):
        x, y, w, h, a = stats[i][:5]
        if a < 15 or w > iw*.9 or h > ih*.9: continue
        if w/max(h,1) > 10 or w/max(h,1) < 0.05: continue
        out.append((x, y, w, h))
    return out

def baseline_y_val(binary, comps):
    if not comps: return binary.shape[0] * .7
    bys  = [y+h for x,y,w,h in comps]
    hist, edges = np.histogram(bys, bins=max(binary.shape[0]//3, 5))
    pk   = np.argmax(hist)
    return float((edges[pk] + edges[pk+1]) / 2)

def measure_baseline(binary, comps):
    if len(comps) < 4:
        return {"direction":"Level (Straight)","trait":"Balanced","score":.5,
                "regularity":.5,"slope":0.0,"slope_deg":0.0}
    xs    = np.array([x+w/2 for x,y,w,h in comps])
    ys    = np.array([y+h   for x,y,w,h in comps])
    slope = float(np.polyfit(xs, ys, 1)[0]) if xs.std() > 1e-6 else 0.0
    TH    = 0.05
    if slope < -TH:   d,t,s = "Ascending (Rising)","Optimistic",  min(1.0,.5+abs(slope)*5)
    elif slope > TH:  d,t,s = "Descending (Falling)","Pessimistic",max(0.0,.5-slope*5)
    else:             d,t,s = "Level (Straight)","Balanced",.5
    bl  = baseline_y_val(binary, comps)
    reg = float(np.clip(1.0 - np.std(np.abs(ys-bl))/20.0, 0, 1))
    return {"direction":d,"trait":t,"score":round(s,4),
            "regularity":round(reg,4),"slope":round(slope,6),
            "slope_deg":round(float(np.degrees(np.arctan(slope))),2)}

def find_hstrokes(binary, mr=0.03):
    iw = binary.shape[1]
    ml = max(5, int(iw*mr))
    k  = cv2.getStructuringElement(cv2.MORPH_RECT, (ml,1))
    d  = cv2.dilate(cv2.erode(binary, k), k)
    cnts, _ = cv2.findContours(d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(x,y,w,h) for cnt in cnts
            for x,y,w,h in [cv2.boundingRect(cnt)] if w/max(h,1) > 3]

T_ZONES = [
    (0.00,0.20,"Above the stem",           "Dreamer",          0.6),
    (0.20,0.35,"Crossed very high",         "High Self-Esteem",1.0),
    (0.35,0.55,"Crossed just above middle", "Moderate Self-Esteem",0.7),
    (0.55,0.75,"Crossed very low",          "Low Self-Esteem", 0.2),
]

def measure_tbar(binary, comps):
    ih, iw = binary.shape
    hs     = find_hstrokes(binary)
    bl     = baseline_y_val(binary, comps) if comps else ih*.75
    cd     = [(x,y,w,h) for x,y,w,h in hs if y < bl]
    if not cd:
        return {"present":False,"position_zone":"Not detected",
                "position_trait":"Not detected",
                "position_desc":"No t-bar crossbar found.",
                "length_norm":0.0,"length_category":"—","length_trait":"—",
                "score":.5,"avg_y_norm":None}
    ay   = float(np.median([y/ih for x,y,w,h in cd]))
    al   = float(np.median([w/iw for x,y,w,h in cd]))
    zone,trait,desc,score = "Crossed very low","Low Self-Esteem","Fears failure.",0.2
    for y0,y1,z,t,s in T_ZONES:
        if y0 <= ay < y1: zone,trait,score = z,t,s; break
    desc = {
        "Above the stem":           "Goals and dreams lose touch with reality.",
        "Crossed very high":        "Confidence, ambition, high goals and good self-image.",
        "Crossed just above middle":"Practical and successful person with realistic goals.",
        "Crossed very low":         "Fears failure, resists change.",
    }.get(zone, "")
    lcat = "Long" if al>0.15 else ("Medium" if al>0.07 else "Short")
    ldesc = {"Long":"High energy, drive and enthusiasm.",
             "Medium":"Balanced willpower and energy.",
             "Short":"Self-controlled, careful, avoids excess."}[lcat]
    return {"present":True,"position_zone":zone,"position_trait":trait,
            "position_desc":desc,"length_norm":round(al,4),
            "length_category":lcat,"length_trait":ldesc,
            "score":round(score,4),"avg_y_norm":round(ay,4)}

def measure_fbar(binary, comps):
    ih, iw = binary.shape
    hs     = find_hstrokes(binary, 0.02)
    bl     = baseline_y_val(binary, comps) if comps else ih*.75
    cd     = [(x,y,w,h) for x,y,w,h in hs if y < bl and w < iw*.3]
    if not cd:
        return {"present":False,"position_zone":"Not detected",
                "position_trait":"Not detected",
                "position_desc":"No f-bar found.",
                "length_norm":0.0,"length_category":"—","score":.5}
    ay = float(np.median([y/ih for x,y,w,h in cd]))
    al = float(np.median([w/iw for x,y,w,h in cd]))
    if ay < 0.35:   zone,trait,desc,score = "High","Idealistic / Imaginative","Abstract thinking.",0.85
    elif ay < 0.65: zone,trait,desc,score = "Middle","Practical / Realistic","Grounded, realistic.",0.55
    else:           zone,trait,desc,score = "Low","Materialistic / Grounded","Focused on concrete goals.",0.25
    lcat  = "Long" if al > 0.10 else "Short"
    ldesc = ("Generous, expressive." if lcat=="Long" else "Reserved, selective.")
    return {"present":True,"position_zone":zone,"position_trait":trait,
            "position_desc":desc,"length_norm":round(al,4),
            "length_category":lcat,"length_trait":ldesc,"score":round(score,4)}

def measure_zbar(binary):
    ih, iw = binary.shape
    hs     = find_hstrokes(binary, 0.02)
    cd     = [(x,y,w,h) for x,y,w,h in hs if .30*ih < y < .70*ih]
    if not cd:
        return {"present":False,"strength":0.0,"category":"Weak / Absent",
                "trait":"Abstract Thinker",
                "desc":"Intuitive thinker, may overlook small details.","score":.25}
    s = float(np.clip(np.median([w for x,y,w,h in cd]) / iw, 0, 1))
    if s > 0.12:   cat,trait,desc,score = "Strong","Clear Thinker / Good Memory","Systematic, logical, detail-oriented.",0.90
    elif s > 0.05: cat,trait,desc,score = "Moderate","Average Detail","Balanced thinking.",0.55
    else:          cat,trait,desc,score = "Weak","Abstract Thinker","Intuitive, big-picture thinker.",0.25
    return {"present":True,"strength":round(s,4),"category":cat,
            "trait":trait,"desc":desc,"score":round(score,4)}

SLANT_ZONES = [
    ( 15, 90,"Strong forward (>+15°)",       "Highly Emotional / Very Sociable",    "Driven by emotions, very sociable."),
    (  5, 15,"Slight forward (+5° to +15°)", "Sociable / Warm / Future-oriented",   "Warm, friendly, future-oriented."),
    ( -5,  5,"Upright (-5° to +5°)",         "Logical / Self-reliant / Controlled", "Logical, self-reliant, emotionally controlled."),
    (-15, -5,"Slight backward (-15° to -5°)","Somewhat Reserved / Independent",     "Reserved, self-sufficient."),
    (-90,-15,"Strong backward (<-15°)",      "Strongly Introverted / Past-oriented","Strongly introverted, emotionally reserved."),
]

def detect_slant(binary):
    edges = cv2.Canny(binary, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=30)
    if lines is None or len(lines) < 3:
        return {"angle":0.0,"zone":"Upright (-5° to +5°)",
                "trait":"Logical / Self-reliant / Controlled",
                "desc":"Logical thinker, self-reliant, emotionally controlled.","score":.5}
    angles = [np.degrees(l[0][1])-90 for l in lines if 50 < np.degrees(l[0][1]) < 130]
    if not angles:
        return {"angle":0.0,"zone":"Upright (-5° to +5°)",
                "trait":"Logical / Self-reliant / Controlled","desc":"","score":.5}
    a    = float(np.clip(np.median(angles), -60, 60))
    zone, trait, desc = "Upright (-5° to +5°)","Logical / Self-reliant / Controlled",""
    for lo,hi,z,t,d in SLANT_ZONES:
        if lo <= a < hi: zone,trait,desc = z,t,d; break
    return {"angle":round(a,2),"zone":zone,"trait":trait,"desc":desc,
            "score":round(float(np.clip((a+60)/120, 0, 1)), 4)}

def measure_letter_size(binary, comps):
    ih, iw = binary.shape
    if not comps:
        return {"mean_height_px":0,"mean_width_px":0,"normalized_height":.5,
                "category":"Medium","trait":"Adaptable / Balanced",
                "desc":"Adaptable, balanced.","score":.5}
    hs   = np.array([h for x,y,w,h in comps])
    ws   = np.array([w for x,y,w,h in comps])
    p5,p95 = np.percentile(hs,5), np.percentile(hs,95)
    fh   = hs[(hs>=p5)&(hs<=p95)]
    mh   = float(np.mean(fh) if len(fh)>0 else np.mean(hs))
    mw   = float(np.mean(ws))
    nh   = float(np.clip(mh/ih, 0, 1))
    if nh > 0.40:   cat,trait,desc,score = "Large","Extrovert / Sociable","Sociable, needs recognition, outgoing.",0.85
    elif nh < 0.20: cat,trait,desc,score = "Small","Introvert / Detail-oriented","Detail-oriented, scholarly, introverted.",0.20
    else:           cat,trait,desc,score = "Medium","Adaptable / Balanced","Adaptable, balanced.",0.55
    return {"mean_height_px":round(mh,1),"mean_width_px":round(mw,1),
            "normalized_height":round(nh,4),"category":cat,
            "trait":trait,"desc":desc,"score":round(score,4)}

def measure_spacing(binary, comps):
    iw = binary.shape[1]
    if len(comps) < 3:
        return {"letter_spacing_px":0,"word_spacing_px":0,
                "letter_category":"Normal","word_category":"Normal",
                "letter_trait":"Socially Comfortable","word_trait":"Balanced Awareness",
                "letter_desc":"","word_desc":"","letter_score":.5,"word_score":.5}
    sc   = sorted(comps, key=lambda c: c[0])
    gaps = np.array([sc[i][0]-(sc[i-1][0]+sc[i-1][2])
                     for i in range(1,len(sc))
                     if sc[i][0]-(sc[i-1][0]+sc[i-1][2]) >= 0])
    if len(gaps) == 0: gaps = np.array([5])
    med  = np.median(gaps)
    ls   = float(np.mean(gaps[gaps<=med])) if np.any(gaps<=med) else 3.0
    ws   = float(np.mean(gaps[gaps>med]))  if np.any(gaps>med)  else 8.0
    ls_n = ls/iw; ws_n = ws/iw
    lcat = "Wide" if ls_n>0.04 else ("Narrow" if ls_n<0.015 else "Normal")
    wcat = "Wide" if ws_n>0.08 else ("Narrow" if ws_n<0.04  else "Normal")
    LTRTS = {"Wide":("Independent / Freedom-loving","Values personal space, independent."),
             "Normal":("Socially Comfortable","Balanced personal boundaries."),
             "Narrow":("Dependent / Friendly","Friendly, comfortable in crowds.")}
    WTRTS = {"Wide":("Good Judgement / Wisdom","Clear thinker, good judgement."),
             "Normal":("Balanced Awareness","Balanced social awareness."),
             "Narrow":("Intrusive Tendencies","May overstep personal boundaries.")}
    lt,ld = LTRTS[lcat]; wt,wd = WTRTS[wcat]
    lsc = {"Wide":.85,"Normal":.50,"Narrow":.20}[lcat]
    wsc = {"Wide":.85,"Normal":.50,"Narrow":.20}[wcat]
    return {"letter_spacing_px":round(ls,1),"word_spacing_px":round(ws,1),
            "letter_category":lcat,"word_category":wcat,
            "letter_trait":lt,"word_trait":wt,"letter_desc":ld,"word_desc":wd,
            "letter_score":round(lsc,4),"word_score":round(wsc,4)}

def measure_margins(binary, comps):
    iw = binary.shape[1]
    if not comps:
        return {"left_px":0,"right_px":0,"left_norm":.1,"right_norm":.1,
                "left_category":"Normal","right_category":"Normal",
                "left_trait":"Balanced","right_trait":"Balanced",
                "left_desc":"","right_desc":"","left_score":.5,"right_score":.5}
    lm   = min(x for x,y,w,h in comps)
    rm   = iw - max(x+w for x,y,w,h in comps)
    ln   = lm/iw; rn = rm/iw
    lcat = "Wide" if ln>0.15 else ("Narrow" if ln<0.05 else "Normal")
    rcat = "Wide" if rn>0.15 else ("Narrow" if rn<0.05 else "Normal")
    LTRTS = {"Wide":("Reserved / Aesthetic","Reserved, aesthetic sense, cultured."),
             "Normal":("Balanced","Comfortable in social situations."),
             "Narrow":("Thrifty / Past-oriented","Thrifty, holds on to the past.")}
    RTRTS = {"Wide":("Fear of Future / Timid","Fearful of the future, cautious."),
             "Normal":("Balanced Future Outlook","Balanced attitude toward future."),
             "Narrow":("Bold / Socially Confident","Bold, socially confident, future-oriented.")}
    lt,ld = LTRTS[lcat]; rt,rd = RTRTS[rcat]
    lsc = {"Wide":.80,"Normal":.50,"Narrow":.25}[lcat]
    rsc = {"Wide":.20,"Normal":.50,"Narrow":.85}[rcat]
    return {"left_px":round(lm,1),"right_px":round(rm,1),
            "left_norm":round(ln,4),"right_norm":round(rn,4),
            "left_category":lcat,"right_category":rcat,
            "left_trait":lt,"right_trait":rt,"left_desc":ld,"right_desc":rd,
            "left_score":round(lsc,4),"right_score":round(rsc,4)}

def extract_feature_vec(binary):
    comps = detect_letters(binary)
    bl    = measure_baseline(binary, comps)
    sl    = detect_slant(binary)
    tb    = measure_tbar(binary, comps)
    fb    = measure_fbar(binary, comps)
    zb    = measure_zbar(binary)
    sz    = measure_letter_size(binary, comps)
    sp    = measure_spacing(binary, comps)
    mg    = measure_margins(binary, comps)
    ih,iw = binary.shape
    dens  = float(np.sum(binary>0))/(ih*iw)
    return np.array([
        bl["score"],bl["regularity"],sl["score"],
        tb["score"],tb.get("length_norm",0.0),fb["score"],fb.get("length_norm",0.0),
        zb["score"],sz["score"],sz["normalized_height"],
        sp["letter_score"],sp["word_score"],
        mg["left_score"],mg["right_score"],
        float(np.clip(dens*5,0,1)),
        float(np.clip(len(comps)/100,0,1)),
    ], dtype=np.float32)

def compute_tpd(binary, n=TPD_WINDOWS):
    ih, iw = binary.shape
    ww     = iw // n
    wf     = []
    for i in range(n):
        x0    = i * ww
        x1    = (iw if i==n-1 else (i+1)*ww)
        strip = binary[:, x0:x1]
        if strip.shape[1] < 20:
            strip = cv2.copyMakeBorder(strip,0,0,0,20-strip.shape[1],
                                       cv2.BORDER_CONSTANT, value=0)
        try:    fvec = extract_feature_vec(strip)
        except: fvec = np.full(NUM_HC, .5, dtype=np.float32)
        wf.append(fvec)
    wf     = np.array(wf)
    drift  = np.std(wf, axis=0)
    slopes = np.array([np.polyfit(range(n), wf[:,i], 1)[0] for i in range(NUM_HC)])
    stab   = np.clip(1.0 - drift*10, 0, 1)
    return wf, drift, slopes, stab


# ══════════════════════════════════════════════════════════════════
#  SECTION 6 — AUTO CONCLUSIONS (inline, no external file needed)
# ══════════════════════════════════════════════════════════════════

def conclude_baseline(bl):
    d = bl["direction"]; reg = bl.get("regularity",.5); deg = abs(bl.get("slope_deg",0))
    sub = "steep" if deg > 5 else "gentle"
    if d == "Ascending (Rising)":
        c = ("The baseline rises steeply — strongly optimistic, high energy, positive expectations."
             if sub=="steep" else
             "A gentle upward drift — generally optimistic, motivated, positive outlook.")
        p, pc = "Optimistic", "pg"
    elif d == "Descending (Falling)":
        c = ("The baseline falls significantly — fatigue, pessimism or stress detected."
             if sub=="steep" else
             "Slight downward drift — mild tiredness or cautious, realistic outlook.")
        p, pc = "Pessimistic / Tired", "pr"
    else:
        c = ("Level baseline — well-balanced, emotionally controlled, consistent personality.")
        p, pc = "Balanced", "pb"
    if reg > .80: c += " Very regular baseline confirms strong self-discipline."
    elif reg < .40: c += " Irregular baseline suggests emotional variability."
    rule = "Rising = optimistic · Falling = pessimistic/tired · Level = balanced"
    return {"conclusion":c,"rule":rule,"pill_text":p,"pill_cls":pc}

def conclude_slant(sl):
    a = sl["angle"]
    if a > 15:   c,p,pc = "Strongly forward slant — highly emotional, very sociable, spontaneous.", "Highly Emotional","pr"
    elif a > 5:  c,p,pc = "Moderate forward slant — warm, sociable, future-oriented, expressive.", "Sociable","pg"
    elif a >= -5:c,p,pc = "Upright slant — logical, self-reliant, emotionally controlled.", "Logical","pb"
    elif a >= -15:c,p,pc= "Slight backward slant — reserved, independent, self-sufficient.", "Reserved","pa"
    else:        c,p,pc = "Strong backward slant — deeply introverted, past-oriented, emotionally guarded.", "Introverted","pp"
    rule = "Forward = emotional/sociable · Upright = logical · Backward = reserved/introverted"
    return {"conclusion":c,"rule":rule,"pill_text":p,"pill_cls":pc}

def conclude_tbar(tb):
    if not tb["present"]:
        return {"conclusion":"No t-bar detected. Letter 't' may not be present in the sample.",
                "rule":"T-bar requires letter 't' to be measurable.",
                "pill_text":"Not detected","pill_cls":"pb"}
    pos = tb["position_zone"]; lcat = tb["length_category"]
    MAP = {
        "Crossed very high":         ("High self-esteem — confidence, ambition, high goals, good self-image.", "High Self-Esteem","pg"),
        "Above the stem":            ("Dreamer — goals and aspirations lose touch with practical reality.","Dreamer","pp"),
        "Crossed just above middle": ("Moderate self-esteem — practical, realistic, generally successful.","Moderate Self-Esteem","pb"),
        "Crossed very low":          ("Low self-esteem — fears failure, resists change, rarely satisfied.","Low Self-Esteem","pr"),
    }
    c, p, pc = MAP.get(pos, ("T-bar detected.","Detected","pb"))
    if lcat == "Long":   c += " Long t-bar adds enthusiasm and high drive."
    elif lcat == "Short":c += " Short t-bar indicates self-control and caution."
    rule = "High = confident · Middle = practical · Low = self-doubt · Above stem = dreamer · Length = energy"
    return {"conclusion":c,"rule":rule,"pill_text":p,"pill_cls":pc}

def conclude_fbar(fb):
    if not fb["present"]:
        return {"conclusion":"No f-bar detected. Letter 'f' may not be present in the sample.",
                "rule":"F-bar requires letter 'f' in the sample.",
                "pill_text":"Not detected","pill_cls":"pb"}
    pos  = fb["position_zone"]; lcat = fb["length_category"]
    MAP  = {
        "High":   ("High f-bar — idealistic, imaginative, abstract thinker.","Idealistic","pp"),
        "Middle": ("Middle f-bar — practical, realistic, grounded.","Practical","pb"),
        "Low":    ("Low f-bar — materialistic, highly grounded, concrete goals.","Materialistic","pa"),
    }
    c, p, pc = MAP.get(pos, ("F-bar detected.","Detected","pb"))
    if lcat == "Long":  c += " Long f-bar adds generosity and expressiveness."
    else:               c += " Short f-bar suggests selectivity and reserve."
    rule = "High = idealistic · Middle = practical · Low = materialistic · Length = generosity"
    return {"conclusion":c,"rule":rule,"pill_text":p,"pill_cls":pc}

def conclude_zbar(zb):
    MAP = {
        "Strong":       ("Strong z-bar — clear thinker, excellent memory, systematic, detail-oriented.","Clear Thinker","pg"),
        "Moderate":     ("Moderate z-bar — average attention to detail, balanced thinking.","Average Detail","pb"),
        "Weak / Absent":("Weak/absent z-bar — abstract, intuitive thinker, big-picture oriented.","Abstract Thinker","pp"),
        "Weak":         ("Weak z-bar — abstract, intuitive thinker, may overlook details.","Abstract Thinker","pp"),
    }
    c, p, pc = MAP.get(zb["category"], ("Z-bar measured.","Measured","pb"))
    rule = "Strong = analytical/detail-oriented · Weak = intuitive/abstract"
    return {"conclusion":c,"rule":rule,"pill_text":p,"pill_cls":pc}

def conclude_letter_size(sz):
    MAP = {
        "Large":  ("Large letters — extroverted, sociable, needs recognition, outgoing.","Extrovert","pg"),
        "Medium": ("Medium letters — adaptable, balanced, comfortable in social and solitary settings.","Adaptable","pb"),
        "Small":  ("Small letters — introverted, detail-oriented, scholarly, self-sufficient.","Introvert","pp"),
    }
    c, p, pc = MAP.get(sz["category"], ("Letter size measured.","Measured","pb"))
    rule = "Large = extrovert/recognition-seeking · Medium = balanced · Small = introvert/focused"
    return {"conclusion":c,"rule":rule,"pill_text":p,"pill_cls":pc}

def conclude_spacing(sp):
    lcat = sp["letter_category"]; wcat = sp["word_category"]
    LMAP = {
        "Wide":   ("Wide letter spacing — independent, values personal space, freedom-loving.","Independent","pg"),
        "Normal": ("Normal letter spacing — socially comfortable, balanced boundaries.","Comfortable","pb"),
        "Narrow": ("Narrow letter spacing — dependent, friendly, crowd-comfortable.","Dependent","pa"),
    }
    WMAP = {
        "Wide":   " Wide word spacing adds good judgement and wisdom.",
        "Normal": " Normal word spacing reflects balanced social awareness.",
        "Narrow": " Narrow word spacing suggests intrusive tendencies.",
    }
    c, p, pc = LMAP.get(lcat, ("Spacing measured.","Measured","pb"))
    c += WMAP.get(wcat, "")
    rule = "Letter: Wide=independent · Normal=comfortable · Narrow=dependent | Word: Wide=wise · Narrow=intrusive"
    return {"conclusion":c,"rule":rule,"pill_text":p,"pill_cls":pc}

def conclude_margins(mg):
    lcat = mg["left_category"]; rcat = mg["right_category"]
    LMAP = {
        "Wide":   ("Wide left margin — reserved, aesthetic sense, cultured.","Reserved","pb"),
        "Normal": ("Normal margins — balanced social approach.","Balanced","pb"),
        "Narrow": ("Narrow left margin — thrifty, frugal, past-oriented.","Thrifty","pa"),
    }
    RMAP = {
        "Wide":   " Wide right margin — fear of future, cautious, timid.",
        "Normal": " Normal right margin — balanced attitude toward the future.",
        "Narrow": " Narrow right margin — bold, socially confident, future-oriented.",
    }
    c, p, pc = LMAP.get(lcat, ("Margins measured.","Measured","pb"))
    c += RMAP.get(rcat, "")
    rule = "Left: Wide=reserved · Narrow=thrifty | Right: Wide=fearful · Narrow=bold"
    return {"conclusion":c,"rule":rule,"pill_text":p,"pill_cls":pc}

def conclude_tpd(wf, drift, slopes, stab):
    avg_stab = float(np.mean(stab))
    KEY = [(0,"baseline","emotional mood"),(3,"t-bar","self-esteem"),
           (8,"letter size","social energy"),(2,"slant","emotional expression"),
           (10,"letter spacing","personal boundaries")]
    obs = []
    for idx, name, meaning in KEY:
        d   = float(drift[idx]); sl = float(slopes[idx])
        if d < 0.04:   obs.append(f"{name} stable — consistent {meaning} throughout.")
        elif sl > 0.01:obs.append(f"{name} rising — {meaning} builds during writing.")
        else:          obs.append(f"{name} falling — {meaning} diminishes during writing.")
    if avg_stab > .85:  overall = "Very high stability — settled personality, excellent emotional regulation."
    elif avg_stab > .70:overall = "Good stability — generally regulated with minor fluctuations."
    elif avg_stab > .50:overall = "Moderate variability — emotionally reactive profile."
    else:               overall = "High drift — significant psychological variability during writing."
    return overall + "\n\n" + "\n".join(f"• {o}" for o in obs)


# ══════════════════════════════════════════════════════════════════
#  SECTION 7 — MATPLOTLIB CHARTS
# ══════════════════════════════════════════════════════════════════

def annotated_fig(binary, comps, bl_y):
    fig, ax = plt.subplots(figsize=(9,2.5))
    fig.patch.set_facecolor("#111c2e"); ax.set_facecolor("#111c2e")
    ax.imshow(binary, cmap="gray", aspect="auto")
    for x,y,w,h in comps:
        ax.add_patch(plt.Rectangle((x,y),w,h,lw=.6,ec="#4ecca3",fc="none",alpha=.6))
    if comps:
        ax.axhline(bl_y, color="#e0b04e", lw=1.2, ls="--", alpha=.8)
    ax.axis("off"); plt.tight_layout(pad=.2)
    return fig

def tpd_chart(wf, drift, slopes):
    ki = [0,3,8,2,10]
    kn = ["Baseline","T-bar","Letter size","Slant","Spacing"]
    kc = ["#4ecca3","#e0b04e","#4e9bcc","#a04ecc","#e94560"]
    ts = range(1, TPD_WINDOWS+1)
    fig, axes = plt.subplots(1,5,figsize=(13,2.2))
    fig.patch.set_facecolor("#111c2e")
    for ax,idx,name,col in zip(axes,ki,kn,kc):
        ax.set_facecolor("#0d1520"); vals = wf[:,idx]
        ax.plot(ts,vals,color=col,lw=2,marker="o",ms=3.5,mfc="white",mec=col)
        ax.fill_between(ts,vals,.5,alpha=.12,color=col)
        ax.axhline(.5,color="#1a2a40",lw=.7,ls="--")
        ax.set_ylim(0,1); ax.set_xlim(.5,TPD_WINDOWS+.5); ax.set_xticks(ts)
        ax.set_xticklabels([f"T{j}" for j in ts],fontsize=6,color="#3a4a60")
        ax.set_yticks([]); ax.set_title(name,fontsize=7,color="#5a6880",pad=3)
        for sp in ax.spines.values(): sp.set_color("#1a2a40")
        d = float(drift[idx])
        ax.text(.97,.93,f"d={d:.2f}",transform=ax.transAxes,fontsize=5.5,
                color=col if d<.1 else "#e94560",ha="right",va="top")
    plt.tight_layout(pad=.3); return fig

def radar_chart(traits):
    labels = list(traits.keys()); vals = list(traits.values()); N = len(labels)
    angles = [n/float(N)*2*np.pi for n in range(N)]; angles += angles[:1]
    vals_p = vals + vals[:1]
    fig, ax = plt.subplots(figsize=(3.5,3.5), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#111c2e"); ax.set_facecolor("#111c2e")
    ax.plot(angles,vals_p,color="#4ecca3",lw=2)
    ax.fill(angles,vals_p,color="#4ecca3",alpha=.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels,size=7,color="#7a8499")
    ax.set_ylim(0,1); ax.set_yticks([.25,.5,.75,1.0])
    ax.set_yticklabels(["","0.5","","1.0"],size=6,color="#3a4a60")
    ax.grid(color="#1e2d45",lw=.8); ax.spines["polar"].set_color("#1e2d45")
    plt.tight_layout(pad=.5); return fig

def fig_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=150,facecolor=fig.get_facecolor(),bbox_inches="tight")
    buf.seek(0); plt.close(fig); return buf


# ══════════════════════════════════════════════════════════════════
#  SECTION 8 — HTML HELPERS
# ══════════════════════════════════════════════════════════════════

def sbar(score, color):
    return (f'<div class="sbar-bg"><div class="sbar-fill" '
            f'style="width:{int(score*100)}%;background:{color};"></div></div>')

def pill(text, cls="pg"):
    return f'<span class="pill {cls}">{text}</span>'

def col_score(s):
    return "#4ecca3" if s>=.7 else ("#e0b04e" if s>=.4 else "#e94560")

def feature_block(label, value, value_color, raw_text, score, conc_dict):
    bar = sbar(score, value_color)
    p   = pill(conc_dict["pill_text"], conc_dict["pill_cls"])
    return f"""
    <div class="fblock">
        <div class="fhead">
            <div class="f-label">{label}</div>
            <div>
                <div class="f-value" style="color:{value_color};">{value} &nbsp;{p}</div>
                {bar}
            </div>
            <div class="f-raw">{raw_text}</div>
        </div>
        <div class="f-conclusion">
            {conc_dict["conclusion"]}
            <div class="f-rule">{conc_dict["rule"]}</div>
        </div>
    </div>"""


# ══════════════════════════════════════════════════════════════════
#  SECTION 9 — MAIN APP
# ══════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════
#  SECTION 9 — OVERALL CONCLUSION ENGINE
# ══════════════════════════════════════════════════════════════════

def build_overall_conclusion(bl, sl, tb, fb, zb, sz, sp, mg,
                              traits, wf, drift, stab, ink_d):
    """
    Builds a full paragraph-form personality conclusion by reading
    every measured feature and combining them into coherent, flowing
    prose — like a real graphologist would write.
    """
    dominant  = max(traits, key=traits.get)
    dom_score = traits[dominant]
    lowest    = min(traits, key=traits.get)
    low_score = traits[lowest]
    avg_stab  = float(np.mean(stab))
    parts     = []

    # Opening — dominant trait
    OPENING = {
        "Openness"         : "This handwriting sample reveals a creative, curious, and open-minded individual who embraces new experiences and ideas.",
        "Conscientiousness": "This handwriting sample reveals a highly organised, disciplined, and reliable individual who takes their responsibilities seriously.",
        "Extraversion"     : "This handwriting sample reveals an outgoing, sociable, and energetic individual who thrives in social environments.",
        "Agreeableness"    : "This handwriting sample reveals a cooperative, empathetic, and warm-natured individual who values harmony in relationships.",
        "Neuroticism"      : "This handwriting sample reveals an emotionally sensitive individual whose feelings are strongly reflected in their writing style.",
        "Optimism"         : "This handwriting sample reveals a strongly optimistic individual with a positive, forward-looking outlook on life.",
        "Self-Esteem"      : "This handwriting sample reveals a confident individual with strong self-belief and high personal expectations.",
    }
    parts.append(OPENING.get(dominant,
        f"This handwriting sample reveals a personality where {dominant} is the dominant trait ({dom_score:.2f})."))

    # Baseline
    BL_MAP = {
        "Ascending (Rising)":  "The rising baseline is a strong indicator of optimism and enthusiasm — this person approaches tasks with positive energy and rarely lets setbacks dampen their motivation.",
        "Descending (Falling)":"The falling baseline suggests fatigue or a pessimistic tendency — the writer may be experiencing emotional tiredness or a cautious, downward outlook at the time of writing.",
        "Level (Straight)":    "The level, steady baseline reflects excellent emotional regulation and psychological balance — this person maintains consistent energy and mood regardless of external pressures.",
    }
    parts.append(BL_MAP.get(bl["direction"], ""))
    if bl.get("regularity", 0.5) > 0.78:
        parts.append("The exceptional regularity of the baseline further confirms strong self-discipline and a stable, dependable character.")
    elif bl.get("regularity", 0.5) < 0.42:
        parts.append("The irregular baseline suggests emotional variability — this person's mood and energy levels fluctuate noticeably, which may affect their consistency.")

    # Slant
    SL_MAP = {
        "Strong forward (>+15°)":       "The strongly forward slant confirms deep emotional expressiveness — this individual is highly responsive to others, leads with feelings, and is powerfully socially oriented.",
        "Slight forward (+5° to +15°)": "The slight forward lean shows a warm, people-oriented nature — this person enjoys connection, communicates feelings openly, and is oriented toward the future.",
        "Upright (-5° to +5°)":         "The upright, vertical slant signals logical thinking and emotional self-control — this individual thinks carefully before acting and keeps feelings private.",
        "Slight backward (-15° to -5°)":"The slight backward slant indicates independence and emotional reserve — this person is self-sufficient and tends to keep others at a comfortable distance.",
        "Strong backward (<-15°)":      "The strong backward slant reveals marked introversion — this individual guards their emotions carefully and is strongly oriented toward the past and inner life.",
    }
    parts.append(SL_MAP.get(sl.get("zone",""), ""))

    # T-bar
    if tb.get("present"):
        lcat = tb.get("length_category","")
        TBAR_MAP = {
            "Crossed very high":
                f"The t-bar crossing at the very top of the stem is a powerful indicator of high self-esteem — this person sets ambitious goals, believes in themselves, and projects confidence to the world. "
                f"{'The long t-bar adds significant enthusiasm and drive to these ambitions.' if lcat=='Long' else 'The measured t-bar length suggests this ambition is channelled with control and focus.'}",
            "Above the stem":
                "The t-bar crossing above the stem entirely marks a dreamer personality — this person sets goals that may exceed practical reality, driven by vision and imagination rather than pragmatic planning.",
            "Crossed just above middle":
                f"The t-bar at mid-stem height indicates healthy, moderate self-esteem — this person is practical, realistic about their capabilities, and consistently achieves what they set out to do. "
                f"{'Their long t-bar shows they bring real enthusiasm to these realistic goals.' if lcat=='Long' else ''}",
            "Crossed very low":
                "The low t-bar position reveals low self-esteem — this individual tends to underestimate themselves, fears failure, and often feels unsatisfied with accomplishments that others would consider impressive.",
        }
        parts.append(TBAR_MAP.get(tb.get("position_zone",""), ""))

    # Letter size
    SZ_MAP = {
        "Large":  "The large letter size reinforces the extroverted picture — this person has a strong social presence, craves recognition, and tends to think in broad, expansive terms rather than fine detail.",
        "Medium": "The medium letter size shows adaptability — this individual is comfortable shifting between social and solitary modes, making them effective in a wide range of environments.",
        "Small":  "The small letter size is characteristic of an introverted, scholarly nature — this person prefers depth over breadth, works well alone, and has a remarkable capacity for concentration and detail.",
    }
    parts.append(SZ_MAP.get(sz.get("category",""), ""))

    # Spacing — all 9 combinations
    SP_COMBOS = {
        ("Wide",   "Wide"):   "Both wide letter and word spacing signal a strong need for personal freedom — this person values independence highly, thinks clearly before speaking, and has excellent social judgement.",
        ("Wide",   "Normal"): "The wide letter spacing reflects a need for personal space and autonomy, while normal word spacing shows this independence is balanced with good social awareness.",
        ("Wide",   "Narrow"): "Wide letter spacing suggests independence, but narrow word spacing points to a tension between needing space and craving connection — this person may struggle with personal boundaries.",
        ("Normal", "Wide"):   "Normal letter spacing with wide word spacing shows a socially comfortable person with notably good judgement and a clear sense of appropriate interpersonal distance.",
        ("Normal", "Normal"): "Both letter and word spacing are balanced, confirming a socially well-adjusted individual with comfortable, healthy interpersonal boundaries.",
        ("Normal", "Narrow"): "Normal letter spacing with narrow word spacing may indicate friendly, sociable behaviour that occasionally edges toward over-familiarity with others.",
        ("Narrow", "Wide"):   "Narrow letter spacing suggests dependency or a love of closeness, while wide word spacing shows this need for connection is tempered by good judgement.",
        ("Narrow", "Normal"): "The narrow letter spacing points to a friendly, dependent personality who is most comfortable when surrounded by others.",
        ("Narrow", "Narrow"): "Both narrow spacings reveal a very sociable, perhaps over-friendly personality who struggles with personal boundaries and craves constant connection.",
    }
    parts.append(SP_COMBOS.get((sp.get("letter_category","Normal"), sp.get("word_category","Normal")), ""))

    # Margins
    ML = mg.get("left_category","Normal"); MR = mg.get("right_category","Normal")
    if ML == "Wide" and MR == "Wide":
        parts.append("Wide margins on both sides reflect a refined, aesthetically aware personality who is somewhat cautious about both past and future — they move through life thoughtfully rather than impulsively.")
    elif ML == "Narrow" and MR == "Narrow":
        parts.append("Narrow margins on both sides suggest a bold, thrifty character — practical and direct with no unnecessary distance from the world.")
    elif ML == "Wide" and MR == "Narrow":
        parts.append("The wide left and narrow right margin combination is particularly revealing — this person has detached from the past and is boldly moving toward the future with confidence.")
    elif ML == "Narrow" and MR == "Wide":
        parts.append("Narrow left but wide right margin suggests someone who clings to the familiar past while holding back from the future — thrifty and traditional, but hesitant about what lies ahead.")
    else:
        ml_desc = {"Wide":"reserved and aesthetic","Normal":"balanced","Narrow":"thrifty and past-oriented"}.get(ML,"balanced")
        mr_desc = {"Wide":"cautious about the future","Normal":"balanced toward the future","Narrow":"bold and future-oriented"}.get(MR,"balanced toward the future")
        parts.append(f"The margins reveal a {ml_desc} approach to the past and a {mr_desc} stance toward what lies ahead.")

    # Z-bar
    if zb.get("present"):
        ZB_MAP = {
            "Strong":        "The strong z-bar confirms an analytical, systematic mind — this person remembers details and follows through on commitments.",
            "Moderate":      "The moderate z-bar suggests a balanced mind — neither purely abstract nor rigidly detail-focused.",
            "Weak / Absent": "The weak z-bar aligns with an intuitive, big-picture thinker who trusts instinct over procedure.",
            "Weak":          "The weak z-bar points toward abstract, intuitive thinking over methodical detail.",
        }
        parts.append(ZB_MAP.get(zb.get("category",""), ""))

    # F-bar
    if fb.get("present"):
        FB_MAP = {
            "High":  "The high f-bar position adds an idealistic streak — this person holds to principles and visions that go beyond immediate practical concerns.",
            "Middle":"The middle f-bar position confirms the practical, realistic character seen in other features.",
            "Low":   "The low f-bar position grounds this personality in concrete, material reality — they are focused on what is tangible and achievable.",
        }
        parts.append(FB_MAP.get(fb.get("position_zone",""), ""))

    # Ink density
    if ink_d > 0.15:
        parts.append("The high ink density points to strong pen pressure — a physically and emotionally intense person who invests full energy into everything they do.")
    elif ink_d < 0.06:
        parts.append("The light ink density reflects gentle pen pressure — a sensitive person whose emotional experiences run deep beneath a quiet exterior.")

    # TPD closing
    if avg_stab > 0.80:
        parts.append("Temporal analysis across 5 writing windows confirms exceptional psychological consistency — the personality expressed at the start of writing is the same at the end, reflecting a genuinely settled and stable character.")
    elif avg_stab > 0.55:
        parts.append("Temporal analysis shows moderate psychological consistency with some natural fluctuation — this person is generally stable but emotionally responsive to the conditions around them.")
    else:
        parts.append("Temporal analysis reveals significant personality drift across the writing session — emotional state, confidence, and energy shifted noticeably during writing, suggesting a reactive, emotionally dynamic personality.")

    # Closing — lowest trait
    LOW_CLOSING = {
        "Neuroticism"      : f"Notably, Neuroticism scores very low ({low_score:.2f}), confirming strong emotional stability and resilience — this person is not easily destabilised by stress or anxiety.",
        "Openness"         : f"The relatively low Openness score ({low_score:.2f}) suggests a preference for the familiar and conventional over the experimental and abstract.",
        "Conscientiousness": f"The lower Conscientiousness score ({low_score:.2f}) indicates a more flexible, spontaneous approach to structure and planning.",
        "Extraversion"     : f"The lower Extraversion score ({low_score:.2f}) confirms a reserved streak — this person recharges through solitude and does not seek the spotlight.",
        "Agreeableness"    : f"The lower Agreeableness score ({low_score:.2f}) suggests a degree of directness or competitiveness — this person prioritises honesty and results over social harmony.",
        "Optimism"         : f"The lower Optimism score ({low_score:.2f}) reflects a realistic or cautious orientation — this person plans for difficulties rather than assuming everything will work out.",
        "Self-Esteem"      : f"The lower Self-Esteem score ({low_score:.2f}) suggests some self-doubt runs beneath the surface, which may drive perfectionism or over-caution.",
    }
    parts.append(LOW_CLOSING.get(lowest, ""))

    return " ".join(p for p in parts if p.strip())


def main():
    model = load_model()
    inject_css()

    # ── Hero ──
    model_status = "CNN Model Active" if model else "Rule-based Mode"
    model_pill   = "pg" if model else "pa"
    st.markdown(f"""
    <div class="hero">
        <div class="hero-title">Grapho<span>logy</span> AI</div>
        <div class="hero-sub">Handwriting Personality Analysis · College Project</div>
        <div style="margin-top:.7rem;">
            <span class="pill pg">Feature Extraction</span>&nbsp;
            <span class="pill pb">TPD — Novel</span>&nbsp;
            <span class="pill {model_pill}">{model_status}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1, 2.3], gap="small")

    # ════════════════════════
    #  LEFT PANEL
    # ════════════════════════
    with left:
        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

        # Upload
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Upload handwriting image</div>',
                    unsafe_allow_html=True)
        uploaded = st.file_uploader("img", type=["png","jpg","jpeg"],
                                    label_visibility="collapsed")
        if uploaded:
            img_pil  = Image.open(uploaded).convert("L")
            img_gray = np.array(img_pil)
            st.image(img_pil, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Manual conclusion
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Your overall conclusion (optional)</div>',
                    unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:.62rem;color:#2a3a50;margin-bottom:.5rem;">'
            'Auto conclusions appear per feature below.<br>'
            'Add your own overall summary here if you wish.'
            '</div>', unsafe_allow_html=True)
        conclusion = st.text_area(
            "c",
            placeholder="Add your overall personality conclusion here...",
            height=150, label_visibility="collapsed", key="conc")
        st.markdown('</div>', unsafe_allow_html=True)

        analyse = st.button("Analyse handwriting") if uploaded else False

        # Model status card
        if model:
            st.markdown("""
            <div class="card" style="border-color:#4ecca3;">
                <div class="card-title">Model status</div>
                <div style="font-size:.65rem;color:#4ecca3;">
                    best_graphology_model.keras loaded
                </div>
                <div style="font-size:.6rem;color:#3a4a60;margin-top:.3rem;">
                    CNN predictions active for personality traits
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="card" style="border-color:#e0b04e;">
                <div class="card-title">Model status</div>
                <div style="font-size:.65rem;color:#e0b04e;">
                    No .keras model found
                </div>
                <div style="font-size:.6rem;color:#3a4a60;margin-top:.3rem;">
                    Using rule-based personality prediction.<br>
                    Put <b style="color:#dde2ec;">best_graphology_model.keras</b><br>
                    in the same folder as app.py.
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <div class="card-title">How to use</div>
            <div style="font-size:.63rem;color:#2a3a50;line-height:1.9;">
                1. Upload a handwriting image<br>
                2. Click <b style="color:#4ecca3;">Analyse handwriting</b><br>
                3. See personality prediction + all features<br>
                4. Each feature has an auto conclusion<br>
                5. Add your own summary if needed
            </div>
        </div>""", unsafe_allow_html=True)

    # ════════════════════════
    #  RIGHT PANEL
    # ════════════════════════
    with right:
        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

        if not uploaded:
            st.markdown("""
            <div style="height:70vh;display:flex;align-items:center;justify-content:center;
                        border:1.5px dashed #1a2a40;border-radius:8px;flex-direction:column;gap:.5rem;">
                <div style="font-size:2.5rem;color:#1a2a40;">✍</div>
                <div style="font-size:.68rem;color:#2a3a50;letter-spacing:.1em;text-transform:uppercase;">
                    Upload a handwriting image to begin
                </div>
            </div>""", unsafe_allow_html=True)
            return

        if not analyse:
            st.markdown("""
            <div style="height:70vh;display:flex;align-items:center;justify-content:center;
                        border:1.5px dashed #1a2a40;border-radius:8px;">
                <div style="font-size:.68rem;color:#2a3a50;letter-spacing:.1em;text-transform:uppercase;">
                    Press "Analyse handwriting" to run full analysis
                </div>
            </div>""", unsafe_allow_html=True)
            return

        with st.spinner("Analysing handwriting..."):
            time.sleep(0.2)
            _, binary, norm = full_preprocess(img_gray)
            comps  = detect_letters(binary)
            bl     = measure_baseline(binary, comps)
            sl     = detect_slant(binary)
            tb     = measure_tbar(binary, comps)
            fb     = measure_fbar(binary, comps)
            zb     = measure_zbar(binary)
            sz     = measure_letter_size(binary, comps)
            sp     = measure_spacing(binary, comps)
            mg     = measure_margins(binary, comps)
            bl_y   = baseline_y_val(binary, comps)
            wf, drift, slopes, stab = compute_tpd(binary)
            ink_d  = float(np.sum(binary>0))/(binary.shape[0]*binary.shape[1])
            hc_vec = extract_feature_vec(binary)
            traits = predict_personality(model, norm, hc_vec)

            # Generate all conclusions
            c_bl  = conclude_baseline(bl)
            c_sl  = conclude_slant(sl)
            c_tb  = conclude_tbar(tb)
            c_fb  = conclude_fbar(fb)
            c_zb  = conclude_zbar(zb)
            c_sz  = conclude_letter_size(sz)
            c_sp  = conclude_spacing(sp)
            c_mg  = conclude_margins(mg)
            c_tpd = conclude_tpd(wf, drift, slopes, stab)

        # ── Annotated image ──
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Annotated image — letter detection + baseline</div>',
                    unsafe_allow_html=True)
        st.image(fig_bytes(annotated_fig(binary, comps, bl_y)), use_container_width=True)
        st.markdown(
            f'<div style="font-size:.6rem;color:#2a3a50;margin-top:.3rem;">'
            f'<span style="color:#4ecca3;">■</span> Letter boxes &nbsp;·&nbsp;'
            f'<span style="color:#e0b04e;">- -</span> Baseline &nbsp;·&nbsp;'
            f'Letters detected: <b style="color:#dde2ec;">{len(comps)}</b>'
            f'</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Personality prediction ──
        src_label = "CNN Model" if model else "Rule-based"
        st.markdown(f'<div class="card anim">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="card-title">Personality prediction — {src_label}</div>',
            unsafe_allow_html=True)

        col_bars, col_radar = st.columns([1.5, 1])
        with col_bars:
            bars_html = ""
            for (t,s), col in zip(traits.items(), TRAIT_COLORS):
                pct = int(s*100)
                bars_html += f"""
                <div class="trait-row">
                    <div class="trait-name">{t}</div>
                    <div class="trait-bar-bg">
                        <div class="trait-bar-fill" style="width:{pct}%;background:{col};"></div>
                    </div>
                    <div class="trait-score">{s:.2f}</div>
                </div>
                <div class="trait-desc">{TRAIT_DESCRIPTIONS.get(t,'')}</div>"""
            st.markdown(bars_html, unsafe_allow_html=True)
        with col_radar:
            st.image(fig_bytes(radar_chart(traits)), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Feature + conclusion blocks ──

        # 1. Baseline
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">1. Baseline</div>', unsafe_allow_html=True)
        bl_col = {"Ascending (Rising)":"#4ecca3","Descending (Falling)":"#e94560",
                  "Level (Straight)":"#378add"}.get(bl["direction"],"#5a6880")
        html = feature_block("Direction", bl["direction"], bl_col,
            f'Slope: {bl["slope_deg"]:+.2f}°  |  Regularity: {bl["regularity"]:.3f}  |  Score: {bl["score"]:.3f}',
            bl["score"], c_bl)
        st.markdown(html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 2. Slant
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">2. Slant</div>', unsafe_allow_html=True)
        sl_col = "#4ecca3" if sl["angle"]>5 else ("#e94560" if sl["angle"]<-5 else "#378add")
        html = feature_block("Angle", f'{sl["angle"]:+.1f}°', sl_col,
            f'Zone: {sl["zone"]}  |  Score: {sl["score"]:.3f}',
            sl["score"], c_sl)
        st.markdown(html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 3. T-bar
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">3. T-bar — crossbar of letter "t"</div>',
                    unsafe_allow_html=True)
        html = feature_block(
            "Position", tb["position_trait"], col_score(tb["score"]),
            f'Zone: {tb["position_zone"]}  |  Length: {tb["length_category"]}  |  Score: {tb["score"]:.3f}',
            tb["score"], c_tb)
        st.markdown(html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 4. F-bar
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">4. F-bar — crossbar of letter "f"</div>',
                    unsafe_allow_html=True)
        html = feature_block(
            "Position", fb["position_trait"], col_score(fb["score"]),
            f'Zone: {fb["position_zone"]}  |  Length: {fb["length_category"]}  |  Score: {fb["score"]:.3f}',
            fb["score"], c_fb)
        st.markdown(html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 5. Z-bar
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">5. Z-bar — middle stroke of letter "z"</div>',
                    unsafe_allow_html=True)
        html = feature_block(
            "Strength", zb["category"], col_score(zb["score"]),
            f'Present: {"Yes" if zb["present"] else "No"}  |  Raw: {zb["strength"]:.4f}  |  Score: {zb["score"]:.3f}',
            zb["score"], c_zb)
        st.markdown(html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 6. Letter size
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">6. Letter size</div>', unsafe_allow_html=True)
        html = feature_block(
            "Category", sz["category"], col_score(sz["score"]),
            f'Mean height: {sz["mean_height_px"]} px  |  Norm: {sz["normalized_height"]:.4f}  |  Score: {sz["score"]:.3f}',
            sz["score"], c_sz)
        st.markdown(html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 7. Spacing
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">7. Spacing</div>', unsafe_allow_html=True)
        html  = feature_block(
            "Letter spacing", sp["letter_category"], col_score(sp["letter_score"]),
            f'Raw: {sp["letter_spacing_px"]} px  |  Trait: {sp["letter_trait"]}  |  Score: {sp["letter_score"]:.3f}',
            sp["letter_score"], c_sp)
        html += feature_block(
            "Word spacing", sp["word_category"], col_score(sp["word_score"]),
            f'Raw: {sp["word_spacing_px"]} px  |  Trait: {sp["word_trait"]}  |  Score: {sp["word_score"]:.3f}',
            sp["word_score"],
            {"conclusion": f'Word spacing is <b>{sp["word_category"]}</b> → {sp["word_trait"]}.',
             "rule":"Wide word = good judgement · Narrow word = intrusive tendencies.",
             "pill_text":sp["word_category"],"pill_cls":"pb"})
        st.markdown(html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 8. Margins
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">8. Margins</div>', unsafe_allow_html=True)
        html  = feature_block(
            "Left margin", mg["left_category"], col_score(mg["left_score"]),
            f'{mg["left_px"]} px  |  Norm: {mg["left_norm"]:.4f}  |  Trait: {mg["left_trait"]}',
            mg["left_score"], c_mg)
        html += feature_block(
            "Right margin", mg["right_category"], col_score(mg["right_score"]),
            f'{mg["right_px"]} px  |  Norm: {mg["right_norm"]:.4f}  |  Trait: {mg["right_trait"]}',
            mg["right_score"],
            {"conclusion": f'Right margin is <b>{mg["right_category"]}</b> → {mg["right_trait"]}.',
             "rule":"Wide right = fear of future · Narrow right = bold/confident.",
             "pill_text":mg["right_category"],"pill_cls":"pb"})
        st.markdown(html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 9. General stats
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">9. General statistics</div>',
                    unsafe_allow_html=True)
        dens_case = "high" if ink_d>0.15 else ("low" if ink_d<0.06 else "normal")
        dens_conc = {
            "high":  "High ink density — strong pen pressure, emotional intensity, forceful personality.",
            "normal":"Normal ink density — balanced pen pressure and energy levels.",
            "low":   "Low ink density — light pen pressure, sensitivity or low energy.",
        }[dens_case]
        html = feature_block(
            "Letters detected", str(len(comps)), "#4ecca3",
            "Total connected components classified as letters",
            float(np.clip(len(comps)/50, 0, 1)),
            {"conclusion":"Letter count reflects writing density and overall sample quality.",
             "rule":"More letters = more reliable feature measurements.",
             "pill_text":f"{len(comps)} letters","pill_cls":"pb"})
        html += feature_block(
            "Ink density", f'{ink_d*100:.1f}%', col_score(ink_d*3),
            f'Raw: {ink_d:.4f}  |  {binary.shape[1]}×{binary.shape[0]} px image',
            float(np.clip(ink_d*5, 0, 1)),
            {"conclusion":dens_conc,
             "rule":"Pen pressure (via ink density) = emotional intensity and vitality.",
             "pill_text":dens_case.capitalize(),"pill_cls":"pg" if dens_case=="normal" else "pa"})
        st.markdown(html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 10. TPD
        st.markdown('<div class="card anim">', unsafe_allow_html=True)
        st.markdown("""
        <div class="card-title">
            10. Temporal Personality Drift (TPD)
            <span style="float:right;color:#4ecca3;font-size:.52rem;letter-spacing:.1em;">
                NOVEL CONTRIBUTION
            </span>
        </div>
        <div style="font-size:.63rem;color:#2a3a50;margin-bottom:.8rem;line-height:1.6;">
            Image divided into 5 left→right windows. Features tracked across windows
            to detect mood shifts, fatigue, and emotional stability during writing.
        </div>
        """, unsafe_allow_html=True)

        st.image(fig_bytes(tpd_chart(wf, drift, slopes)), use_container_width=True)

        # TPD table
        TPD_FEATS = [(0,"Baseline","#4ecca3"),(3,"T-bar","#e0b04e"),
                     (8,"Letter size","#4e9bcc"),(2,"Slant","#a04ecc"),
                     (10,"Letter spacing","#e94560"),(1,"Baseline reg.","#4ecca3"),
                     (12,"Left margin","#378add"),(13,"Right margin","#e0b04e")]
        tpd_html = ""
        for idx,name,col in TPD_FEATS:
            vals  = wf[:,idx].tolist()
            d_val = float(drift[idx]); sl_val = float(slopes[idx]); stb = float(stab[idx])
            direc = "Stable" if d_val<0.05 else ("Rising" if sl_val>0.01 else "Falling")
            dc    = {"Stable":"pg","Rising":"pg","Falling":"pr"}[direc]
            wstr  = "  ".join([f"T{i+1}:{v:.2f}" for i,v in enumerate(vals)])
            arrow = "↑" if direc=="Rising" else ("↓" if direc=="Falling" else "→")
            tpd_html += f"""
            <div class="tpd-row">
                <div class="tpd-label">{name}</div>
                <div style="font-size:.6rem;color:#3a4a60;line-height:1.8;">
                    {wstr}<br>
                    {pill(direc,dc)}&nbsp;
                    <span style="font-size:.57rem;color:#2a3a50;">
                        drift={d_val:.3f} · stability={stb:.2f}
                    </span>
                </div>
                <div style="font-size:.58rem;color:{col};text-align:right;">
                    {arrow} {sl_val:+.4f}
                </div>
            </div>"""
        st.markdown(tpd_html, unsafe_allow_html=True)

        # TPD conclusion
        st.markdown(f"""
        <div class="f-conclusion" style="margin-top:.6rem;border-left-color:#a04ecc;">
            {c_tpd.replace(chr(10),"<br>")}
            <div class="f-rule">Novel: No existing graphology system tracks feature drift
            across temporal windows. Drift = std(T1…T5).</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════
        #  OVERALL CONCLUSION — auto-generated from all features
        # ══════════════════════════════════════════════════════
        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

        # Build the conclusion
        auto_conclusion = build_overall_conclusion(
            bl, sl, tb, fb, zb, sz, sp, mg, traits, wf, drift, stab, ink_d
        )

        # Use user's typed conclusion if provided, otherwise use auto
        final_text = conclusion.strip() if conclusion.strip() else auto_conclusion
        card_title = "Your conclusion" if conclusion.strip() else "Full personality report"
        card_border = "#4ecca3" if not conclusion.strip() else "#378add"

        st.markdown(f"""
        <div class="conclusion-box anim" style="border-color:{card_border};">
            <div class="conclusion-author">{card_title}</div>
            <div class="conclusion-text">{final_text}</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Feature summary strip below the conclusion ──
        dominant  = max(traits, key=traits.get)
        dom_score = traits[dominant]
        st.markdown(f"""
        <div style="display:grid;grid-template-columns:repeat(4,1fr);
                    gap:.6rem;margin-top:1rem;">
            <div style="background:var(--card);border:1px solid var(--border);
                        border-radius:6px;padding:.8rem;">
                <div style="font-size:.55rem;letter-spacing:.18em;text-transform:uppercase;
                            color:var(--muted);margin-bottom:.3rem;">Dominant trait</div>
                <div style="font-family:'Syne',sans-serif;font-size:.9rem;font-weight:700;
                            color:#4ecca3;">{dominant}</div>
                <div style="font-size:.62rem;color:var(--muted2);">score {dom_score:.2f}</div>
            </div>
            <div style="background:var(--card);border:1px solid var(--border);
                        border-radius:6px;padding:.8rem;">
                <div style="font-size:.55rem;letter-spacing:.18em;text-transform:uppercase;
                            color:var(--muted);margin-bottom:.3rem;">Baseline</div>
                <div style="font-family:'Syne',sans-serif;font-size:.9rem;font-weight:700;
                            color:{'#4ecca3' if bl['direction']=='Ascending (Rising)' else '#e94560' if bl['direction']=='Descending (Falling)' else '#378add'};">
                    {bl['trait']}</div>
                <div style="font-size:.62rem;color:var(--muted2);">{bl['direction']}</div>
            </div>
            <div style="background:var(--card);border:1px solid var(--border);
                        border-radius:6px;padding:.8rem;">
                <div style="font-size:.55rem;letter-spacing:.18em;text-transform:uppercase;
                            color:var(--muted);margin-bottom:.3rem;">T-bar</div>
                <div style="font-family:'Syne',sans-serif;font-size:.9rem;font-weight:700;
                            color:#e0b04e;">{tb['position_trait']}</div>
                <div style="font-size:.62rem;color:var(--muted2);">{tb['position_zone']}</div>
            </div>
            <div style="background:var(--card);border:1px solid var(--border);
                        border-radius:6px;padding:.8rem;">
                <div style="font-size:.55rem;letter-spacing:.18em;text-transform:uppercase;
                            color:var(--muted);margin-bottom:.3rem;">Slant</div>
                <div style="font-family:'Syne',sans-serif;font-size:.9rem;font-weight:700;
                            color:#a04ecc;">{sl['trait'].split('/')[0].strip()}</div>
                <div style="font-size:.62rem;color:var(--muted2);">{sl['angle']:+.1f}°</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
