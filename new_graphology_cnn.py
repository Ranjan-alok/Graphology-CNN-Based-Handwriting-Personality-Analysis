"""
╔══════════════════════════════════════════════════════════════════╗
║         GRAPHOLOGY — CNN Handwriting Personality Analysis        ║
║                      College Project                             ║
╠══════════════════════════════════════════════════════════════════╣
║  STANDARD FEATURES:                                              ║
║    Baseline (Optimistic/Pessimistic/Balanced)                    ║
║    T-bar position & length → self-esteem                         ║
║    F-bar position & length → idealism/generosity                 ║
║    Z-bar strength → clear thinking                               ║
║    Slant → emotional orientation                                 ║
║    Letter size → introvert/extrovert                             ║
║    Spacing → independence                                        ║
║    Margins → boldness/reserve                                    ║
║                                                                  ║
║  NOVEL CONTRIBUTION — Temporal Personality Drift (TPD):          ║
║    No existing graphology system measures how personality        ║
║    indicators CHANGE across a writing sample.                    ║
║    TPD divides the image into 5 horizontal time-windows          ║
║    and tracks feature drift between them, revealing:             ║
║      • Mood shifts during writing                                ║
║      • Emotional fatigue / pressure buildup                      ║
║      • Psychological stability vs instability                    ║
║      • Writing-state vs resting-state personality gap            ║
║                                                                  ║
║  OUTPUTS:                                                        ║
║    • training_accuracy.png    — accuracy + loss curves           ║
║    • test_results.png         — per-image test report            ║
║    • graphology_report.png    — full analysis visual             ║
║    • tpd_profile.png          — Temporal Personality Drift chart ║
║    • best_graphology_model.keras                                 ║
╚══════════════════════════════════════════════════════════════════╝

  ONLY CHANGE: BASE_PATH and TEST_IMAGES_PATH in SECTION 1
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.metrics         import classification_report, confusion_matrix
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers


# ══════════════════════════════════════════════════════════════════
#  SECTION 1 — CONFIGURATION
# ══════════════════════════════════════════════════════════════════

BASE_PATH        = "iam_words/words/"
# Set this to a folder of your own handwriting images for testing:
TEST_IMAGES_PATH = "my_test_images/"
# Examples:
#   BASE_PATH        = "/Users/mac/Downloads/iam_words/words/"
#   TEST_IMAGES_PATH = "/Users/mac/Desktop/my_handwriting/"

IMG_H       = 64
IMG_W       = 256
BATCH_SIZE  = 64     # increased from 32 — larger batches give smoother val loss
EPOCHS      = 100    # EarlyStopping will stop at right point; more room to improve
MAX_IMAGES  = 15000
TPD_WINDOWS = 5      # number of temporal slices for TPD


# ══════════════════════════════════════════════════════════════════
#  SECTION 2 — IMAGE PREPROCESSING
# ══════════════════════════════════════════════════════════════════

def full_preprocess(img_gray):
    denoised  = cv2.GaussianBlur(img_gray, (3, 3), sigmaX=0.8)
    clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced  = clahe.apply(denoised)
    binary    = cv2.adaptiveThreshold(enhanced, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV, 15, 8)
    coords    = np.column_stack(np.where(binary > 0))
    if len(coords) >= 50:
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if abs(angle) > 0.5:
            h, w = binary.shape
            M    = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            binary = cv2.warpAffine(binary, M, (w, h),
                                    flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_REPLICATE)
    k      = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    norm   = cv2.resize(enhanced, (IMG_W, IMG_H)).astype(np.float32) / 255.0
    return enhanced, binary, norm


# ══════════════════════════════════════════════════════════════════
#  SECTION 3 — FEATURE EXTRACTORS
# ══════════════════════════════════════════════════════════════════

def detect_letters(binary):
    img_h, img_w = binary.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = []
    for i in range(1, len(stats)):
        x, y, w, h, area = stats[i][:5]
        if area < 15: continue
        if w > img_w * 0.9 or h > img_h * 0.9: continue
        if w / max(h, 1) > 10 or w / max(h, 1) < 0.05: continue
        comps.append((x, y, w, h))
    return comps

def baseline_y(binary, comps):
    if not comps: return binary.shape[0] * 0.7
    bys = [y + h for x, y, w, h in comps]
    hist, edges = np.histogram(bys, bins=max(binary.shape[0]//3, 5))
    pk = np.argmax(hist)
    return float((edges[pk] + edges[pk+1]) / 2)

def measure_baseline(binary, comps):
    if len(comps) < 4:
        return {"slope":0.0,"direction":"level","trait":"Balanced","score":0.5,"regularity":0.5}
    xs = np.array([x+w/2 for x,y,w,h in comps])
    ys = np.array([y+h   for x,y,w,h in comps])
    slope = float(np.polyfit(xs, ys, 1)[0]) if xs.std()>1e-6 else 0.0
    TH = 0.05
    if slope < -TH:
        direction,trait,score = "ascending","Optimistic", min(1.0, 0.5+abs(slope)*5)
    elif slope > TH:
        direction,trait,score = "descending","Pessimistic", max(0.0, 0.5-slope*5)
    else:
        direction,trait,score = "level","Balanced", 0.5
    bl = baseline_y(binary, comps)
    reg = float(np.clip(1.0 - np.std(np.abs(ys-bl))/20.0, 0, 1))
    return {"slope":round(slope,4),"direction":direction,"trait":trait,
            "score":round(score,4),"regularity":round(reg,4)}

def find_hstrokes(binary, min_ratio=0.03):
    img_w = binary.shape[1]
    ml = max(5, int(img_w * min_ratio))
    k  = cv2.getStructuringElement(cv2.MORPH_RECT, (ml, 1))
    d  = cv2.dilate(cv2.erode(binary, k), k)
    cnts,_ = cv2.findContours(d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(x,y,w,h) for cnt in cnts for x,y,w,h in [cv2.boundingRect(cnt)]
            if w/max(h,1) > 3]

T_ZONES = [
    (0.00,0.20,"above_stem","Dreamer",0.6),
    (0.20,0.35,"very_high","High Self-Esteem",1.0),
    (0.35,0.55,"above_middle","Moderate Self-Esteem",0.7),
    (0.55,0.75,"very_low","Low Self-Esteem",0.2),
]

def measure_tbar(binary, comps):
    img_h,img_w = binary.shape
    hs  = find_hstrokes(binary)
    bl  = baseline_y(binary,comps) if comps else img_h*0.75
    cands = [(x,y,w,h) for x,y,w,h in hs if y < bl]
    if not cands:
        return {"present":False,"position_zone":"not_detected",
                "position_trait":"Not Detected","length_norm":0.0,
                "length_category":"not_detected","score":0.5}
    ay = float(np.median([y/img_h for x,y,w,h in cands]))
    al = float(np.median([w/img_w for x,y,w,h in cands]))
    zone,trait,score = "very_low","Low Self-Esteem",0.2
    for y0,y1,z,t,s in T_ZONES:
        if y0 <= ay < y1:
            zone,trait,score = z,t,s; break
    lcat = "long" if al>0.15 else ("medium" if al>0.07 else "short")
    return {"present":True,"position_zone":zone,"position_trait":trait,
            "length_norm":round(al,4),"length_category":lcat,
            "score":round(score,4)}

def measure_fbar(binary, comps):
    img_h,img_w = binary.shape
    hs  = find_hstrokes(binary, 0.02)
    bl  = baseline_y(binary,comps) if comps else img_h*0.75
    cands = [(x,y,w,h) for x,y,w,h in hs if y<bl and w<img_w*0.3]
    if not cands:
        return {"present":False,"position_zone":"not_detected",
                "position_trait":"Not Detected","score":0.5,"length_norm":0.0}
    ay = float(np.median([y/img_h for x,y,w,h in cands]))
    al = float(np.median([w/img_w for x,y,w,h in cands]))
    if ay < 0.35:   zone,trait,score = "high","Idealistic",0.85
    elif ay < 0.65: zone,trait,score = "middle","Practical",0.55
    else:           zone,trait,score = "low","Materialistic",0.25
    return {"present":True,"position_zone":zone,"position_trait":trait,
            "score":round(score,4),"length_norm":round(al,4)}

def measure_zbar(binary):
    img_h,img_w = binary.shape
    hs = find_hstrokes(binary, 0.02)
    cands = [(x,y,w,h) for x,y,w,h in hs if 0.30*img_h < y < 0.70*img_h]
    if not cands:
        return {"present":False,"strength":0.0,"category":"weak",
                "trait":"Abstract Thinker","score":0.25}
    s = float(np.clip(np.median([w for x,y,w,h in cands])/img_w, 0, 1))
    if s>0.12:   cat,trait,score = "strong","Clear Thinker",0.90
    elif s>0.05: cat,trait,score = "moderate","Average Detail",0.55
    else:        cat,trait,score = "weak","Abstract Thinker",0.25
    return {"present":True,"strength":round(s,4),"category":cat,
            "trait":trait,"score":round(score,4)}

SLANT_ZONES = [
    (15,90,"strong_forward","Highly Emotional / Sociable"),
    (5,15,"slight_forward","Sociable / Warm"),
    (-5,5,"upright","Logical / Controlled"),
    (-15,-5,"slight_backward","Somewhat Reserved"),
    (-90,-15,"strong_backward","Strongly Introverted"),
]

def detect_slant(binary):
    edges = cv2.Canny(binary,50,150,apertureSize=3)
    lines = cv2.HoughLines(edges,1,np.pi/180,threshold=30)
    if lines is None or len(lines)<3:
        return {"angle":0.0,"zone":"upright","trait":"Logical / Controlled","score":0.5}
    angles = [np.degrees(l[0][1])-90 for l in lines if 50<np.degrees(l[0][1])<130]
    if not angles: return {"angle":0.0,"zone":"upright","trait":"Logical / Controlled","score":0.5}
    a = float(np.clip(np.median(angles),-60,60))
    zone,trait = "upright","Logical / Controlled"
    for lo,hi,z,t in SLANT_ZONES:
        if lo <= a < hi: zone,trait=z,t; break
    return {"angle":round(a,2),"zone":zone,"trait":trait,
            "score":round(float(np.clip((a+60)/120,0,1)),4)}

def measure_letter_size(binary, comps):
    img_h = binary.shape[0]
    if not comps:
        return {"normalized_height":0.5,"category":"medium","trait":"Adaptable","score":0.5}
    hs = np.array([h for x,y,w,h in comps])
    p5,p95 = np.percentile(hs,5),np.percentile(hs,95)
    fh = hs[(hs>=p5)&(hs<=p95)]
    mh = float(np.mean(fh) if len(fh)>0 else np.mean(hs))
    nh = float(np.clip(mh/img_h,0,1))
    if nh>0.40:   cat,trait,score = "large","Extrovert / Sociable",0.85
    elif nh<0.20: cat,trait,score = "small","Introvert / Detail-oriented",0.20
    else:         cat,trait,score = "medium","Adaptable / Balanced",0.55
    return {"normalized_height":round(nh,4),"category":cat,"trait":trait,"score":round(score,4)}

def measure_spacing(binary, comps):
    img_w = binary.shape[1]
    if len(comps)<3:
        return {"letter_score":0.5,"word_score":0.5,
                "letter_category":"normal","word_category":"normal"}
    sc = sorted(comps, key=lambda c:c[0])
    gaps = np.array([sc[i][0]-(sc[i-1][0]+sc[i-1][2])
                     for i in range(1,len(sc)) if sc[i][0]-(sc[i-1][0]+sc[i-1][2])>=0])
    if len(gaps)==0: gaps=np.array([5])
    med = np.median(gaps)
    ls  = float(np.mean(gaps[gaps<=med]))/img_w if np.any(gaps<=med) else 0.02
    ws  = float(np.mean(gaps[gaps>med])) /img_w if np.any(gaps>med)  else 0.05
    lcat = "wide" if ls>0.04 else ("narrow" if ls<0.015 else "normal")
    wcat = "wide" if ws>0.08 else ("narrow" if ws<0.04  else "normal")
    lsc = {"wide":0.85,"normal":0.50,"narrow":0.20}[lcat]
    wsc = {"wide":0.85,"normal":0.50,"narrow":0.20}[wcat]
    return {"letter_score":round(lsc,4),"word_score":round(wsc,4),
            "letter_category":lcat,"word_category":wcat,
            "letter_spacing":round(ls,5),"word_spacing":round(ws,5)}

def measure_margins(binary, comps):
    img_w = binary.shape[1]
    if not comps:
        return {"left_margin":0.1,"right_margin":0.1,
                "left_score":0.5,"right_score":0.5,
                "left_category":"normal","right_category":"normal"}
    lm = min(x for x,y,w,h in comps)/img_w
    rm = (img_w - max(x+w for x,y,w,h in comps))/img_w
    lcat = "wide" if lm>0.15 else ("narrow" if lm<0.05 else "normal")
    rcat = "wide" if rm>0.15 else ("narrow" if rm<0.05 else "normal")
    lsc = {"wide":0.80,"normal":0.50,"narrow":0.25}[lcat]
    rsc = {"wide":0.20,"normal":0.50,"narrow":0.85}[rcat]
    return {"left_margin":round(lm,4),"right_margin":round(rm,4),
            "left_score":round(lsc,4),"right_score":round(rsc,4),
            "left_category":lcat,"right_category":rcat}

FEATURE_NAMES = [
    "baseline_score","baseline_regularity","slant_score",
    "tbar_score","tbar_length","fbar_score","fbar_length",
    "zbar_score","letter_size_score","letter_size_norm",
    "letter_spacing_score","word_spacing_score",
    "left_margin_score","right_margin_score",
    "ink_density","component_count_norm",
]
NUM_HC = len(FEATURE_NAMES)

def extract_features(binary):
    comps   = detect_letters(binary)
    bl      = measure_baseline(binary,comps)
    sl      = detect_slant(binary)
    tb      = measure_tbar(binary,comps)
    fb      = measure_fbar(binary,comps)
    zb      = measure_zbar(binary)
    sz      = measure_letter_size(binary,comps)
    sp      = measure_spacing(binary,comps)
    mg      = measure_margins(binary,comps)
    img_h,img_w = binary.shape
    dens    = float(np.sum(binary>0))/(img_h*img_w)
    return np.array([
        bl["score"], bl["regularity"], sl["score"],
        tb["score"], tb["length_norm"], fb["score"], fb["length_norm"],
        zb["score"], sz["score"], sz["normalized_height"],
        sp["letter_score"], sp["word_score"],
        mg["left_score"], mg["right_score"],
        float(np.clip(dens*5,0,1)),
        float(np.clip(len(comps)/100,0,1)),
    ], dtype=np.float32)


# ══════════════════════════════════════════════════════════════════
#  SECTION 4 — NOVEL: TEMPORAL PERSONALITY DRIFT (TPD)
#
#  CONTRIBUTION: No published graphology system analyzes how
#  handwriting features CHANGE across the writing session.
#  We divide the image into N vertical windows (time-slices)
#  and track each feature across them.
#
#  This detects:
#    • Mood shifts during writing
#    • Fatigue (baseline drops, letters shrink over time)
#    • Confidence build/decay (t-bar position trend)
#    • Emotional regulation stability
#    • Writing-state vs resting-state personality gap
# ══════════════════════════════════════════════════════════════════

TPD_TRAIT_MEANINGS = {
    "baseline_score": {
        "rising" : "Optimism increases during writing — person starts reserved but gains confidence.",
        "falling": "Pessimism grows during writing — fatigue or emotional drain detected.",
        "stable" : "Emotionally consistent throughout — psychologically stable.",
    },
    "tbar_score": {
        "rising" : "Self-esteem builds during task — motivated by progress.",
        "falling": "Self-confidence erodes under sustained effort — pressure sensitive.",
        "stable" : "Consistent self-image — not affected by task duration.",
    },
    "letter_size_score": {
        "rising" : "Extraversion increases — person warms up socially as they write.",
        "falling": "Fatigue-induced introversion — energy depleting over time.",
        "stable" : "Consistent social orientation.",
    },
    "slant_score": {
        "rising" : "Becomes more emotionally expressive as writing continues.",
        "falling": "Emotional withdrawal during writing — possible stress response.",
        "stable" : "Emotionally regulated throughout.",
    },
    "letter_spacing_score": {
        "rising" : "Independence increases — person needs more psychological space as writing continues.",
        "falling": "Closes up over time — increasing need for connection or belonging.",
        "stable" : "Consistent interpersonal boundaries.",
    },
}


def compute_tpd(binary, n_windows=TPD_WINDOWS):
    """
    NOVEL CONTRIBUTION — Temporal Personality Drift

    Splits image into n_windows vertical strips.
    Extracts feature vector from each strip independently.
    Computes: drift score, trend direction, stability index per feature.

    Returns:
        window_features : (n_windows, NUM_HC) array
        drift_scores    : (NUM_HC,) std across windows
        trend_slopes    : (NUM_HC,) linear slope across windows
        stability_index : (NUM_HC,) 1=stable, 0=highly volatile
        tpd_summary     : dict of human-readable interpretations
    """
    img_h, img_w = binary.shape
    win_w        = img_w // n_windows
    window_features = []

    for i in range(n_windows):
        x0 = i * win_w
        x1 = (i+1) * win_w if i < n_windows-1 else img_w
        strip = binary[:, x0:x1]
        # Pad narrow strips to minimum width for processing
        if strip.shape[1] < 20:
            strip = cv2.copyMakeBorder(strip, 0, 0, 0, 20-strip.shape[1],
                                       cv2.BORDER_CONSTANT, value=0)
        try:
            fvec = extract_features(strip)
        except Exception:
            fvec = np.full(NUM_HC, 0.5, dtype=np.float32)
        window_features.append(fvec)

    wf = np.array(window_features)   # (n_windows, NUM_HC)

    drift_scores    = np.std(wf, axis=0)
    trend_slopes    = np.array([np.polyfit(range(n_windows), wf[:, i], 1)[0]
                                 for i in range(NUM_HC)], dtype=np.float32)
    stability_index = np.clip(1.0 - drift_scores * 10, 0, 1)

    # Human-readable TPD summary for key features
    tpd_summary = {}
    key_features = ["baseline_score","tbar_score","letter_size_score",
                    "slant_score","letter_spacing_score"]

    for fname in key_features:
        fi    = FEATURE_NAMES.index(fname)
        slope = float(trend_slopes[fi])
        drift = float(drift_scores[fi])
        stab  = float(stability_index[fi])

        if drift < 0.05:
            direction = "stable"
        elif slope > 0.01:
            direction = "rising"
        else:
            direction = "falling"

        meanings = TPD_TRAIT_MEANINGS.get(fname, {})
        meaning  = meanings.get(direction, "No significant drift detected.")

        tpd_summary[fname] = {
            "direction"      : direction,
            "drift_score"    : round(drift, 4),
            "trend_slope"    : round(slope, 4),
            "stability_index": round(stab,  4),
            "interpretation" : meaning,
            "window_values"  : wf[:, fi].tolist(),
        }

    return wf, drift_scores, trend_slopes, stability_index, tpd_summary


def plot_tpd_profile(tpd_summary, save_path="tpd_profile.png"):
    """
    Plot the Temporal Personality Drift profile.
    Shows how each key feature evolves across the writing sample.
    """
    key_features = list(tpd_summary.keys())
    n  = len(key_features)
    ts = range(1, TPD_WINDOWS + 1)

    fig, axes = plt.subplots(n, 1, figsize=(12, 3*n))
    fig.patch.set_facecolor("#0f0f1a")
    fig.suptitle(
        "TEMPORAL PERSONALITY DRIFT  —  Novel Graphology Contribution\n"
        "How personality indicators evolve across the writing session",
        fontsize=13, fontweight="bold", color="white", y=1.01
    )

    colors = ["#4ecca3","#e94560","#4e9bcc","#e0b04e","#a04ecc"]

    for i, fname in enumerate(key_features):
        ax   = axes[i] if n > 1 else axes
        data = tpd_summary[fname]
        vals = data["window_values"]
        col  = colors[i % len(colors)]

        ax.set_facecolor("#16213e")
        ax.plot(ts, vals, color=col, linewidth=2.5, marker="o",
                markersize=6, markerfacecolor="white", markeredgecolor=col)
        ax.fill_between(ts, vals, 0.5, alpha=0.15, color=col)
        ax.axhline(0.5, color="#444466", linewidth=0.8, linestyle="--")
        ax.set_xlim(0.5, TPD_WINDOWS + 0.5)
        ax.set_ylim(0, 1)
        ax.set_xticks(ts)
        ax.set_xticklabels([f"Window {j}" for j in ts], color="#aaaacc", fontsize=8)
        ax.tick_params(axis="y", colors="#aaaacc", labelsize=8)
        for sp in ax.spines.values(): sp.set_color("#333355")

        # Drift badge
        stab  = data["stability_index"]
        direc = data["direction"]
        badge_col = "#4ecca3" if direc=="stable" else ("#e0b04e" if direc=="rising" else "#e94560")
        ax.set_ylabel(fname.replace("_score","").replace("_"," ").title(),
                      color="white", fontsize=9)
        ax.set_title(
            f"  {direc.upper()}  |  drift={data['drift_score']:.3f}  |  "
            f"stability={stab:.2f}  |  {data['interpretation']}",
            color=badge_col, fontsize=8, loc="left", pad=4
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.show()
    print(f"Saved → {save_path}")


# ══════════════════════════════════════════════════════════════════
#  SECTION 5 — PERSONALITY MAPPING
# ══════════════════════════════════════════════════════════════════

PERSONALITY_WEIGHTS = np.array([
    [0.1,0.0,0.4,0.3,0.2,0.3,0.3,-0.2,0.4,0.3,0.3,0.3,0.1,0.2,0.1,0.0],
    [0.2,0.6,0.0,0.5,0.4,0.3,0.1, 0.5,0.0,-0.1,-0.2,0.1,0.3,0.1,0.1,0.2],
    [0.2,0.1,0.5,0.2,0.3,0.1,0.2, 0.0,0.6,0.4,0.3,0.2,-0.3,-0.2,0.2,0.3],
    [0.3,0.4,0.1,0.2,0.2,0.2,0.3, 0.3,0.1,0.1,0.2,0.2,0.2,0.2,0.0,0.1],
    [-0.4,-0.5,0.1,-0.4,-0.1,-0.2,-0.1,-0.3,0.1,0.1,0.2,0.1,0.0,0.1,0.1,-0.1],
    [0.9,0.3,0.2,0.2,0.1,0.1,0.1,0.1,0.1,0.0,0.1,0.1,0.0,0.1,0.0,0.0],
    [0.1,0.3,0.2,0.9,0.4,0.2,0.1,0.2,0.2,0.0,0.1,0.2,0.2,0.2,0.0,0.1],
], dtype=np.float32)

TRAIT_NAMES = ["Openness","Conscientiousness","Extraversion",
               "Agreeableness","Neuroticism","Optimism","Self-Esteem"]
NUM_TRAITS  = len(TRAIT_NAMES)

def features_to_personality(fvec):
    raw    = PERSONALITY_WEIGHTS @ fvec
    scores = 1 / (1 + np.exp(-(raw*2 - 1.5)))
    return {t: round(float(s),3) for t,s in zip(TRAIT_NAMES,scores)}


# ══════════════════════════════════════════════════════════════════
#  SECTION 6 — DATASET LOADING
# ══════════════════════════════════════════════════════════════════

def load_dataset(base_path, max_images=None):
    try:
        writers = sorted([d for d in os.listdir(base_path)
                          if os.path.isdir(os.path.join(base_path,d))])
    except FileNotFoundError:
        raise FileNotFoundError(
            f"\n[ERROR] BASE_PATH not found: '{base_path}'\n"
            f"  Update BASE_PATH in SECTION 1.\n"
        )
    print(f"Writers: {len(writers)}")
    imgs,hcs,labs = [],[],[]
    total = 0
    for w in writers:
        for root,_,files in os.walk(os.path.join(base_path,w)):
            for f in sorted(files):
                if not f.lower().endswith(".png"): continue
                if max_images and total>=max_images: break
                g = cv2.imread(os.path.join(root,f), cv2.IMREAD_GRAYSCALE)
                if g is None: continue
                _,binary,norm = full_preprocess(g)
                imgs.append(norm); hcs.append(extract_features(binary)); labs.append(w)
                total += 1
            if max_images and total>=max_images: break
        if max_images and total>=max_images: break
    print(f"Loaded: {total}")
    enc = LabelEncoder()
    li  = enc.fit_transform(labs)
    nc  = len(enc.classes_)
    return (np.expand_dims(np.array(imgs,dtype=np.float32),axis=-1),
            np.array(hcs,dtype=np.float32), li, list(enc.classes_), nc)


# ══════════════════════════════════════════════════════════════════
#  SECTION 7 — MODEL
# ══════════════════════════════════════════════════════════════════

def build_model(img_shape, hc_dim, nc):
    img_in = layers.Input(shape=img_shape, name="image_input")
    x = layers.Conv2D(32,(3,3),padding="same")(img_in)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.Conv2D(32,(3,3),padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x); x = layers.Dropout(0.30)(x)  # was 0.25

    x = layers.Conv2D(64,(3,3),padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.Conv2D(64,(3,3),padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x); x = layers.Dropout(0.30)(x)  # was 0.25

    x = layers.Conv2D(128,(3,3),padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.Conv2D(128,(3,3),padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x); x = layers.Dropout(0.35)(x)  # was 0.30

    x = layers.Conv2D(256,(3,3),padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.Conv2D(256,(3,3),padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x); x = layers.Dropout(0.35)(x)  # was 0.30
    x = layers.GlobalAveragePooling2D()(x)
    cnn_out = layers.Dense(256,activation="relu",name="bottleneck")(x)

    hc_in  = layers.Input(shape=(hc_dim,), name="hc_input")
    h      = layers.Dense(64,activation="relu")(hc_in)
    h      = layers.BatchNormalization()(h)
    h      = layers.Dropout(0.20)(h)        # added dropout to feature branch
    hc_out = layers.Dense(32,activation="relu")(h)

    m = layers.Concatenate()([cnn_out,hc_out])
    m = layers.Dense(256,activation="relu",
                     kernel_regularizer=regularizers.l2(3e-4))(m)  # was 1e-4
    m = layers.Dropout(0.50)(m)                                     # was 0.40
    m = layers.Dense(128,activation="relu",
                     kernel_regularizer=regularizers.l2(3e-4))(m)  # was 1e-4
    m = layers.Dropout(0.40)(m)                                     # was 0.30

    w_out = layers.Dense(nc,  activation="softmax", name="writer_output")(m)
    p_out = layers.Dense(NUM_TRAITS, activation="sigmoid", name="personality_output")(m)

    return models.Model(inputs=[img_in,hc_in], outputs=[w_out,p_out],
                        name="Graphology_CNN")


# ══════════════════════════════════════════════════════════════════
#  SECTION 8 — DATA PREP & TRAINING
# ══════════════════════════════════════════════════════════════════

def augment_batch(images):
    """
    Light augmentation applied only to training images.
    Adds small random brightness/contrast variation to
    simulate different pen pressures and paper conditions.
    """
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomBrightness(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ])
    return aug(images, training=True)


def prepare_data(imgs, hcs, li, nc):
    plabs = np.array([list(features_to_personality(f).values())
                      for f in hcs], dtype=np.float32)
    wohe  = tf.keras.utils.to_categorical(li, nc)
    sc    = StandardScaler()
    hcs_s = sc.fit_transform(hcs).astype(np.float32)
    idx   = np.arange(len(imgs))
    tr,tmp = train_test_split(idx, test_size=0.30, random_state=42, stratify=li)
    val,te = train_test_split(tmp, test_size=0.50, random_state=42)
    def s(a): return a[tr],a[val],a[te]
    xi_tr,xi_v,xi_te = s(imgs)
    xh_tr,xh_v,xh_te = s(hcs_s)
    yw_tr,yw_v,yw_te  = s(wohe)
    yp_tr,yp_v,yp_te  = s(plabs)
    print(f"Train:{len(tr)}  Val:{len(val)}  Test:{len(te)}")
    return xi_tr,xi_v,xi_te,xh_tr,xh_v,xh_te,yw_tr,yw_v,yw_te,yp_tr,yp_v,yp_te,sc

def get_callbacks():
    return [
        # Wait 15 epochs before giving up — gives model more time to escape spikes
        callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint("best_graphology_model.keras",
                                  monitor="val_loss", save_best_only=True, verbose=1),
        # Reduce LR more aggressively when stuck — factor 0.3 instead of 0.5
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                    patience=6, min_lr=1e-7, verbose=1),
    ]

def train_model(model,xi_tr,xh_tr,yw_tr,yp_tr,xi_v,xh_v,yw_v,yp_v):
    model.compile(
        # Lower LR from 1e-3 to 3e-4 — the main cause of val loss spikes
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4, clipnorm=1.0),
        loss={
            # Label smoothing 0.1 reduces overconfidence on writer classification
            "writer_output"     : tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            "personality_output": "mse",
        },
        loss_weights={"writer_output":0.3,"personality_output":1.0},
        metrics={"writer_output":["accuracy"],"personality_output":["mae"]}
    )
    model.summary()
    return model.fit(
        {"image_input":xi_tr,"hc_input":xh_tr},
        {"writer_output":yw_tr,"personality_output":yp_tr},
        validation_data=(
            {"image_input":xi_v,"hc_input":xh_v},
            {"writer_output":yw_v,"personality_output":yp_v}
        ),
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=get_callbacks()
    )


# ══════════════════════════════════════════════════════════════════
#  SECTION 9 — ACCURACY GRAPHS
# ══════════════════════════════════════════════════════════════════

def plot_training_curves(history, save_path="training_accuracy.png"):
    """
    Plots 4 panels:
      1. Total loss (train vs val)
      2. Writer classification accuracy (train vs val)
      3. Personality prediction MAE (train vs val)
      4. Learning rate schedule
    """
    h   = history.history
    ep  = range(1, len(h["loss"])+1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#0f0f1a")
    fig.suptitle("TRAINING CURVES — Graphology CNN", fontsize=14,
                 fontweight="bold", color="white")

    def styled(ax, title, ylabel):
        ax.set_facecolor("#16213e")
        for sp in ax.spines.values(): sp.set_color("#333355")
        ax.set_title(title, color="white", fontsize=11, pad=8)
        ax.set_xlabel("Epoch", color="#aaaacc", fontsize=9)
        ax.set_ylabel(ylabel, color="#aaaacc", fontsize=9)
        ax.tick_params(colors="#aaaacc", labelsize=8)
        ax.grid(color="#222244", linewidth=0.5)
        ax.legend(facecolor="#1a1a2e", edgecolor="#333355",
                  labelcolor="white", fontsize=9)

    # Panel 1 — Total loss
    axes[0,0].plot(ep, h["loss"],     color="#4ecca3", linewidth=2, label="Train loss")
    axes[0,0].plot(ep, h["val_loss"], color="#e94560", linewidth=2,
                   linestyle="--", label="Val loss")
    styled(axes[0,0], "Total Loss", "Loss")

    # Panel 2 — Writer accuracy
    acc_key = "writer_output_accuracy"
    if acc_key in h:
        axes[0,1].plot(ep, h[acc_key],         color="#4ecca3", linewidth=2,
                       label="Train accuracy")
        axes[0,1].plot(ep, h["val_"+acc_key],  color="#e94560", linewidth=2,
                       linestyle="--", label="Val accuracy")
        best_acc = max(h["val_"+acc_key])
        axes[0,1].axhline(best_acc, color="#e0b04e", linewidth=0.8, linestyle=":")
        axes[0,1].text(len(ep)*0.7, best_acc+0.005, f"Best: {best_acc:.3f}",
                       color="#e0b04e", fontsize=8)
    styled(axes[0,1], "Writer Classification Accuracy", "Accuracy")

    # Panel 3 — Personality MAE
    mae_key = "personality_output_mae"
    if mae_key in h:
        axes[1,0].plot(ep, h[mae_key],        color="#4ecca3", linewidth=2,
                       label="Train MAE")
        axes[1,0].plot(ep, h["val_"+mae_key], color="#e94560", linewidth=2,
                       linestyle="--", label="Val MAE")
        best_mae = min(h["val_"+mae_key])
        axes[1,0].axhline(best_mae, color="#e0b04e", linewidth=0.8, linestyle=":")
        axes[1,0].text(len(ep)*0.7, best_mae+0.001, f"Best: {best_mae:.4f}",
                       color="#e0b04e", fontsize=8)
    styled(axes[1,0], "Personality Prediction MAE", "MAE")

    # Panel 4 — Train vs Val gap (overfitting monitor)
    if acc_key in h:
        gap = np.array(h[acc_key]) - np.array(h["val_"+acc_key])
        axes[1,1].plot(ep, gap, color="#a04ecc", linewidth=2, label="Train−Val gap")
        axes[1,1].axhline(0, color="#444466", linewidth=0.8, linestyle="--")
        axes[1,1].fill_between(ep, gap, 0, alpha=0.15, color="#a04ecc")
    styled(axes[1,1], "Overfitting Monitor (Train−Val accuracy gap)", "Gap")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.show()
    print(f"Saved → {save_path}")


# ══════════════════════════════════════════════════════════════════
#  SECTION 10 — TEST PIPELINE (your own images)
# ══════════════════════════════════════════════════════════════════

def test_on_folder(model, scaler, test_path, save_path="test_results.png"):
    """
    Run the full graphology analysis on every image in TEST_IMAGES_PATH.
    Generates a grid report with personality bars + key feature indicators
    for each test image. Also prints the full text report per image.
    """
    test_imgs = []
    for f in sorted(os.listdir(test_path)):
        if f.lower().endswith((".png",".jpg",".jpeg")):
            test_imgs.append(os.path.join(test_path, f))

    if not test_imgs:
        print(f"[WARN] No images found in TEST_IMAGES_PATH: '{test_path}'")
        return

    print(f"\nTesting on {len(test_imgs)} images from {test_path}\n")

    results = []
    for path in test_imgs:
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if g is None: continue
        _,binary,norm = full_preprocess(g)
        comps  = detect_letters(binary)
        bl     = measure_baseline(binary,comps)
        sl     = detect_slant(binary)
        tb     = measure_tbar(binary,comps)
        sz     = measure_letter_size(binary,comps)
        hc_vec = extract_features(binary)
        hc_sc  = scaler.transform(hc_vec.reshape(1,-1)).astype(np.float32)
        img_in = np.expand_dims(norm, axis=(0,-1))
        _,per  = model.predict({"image_input":img_in,"hc_input":hc_sc},verbose=0)
        traits = {t:round(float(v),3) for t,v in zip(TRAIT_NAMES,per[0])}

        # Also compute TPD
        _,_,_,_,tpd = compute_tpd(binary)

        results.append({
            "name"   : os.path.basename(path),
            "image"  : g,
            "traits" : traits,
            "baseline": bl["trait"],
            "slant"  : sl["zone"],
            "tbar"   : tb["position_trait"] if tb["present"] else "Not detected",
            "size"   : sz["category"],
            "tpd"    : tpd,
        })

        # Print text report
        sep = "─"*55
        print(sep)
        print(f"  {os.path.basename(path)}")
        print(sep)
        print(f"  Baseline   : {bl['trait']}")
        print(f"  Slant      : {sl['zone']}")
        print(f"  T-bar      : {tb['position_trait'] if tb['present'] else 'Not detected'}")
        print(f"  Letter size: {sz['category']}")
        print(f"  Personality:")
        for t,s in traits.items():
            bar = "█"*int(s*20) + "░"*(20-int(s*20))
            print(f"    {t:18s}  {bar}  {s:.3f}")
        print(f"  TPD baseline: {tpd['baseline_score']['direction']} "
              f"({tpd['baseline_score']['interpretation'][:60]}...)")
        print()

    if not results: return

    # Visual grid
    n    = len(results)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig  = plt.figure(figsize=(6*cols, 7*rows))
    fig.patch.set_facecolor("#0f0f1a")
    fig.suptitle("TEST RESULTS — Graphology Analysis", fontsize=14,
                 fontweight="bold", color="white")

    for i, r in enumerate(results):
        ax_img = fig.add_subplot(rows*2, cols, i*2//cols*cols*2+i%cols+1)
        ax_bar = fig.add_subplot(rows*2, cols, i*2//cols*cols*2+i%cols+1+cols)

        ax_img.imshow(r["image"], cmap="gray")
        ax_img.axis("off")
        ax_img.set_facecolor("#16213e")
        ax_img.set_title(r["name"], color="white", fontsize=9)
        ax_img.text(5, r["image"].shape[0]-10,
                    f"Base:{r['baseline']}  Slant:{r['slant']}  Size:{r['size']}",
                    color="#4ecca3", fontsize=6, va="bottom")

        colors = ["#4ecca3","#4e9bcc","#e0b04e","#a04ecc","#e94560","#4ecc4e","#cc9b4e"]
        ax_bar.set_facecolor("#16213e")
        for sp in ax_bar.spines.values(): sp.set_color("#333355")
        ys  = list(r["traits"].keys())
        vs  = list(r["traits"].values())
        bars = ax_bar.barh(ys, vs, color=colors[:len(ys)], edgecolor="none", height=0.6)
        ax_bar.set_xlim(0, 1)
        ax_bar.tick_params(colors="#aaaacc", labelsize=7)
        for bar, val in zip(bars, vs):
            ax_bar.text(val+0.01, bar.get_y()+bar.get_height()/2,
                        f"{val:.2f}", va="center", color="white", fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.show()
    print(f"Saved → {save_path}")
    return results


def test_single_image(model, scaler, image_path):
    """
    Full analysis on a single image including TPD profile.
    """
    g = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(f"Cannot load: {image_path}")
    _,binary,norm = full_preprocess(g)
    comps = detect_letters(binary)

    bl  = measure_baseline(binary,comps)
    sl  = detect_slant(binary)
    tb  = measure_tbar(binary,comps)
    fb  = measure_fbar(binary,comps)
    zb  = measure_zbar(binary)
    sz  = measure_letter_size(binary,comps)
    sp  = measure_spacing(binary,comps)
    mg  = measure_margins(binary,comps)

    hc_vec = extract_features(binary)
    hc_sc  = scaler.transform(hc_vec.reshape(1,-1)).astype(np.float32)
    img_in = np.expand_dims(norm, axis=(0,-1))
    _,per  = model.predict({"image_input":img_in,"hc_input":hc_sc},verbose=0)
    traits = {t:round(float(v),3) for t,v in zip(TRAIT_NAMES,per[0])}

    # TPD Analysis
    _,drift,slopes,stab,tpd_summary = compute_tpd(binary)

    sep = "═"*60
    print(f"\n{sep}")
    print(f"  GRAPHOLOGY REPORT — {os.path.basename(image_path)}")
    print(sep)
    print(f"\n  Letters detected : {len(comps)}")
    print(f"\n  BASELINE  : {bl['direction'].upper()}  →  {bl['trait']}")
    print(f"  SLANT     : {sl['angle']:+.1f}°  →  {sl['trait']}")
    print(f"  T-BAR     : {tb['position_trait'] if tb['present'] else 'Not detected'}")
    print(f"             Length: {tb['length_category'] if tb['present'] else '—'}")
    print(f"  F-BAR     : {fb['position_trait'] if fb['present'] else 'Not detected'}")
    print(f"  Z-BAR     : {zb['trait']}")
    print(f"  LETTERS   : {sz['category'].upper()}  →  {sz['trait']}")
    print(f"  SPACING   : letter={sp['letter_category']}, word={sp['word_category']}")
    print(f"  MARGINS   : left={mg['left_category']}, right={mg['right_category']}")
    print(f"\n  PERSONALITY PROFILE")
    print(f"  {'─'*50}")
    for t,s in traits.items():
        bar = "█"*int(s*28)+"░"*(28-int(s*28))
        print(f"  {t:20s}  {bar}  {s:.3f}")
    print(f"\n  TEMPORAL PERSONALITY DRIFT (Novel Contribution)")
    print(f"  {'─'*50}")
    for fname,data in tpd_summary.items():
        print(f"  {fname.replace('_score',''):20s}  "
              f"{data['direction'].upper():10s}  "
              f"drift={data['drift_score']:.3f}  "
              f"stability={data['stability_index']:.2f}")
        print(f"    → {data['interpretation']}")
    print(f"\n{sep}\n")

    plot_tpd_profile(tpd_summary)
    return traits, tpd_summary


# ══════════════════════════════════════════════════════════════════
#  SECTION 11 — MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("╔"+"═"*58+"╗")
    print("║   GRAPHOLOGY — CNN + Temporal Personality Drift (TPD)    ║")
    print("╚"+"═"*58+"╝\n")

    # 1. Load dataset
    imgs,hcs,li,classes,nc = load_dataset(BASE_PATH, max_images=MAX_IMAGES)

    # 2. Prepare splits
    (xi_tr,xi_v,xi_te,
     xh_tr,xh_v,xh_te,
     yw_tr,yw_v,yw_te,
     yp_tr,yp_v,yp_te,sc) = prepare_data(imgs,hcs,li,nc)

    # 3. Build & train model
    model = build_model((IMG_H,IMG_W,1), NUM_HC, nc)
    history = train_model(model,xi_tr,xh_tr,yw_tr,yp_tr,
                                xi_v, xh_v, yw_v, yp_v)

    # 4. Accuracy graphs  ← NEW
    plot_training_curves(history, "training_accuracy.png")

    # 5. Evaluate on test set
    print("\n── Test Set Evaluation ──")
    model.evaluate({"image_input":xi_te,"hc_input":xh_te},
                   {"writer_output":yw_te,"personality_output":yp_te})

    # 6. Save model
    model.save("graphology_full_model.keras")
    print("\nSaved → graphology_full_model.keras")

    # 7. Test on YOUR images  ← SET TEST_IMAGES_PATH ABOVE
    if os.path.exists(TEST_IMAGES_PATH):
        test_on_folder(model, sc, TEST_IMAGES_PATH, "test_results.png")
    else:
        print(f"\n[INFO] Set TEST_IMAGES_PATH to test your own handwriting images.")

    # 8. Single image full analysis with TPD  ← UNCOMMENT & SET PATH
    # test_single_image(model, sc, "/path/to/your/handwriting.png")
