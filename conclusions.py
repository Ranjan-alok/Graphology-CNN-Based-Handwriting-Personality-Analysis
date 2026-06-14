"""
╔══════════════════════════════════════════════════════════════════╗
║            GRAPHOLOGY — Conclusions Dictionary                   ║
║                                                                  ║
║  HOW IT WORKS:                                                   ║
║    Every possible measured value of every feature has a          ║
║    pre-written conclusion sentence stored here.                  ║
║    Call get_conclusion(feature, case, sub_case) anywhere         ║
║    in your app — it returns the correct text automatically.      ║
║                                                                  ║
║  USAGE IN app.py:                                                ║
║    from conclusions import get_conclusion, CONCLUSIONS           ║
║                                                                  ║
║    text = get_conclusion("baseline_direction", "Ascending (Rising)", "steep")  ║
║    text = get_conclusion("tbar_position", "Crossed very high")   ║
║    text = get_conclusion("slant", "strong_forward")              ║
╚══════════════════════════════════════════════════════════════════╝
"""


# ══════════════════════════════════════════════════════════════════
#  MASTER CONCLUSIONS DICTIONARY
#
#  Structure:
#    CONCLUSIONS[feature_name][case] = "conclusion text"
#    CONCLUSIONS[feature_name][case][sub_case] = "conclusion text"
#
#  Every leaf value is a plain string — the conclusion sentence.
# ══════════════════════════════════════════════════════════════════

CONCLUSIONS = {

    # ──────────────────────────────────────────────────────────────
    #  BASELINE DIRECTION
    #  Cases: Ascending (Rising) / Descending (Falling) / Level (Straight)
    #  Sub-cases: steep / gentle  (based on abs slope_deg threshold 5°)
    # ──────────────────────────────────────────────────────────────
    "baseline_direction": {
        "Ascending (Rising)": {
            "steep": (
                "The baseline rises steeply, revealing a highly optimistic and enthusiastic "
                "personality. This person approaches every task with high energy, strong "
                "positive expectations, and genuine excitement about the future. They tend "
                "to uplift others around them and rarely dwell on setbacks."
            ),
            "gentle": (
                "A gentle upward drift in the baseline indicates a generally optimistic "
                "outlook. This person maintains a positive attitude day-to-day and finds "
                "motivation in their work, though not to an extreme degree."
            ),
        },
        "Descending (Falling)": {
            "steep": (
                "The baseline falls significantly, suggesting fatigue, pessimism, or low "
                "energy at the time of writing. This person may be experiencing stress, "
                "discouragement, or emotional exhaustion. A steeply falling baseline can "
                "also indicate depression or burnout."
            ),
            "gentle": (
                "A slight downward drift in the baseline suggests mild tiredness or a "
                "cautious, realistic outlook. The person may be mentally fatigued at the "
                "time of writing but is not deeply pessimistic overall."
            ),
        },
        "Level (Straight)": (
            "The baseline is level and straight, indicating a well-balanced, controlled, "
            "and consistent personality. This person has strong emotional regulation and "
            "approaches tasks steadily without dramatic mood swings. They are reliable "
            "and predictable in their behaviour."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  BASELINE REGULARITY
    #  Cases: high (≥0.75) / medium (0.45–0.74) / low (<0.45)
    # ──────────────────────────────────────────────────────────────
    "baseline_regularity": {
        "high": (
            "The highly regular baseline confirms strong self-discipline and emotional "
            "stability. This person is consistent, reliable, and keeps their feelings "
            "well under control even under pressure."
        ),
        "medium": (
            "Moderate baseline regularity suggests a generally stable person who "
            "experiences occasional emotional fluctuations — normal and healthy."
        ),
        "low": (
            "Low baseline regularity reveals emotional variability and possible mood "
            "instability. This person's feelings shift noticeably, which may affect "
            "their concentration and consistency in work."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  SLANT
    #  Cases match the zone names from detect_slant()
    # ──────────────────────────────────────────────────────────────
    "slant": {
        "Strong forward (>+15°)": (
            "A strongly forward (right-leaning) slant reveals a highly emotional and "
            "spontaneous personality. This person is deeply responsive to others, very "
            "empathetic, and acts from the heart. They are strongly people-oriented, "
            "may act before thinking, and find it difficult to hide their feelings."
        ),
        "Slight forward (+5° to +15°)": (
            "A moderate forward slant indicates a warm, sociable, and future-oriented "
            "person. They are comfortable expressing emotions, enjoy connecting with "
            "others, and are generally optimistic. They balance feeling with reason "
            "reasonably well."
        ),
        "Upright (-5° to +5°)": (
            "An upright slant reveals a logical, self-reliant, and emotionally controlled "
            "person. They think carefully before acting, are not easily swayed by emotion, "
            "and prefer objectivity. They are independent and value their own judgement."
        ),
        "Slight backward (-15° to -5°)": (
            "A slight backward slant suggests a reserved and independent individual who "
            "tends to hold back emotions in public. They are self-sufficient, may appear "
            "cool or distant to others, but have a rich inner emotional life."
        ),
        "Strong backward (<-15°)": (
            "A strongly backward (left-leaning) slant indicates deep introversion and "
            "emotional guardedness. This person is strongly past-oriented, withdraws from "
            "social situations, and finds it very difficult to express feelings openly. "
            "They may carry unresolved emotional experiences."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  T-BAR POSITION
    #  Cases match position_zone from measure_tbar()
    # ──────────────────────────────────────────────────────────────
    "tbar_position": {
        "Crossed very high": (
            "The t-bar is crossed at the very top of the stem, revealing high self-esteem, "
            "strong ambition, and the ability to plan ahead. This person sets high personal "
            "goals, has high expectations of themselves and others, and projects confidence. "
            "They believe in their own ability to succeed."
        ),
        "Above the stem": (
            "The t-bar is crossed entirely above the stem, indicating a dreamer personality. "
            "This person's aspirations and goals tend to lose touch with practical reality. "
            "They have a rich imagination and vision, but may struggle to ground dreams in "
            "actionable steps."
        ),
        "Crossed just above middle": (
            "The t-bar sits just above the middle of the stem, indicating moderate and "
            "healthy self-esteem. This person is practical, realistic about their abilities, "
            "and generally succeeds at what they set out to do without overreaching."
        ),
        "Crossed very low": (
            "The t-bar is crossed very low on the stem, revealing low self-esteem and a "
            "fear of failure. This person may resist change, set overly cautious goals, "
            "and rarely feel satisfied with their own accomplishments — even when others "
            "would consider them successful."
        ),
        "Not detected": (
            "No t-bar crossbar was detected in this sample. This may be because the "
            "handwriting does not contain the letter 't', or the crossbar is very faint. "
            "Self-esteem cannot be assessed from this feature alone."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  T-BAR LENGTH
    #  Cases: Long / Medium / Short / —
    # ──────────────────────────────────────────────────────────────
    "tbar_length": {
        "Long": (
            "The long t-bar reveals high enthusiasm, strong drive, and abundant energy. "
            "This person brings vigour and determination to their pursuits and is rarely "
            "half-hearted in their efforts."
        ),
        "Medium": (
            "A medium-length t-bar reflects balanced willpower and energy. This person "
            "is neither over-zealous nor lethargic — they apply consistent, sustainable "
            "effort to their tasks."
        ),
        "Short": (
            "A short t-bar suggests self-control, caution, and carefully measured energy. "
            "This person thinks twice before committing and avoids wasting effort on "
            "low-priority activities."
        ),
        "—": (
            "T-bar length could not be measured."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  F-BAR POSITION
    #  Cases: High / Middle / Low / Not detected
    # ──────────────────────────────────────────────────────────────
    "fbar_position": {
        "High": (
            "A high f-bar position reveals an idealistic and imaginative personality. "
            "This person tends toward abstract thinking, has a rich inner life, and may "
            "prefer ideas and possibilities over concrete material concerns. They are "
            "often creative and visionary."
        ),
        "Middle": (
            "A middle f-bar position indicates a practical and realistic person. They are "
            "grounded in reality, value concrete results, and balance idealism with "
            "pragmatism. They are effective at translating ideas into action."
        ),
        "Low": (
            "A low f-bar position suggests a materialistic and highly grounded individual. "
            "This person is focused on tangible, concrete goals and is less drawn to "
            "abstract or philosophical pursuits."
        ),
        "Not detected": (
            "No f-bar was detected. This feature requires the letter 'f' in the sample. "
            "No idealism assessment can be made from this feature."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  F-BAR LENGTH
    #  Cases: Long / Short / —
    # ──────────────────────────────────────────────────────────────
    "fbar_length": {
        "Long": (
            "The long f-bar adds generosity and emotional expressiveness. "
            "This person gives freely of themselves to others and is open with their feelings."
        ),
        "Short": (
            "The short f-bar suggests selectivity and emotional reserve. "
            "This person is careful about who they open up to and how much they give."
        ),
        "—": (
            "F-bar length could not be measured."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  Z-BAR STRENGTH
    #  Cases: Strong / Moderate / Weak / Absent  (from category field)
    # ──────────────────────────────────────────────────────────────
    "zbar_strength": {
        "Strong": (
            "A strong z-bar indicates a clear thinker with excellent memory and strong "
            "attention to detail. This person is systematic, logical, and methodical. "
            "They remember specifics, follow through carefully on tasks, and rarely "
            "overlook important details."
        ),
        "Moderate": (
            "A moderate z-bar suggests average attention to detail. This person balances "
            "abstract and concrete thinking, noticing important details without getting "
            "lost in minutiae."
        ),
        "Weak / Absent": (
            "A weak or absent z-bar indicates an abstract, intuitive thinker. This person "
            "operates on instinct and broad concepts rather than precise detail. They may "
            "overlook small specifics but excel at seeing the bigger picture."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  LETTER SIZE
    #  Cases: Large / Medium / Small
    # ──────────────────────────────────────────────────────────────
    "letter_size": {
        "Large": (
            "Large letter size reveals an extroverted, sociable personality who needs "
            "recognition and enjoys being noticed. This person is expressive, outgoing, "
            "and comfortable in the spotlight. They think in broad strokes and prefer "
            "working with people over solitary work."
        ),
        "Medium": (
            "Medium letter size reflects an adaptable, well-adjusted personality. This "
            "person is comfortable in both social and solitary settings, balancing "
            "extraversion and introversion depending on context and need."
        ),
        "Small": (
            "Small letter size indicates an introverted, concentrated, and detail-oriented "
            "personality. This person prefers quiet focused work, is scholarly and precise, "
            "and does not need external validation. They are comfortable being unnoticed "
            "and find satisfaction in depth over breadth."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  LETTER SPACING
    #  Cases: Wide / Normal / Narrow
    # ──────────────────────────────────────────────────────────────
    "letter_spacing": {
        "Wide": (
            "Wide letter spacing reveals an independent personality who strongly values "
            "personal space and freedom. This person dislikes feeling crowded or "
            "constrained, prefers to operate autonomously, and may find close "
            "relationships somewhat suffocating if boundaries are not respected."
        ),
        "Normal": (
            "Normal letter spacing indicates comfortable personal boundaries. This person "
            "is socially balanced — neither excessively independent nor overly dependent "
            "on others. They adapt well to both group and solo environments."
        ),
        "Narrow": (
            "Narrow letter spacing suggests a dependent and friendly personality who is "
            "very comfortable in close social situations. This person enjoys being around "
            "others, may crave company, and occasionally has a tendency to overstep "
            "personal boundaries."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  WORD SPACING
    #  Cases: Wide / Normal / Narrow
    # ──────────────────────────────────────────────────────────────
    "word_spacing": {
        "Wide": (
            "Wide word spacing reveals good judgement, clarity of thought, and wisdom in "
            "interpersonal dealings. This person thinks clearly before speaking or acting "
            "and has a natural sense of appropriate personal distance with others."
        ),
        "Normal": (
            "Normal word spacing reflects a balanced awareness of social norms and "
            "personal boundaries. This person navigates social situations sensibly "
            "without being either withdrawn or intrusive."
        ),
        "Narrow": (
            "Narrow word spacing indicates a tendency toward intrusive behaviour or poor "
            "judgement about personal boundaries. This person may not always read social "
            "cues correctly and can unintentionally crowd others."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  LEFT MARGIN
    #  Cases: Wide / Normal / Narrow
    # ──────────────────────────────────────────────────────────────
    "left_margin": {
        "Wide": (
            "A wide left margin reveals a reserved, aesthetically sensitive personality "
            "with cultural refinement. This person values presentation, maintains a "
            "degree of distance from their past, and approaches the world with taste "
            "and deliberateness."
        ),
        "Normal": (
            "A normal left margin indicates a comfortable, balanced relationship with "
            "the past and with social norms. This person is neither overly reserved "
            "nor clinging to history."
        ),
        "Narrow": (
            "A narrow left margin suggests a thrifty, frugal individual oriented toward "
            "the past. They may be reluctant to let go of familiar patterns, past "
            "experiences, or material things. Economy and familiarity are important to them."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  RIGHT MARGIN
    #  Cases: Wide / Normal / Narrow
    # ──────────────────────────────────────────────────────────────
    "right_margin": {
        "Wide": (
            "A wide right margin reveals caution or even fear about the future. This "
            "person holds back, hesitates before committing, and may be timid about "
            "new experiences or stepping into the unknown."
        ),
        "Normal": (
            "A normal right margin shows a balanced and healthy attitude toward the "
            "future. This person moves forward with reasonable confidence without "
            "recklessness or excessive caution."
        ),
        "Narrow": (
            "A narrow right margin reveals boldness, social confidence, and a strong "
            "orientation toward the future. This person moves toward new experiences "
            "without hesitation and is comfortable taking initiative."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  INK DENSITY  (approximates pen pressure)
    #  Cases: high (>0.15 after ×5 norm) / normal (0.06–0.15) / low (<0.06)
    # ──────────────────────────────────────────────────────────────
    "ink_density": {
        "high": (
            "High ink density suggests strong pen pressure, indicating emotional "
            "intensity, vitality, and a forceful personality. This person invests "
            "significant energy in everything they do and has a strong physical "
            "and emotional presence."
        ),
        "normal": (
            "Normal ink density reflects balanced pen pressure — average emotional "
            "intensity and healthy energy levels. This person is neither overly "
            "intense nor lacking in drive."
        ),
        "low": (
            "Low ink density suggests light pen pressure, associated with sensitivity, "
            "introversion, or low physical energy. This person may be emotionally "
            "delicate, spiritually inclined, or simply experiencing fatigue."
        ),
    },

    # ──────────────────────────────────────────────────────────────
    #  TPD (Temporal Personality Drift) PER FEATURE
    #  Cases: rising / falling / stable
    # ──────────────────────────────────────────────────────────────
    "tpd_baseline": {
        "rising": (
            "The baseline rises across writing windows — optimism and energy build "
            "as writing progresses. This person starts cautiously and gains confidence "
            "and motivation as they engage with the task."
        ),
        "falling": (
            "The baseline falls across writing windows — pessimism or fatigue develops "
            "during writing. This person starts with reasonable energy but their mood "
            "or stamina drops noticeably over the course of the session."
        ),
        "stable": (
            "The baseline remains stable across all five windows — emotional mood is "
            "consistent throughout the writing session. This indicates strong "
            "psychological stability and self-regulation."
        ),
    },

    "tpd_tbar": {
        "rising": (
            "T-bar position rises across windows — self-esteem builds during the task. "
            "This person is motivated by progress; the act of doing something increases "
            "their confidence."
        ),
        "falling": (
            "T-bar position falls across windows — confidence erodes under sustained "
            "effort. This person may feel increasingly self-critical or pressured as "
            "the writing session continues."
        ),
        "stable": (
            "T-bar position is consistent across windows — self-esteem does not fluctuate "
            "with task duration. This person has a settled, stable self-image."
        ),
    },

    "tpd_letter_size": {
        "rising": (
            "Letter size increases across windows — social energy and expressiveness "
            "build during writing. This person warms up and becomes more open and "
            "outgoing as they engage with the task."
        ),
        "falling": (
            "Letter size decreases across windows — fatigue-induced introversion is "
            "observed. This person's social energy depletes over the course of "
            "the writing session."
        ),
        "stable": (
            "Letter size remains consistent — social orientation does not change "
            "during writing. This person maintains the same level of expressiveness "
            "from start to finish."
        ),
    },

    "tpd_slant": {
        "rising": (
            "Slant angle increases across windows — the person becomes more emotionally "
            "expressive as writing continues. They open up and lean forward emotionally "
            "over time."
        ),
        "falling": (
            "Slant angle decreases (backward drift) across windows — emotional withdrawal "
            "during writing. This may indicate stress, discomfort, or a desire to "
            "pull back as the session progresses."
        ),
        "stable": (
            "Slant angle is consistent — emotional expression level does not change "
            "during the writing session. Strong emotional regulation is indicated."
        ),
    },

    "tpd_spacing": {
        "rising": (
            "Letter spacing increases across windows — the person needs increasing "
            "personal space as writing continues. They may feel more independent "
            "or self-reliant as they engage with the task."
        ),
        "falling": (
            "Letter spacing decreases across windows — the person closes up during "
            "writing. This may reflect increasing need for connection or belonging "
            "as the session continues."
        ),
        "stable": (
            "Letter spacing remains consistent — personal space boundaries do not "
            "shift during writing. Interpersonal orientation is stable."
        ),
    },

    "tpd_overall": {
        "very_stable": (
            "Overall, this writer shows very high psychological stability across all "
            "five temporal windows. Handwriting features remain remarkably consistent "
            "from start to finish, indicating exceptional emotional regulation, a "
            "settled personality, and strong resistance to situational mood shifts."
        ),
        "stable": (
            "Overall, this writer shows good psychological stability. Most features "
            "remain consistent across windows, with only minor drift. This suggests "
            "a well-regulated personality with occasional normal emotional fluctuations."
        ),
        "moderate": (
            "Overall, moderate psychological variability is observed across the writing "
            "session. Some features drift while others stay consistent, suggesting a "
            "balanced but emotionally reactive profile — the writer responds to the "
            "act of writing itself."
        ),
        "unstable": (
            "Overall, significant feature drift across windows indicates high "
            "psychological variability during this writing session. The writer's "
            "emotional state, confidence, and energy shift considerably, suggesting "
            "emotional sensitivity, situational reactivity, or current stress."
        ),
    },
}


# ══════════════════════════════════════════════════════════════════
#  LOOKUP FUNCTION
#  Call this anywhere — it returns the conclusion string.
# ══════════════════════════════════════════════════════════════════

def get_conclusion(feature: str, case: str, sub_case: str = None) -> str:
    """
    Look up the conclusion for a given feature + measured case.

    Parameters
    ----------
    feature  : str   key in CONCLUSIONS dict
                     e.g. "baseline_direction", "tbar_position", "slant"
    case     : str   measured value / category
                     e.g. "Ascending (Rising)", "Crossed very high", "Wide"
    sub_case : str   optional secondary qualifier
                     e.g. "steep" / "gentle" for baseline_direction

    Returns
    -------
    str — the conclusion sentence, or a fallback message if not found.

    Examples
    --------
    get_conclusion("baseline_direction", "Ascending (Rising)", "steep")
    get_conclusion("tbar_position", "Crossed very high")
    get_conclusion("slant", "Upright (-5° to +5°)")
    get_conclusion("letter_size", "Large")
    get_conclusion("tpd_baseline", "rising")
    """
    feature_dict = CONCLUSIONS.get(feature)
    if feature_dict is None:
        return f"No conclusion available for feature '{feature}'."

    case_value = feature_dict.get(case)
    if case_value is None:
        # Try case-insensitive match
        for k, v in feature_dict.items():
            if k.lower() == case.lower():
                case_value = v
                break
        if case_value is None:
            return f"No conclusion for {feature} = '{case}'."

    # If there's a sub_case and the value is a dict, go deeper
    if sub_case and isinstance(case_value, dict):
        result = case_value.get(sub_case)
        if result is None:
            # Fallback to first available sub_case
            result = next(iter(case_value.values()), "")
        return result

    # If it's already a string, return it
    if isinstance(case_value, str):
        return case_value

    # If it's still a dict but no sub_case given, return the first value
    if isinstance(case_value, dict):
        return next(iter(case_value.values()), "")

    return ""


# ══════════════════════════════════════════════════════════════════
#  HELPER — BUILD FULL FEATURE CONCLUSION BLOCK
#  Pass the measured dicts from your feature extractors and get
#  back a complete conclusion dict ready to render.
# ══════════════════════════════════════════════════════════════════

def build_all_conclusions(bl, sl, tb, fb, zb, sz, sp, mg,
                           ink_density_raw, wf, drift, slopes, stab):
    """
    Takes all measured feature dicts and returns a dict of
    conclusion strings for every feature, ready to display.

    Parameters match the return values of the measure_* functions
    in graphology_cnn.py and app.py.

    Returns
    -------
    dict with keys:
        baseline_direction, baseline_regularity,
        slant, tbar_position, tbar_length,
        fbar_position, fbar_length, zbar_strength,
        letter_size, letter_spacing, word_spacing,
        left_margin, right_margin, ink_density,
        tpd_baseline, tpd_tbar, tpd_letter_size,
        tpd_slant, tpd_spacing, tpd_overall
    """
    import numpy as np

    conclusions = {}

    # ── Baseline direction ──
    slope_deg = bl.get("slope_deg", 0.0)
    sub = "steep" if abs(slope_deg) > 5 else "gentle"
    conclusions["baseline_direction"] = get_conclusion(
        "baseline_direction", bl["direction"], sub
    )

    # ── Baseline regularity ──
    reg = bl.get("regularity", 0.5)
    reg_case = "high" if reg >= 0.75 else ("low" if reg < 0.45 else "medium")
    conclusions["baseline_regularity"] = get_conclusion(
        "baseline_regularity", reg_case
    )

    # ── Slant ──
    conclusions["slant"] = get_conclusion("slant", sl["zone"])

    # ── T-bar ──
    conclusions["tbar_position"] = get_conclusion(
        "tbar_position", tb["position_zone"]
    )
    conclusions["tbar_length"] = get_conclusion(
        "tbar_length", tb["length_category"]
    )

    # ── F-bar ──
    conclusions["fbar_position"] = get_conclusion(
        "fbar_position", fb["position_zone"]
    )
    conclusions["fbar_length"] = get_conclusion(
        "fbar_length", fb["length_category"]
    )

    # ── Z-bar ──
    conclusions["zbar_strength"] = get_conclusion(
        "zbar_strength", zb["category"]
    )

    # ── Letter size ──
    conclusions["letter_size"] = get_conclusion(
        "letter_size", sz["category"]
    )

    # ── Spacing ──
    conclusions["letter_spacing"] = get_conclusion(
        "letter_spacing", sp["letter_category"]
    )
    conclusions["word_spacing"] = get_conclusion(
        "word_spacing", sp["word_category"]
    )

    # ── Margins ──
    conclusions["left_margin"] = get_conclusion(
        "left_margin", mg["left_category"]
    )
    conclusions["right_margin"] = get_conclusion(
        "right_margin", mg["right_category"]
    )

    # ── Ink density ──
    dens_case = "high" if ink_density_raw > 0.15 else (
                "low"  if ink_density_raw < 0.06 else "normal")
    conclusions["ink_density"] = get_conclusion("ink_density", dens_case)

    # ── TPD conclusions ──
    def tpd_dir(idx):
        d  = float(drift[idx])
        sl_ = float(slopes[idx])
        if d < 0.04:  return "stable"
        return "rising" if sl_ > 0.01 else "falling"

    conclusions["tpd_baseline"]     = get_conclusion("tpd_baseline",     tpd_dir(0))
    conclusions["tpd_tbar"]         = get_conclusion("tpd_tbar",         tpd_dir(3))
    conclusions["tpd_letter_size"]  = get_conclusion("tpd_letter_size",  tpd_dir(8))
    conclusions["tpd_slant"]        = get_conclusion("tpd_slant",        tpd_dir(2))
    conclusions["tpd_spacing"]      = get_conclusion("tpd_spacing",      tpd_dir(10))

    # ── TPD overall ──
    avg_stab = float(np.mean(stab))
    overall_case = (
        "very_stable" if avg_stab > 0.85 else
        "stable"      if avg_stab > 0.70 else
        "moderate"    if avg_stab > 0.50 else
        "unstable"
    )
    conclusions["tpd_overall"] = get_conclusion("tpd_overall", overall_case)

    return conclusions


# ══════════════════════════════════════════════════════════════════
#  QUICK TEST  (run: python conclusions.py)
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tests = [
        ("baseline_direction", "Ascending (Rising)", "steep"),
        ("baseline_direction", "Descending (Falling)", "gentle"),
        ("baseline_direction", "Level (Straight)", None),
        ("baseline_regularity", "high", None),
        ("slant", "Strong forward (>+15°)", None),
        ("slant", "Upright (-5° to +5°)", None),
        ("tbar_position", "Crossed very high", None),
        ("tbar_position", "Above the stem", None),
        ("tbar_position", "Crossed very low", None),
        ("tbar_position", "Not detected", None),
        ("tbar_length", "Long", None),
        ("fbar_position", "High", None),
        ("fbar_position", "Not detected", None),
        ("zbar_strength", "Strong", None),
        ("zbar_strength", "Weak / Absent", None),
        ("letter_size", "Large", None),
        ("letter_size", "Small", None),
        ("letter_spacing", "Wide", None),
        ("word_spacing", "Narrow", None),
        ("left_margin", "Wide", None),
        ("right_margin", "Narrow", None),
        ("ink_density", "high", None),
        ("tpd_baseline", "rising", None),
        ("tpd_tbar", "falling", None),
        ("tpd_overall", "very_stable", None),
        ("tpd_overall", "unstable", None),
    ]

    print("\n" + "═"*60)
    print("  CONCLUSIONS DICTIONARY — Quick Test")
    print("═"*60 + "\n")

    for feature, case, sub in tests:
        result = get_conclusion(feature, case, sub)
        label  = f"{feature} → {case}" + (f" ({sub})" if sub else "")
        print(f"  {label}")
        print(f"  → {result[:90]}...")
        print()
