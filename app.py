"""
AI Study Planner Agent with Explainable AI
==========================================
A rule-based agentic study planner that:
  - Autonomously calculates study priorities
  - Explains every decision clearly (XAI)
  - Adapts the plan based on task completion status
  
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
from datetime import date, datetime

# ─────────────────────────────────────────────
# PAGE CONFIG & CUSTOM CSS
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Study Planner",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* Import distinctive fonts */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

/* Root variables */
:root {
    --bg: #0d0f14;
    --surface: #161922;
    --surface2: #1e2330;
    --accent: #f0c040;
    --accent2: #e05a5a;
    --accent3: #5ae0a0;
    --text: #e8eaf0;
    --muted: #8891a8;
    --border: #2a3045;
}

/* Global */
html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background-color: var(--bg);
    color: var(--text);
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 4rem; max-width: 1200px; }

/* Headings */
h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

/* Custom card */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}

.card-top {
    background: var(--surface2);
    border: 1px solid var(--accent);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}

/* Priority badge */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.badge-high   { background: #e05a5a33; color: #e05a5a; border: 1px solid #e05a5a55; }
.badge-medium { background: #f0c04033; color: #f0c040; border: 1px solid #f0c04055; }
.badge-low    { background: #5ae0a033; color: #5ae0a0; border: 1px solid #5ae0a055; }
.badge-warn   { background: #ff6b3533; color: #ff6b35; border: 1px solid #ff6b3555; }

/* Warning box */
.warn-box {
    background: #e05a5a18;
    border-left: 4px solid #e05a5a;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    margin-bottom: 0.8rem;
    font-size: 0.88rem;
}

/* Explanation block */
.explain-block {
    background: #0d0f14;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    font-size: 0.82rem;
    color: var(--muted);
    margin-top: 0.6rem;
    line-height: 1.7;
}
.explain-block strong { color: var(--accent); }
.explain-block em     { color: var(--accent3); font-style: normal; }

/* Factor bar */
.factor-row { display: flex; align-items: center; gap: 10px; margin: 4px 0; }
.factor-label { width: 130px; font-size: 0.78rem; color: var(--muted); }
.factor-bar-bg { flex: 1; height: 6px; background: var(--border); border-radius: 3px; }
.factor-bar { height: 6px; border-radius: 3px; }

/* Sidebar tweaks */
section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container { padding: 1.5rem; }

/* Input elements */
.stTextInput > div > div > input,
.stDateInput > div > div > input {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: 'DM Mono', monospace !important;
    border-radius: 8px !important;
}
.stSlider > div { color: var(--text); }

/* Buttons */
.stButton > button {
    background: var(--accent) !important;
    color: #0d0f14 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.5rem 1.5rem !important;
    letter-spacing: 0.05em;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Divider */
hr { border-color: var(--border) !important; }

/* Dataframe */
.stDataFrame { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }

/* Adapted plan callout */
.adapted-box {
    background: #5ae0a018;
    border-left: 4px solid #5ae0a0;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    font-size: 0.88rem;
    color: #5ae0a0;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SESSION STATE INITIALISATION
# ─────────────────────────────────────────────
if "subjects" not in st.session_state:
    st.session_state.subjects = []          # list of subject dicts
if "plan_generated" not in st.session_state:
    st.session_state.plan_generated = False
if "adapted" not in st.session_state:
    st.session_state.adapted = False


# ─────────────────────────────────────────────
# AGENT CORE: SCORING & PRIORITY LOGIC
# ─────────────────────────────────────────────

def compute_scores(subject: dict) -> dict:
    """
    Compute individual factor scores and composite priority.
    
    Priority formula:
        priority = 0.5 * deadline_score + 0.3 * difficulty_score + 0.2 * progress_score
    
    Where:
        deadline_score  = 1 / days_left          (higher = more urgent)
        difficulty_score = difficulty / 5        (higher = harder)
        progress_score  = 1 - (progress / 100)   (higher = less done)
    """
    days_left = max((subject["deadline"] - date.today()).days, 0.5)  # avoid div/0
    deadline_score   = 1 / days_left
    difficulty_score = subject["difficulty"] / 5
    progress_score   = 1 - (subject["progress"] / 100)

    # Weighted composite priority
    priority = (
        0.5 * deadline_score +
        0.3 * difficulty_score +
        0.2 * progress_score
    )

    return {
        **subject,
        "days_left"        : max((subject["deadline"] - date.today()).days, 0),
        "deadline_score"   : round(deadline_score, 4),
        "difficulty_score" : round(difficulty_score, 4),
        "progress_score"   : round(progress_score, 4),
        "priority"         : round(priority, 4),
    }


def allocate_hours(subjects_scored: list, total_hours: float) -> list:
    """
    Distribute daily study hours proportional to each subject's priority score.
    Higher priority → more time allocated today.
    """
    total_priority = sum(s["priority"] for s in subjects_scored) or 1
    for s in subjects_scored:
        s["hours_today"] = round((s["priority"] / total_priority) * total_hours, 2)
    return subjects_scored


def generate_plan(subjects: list, total_hours: float, adapted: bool = False) -> list:
    """
    Agent entry point.
    1. Score every subject.
    2. Sort by descending priority (autonomous ranking).
    3. Allocate hours proportionally.
    Returns sorted, enriched list.
    """
    scored = [compute_scores(s) for s in subjects]
    scored.sort(key=lambda x: x["priority"], reverse=True)
    scored = allocate_hours(scored, total_hours)
    return scored


# ─────────────────────────────────────────────
# EXPLAINABILITY: TEXT RATIONALE GENERATOR
# ─────────────────────────────────────────────

def explain_subject(s: dict, rank: int) -> str:
    """
    Generate a human-readable explanation for WHY this subject got its priority.
    This is the XAI (Explainable AI) layer.
    """
    reasons = []

    # Deadline reasoning
    if s["days_left"] <= 1:
        reasons.append("⚠️ <strong>deadline is tomorrow or overdue</strong> (deadline score: very high)")
    elif s["days_left"] <= 2:
        reasons.append("🔥 <strong>deadline in ≤ 2 days</strong> (deadline score: high)")
    elif s["days_left"] <= 5:
        reasons.append("📅 <strong>deadline is approaching soon</strong> (deadline score: moderate-high)")
    else:
        reasons.append(f"📅 deadline is in <em>{s['days_left']} days</em> (deadline score: lower weight)")

    # Difficulty reasoning
    if s["difficulty"] >= 4:
        reasons.append(f"💡 <strong>high difficulty ({s['difficulty']}/5)</strong> adds significant weight")
    elif s["difficulty"] == 3:
        reasons.append(f"💡 moderate difficulty ({s['difficulty']}/5)")
    else:
        reasons.append(f"💡 low difficulty ({s['difficulty']}/5) — minor contribution")

    # Progress reasoning
    if s["progress"] < 20:
        reasons.append(f"📉 <strong>barely started ({s['progress']}% done)</strong> — high progress gap")
    elif s["progress"] < 60:
        reasons.append(f"📊 partial progress ({s['progress']}% done) — still significant gap")
    else:
        reasons.append(f"✅ good progress ({s['progress']}% done) — lower urgency from this factor")

    reasons_html = "<br>".join(f"&nbsp;&nbsp;• {r}" for r in reasons)
    factor_breakdown = (
        f"Deadline({0.5}×{s['deadline_score']:.4f}) + "
        f"Difficulty({0.3}×{s['difficulty_score']:.4f}) + "
        f"Progress({0.2}×{s['progress_score']:.4f}) = "
        f"<strong>{s['priority']:.4f}</strong>"
    )

    return f"""
    <div class="explain-block">
        <strong>Why #{rank} — {s['name']}?</strong><br>
        {reasons_html}<br><br>
        <em>Score formula:</em> {factor_breakdown}<br>
        Allocated <strong>{s['hours_today']}h</strong> of study today.
    </div>
    """


def priority_label(priority: float) -> str:
    """Return badge HTML based on priority tier."""
    if priority >= 0.5:
        return '<span class="badge badge-high">Critical</span>'
    elif priority >= 0.2:
        return '<span class="badge badge-medium">Moderate</span>'
    else:
        return '<span class="badge badge-low">Low</span>'


def days_badge(days: int) -> str:
    """Return warning badge if deadline < 2 days."""
    if days <= 1:
        return ' <span class="badge badge-warn">🔴 URGENT</span>'
    elif days <= 2:
        return ' <span class="badge badge-warn">🟠 Due Soon</span>'
    return ""


# ─────────────────────────────────────────────
# SIDEBAR: ADD SUBJECTS
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("<h2 style='font-family:Syne;color:#f0c040;margin-bottom:0.2rem'>📚 Add Subject</h2>", unsafe_allow_html=True)
    st.caption("Fill in details and click **Add** to queue a subject.")
    st.divider()

    subject_name  = st.text_input("Subject Name", placeholder="e.g. Mathematics")
    deadline_date = st.date_input("Deadline", min_value=date.today())
    difficulty    = st.slider("Difficulty (1=Easy → 5=Hard)", 1, 5, 3)
    progress      = st.slider("Progress (%)", 0, 100, 0, step=5)

    st.divider()

    if st.button("＋ Add Subject"):
        if not subject_name.strip():
            st.error("Please enter a subject name.")
        else:
            st.session_state.subjects.append({
                "name"       : subject_name.strip(),
                "deadline"   : deadline_date,
                "difficulty" : difficulty,
                "progress"   : progress,
                "completed"  : False,
            })
            st.session_state.plan_generated = False
            st.session_state.adapted = False
            st.success(f"'{subject_name}' added!")

    if st.session_state.subjects:
        st.divider()
        if st.button("🗑 Clear All Subjects"):
            st.session_state.subjects = []
            st.session_state.plan_generated = False
            st.session_state.adapted = False
            st.rerun()


# ─────────────────────────────────────────────
# MAIN AREA HEADER
# ─────────────────────────────────────────────

st.markdown("""
<div style='margin-bottom:0.2rem'>
  <span style='font-family:Syne;font-size:2.2rem;font-weight:800;color:#f0c040'>AI Study Planner</span>
  <span style='font-family:DM Mono;font-size:0.8rem;color:#8891a8;margin-left:1rem;vertical-align:middle'>
    Agentic · Explainable
  </span>
</div>
<p style='color:#8891a8;font-size:0.88rem;margin-top:0;'>
  Autonomous priority-based scheduling with transparent reasoning for every decision.
</p>
""", unsafe_allow_html=True)

st.divider()


# ─────────────────────────────────────────────
# SUBJECT LIST — SHOW QUEUED SUBJECTS
# ─────────────────────────────────────────────

if not st.session_state.subjects:
    st.info("👈  Add subjects from the sidebar to get started.")
    st.stop()

# Display queued subjects as a preview table
df_preview = pd.DataFrame([
    {
        "Subject"    : s["name"],
        "Deadline"   : s["deadline"].strftime("%d %b %Y"),
        "Difficulty" : "★" * s["difficulty"] + "☆" * (5 - s["difficulty"]),
        "Progress"   : f"{s['progress']}%",
    }
    for s in st.session_state.subjects
])
st.markdown("#### Queued Subjects")
st.dataframe(df_preview, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# PLAN CONTROLS
# ─────────────────────────────────────────────

col1, col2 = st.columns([2, 1])
with col1:
    total_hours = st.number_input(
        "Total study hours available today",
        min_value=0.5, max_value=24.0, value=6.0, step=0.5
    )
with col2:
    st.write("")  # spacer
    st.write("")
    if st.button("🚀 Generate Study Plan"):
        st.session_state.plan_generated = True
        st.session_state.adapted = False


# ─────────────────────────────────────────────
# PLAN GENERATION & DISPLAY
# ─────────────────────────────────────────────

if st.session_state.plan_generated:
    st.divider()

    # --- Agent adaptation: check for incomplete tasks ---
    incomplete_subjects = []
    for s in st.session_state.subjects:
        if s.get("completed") is False and s["progress"] > 0:
            pass  # normal
        # Mark incomplete if user flagged it — handled below via checkboxes

    # Run the agent
    plan = generate_plan(st.session_state.subjects, total_hours, st.session_state.adapted)

    # Show adaptation banner if triggered
    if st.session_state.adapted:
        st.markdown("""
        <div class="adapted-box">
            🔄 <strong>Plan Adapted:</strong> One or more tasks were marked incomplete.
            The agent reduced their progress scores and re-ranked all subjects accordingly.
        </div>
        """, unsafe_allow_html=True)

    # ── Summary Table ──────────────────────────────────────
    st.markdown("### 📋 Prioritised Study Plan")

    table_rows = []
    for rank, s in enumerate(plan, 1):
        table_rows.append({
            "Rank"         : f"#{rank}",
            "Subject"      : s["name"],
            "Days Left"    : s["days_left"],
            "Priority Score": s["priority"],
            "Hours Today"  : f"{s['hours_today']}h",
            "Progress"     : f"{s['progress']}%",
        })

    df_plan = pd.DataFrame(table_rows)
    st.dataframe(df_plan, use_container_width=True, hide_index=True)

    # ── Per-Subject Explainability Cards ──────────────────
    st.markdown("### 🧠 Explainability — Why Each Subject Was Ranked This Way")

    for rank, s in enumerate(plan, 1):
        is_top = (rank == 1)

        # Determine card class
        card_class = "card-top" if is_top else "card"
        days_warn  = days_badge(s["days_left"])
        badge_html = priority_label(s["priority"])

        # Top label
        top_label = "🏆 <strong>Highest Priority</strong> — " if is_top else ""

        with st.container():
            st.markdown(f"""
            <div class="{card_class}">
              <div style="display:flex;align-items:center;gap:12px;margin-bottom:4px;">
                <span style="font-family:Syne;font-size:1.05rem;font-weight:700;color:#e8eaf0">
                  #{rank} &nbsp;{s['name']}
                </span>
                {badge_html}
                {days_warn}
              </div>
              <div style="font-size:0.78rem;color:#8891a8;">
                {top_label}Deadline: <strong>{s['deadline'].strftime('%d %b %Y')}</strong> &nbsp;|&nbsp;
                Difficulty: <strong>{s['difficulty']}/5</strong> &nbsp;|&nbsp;
                Progress: <strong>{s['progress']}%</strong>
              </div>
            """, unsafe_allow_html=True)

            # Factor contribution bars
            factors = [
                ("Deadline",   s["deadline_score"],   0.5, "#e05a5a"),
                ("Difficulty", s["difficulty_score"], 0.3, "#f0c040"),
                ("Progress Gap", s["progress_score"], 0.2, "#5ae0a0"),
            ]
            bar_html = ""
            for fname, fscore, fweight, fcolor in factors:
                contribution = fweight * fscore
                bar_pct = min(int(contribution / s["priority"] * 100), 100) if s["priority"] > 0 else 0
                bar_html += f"""
                <div class="factor-row">
                  <span class="factor-label">{fname} (×{fweight})</span>
                  <div class="factor-bar-bg">
                    <div class="factor-bar" style="width:{bar_pct}%;background:{fcolor}"></div>
                  </div>
                  <span style="font-size:0.75rem;color:#8891a8;width:90px;text-align:right">
                    {fweight}×{fscore:.3f} = {contribution:.4f}
                  </span>
                </div>
                """
            st.markdown(f"<div style='margin-top:0.7rem'>{bar_html}</div></div>", unsafe_allow_html=True)

            # Full text explanation
            st.markdown(explain_subject(s, rank), unsafe_allow_html=True)

        # ── Urgent deadline warning ────────────────────────
        if s["days_left"] <= 2:
            st.markdown(f"""
            <div class="warn-box">
                ⚠️ <strong>Deadline Warning:</strong> <em>{s['name']}</em> is due in 
                <strong>{s['days_left']} day(s)</strong>. Prioritise this immediately!
            </div>
            """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────
    # AGENT ADAPTATION: TASK COMPLETION CHECKBOXES
    # ─────────────────────────────────────────────
    st.divider()
    st.markdown("### ⚙️ Agent Adaptation — Task Completion Status")
    st.caption("Mark tasks as incomplete if you didn't finish yesterday's session. The agent will adjust progress scores and regenerate the plan.")

    adaptation_needed = False

    for i, s in enumerate(st.session_state.subjects):
        completed = st.checkbox(
            f"✅  '{s['name']}' — task completed?",
            value=s.get("completed", False),
            key=f"completed_{i}_{s['name']}"
        )
        st.session_state.subjects[i]["completed"] = completed

        if not completed and s["progress"] > 0:
            # Agent adaptation: reduce progress by 10% to reflect incomplete work
            st.session_state.subjects[i]["_adjusted"] = True

    # Check if any marked incomplete → agent needs to adapt
    any_incomplete = any(
        not s.get("completed", True) and s.get("progress", 0) > 0
        for s in st.session_state.subjects
    )

    if any_incomplete:
        if st.button("🔄 Adapt Plan for Incomplete Tasks"):
            for i, s in enumerate(st.session_state.subjects):
                if not s.get("completed", True) and s["progress"] > 0:
                    # Reduce progress score — agent penalises incomplete subjects
                    st.session_state.subjects[i]["progress"] = max(
                        0, s["progress"] - 10
                    )
            st.session_state.adapted = True
            st.rerun()

    # ─────────────────────────────────────────────
    # HOW THIS WORKS — MINI EXPLAINER
    # ─────────────────────────────────────────────
    st.divider()
    with st.expander("ℹ️  How the Agent & XAI Work", expanded=False):
        st.markdown("""
**Agentic AI Behaviour**
- The agent *autonomously* ranks all subjects using a weighted scoring formula — no manual sorting needed.
- When you mark tasks as incomplete, it *adapts* by reducing progress scores and regenerating the entire plan without you re-entering data.
- Hour allocation is *dynamically* calculated based on relative priority weights.

**Explainable AI (XAI)**
- Every ranking decision is *justified* in plain language with three contributing factors.
- Visual factor bars show the *proportional contribution* of each component to the final priority score.
- The numeric formula is shown explicitly so you can verify any result.
- Urgent deadline warnings surface *contextual alerts* rather than hiding them in data.

**Priority Formula**
```
priority = (0.5 × 1/days_left) + (0.3 × difficulty/5) + (0.2 × (1 - progress/100))
```

**Adaptation Logic**
```
If task marked incomplete AND progress > 0:
    progress -= 10   ← agent reduces progress estimate
    re-rank all subjects ← plan regenerated automatically
```
        """)
