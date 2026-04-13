# streamlit_app.py — Streamlit Frontend for Padel Intelligence Platform
# Run with: streamlit run streamlit_app.py
# Requires Flask backend running on http://localhost:5000

import streamlit as st
import requests
import pandas as pd

# ─── Config ───────────────────────────────────────────────────
API_BASE = "http://localhost:5000"

st.set_page_config(
    page_title="Padel Intelligence",
    page_icon="🎾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, .stApp { background: #07090f !important; color: #e2e8f0; font-family: 'DM Sans', sans-serif; }

h1, h2, h3 { font-family: 'Syne', sans-serif !important; letter-spacing: 1px; }

section[data-testid="stSidebar"] { background: #0b0d13 !important; border-right: 1px solid rgba(255,255,255,0.05); }
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

.card {
    background: #0e1118;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 12px;
    transition: border-color 0.2s;
}
.card:hover { border-color: rgba(255,255,255,0.15); }

.stat-card {
    background: linear-gradient(135deg, #0e1118 0%, #111520 100%);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 18px 16px;
    text-align: center;
}
.stat-val  { font-family: 'Syne', sans-serif; font-size: 2rem; font-weight: 800; margin: 6px 0 2px; }
.stat-lbl  { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1.5px; color: #6b7280; }

.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

.tag-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }

.partner-card {
    background: #0e1118;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 10px;
    border-left: 3px solid;
}

.api-box {
    background: #0a0c10;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 14px 16px;
    font-family: monospace;
    font-size: 0.8rem;
    color: #94a3b8;
    margin-bottom: 10px;
}

.pill {
    display: inline-block;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.75rem;
    margin: 2px;
}

div[data-testid="stSelectbox"] > div { background: #0e1118 !important; border-color: rgba(255,255,255,0.1) !important; }
div[data-testid="stNumberInput"] > div { background: #0e1118 !important; }
.stSlider > div > div { background: #0e1118 !important; }
</style>
""", unsafe_allow_html=True)

# ─── API helpers ──────────────────────────────────────────────
def api_get(endpoint, params=None):
    try:
        r = requests.get(f"{API_BASE}{endpoint}", params=params, timeout=6)
        return r.json() if r.ok else None
    except Exception:
        return None

def api_post(endpoint, payload):
    try:
        r = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=6)
        return r.json() if r.ok else None
    except Exception:
        return None

# ─── Check backend ────────────────────────────────────────────
health = api_get("/health")
backend_ok = health is not None

# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div style='padding: 8px 0 20px'>
            <div style='font-family:Syne;font-size:1.3rem;font-weight:800;letter-spacing:2px'>PADEL AI</div>
            <div style='font-size:0.7rem;color:#6b7280;letter-spacing:1px;text-transform:uppercase'>Intelligence Platform</div>
        </div>
    """, unsafe_allow_html=True)

    if backend_ok:
        st.markdown("""<div style='display:flex;align-items:center;gap:8px;margin-bottom:16px'>
            <div style='width:8px;height:8px;border-radius:50%;background:#4ade80'></div>
            <span style='font-size:0.75rem;color:#4ade80'>Backend Online</span>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div style='display:flex;align-items:center;gap:8px;margin-bottom:16px'>
            <div style='width:8px;height:8px;border-radius:50%;background:#ef4444'></div>
            <span style='font-size:0.75rem;color:#ef4444'>Backend Offline</span>
        </div>""", unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["Dashboard", "Player Explorer", "Cluster Predictor",
         "Performance Classifier", "Partner Finder", "Model Metrics", "API Explorer"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("""
        <div style='font-size:0.72rem;color:#6b7280;line-height:1.9'>
            <div>Flask API: <code style='color:#94a3b8'>:5000</code></div>
            <div>Streamlit: <code style='color:#94a3b8'>:8501</code></div>
            <div style='margin-top:8px'>Models:</div>
            <div style='padding-left:8px'>KMeans k=3</div>
            <div style='padding-left:8px'>XGBoost 300 est.</div>
            <div style='padding-left:8px'>GMM 3 components</div>
        </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# PAGE 1 — DASHBOARD
# ──────────────────────────────────────────────────────────────
if page == "Dashboard":
    st.markdown("# Padel Intelligence Platform")
    st.markdown("*World Padel Tour · Player Segmentation, Performance & Partner AI*")
    st.markdown("---")

    metrics = api_get("/metrics")
    clusters = api_get("/clusters/summary")

    c1, c2, c3, c4 = st.columns(4)
    stats = [
        ("100", "Players Analyzed", "#f5c842"),
        ("80%", "XGBoost Accuracy", "#00e5ff"),
        ("0.386", "Silhouette Score", "#4ade80"),
        ("0.896", "ROC AUC (OvR)", "#a78bfa"),
    ]
    for col, (val, lbl, color) in zip([c1, c2, c3, c4], stats):
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-lbl">{lbl}</div>
                <div class="stat-val" style="color:{color}">{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    left, right = st.columns([1, 1])

    with left:
        st.markdown("### Cluster Overview")
        if clusters:
            for cl in clusters["clusters"]:
                color = cl["color"]
                pct   = [49, 37, 14][[0,1,2].index(cl["cluster_id"])]
                st.markdown(f"""
                <div class="card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
                        <span style="color:{color};font-weight:700;font-family:Syne">{cl['label']}</span>
                        <span class="badge" style="background:{color}20;color:{color}">{cl['count']} players</span>
                    </div>
                    <div style="height:5px;background:rgba(255,255,255,0.05);border-radius:3px;overflow:hidden;margin-bottom:10px">
                        <div style="width:{pct}%;height:100%;background:{color};border-radius:3px"></div>
                    </div>
                    <div style="display:flex;gap:20px;font-size:0.8rem;color:#6b7280">
                        <span>Avg rank: <b style="color:#e2e8f0">{cl['avg_ranking']}</b></span>
                        <span>Win rate: <b style="color:#e2e8f0">{cl['avg_win_rate']}%</b></span>
                        <span>Exp: <b style="color:#e2e8f0">{cl['avg_experience']}y</b></span>
                    </div>
                    <div style="margin-top:8px;font-size:0.75rem;color:#6b7280">
                        Top: {' · '.join(cl['top_players'])}
                    </div>
                </div>""", unsafe_allow_html=True)

    with right:
        st.markdown("### ML Pipeline")
        steps = [
            ("01", "Data Collection",    "100 WPT players scraped",        "#f5c842"),
            ("02", "Feature Engineering","Height, age, experience + OHE",  "#00e5ff"),
            ("03", "Normalisation",      "StandardScaler (K-Means req.)",   "#4ade80"),
            ("04", "PCA Reduction",      "3 components for visualisation",  "#a78bfa"),
            ("05", "Clustering",         "KMeans k=3 best (Silhouette)",    "#f97316"),
            ("06", "Performance Label",  "Probabilistic cluster mapping",   "#ec4899"),
            ("07", "Classification",     "XGBoost 80% accuracy",            "#06b6d4"),
            ("08", "Recommendation",     "Score = Strength + Compat + Bonus","#84cc16"),
        ]
        for num, title, desc, color in steps:
            st.markdown(f"""
            <div style="display:flex;align-items:flex-start;gap:14px;margin-bottom:12px">
                <div style="font-family:Syne;font-size:0.65rem;font-weight:800;color:{color};
                            background:{color}15;border-radius:6px;padding:4px 7px;min-width:28px;text-align:center">
                    {num}
                </div>
                <div>
                    <div style="font-weight:600;font-size:0.88rem">{title}</div>
                    <div style="font-size:0.75rem;color:#6b7280">{desc}</div>
                </div>
            </div>""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# PAGE 2 — PLAYER EXPLORER
# ──────────────────────────────────────────────────────────────
elif page == "Player Explorer":
    st.markdown("# Player Explorer")
    st.markdown("*Browse all players with filters*")
    st.markdown("---")

    f1, f2, f3 = st.columns(3)
    with f1:
        circuit_f = st.selectbox("Circuit", ["All","Men","Women"])
    with f2:
        cluster_f = st.selectbox("Cluster", ["All","0 — Elite","1 — Experienced","2 — Young"])
    with f3:
        perf_f = st.selectbox("Performance", ["All","Eleve","Moyenne","Faible"])

    params = {}
    if circuit_f != "All":
        params["circuit"] = circuit_f
    if cluster_f != "All":
        params["cluster"] = cluster_f[0]
    if perf_f != "All":
        params["performance"] = perf_f

    data = api_get("/players", params=params)

    if data:
        st.markdown(f"**{data['count']} players found**")
        if data["players"]:
            df_show = pd.DataFrame(data["players"])

            cluster_colors = {0:"#f5c842", 1:"#00e5ff", 2:"#4ade80"}
            perf_colors    = {"Eleve":"#f5c842","Moyenne":"#00e5ff","Faible":"#4ade80"}
            cluster_labels = {0:"Elite", 1:"Experienced", 2:"Young"}

            for _, row in df_show.iterrows():
                c_color = cluster_colors.get(int(row["cluster"]), "#888")
                p_color = perf_colors.get(row["performance"], "#888")
                wr      = round(float(row["victory_rate"]) * 100, 1)

                st.markdown(f"""
                <div class="card">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start">
                        <div>
                            <div style="font-family:Syne;font-weight:700;font-size:1rem">{row['player_name']}</div>
                            <div style="font-size:0.78rem;color:#6b7280;margin-top:2px">
                                {row['circuit1']} · Rank #{int(row['ranking'])} · {row['court_position']} side
                            </div>
                            <div class="tag-row">
                                <span class="badge" style="background:{c_color}20;color:{c_color}">
                                    Cluster {row['cluster']} — {cluster_labels.get(int(row['cluster']),'')}
                                </span>
                                <span class="badge" style="background:{p_color}20;color:{p_color}">
                                    {row['performance']}
                                </span>
                            </div>
                        </div>
                        <div style="text-align:right">
                            <div style="font-family:Syne;font-size:1.6rem;font-weight:800;color:{c_color}">{wr}%</div>
                            <div style="font-size:0.7rem;color:#6b7280">Win Rate</div>
                            <div style="font-size:0.8rem;margin-top:4px">{int(row['points'])} pts</div>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)
    else:
        st.warning("Could not fetch players from API.")


# ──────────────────────────────────────────────────────────────
# PAGE 3 — CLUSTER PREDICTOR
# ──────────────────────────────────────────────────────────────
elif page == "Cluster Predictor":
    st.markdown("# Cluster Predictor")
    st.markdown("*Enter player attributes to predict their segment*")
    st.markdown("---")

    with st.form("cluster_form"):
        col1, col2 = st.columns(2)
        with col1:
            height   = st.slider("Height (m)", 1.55, 2.00, 1.78, 0.01)
            age      = st.slider("Age", 18, 55, 32)
            exp      = st.slider("Experience (years)", 1, 13, 10)
        with col2:
            ranking  = st.slider("World Ranking", 1, 50, 15)
            wr       = st.slider("Win Rate", 0.30, 1.00, 0.75, 0.01)
            position = st.selectbox("Court Position", ["Right","Left"])

        submitted = st.form_submit_button("Predict Cluster", use_container_width=True)

    if submitted:
        with st.spinner("Calling Flask API..."):
            result = api_post("/predict/cluster", {
                "height": height, "age": age, "experience": exp,
                "ranking": ranking, "victory_rate": wr,
                "court_position": position
            })

        if result:
            cid    = result["cluster_id"]
            color  = result["color"]
            label  = result["cluster_label"]
            desc   = result["description"]
            probs  = result.get("probabilities", {})

            st.markdown(f"""
            <div class="card" style="border-color:{color}40;text-align:center;padding:32px">
                <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:2px;color:{color};margin-bottom:8px">
                    Predicted Cluster
                </div>
                <div style="font-family:Syne;font-size:2.8rem;font-weight:800;color:{color}">
                    Cluster {cid}
                </div>
                <div style="font-family:Syne;font-size:1.3rem;font-weight:700;margin:4px 0 8px">{label}</div>
                <div style="color:#6b7280;font-size:0.85rem">{desc}</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("### Cluster Probabilities")
            p_cols = st.columns(3)
            for i, (col, (k, v), c) in enumerate(zip(
                p_cols,
                probs.items(),
                ["#f5c842","#00e5ff","#4ade80"]
            )):
                with col:
                    pct = round(abs(v) * 100, 1)
                    st.markdown(f"""
                    <div class="stat-card">
                        <div class="stat-lbl">{k.replace('_',' ').title()}</div>
                        <div class="stat-val" style="color:{c}">{pct}%</div>
                        <div style="height:4px;background:rgba(255,255,255,0.05);border-radius:2px;margin-top:8px;overflow:hidden">
                            <div style="width:{min(pct,100)}%;height:100%;background:{c};border-radius:2px"></div>
                        </div>
                    </div>""", unsafe_allow_html=True)
        else:
            st.error("API error — is the Flask backend running?")


# ──────────────────────────────────────────────────────────────
# PAGE 4 — PERFORMANCE CLASSIFIER
# ──────────────────────────────────────────────────────────────
elif page == "Performance Classifier":
    st.markdown("# Performance Classifier")
    st.markdown("*XGBoost model — predict player performance tier*")
    st.markdown("---")

    with st.form("perf_form"):
        col1, col2 = st.columns(2)
        with col1:
            p_height  = st.slider("Height (m)", 1.55, 2.00, 1.78, 0.01, key="ph")
            p_age     = st.slider("Age", 18, 55, 32, key="pa")
            p_exp     = st.slider("Experience (years)", 1, 13, 10, key="pe")
            p_rank    = st.slider("World Ranking", 1, 50, 15, key="pr")
            p_pts     = st.number_input("Points", 0, 20000, 5000, 100, key="pp")
            p_pos     = st.selectbox("Court Position", ["Right","Left"], key="ppos")
        with col2:
            p_res     = st.text_input("Residence city", "Madrid", key="pres")
            p_played  = st.number_input("Matches Played", 10, 300, 96, 5, key="ppl")
            p_won     = st.number_input("Matches Won", 5, 300, 72, 5, key="pw")
            p_wr      = st.slider("Win Rate", 0.30, 1.00, 0.75, 0.01, key="pwr")
            p_consec  = st.number_input("Consecutive Victories", 0, 30, 5, 1, key="pc")
            p_circ    = st.selectbox("Circuit", ["Men","Women"], key="pcirc")

        sub2 = st.form_submit_button("Predict Performance", use_container_width=True)

    if sub2:
        with st.spinner("Calling XGBoost via Flask..."):
            result = api_post("/predict/performance", {
                "height": p_height, "age": p_age, "experience": p_exp,
                "ranking": p_rank, "points": p_pts,
                "court_position": p_pos, "residence": p_res,
                "played_match": p_played, "won_match": p_won,
                "victory_rate": p_wr, "consecuitive_vectories": p_consec,
                "circuit1": p_circ
            })

        if result:
            perf  = result["performance"]
            color = result["color"]
            recs  = result.get("recommendations", [])
            cid   = result.get("cluster_id", "-")

            perf_labels = {"Eleve":"High Performer","Moyenne":"Mid-Level Player","Faible":"Developing Player"}

            st.markdown(f"""
            <div class="card" style="border-color:{color}40;text-align:center;padding:32px">
                <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:2px;color:{color};margin-bottom:8px">
                    Performance Prediction
                </div>
                <div style="font-family:Syne;font-size:3rem;font-weight:800;color:{color}">{perf}</div>
                <div style="font-family:Syne;font-size:1.1rem;color:#94a3b8;margin-top:4px">
                    {perf_labels.get(perf,'')} · Cluster {cid}
                </div>
            </div>""", unsafe_allow_html=True)

            if recs:
                st.markdown("### Strategic Recommendations")
                for i, rec in enumerate(recs, 1):
                    st.markdown(f"""
                    <div style="display:flex;align-items:flex-start;gap:12px;margin-bottom:10px;padding:14px;
                                background:#0e1118;border-radius:10px;border-left:3px solid {color}">
                        <span style="font-family:Syne;font-weight:800;color:{color};min-width:20px">{i:02d}</span>
                        <span style="font-size:0.88rem">{rec}</span>
                    </div>""", unsafe_allow_html=True)
        else:
            st.error("API error — is the Flask backend running?")


# ──────────────────────────────────────────────────────────────
# PAGE 5 — PARTNER FINDER
# ──────────────────────────────────────────────────────────────
elif page == "Partner Finder":
    st.markdown("# Partner Recommendation")
    st.markdown("*GMM-based scoring — Pair Strength + Compatibility + Cluster Bonus*")
    st.markdown("---")

    names_data = api_get("/players/names")
    all_names  = names_data["names"] if names_data else []

    with st.form("partner_form"):
        col1, col2, col3 = st.columns([2,1,1])
        with col1:
            player_name = st.selectbox(
                "Select Player",
                all_names if all_names else ["Francisco Navarro Compan","Juan Lebron Chincoa"],
                key="pname"
            )
        with col2:
            top_n   = st.slider("Top N", 1, 10, 5, key="topn")
        with col3:
            circuit = st.selectbox("Filter Circuit", ["All","Men","Women"], key="ccirc")

        sub3 = st.form_submit_button("Find Best Partners", use_container_width=True)

    if sub3 and player_name:
        payload = {"player_name": player_name, "top_n": top_n}
        if circuit != "All":
            payload["circuit"] = circuit

        with st.spinner("Scoring all candidates..."):
            result = api_post("/recommend/partner", payload)

        if result:
            recs     = result["recommendations"]
            p_circ   = result["player_circuit"]
            p_pos    = result["player_position"]
            p_cl     = result["player_cluster"]

            cluster_colors = {0:"#f5c842",1:"#00e5ff",2:"#4ade80"}
            cl_color = cluster_colors.get(p_cl, "#888")

            st.markdown(f"""
            <div class="card" style="border-color:{cl_color}30">
                <div style="font-family:Syne;font-size:1.2rem;font-weight:800">
                    {player_name}
                </div>
                <div style="font-size:0.8rem;color:#6b7280;margin-top:4px">
                    {p_circ} Circuit · {p_pos} Side ·
                    <span style="color:{cl_color}">Cluster {p_cl}</span>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown(f"### Top {len(recs)} Recommended Partners")

            for i, p in enumerate(recs):
                border_color = cluster_colors.get(p["cluster"], "#888")
                score_pct    = min(round(p["score"] * 60, 0), 100)
                opp_icon     = "✓" if p["opposite_position"] else "—"
                circ_icon    = "✓" if p["same_circuit"] else "—"

                st.markdown(f"""
                <div class="partner-card" style="border-left-color:{border_color}">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start">
                        <div style="flex:1">
                            <div style="display:flex;align-items:center;gap:10px">
                                <span style="font-family:Syne;font-weight:800;color:{border_color};
                                             font-size:0.8rem;min-width:24px">#{i+1}</span>
                                <span style="font-family:Syne;font-weight:700;font-size:1rem">{p['player_name']}</span>
                            </div>
                            <div style="font-size:0.78rem;color:#6b7280;margin:4px 0 8px 34px">
                                {p['circuit']} · Rank #{p['ranking']} · {p['court_position']} side
                            </div>
                            <div class="tag-row" style="padding-left:34px">
                                <span class="badge" style="background:{border_color}20;color:{border_color}">
                                    {p['cluster_label']}
                                </span>
                                <span class="badge" style="background:{p['perf_color']}20;color:{p['perf_color']}">
                                    {p['performance']}
                                </span>
                                <span class="pill">Opp. Position {opp_icon}</span>
                                <span class="pill">Same Circuit {circ_icon}</span>
                            </div>
                        </div>
                        <div style="text-align:right;min-width:100px">
                            <div style="font-family:Syne;font-size:2rem;font-weight:800;color:{border_color}">
                                {p['victory_rate']}%
                            </div>
                            <div style="font-size:0.7rem;color:#6b7280">win rate</div>
                        </div>
                    </div>
                    <div style="margin-top:12px">
                        <div style="font-size:0.72rem;color:#6b7280;margin-bottom:4px;
                                    display:flex;justify-content:space-between">
                            <span>Compatibility Score</span>
                            <span style="color:{border_color}">{p['compatibility']}%</span>
                        </div>
                        <div style="height:5px;background:rgba(255,255,255,0.05);border-radius:3px;overflow:hidden">
                            <div style="width:{p['compatibility']}%;height:100%;
                                        background:{border_color};border-radius:3px"></div>
                        </div>
                    </div>
                    <div style="display:flex;gap:20px;margin-top:10px;font-size:0.78rem;color:#6b7280">
                        <span>Total score: <b style="color:#e2e8f0">{p['score']:.4f}</b></span>
                        <span>Pair strength: <b style="color:#e2e8f0">{p['pair_strength']:.3f}</b></span>
                        <span>Cluster bonus: <b style="color:#e2e8f0">{p['cluster_bonus']}</b></span>
                        <span>Experience: <b style="color:#e2e8f0">{p['experience']}y</b></span>
                    </div>
                </div>""", unsafe_allow_html=True)

        else:
            st.error("Partner recommendation failed. Check Flask API.")


# ──────────────────────────────────────────────────────────────
# PAGE 6 — MODEL METRICS
# ──────────────────────────────────────────────────────────────
elif page == "Model Metrics":
    st.markdown("# Model Metrics")
    st.markdown("*Full evaluation of all trained models*")
    st.markdown("---")

    metrics = api_get("/metrics")
    if not metrics:
        st.error("Cannot fetch metrics from API.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(["Clustering", "XGBoost Classifier", "Comparison"])

    with tab1:
        st.markdown("### Clustering Algorithms Evaluation")
        km = metrics["kmeans"]
        db = metrics["dbscan"]
        gm = metrics["gmm"]

        for name, m, color in [
            ("KMeans",          km, "#4ade80"),
            ("DBSCAN",          db, "#ef4444"),
            ("GaussianMixture", gm, "#00e5ff"),
        ]:
            sil = m.get("silhouette_score", 0)
            dbi = m.get("davies_bouldin",   m.get("davies_bouldin_score", 0))
            bar_sil = min(sil * 100, 100)
            bar_dbi = min(dbi * 33, 100)

            st.markdown(f"""
            <div class="card">
                <div style="font-family:Syne;font-weight:800;font-size:1rem;margin-bottom:12px;color:{color}">
                    {name}
                </div>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">
                    <div>
                        <div style="font-size:0.72rem;color:#6b7280;margin-bottom:4px">
                            Silhouette Score (higher = better)
                        </div>
                        <div style="font-family:Syne;font-size:1.6rem;font-weight:800;color:{color}">
                            {sil:.3f}
                        </div>
                        <div style="height:4px;background:rgba(255,255,255,0.05);border-radius:2px;margin-top:6px;overflow:hidden">
                            <div style="width:{bar_sil}%;height:100%;background:{color};border-radius:2px"></div>
                        </div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem;color:#6b7280;margin-bottom:4px">
                            Davies-Bouldin Index (lower = better)
                        </div>
                        <div style="font-family:Syne;font-size:1.6rem;font-weight:800;color:{color}">
                            {dbi:.3f}
                        </div>
                        <div style="height:4px;background:rgba(255,255,255,0.05);border-radius:2px;margin-top:6px;overflow:hidden">
                            <div style="width:{bar_dbi}%;height:100%;background:{color};border-radius:2px"></div>
                        </div>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

    with tab2:
        st.markdown("### XGBoost Classifier Report")
        xgb = metrics["xgboost"]
        report = xgb.get("classification_report", {})

        m1, m2, m3 = st.columns(3)
        for col, (k, v) in zip([m1, m2, m3], [
            ("Accuracy",  f"{xgb['accuracy']*100:.0f}%"),
            ("ROC AUC",   f"{xgb['roc_auc_ovr_weighted']:.3f}"),
            ("Estimators",str(xgb['n_estimators'])),
        ]):
            with col:
                st.markdown(f"""<div class="stat-card">
                    <div class="stat-lbl">{k}</div>
                    <div class="stat-val" style="color:#00e5ff">{v}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("#### Per-Class Report")
        perf_colors = {"Faible":"#4ade80","Moyenne":"#00e5ff","Eleve":"#f5c842"}

        for cls, scores in report.items():
            color = perf_colors.get(cls, "#888")
            bar_f1 = scores["f1"] * 100

            st.markdown(f"""
            <div class="card">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
                    <span class="badge" style="background:{color}20;color:{color};font-size:0.8rem">
                        {cls}
                    </span>
                    <span style="font-size:0.78rem;color:#6b7280">n={scores['support']}</span>
                </div>
                <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px">
                    <div>
                        <div style="font-size:0.72rem;color:#6b7280">Precision</div>
                        <div style="font-family:Syne;font-size:1.4rem;font-weight:800;color:{color}">
                            {scores['precision']:.2f}
                        </div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem;color:#6b7280">Recall</div>
                        <div style="font-family:Syne;font-size:1.4rem;font-weight:800;color:{color}">
                            {scores['recall']:.2f}
                        </div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem;color:#6b7280">F1 Score</div>
                        <div style="font-family:Syne;font-size:1.4rem;font-weight:800;color:{color}">
                            {scores['f1']:.2f}
                        </div>
                    </div>
                </div>
                <div style="height:4px;background:rgba(255,255,255,0.05);border-radius:2px;margin-top:10px;overflow:hidden">
                    <div style="width:{bar_f1:.0f}%;height:100%;background:{color};border-radius:2px"></div>
                </div>
            </div>""", unsafe_allow_html=True)

    with tab3:
        st.markdown("### Algorithm Comparison")
        comp = metrics["comparison"]
        st.markdown(f"""
        <div class="card" style="border-color:#4ade8040;text-align:center;padding:28px">
            <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:2px;
                        color:#4ade80;margin-bottom:8px">Winner</div>
            <div style="font-family:Syne;font-size:2.5rem;font-weight:800;color:#4ade80">
                {comp['winner']}
            </div>
            <div style="color:#6b7280;margin-top:8px;font-size:0.85rem">{comp['reason']}</div>
        </div>""", unsafe_allow_html=True)

        ranks = comp["ranking"]
        medals = ["01","02","03"]
        mcolors = ["#f5c842","#94a3b8","#cd7c2f"]
        for rank, algo, mc in zip(medals, ranks, mcolors):
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:14px;padding:14px;
                        background:#0e1118;border-radius:10px;margin-bottom:8px">
                <span style="font-family:Syne;font-size:1.5rem;font-weight:800;color:{mc}">{rank}</span>
                <span style="font-size:1rem;font-weight:600">{algo}</span>
            </div>""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# PAGE 7 — API EXPLORER
# ──────────────────────────────────────────────────────────────
elif page == "API Explorer":
    st.markdown("# API Explorer")
    st.markdown("*Flask REST API reference — all available endpoints*")
    st.markdown("---")

    endpoints = [
        ("GET",  "/health",              "Backend health check + model status"),
        ("GET",  "/players",             "List players (filter: circuit, cluster, performance)"),
        ("GET",  "/players/names",       "All player names (filter: circuit)"),
        ("GET",  "/players/{name}",      "Single player by name"),
        ("GET",  "/clusters/summary",    "Cluster statistics and top players"),
        ("GET",  "/metrics",             "All model metrics (KMeans, DBSCAN, GMM, XGBoost)"),
        ("POST", "/predict/cluster",     "Predict cluster from player attributes"),
        ("POST", "/predict/performance", "Predict performance tier via XGBoost"),
        ("POST", "/recommend/partner",   "Get top N recommended partners (GMM scoring)"),
    ]

    method_colors = {"GET": "#4ade80", "POST": "#f97316"}

    for method, path, desc in endpoints:
        color = method_colors.get(method, "#888")
        st.markdown(f"""
        <div class="api-box">
            <div style="display:flex;align-items:center;gap:12px;margin-bottom:6px">
                <span class="badge" style="background:{color}20;color:{color}">{method}</span>
                <span style="color:#e2e8f0;font-weight:600">{path}</span>
            </div>
            <span style="color:#6b7280;font-size:0.78rem">{desc}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Live Test")

    selected = st.selectbox(
        "Select endpoint to test",
        [ep[1] for ep in endpoints if ep[0] == "GET"]
    )

    if st.button("Send Request"):
        with st.spinner("Calling API..."):
            result = api_get(selected.replace("{name}", "Juan Lebron Chincoa"))

        if result:
            st.success("200 OK")
            st.json(result)
        else:
            st.error("Request failed — Flask backend not reachable.")

    st.markdown("---")
    st.markdown("""
    <div class="card">
        <div style="font-family:Syne;font-weight:700;margin-bottom:12px">Quick Start</div>
        <div style="font-family:monospace;font-size:0.82rem;line-height:2;color:#94a3b8">
            <div># Terminal 1 — Flask backend</div>
            <div style="color:#4ade80">pip install flask flask-cors joblib pandas numpy scikit-learn xgboost</div>
            <div style="color:#4ade80">python app.py</div>
            <br>
            <div># Terminal 2 — Streamlit frontend</div>
            <div style="color:#00e5ff">pip install streamlit requests</div>
            <div style="color:#00e5ff">streamlit run streamlit_app.py</div>
        </div>
    </div>""", unsafe_allow_html=True)
