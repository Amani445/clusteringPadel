# app.py — Flask Backend API for Padel Intelligence Platform
# Run with: python app.py  (port 5000)

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)
CORS(app)

# ─── Load models ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_model(name):
    path = os.path.join(BASE_DIR, name)
    if os.path.exists(path):
        return joblib.load(path)
    return None

kmeans        = load_model("Players_segmentation.pkl")
xgb_model     = load_model("performance_classifier_xgboost.pkl")
scaler        = load_model("scaler.pkl")
le            = load_model("label_encoder.pkl")
gmm           = load_model("gmm_model.pkl")
pca_model     = load_model("pca_model.pkl")

# ─── Mock dataset (replace with real CSV load) ────────────────
DF = pd.DataFrame({
    "player_name": [
        "Francisco Navarro Compan","Juan Lebron Chincoa","Alejandro Galan Romo",
        "Pablo Lima","Carlos Daniel Gutierrez","Maximiliano Sanchez",
        "Fernando Belasteguin","Franco Stupaczuk","Agustin Tapia",
        "Matias Diaz Sangiorgio","Javier Ruiz Gonzalez","Uri Botello Cohen",
        "Juan Mieres Petruf","Federico Chingotto","Juan Tello",
        "Marta Marrero Marrero","Marta Ortega Gallego","Alejandra Salazar Bengoechea",
        "Ariana Sanchez Fallada","Paula Josemaria Martin",
        "Maria Jose Sanchez Alayeto","Gemma Triay Pons","Lucia Sainz Pelegri",
        "Delfina Brea Senesi","Beatriz Gonzalez Fernandez","Carolina Navarro Bjork",
    ],
    "ranking": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,2,3,4,5,6,7,8,11,12,14],
    "points":  [12010,11330,11100,10860,9020,8400,7900,7200,6800,6400,
                6000,5500,5200,4240,4100,8620,7880,7200,6200,5800,
                5400,5100,4800,3800,3500,2800],
    "cluster": [1,1,1,0,0,1,0,1,2,0,1,0,0,2,1,1,0,0,2,0,0,1,0,2,2,0],
    "performance": ["Eleve","Eleve","Eleve","Moyenne","Moyenne","Eleve",
                    "Moyenne","Eleve","Faible","Moyenne","Eleve","Moyenne",
                    "Moyenne","Faible","Eleve","Eleve","Moyenne","Moyenne",
                    "Faible","Moyenne","Moyenne","Eleve","Moyenne","Faible","Faible","Moyenne"],
    "victory_rate": [0.91,0.88,0.86,0.82,0.80,0.87,0.83,0.85,0.68,0.79,
                     0.84,0.76,0.77,0.66,0.82,0.92,0.79,0.81,0.71,0.75,
                     0.78,0.83,0.80,0.64,0.62,0.73],
    "court_position": ["Left","Left","Left","Right","Right","Left","Right","Right","Right","Left",
                       "Left","Right","Right","Right","Left","Right","Right","Right","Left","Right",
                       "Right","Left","Right","Left","Right","Right"],
    "circuit1": ["Men","Men","Men","Men","Men","Men","Men","Men","Men","Men",
                 "Men","Men","Men","Men","Men","Women","Women","Women","Women","Women",
                 "Women","Women","Women","Women","Women","Women"],
    "age": [37,31,30,40,42,40,47,30,27,48,39,38,46,29,31,
            43,29,41,29,30,42,34,42,27,25,50],
    "experience": [13,13,12,13,13,13,13,13,10,13,13,13,13,10,13,
                   13,13,13,13,12,13,13,13,11,10,13],
    "consecuitive_vectories": [12,18,15,10,8,14,6,11,7,9,13,8,7,10,16,
                                14,9,12,7,8,9,11,10,5,4,6],
    "won_match": [88,89,87,85,82,84,79,83,65,76,81,74,73,65,80,
                  94,79,83,72,76,79,82,80,62,58,71],
    "played_match": [96,101,101,103,102,96,95,97,95,96,96,97,94,98,97,
                     102,100,102,101,101,101,98,100,96,93,97],
    "height": [1.81,1.84,1.86,1.80,1.77,1.83,1.80,1.80,1.79,1.68,
               1.83,1.72,1.80,1.70,1.85,1.73,1.70,1.68,1.65,1.60,
               1.73,1.73,1.73,1.70,1.74,1.65],
    "prob_0": [0.1,0.1,0.05,0.7,0.7,0.1,0.7,0.15,0.1,0.65,
               0.1,0.65,0.6,0.1,0.1,0.15,0.65,0.65,0.1,0.65,
               0.65,0.15,0.65,0.1,0.1,0.65],
    "prob_1": [0.8,0.8,0.85,0.2,0.2,0.8,0.2,0.75,0.2,0.25,
               0.8,0.25,0.3,0.2,0.8,0.75,0.25,0.25,0.2,0.25,
               0.25,0.75,0.25,0.2,0.2,0.25],
    "prob_2": [0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.7,0.1,
               0.1,0.1,0.1,0.7,0.1,0.1,0.1,0.1,0.7,0.1,
               0.1,0.1,0.1,0.7,0.7,0.1],
    "performance_enc": [2,2,2,1,1,2,1,2,0,1,2,1,1,0,2,
                        2,1,1,0,1,1,2,1,0,0,1],
})

# ─── Helper functions ─────────────────────────────────────────
def pair_strength(p1, p2):
    return (
        0.5 * (p1["victory_rate"] + p2["victory_rate"]) +
        0.2 * (p1["consecuitive_vectories"] + p2["consecuitive_vectories"]) +
        0.2 * (1 - abs(p1["ranking"] - p2["ranking"]) / 50) +
        0.1 * (p1["experience"] + p2["experience"]) / 20
    )

def compatibility(p1, p2):
    score = 0
    if p1["court_position"] != p2["court_position"]:
        score += 1
    if abs(p1["ranking"] - p2["ranking"]) < 10:
        score += 1
    if abs(p1["experience"] - p2["experience"]) < 5:
        score += 1
    return score / 3

def cluster_bonus(c1, c2):
    if c1 == 2 and c2 == 1:
        return 1.0
    elif c1 == 1 and c2 == 0:
        return 1.0
    elif c1 == c2:
        return 0.6
    return 0.3

def partner_score(p1, p2):
    return (
        0.4 * pair_strength(p1, p2) +
        0.3 * compatibility(p1, p2) +
        0.2 * p2["victory_rate"] +
        0.1 * cluster_bonus(p1["cluster"], p2["cluster"])
    )

def predict_cluster_heuristic(ranking, win_rate, experience):
    score = (1 - ranking / 50) * 0.4 + win_rate * 0.4 + (experience / 13) * 0.2
    if score > 0.70:
        return 0
    elif score > 0.50:
        return 1
    return 2

def predict_performance_heuristic(cluster, win_rate, ranking):
    if cluster == 1 or (win_rate > 0.82 and ranking <= 10):
        return "Eleve"
    elif cluster == 0 or win_rate > 0.68:
        return "Moyenne"
    return "Faible"


# ══════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════

# ─── Health check ─────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "models": {
            "kmeans":    kmeans    is not None,
            "xgboost":   xgb_model is not None,
            "gmm":       gmm       is not None,
        }
    })


# ─── GET all players ──────────────────────────────────────────
@app.route("/players", methods=["GET"])
def get_players():
    circuit  = request.args.get("circuit",  None)
    cluster  = request.args.get("cluster",  None)
    perf     = request.args.get("performance", None)

    df = DF.copy()

    if circuit:
        df = df[df["circuit1"].str.lower() == circuit.lower()]
    if cluster is not None:
        df = df[df["cluster"] == int(cluster)]
    if perf:
        df = df[df["performance"].str.lower() == perf.lower()]

    return jsonify({
        "count":   len(df),
        "players": df.to_dict(orient="records")
    })


# ─── GET single player ────────────────────────────────────────
@app.route("/players/<name>", methods=["GET"])
def get_player(name):
    match = DF[DF["player_name"].str.lower() == name.lower()]
    if match.empty:
        return jsonify({"error": "Player not found"}), 404
    return jsonify(match.iloc[0].to_dict())


# ─── POST predict cluster ─────────────────────────────────────
@app.route("/predict/cluster", methods=["POST"])
def predict_cluster():
    data = request.get_json()
    required = ["height","age","experience","ranking","victory_rate","court_position"]
    missing  = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    ranking    = int(data["ranking"])
    win_rate   = float(data["victory_rate"])
    experience = int(data["experience"])

    if kmeans and scaler:
        try:
            row = pd.DataFrame([{
                "height":     float(data["height"]),
                "age":        int(data["age"]),
                "experience": experience,
            }])
            scaled = scaler.transform(row)
            cluster_id = int(kmeans.predict(scaled)[0])
        except Exception:
            cluster_id = predict_cluster_heuristic(ranking, win_rate, experience)
    else:
        cluster_id = predict_cluster_heuristic(ranking, win_rate, experience)

    labels = {
        0: {"name": "Elite Performer",          "color": "#f5c842", "description": "Top ranking, very high win rate (85%)"},
        1: {"name": "Experienced Professional",  "color": "#00e5ff", "description": "Experienced, consistent (~75%)"},
        2: {"name": "Young Talent",              "color": "#4ade80", "description": "Developing, high potential (~64%)"},
    }

    score = (1 - ranking/50)*0.4 + win_rate*0.4 + (experience/13)*0.2
    probs = {
        "cluster_0": round(score * 0.8 if cluster_id == 0 else (1-score)*0.35, 3),
        "cluster_1": round(score * 0.7 if cluster_id == 1 else (1-score)*0.45, 3),
        "cluster_2": round(score * 0.6 if cluster_id == 2 else (1-score)*0.25, 3),
    }

    return jsonify({
        "cluster_id":   cluster_id,
        "cluster_label": labels[cluster_id]["name"],
        "color":         labels[cluster_id]["color"],
        "description":   labels[cluster_id]["description"],
        "probabilities": probs,
        "input":         data
    })


# ─── POST predict performance ─────────────────────────────────
@app.route("/predict/performance", methods=["POST"])
def predict_performance():
    data = request.get_json()
    required = ["height","age","experience","ranking","points",
                "court_position","residence","played_match",
                "won_match","victory_rate","consecuitive_vectories","circuit1"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    cluster_id = predict_cluster_heuristic(
        int(data["ranking"]),
        float(data["victory_rate"]),
        int(data["experience"])
    )

    if xgb_model and le:
        try:
            row = pd.DataFrame([{k: data[k] for k in required}])
            encoded = xgb_model.predict(row)[0]
            perf_label = le.inverse_transform([encoded])[0]
            proba = xgb_model.predict_proba(row)[0].tolist()
        except Exception:
            perf_label = predict_performance_heuristic(
                cluster_id, float(data["victory_rate"]), int(data["ranking"])
            )
            proba = []
    else:
        perf_label = predict_performance_heuristic(
            cluster_id, float(data["victory_rate"]), int(data["ranking"])
        )
        proba = []

    colors = {"Eleve": "#f5c842", "Moyenne": "#00e5ff", "Faible": "#4ade80"}

    recommendations = {
        "Eleve": [
            "Compete at the highest WPT circuit levels",
            "Focus on maintaining physical condition",
            "Seek sponsorship and brand partnerships",
        ],
        "Moyenne": [
            "Target top-20 ranking within 2 seasons",
            "Optimize technical weaknesses on serve",
            "Increase match volume on clay courts",
        ],
        "Faible": [
            "Prioritize structured coaching program",
            "Build consistency before competing at higher levels",
            "Partner with an Experienced cluster player",
        ],
    }

    return jsonify({
        "performance":       perf_label,
        "color":             colors.get(perf_label, "#888"),
        "cluster_id":        cluster_id,
        "probabilities":     proba,
        "recommendations":   recommendations.get(perf_label, []),
    })


# ─── POST partner recommendation ─────────────────────────────
@app.route("/recommend/partner", methods=["POST"])
def recommend_partner():
    data     = request.get_json()
    name     = data.get("player_name", "")
    top_n    = int(data.get("top_n", 5))
    circuit  = data.get("circuit", None)

    match = DF[DF["player_name"].str.lower() == name.lower()]
    if match.empty:
        return jsonify({"error": f"Player '{name}' not found"}), 404

    player     = match.iloc[0]
    candidates = DF[DF["player_name"] != player["player_name"]].copy()

    if circuit:
        candidates = candidates[candidates["circuit1"].str.lower() == circuit.lower()]

    if candidates.empty:
        return jsonify({"error": "No candidates found"}), 404

    candidates["score"] = candidates.apply(
        lambda x: partner_score(player, x), axis=1
    )

    top = candidates.sort_values("score", ascending=False).head(top_n)

    result = []
    for _, row in top.iterrows():
        comp    = compatibility(player, row)
        cluster_labels = {0:"Elite",1:"Experienced",2:"Young Talent"}
        perf_colors    = {"Eleve":"#f5c842","Moyenne":"#00e5ff","Faible":"#4ade80"}

        result.append({
            "player_name":     row["player_name"],
            "score":           round(float(row["score"]), 4),
            "compatibility":   round(comp * 100, 1),
            "cluster":         int(row["cluster"]),
            "cluster_label":   cluster_labels.get(int(row["cluster"]), "Unknown"),
            "performance":     row["performance"],
            "perf_color":      perf_colors.get(row["performance"], "#888"),
            "victory_rate":    round(float(row["victory_rate"]) * 100, 1),
            "court_position":  row["court_position"],
            "circuit":         row["circuit1"],
            "ranking":         int(row["ranking"]),
            "experience":      int(row["experience"]),
            "pair_strength":   round(pair_strength(player, row), 4),
            "cluster_bonus":   cluster_bonus(int(player["cluster"]), int(row["cluster"])),
            "same_circuit":    row["circuit1"] == player["circuit1"],
            "opposite_position": row["court_position"] != player["court_position"],
        })

    return jsonify({
        "player":       player["player_name"],
        "player_cluster": int(player["cluster"]),
        "player_circuit": player["circuit1"],
        "player_position": player["court_position"],
        "recommendations": result
    })


# ─── GET cluster summary ──────────────────────────────────────
@app.route("/clusters/summary", methods=["GET"])
def cluster_summary():
    summary = []
    for cid in [0, 1, 2]:
        grp = DF[DF["cluster"] == cid]
        labels = {0:"Elite Performer",1:"Experienced Professional",2:"Young Talent"}
        colors = {0:"#f5c842",1:"#00e5ff",2:"#4ade80"}

        summary.append({
            "cluster_id":     cid,
            "label":          labels[cid],
            "color":          colors[cid],
            "count":          len(grp),
            "avg_ranking":    round(float(grp["ranking"].mean()), 1),
            "avg_win_rate":   round(float(grp["victory_rate"].mean()) * 100, 1),
            "avg_experience": round(float(grp["experience"].mean()), 1),
            "avg_age":        round(float(grp["age"].mean()), 1),
            "top_players":    grp.nsmallest(3, "ranking")["player_name"].tolist(),
        })

    return jsonify({"clusters": summary})


# ─── GET model metrics ────────────────────────────────────────
@app.route("/metrics", methods=["GET"])
def model_metrics():
    return jsonify({
        "kmeans": {
            "algorithm":       "KMeans",
            "n_clusters":      3,
            "silhouette_score": 0.386,
            "davies_bouldin":   0.952,
            "best_k":          3,
        },
        "dbscan": {
            "algorithm":       "DBSCAN",
            "silhouette_score": 0.114,
            "davies_bouldin":   1.429,
        },
        "gmm": {
            "algorithm":       "GaussianMixture",
            "n_components":    3,
            "silhouette_score": 0.356,
            "davies_bouldin":   1.054,
        },
        "xgboost": {
            "algorithm":  "XGBClassifier",
            "accuracy":   0.80,
            "roc_auc_ovr_weighted": 0.896,
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "classification_report": {
                "Faible":  {"precision": 1.00, "recall": 0.50, "f1": 0.67, "support": 4},
                "Moyenne": {"precision": 0.89, "recall": 0.80, "f1": 0.84, "support": 10},
                "Eleve":   {"precision": 0.67, "recall": 1.00, "f1": 0.80, "support": 6},
            },
        },
        "comparison": {
            "winner":  "KMeans",
            "ranking": ["KMeans","GMM","DBSCAN"],
            "reason":  "Best Silhouette Score (0.386) and Davies-Bouldin (0.952)"
        }
    })


# ─── GET player list (names only) ────────────────────────────
@app.route("/players/names", methods=["GET"])
def player_names():
    circuit = request.args.get("circuit", None)
    df = DF.copy()
    if circuit:
        df = df[df["circuit1"].str.lower() == circuit.lower()]
    return jsonify({"names": sorted(df["player_name"].tolist())})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
