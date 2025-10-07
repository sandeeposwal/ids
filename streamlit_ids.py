# streamlit_ids.py
import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Intrusion Detection Demo", layout="wide")

# 1. Load Artefacts
@st.cache_resource
def load_artifacts():
	model_path = "artefacts/ids_model.pkl"
	metrics_path = "artefacts/ids_metrics.pkl"

	if not (os.path.exists(model_path) and os.path.exists(metrics_path)):
		raise FileNotFoundError("Model/metrics not Found.")
	with open(model_path, "rb") as f:
		model = pickle.load(f)
	with open(metrics_path, "rb") as f:
		M = pickle.load(f)
	return model, M

st.title("🔐 Intrusion Detection (NSL-KDD subset)")

try:
	model, M = load_artifacts()
except Exception as e:
	st.error(str(e))
	st.stop()

FEATURES = M["features"]

# KPIs
k1, k2, k3 = st.columns(3)
k1.metric("Accuracy", f"{M['accuracy']:.2%}")
k2.metric("Precision", f"{M['precision']:.2%}")
k3.metric("Recall", f"{M['recall']:.2%}")

# Feature Importance - Bar Graph
st.subheader("Feature Importance Graph:")
names ,vals = zip(*M["feat_importance"])

imp_df = (pd.DataFrame({"feature": list(names), "importance": list(vals)}).sort_values("importance", ascending=False))
st.bar_chart(imp_df, x="feature", y="importance")

# ---------- Single prediction ----------
st.subheader("Single Connection Prediction")
defaults = M.get("defaults", {k: 0 for k in FEATURES})

cols1 = st.columns(3)
duration      = cols1[0].slider("duration", 0, 1000, int(defaults.get("duration", 5)))
src_bytes     = cols1[1].slider("src_bytes", 0, 50000, int(defaults.get("src_bytes", 100)))
dst_bytes     = cols1[2].slider("dst_bytes", 0, 50000, int(defaults.get("dst_bytes", 50)))

cols2 = st.columns(3)
count         = cols2[0].slider("count", 0, 100, int(defaults.get("count", 5)))
srv_count     = cols2[1].slider("srv_count", 0, 100, int(defaults.get("srv_count", 5)))
same_srv_rate = cols2[2].slider("same_srv_rate", 0.0, 1.0, float(defaults.get("same_srv_rate", 0.5)))

diff_srv_rate = st.slider("diff_srv_rate", 0.0, 1.0, float(defaults.get("diff_srv_rate", 0.5)))

x = np.array([[duration, src_bytes, dst_bytes, count, srv_count, same_srv_rate, diff_srv_rate]], dtype=float)
prob = float(model.predict_proba(x)[0, 1])
pred = "🚨 Attack" if prob >= 0.5 else "✅ Normal"

m1, m2 = st.columns([1, 2])
m1.metric("Risk Score", f"{prob:.1%}")
m1.metric("Prediction", pred)
m2.progress(min(max(prob, 0.0), 1.0))