"""
Synthetic Data Lab — Streamlit app
Generative AI for Synthetic Data Generation (Data Analytics Week-5 project)

Run locally:
    pip install -r requirements.txt
    streamlit run synthetic_data_app.py

Deploy for free:
    1. Push this file + requirements.txt to a public GitHub repo
    2. Go to https://share.streamlit.io , sign in with GitHub
    3. Click "New app", pick the repo/branch, set main file to synthetic_data_app.py
    4. Click Deploy — you get a shareable https://<yourapp>.streamlit.app link
"""

import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Synthetic Data Lab", page_icon="🧪", layout="wide")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .stApp { background-color: #0F1420; color: #EDEFF4; }
    h1, h2, h3 { font-family: 'Trebuchet MS', sans-serif; }
    .stMetric { background-color: #171E2E; padding: 10px; border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧪 Synthetic Data Lab")
st.caption("Generative AI for Synthetic Data Generation — upload real data, generate a synthetic twin, compare distributions.")


# ---------- Helpers ----------
def make_sample_dataset(n=150, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(22, 62, n)
    income = (25000 + rng.random(n) * 70000 + (rng.random(n) ** 2) * 30000).round(0)
    credit_score = np.clip(500 + (age * 0.3 + income / 2000 + rng.normal(0, 20, n)) * 4, 300, 900).round(0)
    city = rng.choice(["Chennai", "Bengaluru", "Hyderabad", "Mumbai", "Delhi"], n)
    churn = rng.choice(["yes", "no"], n, p=[0.25, 0.75])
    return pd.DataFrame(
        {"age": age, "income": income.astype(int), "city": city, "credit_score": credit_score.astype(int), "churn": churn}
    )


def detect_types(df):
    return {c: ("numeric" if pd.api.types.is_numeric_dtype(df[c]) else "categorical") for c in df.columns}


def generate_synthetic(df, col_types, n_rows, noise_level, seed=None):
    rng = np.random.default_rng(seed)
    out = {}
    for col, ctype in col_types.items():
        if ctype == "numeric":
            values = df[col].dropna().values
            std = values.std()
            base = rng.choice(values, size=n_rows, replace=True)
            synth = base + rng.normal(0, std * noise_level, size=n_rows)
            synth = np.clip(synth, values.min(), values.max())
            if np.all(values == values.astype(int)):
                synth = synth.round().astype(int)
            else:
                synth = synth.round(2)
            out[col] = synth
        else:
            freq = df[col].value_counts(normalize=True)
            out[col] = rng.choice(freq.index, size=n_rows, p=freq.values)
    return pd.DataFrame(out)


def similarity_score(real, synth, col_types):
    scores = []
    for col, ctype in col_types.items():
        if ctype == "numeric":
            r_mean, r_std = real[col].mean(), real[col].std()
            s_mean, s_std = synth[col].mean(), synth[col].std()
            mean_diff = abs(r_mean - s_mean) / (abs(r_mean) + 1e-6)
            std_diff = abs(r_std - s_std) / (abs(r_std) + 1e-6)
            scores.append(max(0, 1 - (mean_diff + std_diff) / 2))
        else:
            r_freq = real[col].value_counts(normalize=True)
            s_freq = synth[col].value_counts(normalize=True)
            keys = set(r_freq.index) | set(s_freq.index)
            tv = sum(abs(r_freq.get(k, 0) - s_freq.get(k, 0)) for k in keys)
            scores.append(max(0, 1 - tv / 2))
    return float(np.mean(scores)) if scores else 0.0


# ---------- Sidebar: load data ----------
st.sidebar.header("1. Load data")
uploaded = st.sidebar.file_uploader("Upload a CSV", type=["csv"])
use_sample = st.sidebar.button("Load sample dataset")

if "df" not in st.session_state:
    st.session_state.df = None

if uploaded is not None:
    st.session_state.df = pd.read_csv(uploaded)
elif use_sample:
    st.session_state.df = make_sample_dataset()

df = st.session_state.df

if df is None:
    st.info("Upload a CSV or click **Load sample dataset** in the sidebar to get started.")
    st.stop()

col_types = detect_types(df)

# ---------- Preview ----------
st.subheader("Real data preview")
st.dataframe(df.head(10), use_container_width=True)

stat_cols = st.columns(min(4, len(df.columns)))
for i, col in enumerate(df.columns):
    with stat_cols[i % len(stat_cols)]:
        if col_types[col] == "numeric":
            st.metric(col, f"{df[col].mean():.1f}", f"sd {df[col].std():.1f}")
        else:
            st.metric(col, f"{df[col].nunique()} cats", "categorical")

# ---------- Controls ----------
st.sidebar.header("2. Generate synthetic data")
n_rows = st.sidebar.slider("Rows to generate", 10, 5000, 200, step=10)
noise = st.sidebar.slider("Variation (noise level)", 0.0, 1.0, 0.3, step=0.05)
seed = st.sidebar.number_input("Random seed", value=42, step=1)
generate = st.sidebar.button("Generate synthetic data", type="primary")

if generate:
    st.session_state.synth = generate_synthetic(df, col_types, n_rows, noise, seed=int(seed))

if "synth" in st.session_state:
    synth = st.session_state.synth

    st.subheader("Synthetic data preview")
    st.dataframe(synth.head(10), use_container_width=True)

    score = similarity_score(df, synth, col_types)
    st.metric("Similarity score", f"{score*100:.0f}%", help="How closely synthetic column distributions match real data")

    st.subheader("Real vs synthetic — column comparison")
    col_choice = st.selectbox("Choose a column", df.columns)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor("#0F1420")
    ax.set_facecolor("#0F1420")
    if col_types[col_choice] == "numeric":
        bins = np.histogram_bin_edges(pd.concat([df[col_choice], synth[col_choice]]), bins=15)
        ax.hist(df[col_choice], bins=bins, alpha=0.85, label="Real", color="#34D8B8")
        ax.hist(synth[col_choice], bins=bins, alpha=0.45, label="Synthetic", color="#FFB454")
    else:
        real_counts = df[col_choice].value_counts()
        synth_counts = synth[col_choice].value_counts()
        idx = sorted(set(real_counts.index) | set(synth_counts.index))
        x = np.arange(len(idx))
        width = 0.35
        ax.bar(x - width / 2, [real_counts.get(i, 0) for i in idx], width, label="Real", color="#34D8B8")
        ax.bar(x + width / 2, [synth_counts.get(i, 0) for i in idx], width, label="Synthetic", color="#FFB454")
        ax.set_xticks(x)
        ax.set_xticklabels(idx, rotation=20, color="#EDEFF4")

    ax.tick_params(colors="#9AA4BE")
    for spine in ax.spines.values():
        spine.set_color("#2A3450")
    ax.legend(facecolor="#171E2E", labelcolor="#EDEFF4")
    st.pyplot(fig)

    st.subheader("Download")
    csv_buf = io.StringIO()
    synth.to_csv(csv_buf, index=False)
    st.download_button("Download synthetic CSV", csv_buf.getvalue(), file_name="synthetic_data.csv", mime="text/csv")

    with st.expander("Want a true GAN-based generator instead of statistical bootstrapping?"):
        st.markdown(
            """
            This app uses bootstrap sampling + gaussian noise, which is fast, dependency-light,
            and easy to deploy for a class project. For an actual neural-network GAN:

            - Install the `sdv` library (`pip install sdv`) which wraps CTGAN for tabular data
            - Replace `generate_synthetic()` with a `CTGANSynthesizer` fit on `df`
            - Training takes longer and needs more rows, but produces a real generator network,
              matching the "Generative AI" framing more literally in your report
            """
        )
