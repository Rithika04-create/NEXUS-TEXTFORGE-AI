import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from models import NexusTextForge

# ============================================================
# NEXUS TEXTFORGE AI | MAIN APPLICATION
# ============================================================

st.set_page_config(
    page_title="NEXUS TEXTFORGE AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "nexus_textforge_final.pth"

# ============================================================
# PREMIUM DESIGN SYSTEM
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
    radial-gradient(ellipse at 10% 0%, #21134b 0%, transparent 35%),
    radial-gradient(ellipse at 90% 15%, #063c50 0%, transparent 30%),
    #080b18;
    color: #f4f5ff;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #171b38, #11152c);
    border-right: 1px solid #55458b;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #f1edff !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #a78bfa !important;
    font-weight: 800 !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #ffffff !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    color: #67e8f9 !important;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #b9c8e8 !important;
}

/* Sidebar helper text */
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #FFD6A5 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}

/* Model connected success box */
section[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: linear-gradient(110deg, #49301e, #61391f) !important;
    border: 1px solid #FFAD60 !important;
    border-radius: 12px !important;
}

section[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color: #FFE3BF !important;
    font-weight: 700 !important;
}

/* Success icon */
section[data-testid="stSidebar"] [data-testid="stAlert"] svg {
    color: #FFC078 !important;
}

.hero {
    padding: 32px;
    border-radius: 24px;
    background: linear-gradient(120deg,
        rgba(107,70,193,.30),
        rgba(0,210,220,.12),
        rgba(20,20,50,.65));
    border: 1px solid rgba(140,120,255,.35);
    box-shadow: 0 15px 45px rgba(0,0,0,.25);
    margin-bottom: 25px;
}

.hero h1 {
    font-size: clamp(30px, 5vw, 48px);
    font-weight: 900;
    letter-spacing: -2px;
    background: linear-gradient(90deg,#fff,#a78bfa,#22d3ee);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p { color: #b9c4df; font-size: 15px; }

.metric-card {
    padding: 20px;
    border-radius: 17px;
    background: rgba(24,29,55,.82);
    border: 1px solid #39365f;
    min-height: 112px;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: #67e8f9;
}

.metric-label {
    color: #aeb9d4;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.section-title {
    font-size: 22px;
    font-weight: 800;
    color: #d8c8ff;
    margin-top: 25px;
}

.result-card {
    background: linear-gradient(120deg,#201943,#122d40);
    border: 1px solid #6754a3;
    padding: 13px 18px;
    border-radius: 13px;
    margin: 8px 0;
    color: white;
    font-size: 17px;
    font-weight: 600;
}

.stButton > button {
    background: linear-gradient(100deg,#7845db,#087f9c);
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    border: 1px solid #67e8f9;
    color: white;
    box-shadow: 0 0 18px #5540a5;
}

[data-testid="stMetric"] {
    background: rgba(25,30,56,.7);
    padding: 14px;
    border-radius: 12px;
    border: 1px solid #38365f;
}

.stTabs [data-baseweb="tab"] {
    color: #c4b5fd;
    font-weight: 700;
}

/* Make white box text black */
section[data-testid="stSidebar"] [data-testid="stAlert"] p,
section[data-testid="stSidebar"] [data-testid="stAlert"] div,
section[data-testid="stSidebar"] [data-testid="stAlert"] span {
    color: #000000 !important;
}

footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD ACTUAL TRAINED MODEL
# ============================================================

@st.cache_resource
def load_engine():
    return NexusTextForge(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        "Trained model not found! Place "
        "nexus_textforge_final.pth beside app.py."
    )
    st.stop()

try:
    engine = load_engine()
except Exception as e:
    st.exception(e)
    st.stop()

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 🧠 NEXUS")
    st.markdown("### TEXTFORGE AI")
    st.caption("CHARACTER LANGUAGE MODEL LAB")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Overview",
            "✨ Generation Studio",
            "📊 Model Analytics",
            "🧬 Character Intelligence",
            "🔍 Attention Demo",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.markdown("### ⚙️ GENERATION SETTINGS")

    temperature = st.slider(
        "Creativity / Temperature",
        0.1, 2.0, 0.8, 0.1
    )

    top_k = st.slider(
        "Top-K Sampling",
        1, engine.vocab_size, 5
    )

    st.caption("Lower temperature = more predictable output.")

    st.divider()

    st.success("● Trained model connected")
    st.caption(f"Device: {engine.device}")


# ============================================================
# HERO
# ============================================================

st.markdown("""
<div class="hero">
    <h1>NEXUS TEXTFORGE AI</h1>
    <p>Where Characters Become Intelligence.</p>
    <p>
        An interactive character-level language generation
        laboratory powered by PyTorch.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# METRICS
# ============================================================

def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


m1, m2, m3, m4 = st.columns(4)

with m1:
    metric_card("VOCABULARY", engine.vocab_size)

with m2:
    metric_card("MODEL PARAMETERS", engine.vocab_size ** 2)

with m3:
    metric_card("TRAINING STEPS", len(engine.training_steps)
                and engine.training_steps[-1])

with m4:
    metric_card("MODEL STATUS", "ONLINE")


# ============================================================
# OVERVIEW
# ============================================================

if page == "🏠 Overview":

    st.markdown('<div class="section-title">⚡ Welcome to the AI Lab</div>',
                unsafe_allow_html=True)

    st.write(
        "Explore a character-level language model trained "
        "to learn patterns and generate new name-like sequences."
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### ✨ What can you do?")
        st.write("""
        - Generate original name-like text
        - Control creativity with temperature
        - Experiment with Top-K sampling
        - Analyze model learning
        - Explore character transitions
        """)

    with c2:
        st.markdown("### 🧠 Model information")
        st.write("""
        - Architecture: Bigram Language Model
        - Framework: PyTorch
        - Tokenization: Character-level
        - Dataset: Names collection
        - Learning: Next-character prediction
        """)

    st.info("Choose Generation Studio from the sidebar to begin!")


# ============================================================
# GENERATION STUDIO
# ============================================================

elif page == "✨ Generation Studio":

    st.markdown('<div class="section-title">✨ AI Generation Studio</div>',
                unsafe_allow_html=True)

    st.write(
        "Create name-like sequences using your own trained language model."
    )

    starter = st.text_input(
        "Starting character or sequence",
        placeholder="Example: A"
    )

    count = st.slider(
        "Number of generations",
        1, 30, 10
    )

    max_length = st.slider(
        "Maximum generated characters",
        5, 30, 20
    )

    if st.button("🚀 GENERATE WITH NEXUS AI", use_container_width=True):

        try:
            results = [
                engine.generate(
                    starter=starter,
                    temperature=temperature,
                    top_k=top_k,
                    max_length=max_length
                )
                for _ in range(count)
            ]

            st.session_state["generated_results"] = results

            st.success(f"Successfully generated {len(results)} samples!")

        except Exception as e:
            st.error(str(e))

    if "generated_results" in st.session_state:

        st.markdown("### 🌟 Generated Results")

        results = st.session_state["generated_results"]

        for i, name in enumerate(results, 1):
            st.markdown(
                f'<div class="result-card">{i:02d} &nbsp; ✦ &nbsp; {name}</div>',
                unsafe_allow_html=True
            )

        csv_data = "Generated Names\n" + "\n".join(results)

        st.download_button(
            "⬇️ Download Generated Samples",
            csv_data,
            "nexus_generated_names.csv",
            "text/csv",
            use_container_width=True
        )


# ============================================================
# MODEL ANALYTICS
# ============================================================

elif page == "📊 Model Analytics":

    st.markdown('<div class="section-title">📊 Learning Analytics</div>',
                unsafe_allow_html=True)

    train = engine.train_losses
    val = engine.val_losses
    steps = engine.training_steps

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(steps, train, marker="o", label="Training Loss")
    ax.plot(steps, val, marker="s", label="Validation Loss")

    ax.set_title("Training vs Validation Loss")
    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Cross Entropy Loss")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.patch.set_facecolor("#15182d")
    ax.set_facecolor("#15182d")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")

    st.pyplot(fig)
    plt.close(fig)

    a, b = st.columns(2)

    with a:
        metric_card("FINAL TRAIN LOSS", f"{train[-1]:.4f}")

    with b:
        metric_card("FINAL VALIDATION LOSS", f"{val[-1]:.4f}")

    st.markdown("### 📋 Training History")

    st.caption("Recorded training and validation metrics")

    for i in range(len(steps)):
        st.markdown(
            f"""
            <div class="metric-card" style="margin-bottom:10px;">
                <b style="color:#67e8f9;">Training Step: {steps[i]}</b>
                <p>Training Loss: {train[i]:.4f}</p>
                <p>Validation Loss: {val[i]:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# CHARACTER INTELLIGENCE
# ============================================================

elif page == "🧬 Character Intelligence":

    st.markdown(
        '<div class="section-title">🧬 Character Transition Intelligence</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the learned probability of one character "
        "following another."
    )

    matrix = engine.get_transition_matrix()

    fig, ax = plt.subplots(figsize=(11, 8))

    image = ax.imshow(matrix, cmap="magma", aspect="auto")

    labels = engine.vocab + ["<START>"]

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Next Character")
    ax.set_ylabel("Current Character")
    ax.set_title("Learned Character Transition Matrix")

    fig.colorbar(image, ax=ax, label="Probability")
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    selected = st.selectbox(
        "Explore a character",
        engine.vocab
    )

    row = matrix[engine.stoi[selected]]

    top_indices = np.argsort(row[:len(engine.vocab)])[::-1][:5]

    st.markdown(f"### Top predictions after '{selected}'")

    for idx in top_indices:
        st.write(
            f"**{engine.itos[int(idx)]}** — "
            f"{row[idx] * 100:.2f}%"
        )


# ============================================================
# ATTENTION DEMO
# ============================================================

elif page == "🔍 Attention Demo":

    st.markdown(
        '<div class="section-title">🔍 Self-Attention Concept Lab</div>',
        unsafe_allow_html=True
    )

    st.info(
        "This is an educational causal self-attention demonstration. "
        "It is separate from the trained Bigram model."
    )

    sequence = st.text_input(
        "Enter a demonstration sequence",
        value="HELLO"
    )

    if not sequence:
        st.warning("Enter a sequence to visualize.")
    elif len(sequence) > 20:
        st.warning("Please use a sequence of at most 20 characters.")
    else:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(42)

        T = len(sequence)
        dim = 16

        ids = torch.arange(T).unsqueeze(0)
        embedding = nn.Embedding(20, dim)

        x = embedding(ids)

        q_layer = nn.Linear(dim, dim, bias=False)
        k_layer = nn.Linear(dim, dim, bias=False)
        v_layer = nn.Linear(dim, dim, bias=False)

        Q = q_layer(x)
        K = k_layer(x)
        V = v_layer(x)

        scores = Q @ K.transpose(-2, -1) / (dim ** 0.5)

        mask = torch.tril(torch.ones(T, T))
        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)

        output = weights @ V

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.imshow(weights[0].detach().numpy(), cmap="viridis",
                  vmin=0, vmax=1)

        ax.set_xticks(range(T))
        ax.set_yticks(range(T))
        ax.set_xticklabels(list(sequence))
        ax.set_yticklabels(list(sequence))
        ax.set_xlabel("Previous Characters")
        ax.set_ylabel("Current Characters")
        ax.set_title("Causal Self-Attention Weights")

        st.pyplot(fig)
        plt.close(fig)

        st.write("Attention output shape:", tuple(output.shape))
        st.success("Future-token masking is active.")


# ============================================================
# ABOUT
# ============================================================

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="section-title">🚀 About NEXUS TEXTFORGE AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    NEXUS TEXTFORGE AI is a character-level language
    generation project developed as part of the Skill Nexis
    Week 2 internship assignment.

    **Core implementation**

    - Character-level vocabulary
    - Encoding and decoding
    - Bigram language model
    - Next-character prediction
    - Training and validation loss
    - Temperature and Top-K sampling
    - Text generation
    - Causal self-attention demonstration

    **Technology stack**

    Python | PyTorch | Streamlit | NumPy | Matplotlib
    """)

    st.markdown("---")
    st.markdown("### Built with curiosity. Powered by AI.")
    st.caption("NEXUS TEXTFORGE AI | Skill Nexis | Week 2") 
