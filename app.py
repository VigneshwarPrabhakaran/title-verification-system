import time
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# =======================
# CONFIG
# =======================
st.set_page_config(
    page_title="Title Verification System",
    page_icon="📰",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# =======================
# LOAD DATA & VECTORIZER
# =======================
@st.cache_data(show_spinner="Loading Title Database...")
def load_data():
    df_titles = pd.read_csv("data/sample_titles.csv")
    existing_titles = [
        str(t).strip()
        for t in df_titles["title"].tolist()
        if pd.notna(t) and str(t).strip()
    ]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(existing_titles)
    return existing_titles, vectorizer, tfidf_matrix


existing_titles, vectorizer, tfidf_matrix = load_data()

LOG_FILE = "data/logs.txt"

# =======================
# STYLING
# =======================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

        /* Main page background */
        .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            font-family: 'Inter', sans-serif;
        }

        h1 {
            color: #38bdf8;
            font-weight: 700;
            text-align: center;
            font-size: 2.5rem;
            margin-bottom: 0.2em;
        }

        .subtitle {
            color: #94a3b8;
            text-align: center;
            font-size: 1.1rem;
            margin-bottom: 2.5rem;
            font-weight: 300;
        }

        /* Input styling */
        .stTextInput>div>div>input {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: white;
            border-radius: 12px;
            padding: 15px;
            font-size: 18px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .stTextInput>div>div>input:focus {
            border-color: #38bdf8;
            box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2);
        }

        /* Button styling */
        .stButton>button {
            background: linear-gradient(135deg, #38bdf8 0%, #2563eb 100%);
            color: white;
            font-weight: 600;
            border-radius: 12px;
            padding: 12px 24px;
            border: none;
            width: 100%;
            height: 100%;
            transition: all 0.3s ease;
        }
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.4);
            border: none;
            color: white;
        }

        /* Glassmorphism Cards */
        .result-card {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 24px;
            margin-top: 20px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.2);
            animation: fadeIn 0.5s ease-out;
        }

        .accepted {
            border-top: 4px solid #10b981;
        }

        .rejected {
            border-top: 4px solid #ef4444;
        }

        .result-header {
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .result-detail {
            font-size: 1.1rem;
            color: #cbd5e1;
            margin-bottom: 8px;
        }

        .highlight {
            color: #f8fafc;
            font-weight: 600;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* Progress bar color override */
        .stProgress > div > div > div {
            background-color: #38bdf8;
        }
    </style>
""",
    unsafe_allow_html=True,
)

# =======================
# HEADER
# =======================
st.markdown("<h1>📰 PRGI Title Verification</h1>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Similarity & Uniqueness Checking against Registered Titles</div>",
    unsafe_allow_html=True,
)

# =======================
# USER INPUT & VERIFICATION
# =======================
col1, col2 = st.columns([3, 1])
with col1:
    new_title = st.text_input(
        " ",
        label_visibility="collapsed",
        placeholder="Enter proposed publication title...",
    )
with col2:
    verify_clicked = st.button("Verify Title")

if verify_clicked:
    cleaned_title = new_title.strip()
    if not cleaned_title:
        st.warning("⚠️ Please enter a title to verify.")
    elif not existing_titles or tfidf_matrix.shape[0] == 0:
        st.error("No titles found in data/sample_titles.csv.")
    else:
        with st.spinner("Analyzing title & searching database..."):
            time.sleep(0.3)

            query_vec = vectorizer.transform([cleaned_title])
            scores = cosine_similarity(query_vec, tfidf_matrix)[0]
            max_index = int(scores.argmax())
            max_score = float(scores[max_index])

            top_match = existing_titles[max_index]
            similarity_percent = max_score * 100

            # Decision threshold (tune if needed for TF-IDF scores)
            THRESHOLD = 0.85

            if max_score > THRESHOLD:
                status = "REJECTED"
                confidence = similarity_percent
                card_class = "rejected"
                icon = "❌"
                color = "#ef4444"
                reason = (
                    "Fails uniqueness check. High similarity to an existing"
                    " active publication."
                )
            else:
                status = "ACCEPTED"
                confidence = (1 - max_score) * 100
                card_class = "accepted"
                icon = "✅"
                color = "#10b981"
                reason = (
                    "Passes uniqueness check. Title shows sufficient"
                    " distinctiveness."
                )

            st.markdown(
                f"""
                <div class="result-card {card_class}">
                    <div class="result-header" style="color: {color};">
                        {icon} Result: {status}
                    </div>
                    <div class="result-detail">
                        Confidence Score: <span class="highlight">{confidence:.1f}%</span>
                    </div>
                    <div class="result-detail">
                        Reason: <span class="highlight">{reason}</span>
                    </div>
                    <hr style="border-color: rgba(255,255,255,0.1); margin: 15px 0;">
                    <div class="result-detail" style="font-size: 0.95rem; color: #94a3b8;">
                        Closest Database Match: <span style="color: #cbd5e1; font-style: italic;">"{top_match}"</span> (Similarity: {similarity_percent:.1f}%)
                    </div>
                </div>
            """,
                unsafe_allow_html=True,
            )

            # Log submission safely
            try:
                with open(LOG_FILE, "a", encoding="utf-8") as f:
                    safe_title = cleaned_title.replace("\n", " ")
                    safe_match = top_match.replace("\n", " ")
                    f.write(
                        f"{safe_title},{status},{safe_match},{similarity_percent:.2f}\n"
                    )
            except Exception:
                pass

# Display DB Stats softly at bottom
st.markdown("<br><br><br>", unsafe_allow_html=True)
st.markdown(
    f"<p style='text-align: center; color: #64748b; font-size: 0.8rem;'>Currently indexing {len(existing_titles):,} active titles.</p>",
    unsafe_allow_html=True,
)