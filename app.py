import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# =======================
# CONFIG
# =======================
st.set_page_config(
    page_title="Title Verification System",
    page_icon="📰",
    layout="wide"
)

# =======================
# LOAD MODEL & DATA
# =======================
# Cache the model to avoid re-loading on every user interaction
@st.cache_resource
def load_model():
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

model = load_model()

# Caching data loading for performance
@st.cache_data
def load_data():
    df_titles = pd.read_csv("data/sample_titles.csv")
    existing_titles = df_titles['title'].tolist()
    existing_embeddings = model.encode(existing_titles, convert_to_tensor=True)
    return existing_titles, existing_embeddings

existing_titles, existing_embeddings = load_data()

LOG_FILE = "data/logs.txt"

# =======================
# STYLING (UPDATED)
# =======================
st.markdown("""
    <style>
        /* Main page background */
        .stApp {
            background-image: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            background-attachment: fixed;
            color: #333;
        }

        /* Adjusting main content block padding for better spacing */
        .st-emotion-cache-1wv7k4k { /* This often targets the main content block */
            padding-top: 3rem; /* Increase top padding */
            padding-bottom: 3rem; /* Increase bottom padding */
        }
        
        /* Adjusting font color for general text if needed */
        p, .stMarkdown {
            color: #444;
        }

        h1 {
            color: #1e3a8a;
            font-weight: 700;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
            text-align: center;
            margin-bottom: 0.5em; /* Space below title */
        }
        h3 {
            font-weight: 600;
            text-align: center;
            color: #333; /* Ensure subheaders are visible */
            margin-top: 1.5em; /* Space above subheader */
        }
        
        /* Customizing the "Enter New Title" descriptive text */
        .stMarkdown p {
            font-size: 1.2em;
            color: #555;
            text-align: center;
            margin-bottom: 2em; /* More space below description */
        }

        /* Button styling */
        .stButton>button {
            background-color: #3b82f6; /* A vibrant blue */
            color: white;
            font-size: 16px;
            font-weight: bold;
            border-radius: 12px;
            padding: 10px 20px;
            border: none;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: all 0.3s ease;
            width: 100%; /* Make button fill its column */
        }
        .stButton>button:hover {
            background-color: #2563eb; /* Darker blue on hover */
            transform: translateY(-2px);
            box-shadow: 0 6px 8px rgba(0, 0, 0, 0.15);
        }

        /* Text input styling */
        .stTextInput>div>div>input { /* More specific selector for the actual input field */
            height: 50px;
            font-size: 18px;
            border-radius: 12px;
            border: 2px solid #a8c4ea; /* Softer blue border */
            padding: 0 15px;
            box-shadow: inset 0 1px 3px rgba(0,0,0,0.1);
            background-color: #ffffff; /* Explicitly white background */
        }
        .stTextInput>div>div>input:focus {
            border-color: #3b82f6; /* Highlight border on focus */
            box-shadow: 0 0 0 0.2rem rgba(59, 130, 246, 0.25); /* Focus ring */
            outline: none; /* Remove default outline */
        }

        /* Styling for the alert messages (Accepted/Rejected/Warning/Info) */
        .stAlert > div {
            border-radius: 12px;
            margin-top: 1.5em; /* Space above alerts */
            padding: 1em 1.5em; /* More padding inside alerts */
            font-size: 1.1em;
            line-height: 1.5;
        }
        .stAlert.success {
            background-color: #d1fae5; /* Light green */
            color: #065f46; /* Dark green text */
            border-left: 5px solid #10b981; /* Green left border */
        }
        .stAlert.info {
            background-color: #e0f2fe; /* Light blue */
            color: #0c4a6e; /* Dark blue text */
            border-left: 5px solid #38bdf8; /* Blue left border */
        }
        .stAlert.warning {
            background-color: #fffbeb; /* Light yellow */
            color: #92400e; /* Dark yellow text */
            border-left: 5px solid #fbbf24; /* Yellow left border */
        }
        .stAlert.error { /* Added styling for error specifically for 'Rejected' */
            background-color: #fee2e2; /* Light red */
            color: #991b1b; /* Dark red text */
            border-left: 5px solid #ef4444; /* Red left border */
        }
    </style>
""", unsafe_allow_html=True)

# =======================
# HEADER
# =======================
st.title("📰 Title Verification System")
st.markdown("<p>Enter a new title below and check if it can be accepted or rejected!</p>", unsafe_allow_html=True)

# =======================
# USER INPUT & VERIFICATION
# =======================
st.subheader("Enter New Title:")
col1, col2 = st.columns([4, 1])
with col1:
    new_title = st.text_input(" ", label_visibility="collapsed", placeholder="e.g., The Future of AI in Healthcare")
with col2:
    if st.button("Verify"):
        if new_title.strip() == "":
            st.warning("⚠️ Please enter a title to verify.")
        else:
            # Compute similarity
            new_embedding = model.encode(new_title, convert_to_tensor=True)
            scores = util.cos_sim(new_embedding, existing_embeddings)[0]
            max_score = float(scores.max())
            max_index = int(scores.argmax())
            
            # Decision
            if max_score > 0.85:
                status = "Rejected ❌"
                reason = f"Too similar to an existing title: '{existing_titles[max_index]}'"
                probability = (1 - max_score) * 100
                st.error(f"### {status}") # Use st.error for rejected
                st.warning(f"**Reason:** {reason}")
                st.info(f"**Similarity Score:** {max_score:.2f}")
            else:
                status = "Accepted ✅"
                reason = "Passed all checks."
                probability = 100.0
                st.success(f"### {status}") # Use st.success for accepted
                st.info(f"**Reason:** {reason}")
                st.success(f"**Confidence Score:** {probability:.2f}%")
            
            # Log submission
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"{new_title},{status},{reason},{probability:.2f}\n")



