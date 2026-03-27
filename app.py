"""
CreditSage Loan Advisory Agent — Streamlit UI
Entry point: python run.py (which runs: streamlit run app.py)
"""
import json
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Page config — must be the very first Streamlit call
st.set_page_config(
    page_title="CreditSage Loan Advisory Agent",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Lazy imports (avoid crashing at startup if deps not installed)
# ---------------------------------------------------------------------------
try:
    from agents.tools import get_applicant_summary, calculate_emi
    from agents.loan_agent import process_query, create_memory
    IMPORTS_OK = True
except Exception as import_err:
    IMPORTS_OK = False
    IMPORT_ERROR = str(import_err)

# ---------------------------------------------------------------------------
# Custom CSS — premium dark theme for a professional financial product feel
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Dark sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1923 0%, #1a2535 100%);
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    [data-testid="stSidebar"] .stButton > button {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
        padding: 0.5rem 1rem;
        transition: all 0.2s;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: linear-gradient(135deg, #3b82f6, #2563eb);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.4);
    }
    /* Clear button distinct style */
    .clear-btn button {
        background: linear-gradient(135deg, #dc2626, #b91c1c) !important;
    }
    .clear-btn button:hover {
        background: linear-gradient(135deg, #ef4444, #dc2626) !important;
    }
    /* Chat message styling */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        margin-bottom: 0.5rem;
    }
    /* Metric cards */
    [data-testid="metric-container"] {
        background: #1e293b;
        border-radius: 10px;
        padding: 1rem;
        border: 1px solid #334155;
    }
    /* Main content area */
    .main .block-container {
        padding-top: 1rem;
    }
    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
    }
    .badge-eligible { background: #065f46; color: #6ee7b7; }
    .badge-ineligible { background: #7f1d1d; color: #fca5a5; }
    h1, h2, h3 { color: #f1f5f9 !important; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "applicant_id" not in st.session_state:
    st.session_state.applicant_id = None
if "applicant_data" not in st.session_state:
    st.session_state.applicant_data = None
if "memory" not in st.session_state:
    st.session_state.memory = create_memory() if IMPORTS_OK else None


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🏦 CreditSage AI")
    st.caption("AI-powered loan advisory — replacing 15-min manual reviews with instant, accurate advice")
    st.divider()

    if not IMPORTS_OK:
        st.error(f"⚠️ Import error: {IMPORT_ERROR}")
        st.info("Run: `pip install -r requirements.txt` and set your `.env` file.")
    else:
        # Applicant selection
        st.subheader("👤 Load Applicant")
        applicant_id_input = st.number_input(
            "Applicant ID (1–25)",
            min_value=1,
            max_value=25,
            step=1,
            value=1,
            key="applicant_id_input",
        )

        col1, col2 = st.columns(2)
        with col1:
            load_clicked = st.button("📂 Load", use_container_width=True)
        with col2:
            with st.container():
                st.markdown('<div class="clear-btn">', unsafe_allow_html=True)
                clear_clicked = st.button("🗑️ Clear", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

        # Load applicant
        if load_clicked:
            with st.spinner("Loading applicant profile..."):
                result_str = get_applicant_summary.invoke({"applicant_id": int(applicant_id_input)})
                result = json.loads(result_str)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.session_state.applicant_id = int(applicant_id_input)
                    st.session_state.applicant_data = result
                    # Reset memory and prime it with applicant context
                    st.session_state.memory = create_memory()
                    st.session_state.messages = []
                    # Add system greeting to chat
                    greeting = (
                        f"Hello! I've loaded the profile for **{result['name']}** (ID: {result['applicant_id']}).\n\n"
                        f"📋 **Loan Request**: ₹{result['requested_amount']:,.0f} {result['loan_purpose']} loan "
                        f"over {result['preferred_tenure_months']} months\n"
                        f"📊 **Credit Score**: {result['credit_score']} | "
                        f"💼 **Employment**: {result['employment_type']}\n\n"
                        f"How can I assist you today? You can ask about eligibility, loan products, EMI calculations, or anything else!"
                    )
                    st.session_state.messages.append({"role": "assistant", "content": greeting})
                    st.success(f"✅ Loaded: {result['name']}")
                    st.rerun()

        # Clear conversation
        if clear_clicked:
            st.session_state.messages = []
            st.session_state.memory = create_memory()
            st.session_state.applicant_id = None
            st.session_state.applicant_data = None
            st.success("Conversation cleared!")
            st.rerun()

        # Show loaded applicant summary in sidebar
        if st.session_state.applicant_data:
            st.divider()
            d = st.session_state.applicant_data
            st.success(f"**{d['name']}** — ID {d['applicant_id']}")
            st.caption(f"📍 {d['city']} | {d['employment_type']}")
            st.caption(f"🎯 {d['loan_purpose']} loan — ₹{d['requested_amount']:,.0f}")

    st.divider()
    st.subheader("ℹ️ About")
    st.markdown("""
**CreditSage AI** replaces manual 15-20 min loan advisory with:
- ⚡ Instant eligibility decisions  
- 🎯 Personalised product matching  
- 📐 Accurate EMI calculations  
- 🧠 Full session memory  
- 🔀 LLM-based intelligent routing
""")


# ---------------------------------------------------------------------------
# MAIN AREA
# ---------------------------------------------------------------------------
st.title("🏦 CreditSage Loan Advisory Agent")

if not IMPORTS_OK:
    st.error("Cannot load agent — please fix import errors and restart.")
    st.stop()

# --- Applicant Snapshot Expander ---
if st.session_state.applicant_data:
    d = st.session_state.applicant_data
    with st.expander("📊 Applicant Snapshot", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Monthly Income", f"₹{d['monthly_income']:,.0f}")
        c2.metric("Credit Score", d["credit_score"])
        c3.metric("Loan Amount", f"₹{d['requested_amount']:,.0f}")
        c4.metric("Existing EMI", f"₹{d['existing_emi']:,.0f}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Loan Purpose", d["loan_purpose"])
        c6.metric("Employment", d["employment_type"])
        c7.metric("City", d["city"])
        c8.metric("Tenure", f"{d['preferred_tenure_months']} mo")

        st.caption(
            f"👤 **{d['name']}**, Age {d['age']} | "
            f"Employer: {d['employer_name']} | "
            f"Years on job: {d['years_at_current_job']} | "
            f"DTI Ratio: {d['debt_to_income_ratio']:.1%} | "
            f"Collateral: {d['collateral']}"
        )
else:
    st.info("👈 Use the sidebar to select and load an applicant profile (ID 1–25) to begin.")

st.divider()

# --- Chat History ---
chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🏦" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])

# --- Chat Input ---
user_input = st.chat_input("Ask about eligibility, products, EMI, or anything loan-related...")

if user_input:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant", avatar="🏦"):
        with st.spinner("🔍 Analyzing your query..."):
            response = process_query(
                query=user_input,
                applicant_id=st.session_state.applicant_id,
                applicant_data=st.session_state.applicant_data,
                memory=st.session_state.memory,
            )
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
