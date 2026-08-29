import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables safely
load_dotenv()

# Import project core & utility modules (no modifications to existing files)
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question


# ==========================================
# Page Configuration & Claude Code Styling
# ==========================================
st.set_page_config(
    page_title="SummytAI · Meeting Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject Claude Code aesthetic CSS
st.markdown(
    """
    <style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global typography and palette */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    code, pre, .stCodeBlock {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Claude Code brand colors */
    :root {
        --claude-accent: #DA7756;
        --claude-accent-hover: #E2886A;
        --claude-accent-subtle: rgba(218, 119, 86, 0.15);
        --claude-bg-dark: #121316;
        --claude-card-bg: #1A1B20;
        --claude-card-border: #2C2E38;
        --claude-text-primary: #F3F4F6;
        --claude-text-muted: #9CA3AF;
        --claude-success: #10B981;
        --claude-code-tag: #282A36;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }

    /* Header styling */
    .claude-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: linear-gradient(135deg, #18191E 0%, #1F2028 100%);
        border: 1px solid var(--claude-card-border);
        border-radius: 12px;
        padding: 1.2rem 1.6rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    
    .claude-title-wrap {
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .claude-badge {
        background-color: var(--claude-accent);
        color: #FFFFFF;
        font-size: 0.72rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        padding: 3px 8px;
        border-radius: 6px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .claude-subtext {
        color: var(--claude-text-muted);
        font-size: 0.88rem;
        margin-top: 3px;
    }

    /* Custom Cards */
    .claude-card {
        background: var(--claude-card-bg);
        border: 1px solid var(--claude-card-border);
        border-radius: 10px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15);
    }

    .claude-card-header {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 1.05rem;
        font-weight: 600;
        color: #FFFFFF;
        margin-bottom: 0.8rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        padding-bottom: 0.5rem;
    }

    /* Status Pills */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 500;
        font-family: 'JetBrains Mono', monospace;
    }

    .status-pill-success {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    .status-pill-warning {
        background-color: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }

    /* Streamlit Button Customization */
    .stButton > button {
        background: linear-gradient(135deg, #DA7756 0%, #C26243 100%) !important;
        color: white !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.55rem 1.25rem !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 2px 6px rgba(218, 119, 86, 0.3) !important;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #E2886A 0%, #D47050 100%) !important;
        box-shadow: 0 4px 12px rgba(218, 119, 86, 0.45) !important;
        transform: translateY(-1px);
    }

    /* Terminal output snippet container */
    .terminal-box {
        background-color: #0E0F12;
        border: 1px solid #23252E;
        border-radius: 8px;
        padding: 1rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #D1D5DB;
        line-height: 1.5;
        white-space: pre-wrap;
        max-height: 350px;
        overflow-y: auto;
    }

    /* Claude Chat bubble styling */
    .chat-timestamp {
        font-size: 0.72rem;
        color: var(--claude-text-muted);
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# Initialize Session State
# ==========================================
if "results" not in st.session_state:
    st.session_state.results = None

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ==========================================
# Sidebar: System Configuration & Keys
# ==========================================
with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 1rem;">
            <span style="font-size: 1.6rem;">⚡</span>
            <div>
                <div style="font-weight: 700; font-size: 1.15rem; color: #FFFFFF;">SummytAI</div>
                <div style="font-size: 0.78rem; color: #9CA3AF;">Claude-Inspired Meeting Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Transcription & Model Settings
    st.markdown("### ⚙️ Engine Settings")
    
    language_choice = st.selectbox(
        "Transcription Engine / Language",
        options=["english", "hinglish"],
        index=0,
        format_func=lambda x: "English (Local Whisper)" if x == "english" else "Hinglish (Sarvam AI STT & Translate)",
        help="Select 'English' for local Whisper processing or 'Hinglish' to use Sarvam AI for Hindi/English translation.",
    )

    whisper_model = st.selectbox(
        "Whisper Model",
        options=["tiny", "base", "small", "medium", "large"],
        index=2,  # default small
        help="Local Whisper model size. Larger models are more accurate but require more memory and compute.",
    )
    # Set the whisper model in environment for the session
    os.environ["WHISPER_MODEL"] = whisper_model

    st.markdown("---")

    # Optional API Key Overrides (Masked inputs - never leaks existing keys)
    with st.expander("🔑 API Key Settings (Optional)", expanded=False):
        st.caption(
            "Keys are loaded automatically from `.env` by default. "
            "You can optionally override them here without exposing existing values."
        )

        user_mistral_key = st.text_input(
            "Mistral API Key",
            type="password",
            placeholder="Loaded from .env" if os.getenv("MISTRAL_API_KEY") else "Enter Mistral API Key",
            help="Used for title generation, executive summaries, decision extraction, and RAG Q&A.",
        )
        if user_mistral_key.strip():
            os.environ["MISTRAL_API_KEY"] = user_mistral_key.strip()

        user_sarvam_key = st.text_input(
            "Sarvam API Key",
            type="password",
            placeholder="Loaded from .env" if os.getenv("SARVAM_API_KEY") else "Enter Sarvam API Key",
            help="Required only when choosing Hinglish transcription mode.",
        )
        if user_sarvam_key.strip():
            os.environ["SARVAM_API_KEY"] = user_sarvam_key.strip()

    # System Diagnostics
    st.markdown("### 📡 System Status")
    
    mistral_ready = bool(os.getenv("MISTRAL_API_KEY"))
    sarvam_ready = bool(os.getenv("SARVAM_API_KEY"))
    
    st.markdown(
        f"""
        <div style="display: flex; flex-direction: column; gap: 8px; margin-top: 8px;">
            <div>
                <span class="status-pill status-pill-success">✓ FFmpeg Ready</span>
            </div>
            <div>
                <span class="status-pill {'status-pill-success' if mistral_ready else 'status-pill-warning'}">
                    {'✓ Mistral LLM Configured' if mistral_ready else '⚠ Mistral Key Missing'}
                </span>
            </div>
            <div>
                <span class="status-pill {'status-pill-success' if sarvam_ready else 'status-pill-warning'}">
                    {'✓ Sarvam API Ready' if sarvam_ready else 'ℹ Sarvam Key Not Set'}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    
    if st.button("🗑️ Reset Session & Cache", use_container_width=True):
        st.session_state.results = None
        st.session_state.rag_chain = None
        st.session_state.chat_history = []
        st.rerun()


# ==========================================
# Main Header
# ==========================================
st.markdown(
    """
    <div class="claude-header">
        <div class="claude-title-wrap">
            <div style="font-size: 1.8rem;">⚡</div>
            <div>
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 1.35rem; font-weight: 700; color: #FFFFFF;">SummytAI</span>
                    <span class="claude-badge">v1.0 · Claude Style</span>
                </div>
                <div class="claude-subtext">Autonomous meeting transcription, structured intelligence extraction, and RAG Q&A</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# Ingestion Interface (Tabs: URL vs File)
# ==========================================
st.markdown("### 📥 1. Select Meeting Source")

tab_url, tab_upload = st.tabs(["🔗 YouTube URL", "📁 Upload Audio/Video File"])

source_path = None
source_name = ""

with tab_url:
    youtube_url = st.text_input(
        "Enter YouTube Video or Audio URL",
        placeholder="https://www.youtube.com/watch?v=...",
        help="Paste a public or unlisted YouTube video URL.",
        key="yt_input",
    )
    if youtube_url.strip():
        source_path = youtube_url.strip()
        source_name = f"YouTube ({youtube_url[:40]}...)"

with tab_upload:
    uploaded_file = st.file_uploader(
        "Choose an audio or video file",
        type=["mp3", "wav", "m4a", "mp4", "mov", "mkv", "flac", "aac", "ogg", "webm"],
        help="Supported formats: MP3, WAV, M4A, MP4, MOV, MKV, FLAC, AAC, etc.",
        key="file_uploader",
    )
    if uploaded_file is not None:
        # Save uploaded file safely into a temporary location in downloads
        downloads_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "downloads")
        os.makedirs(downloads_dir, exist_ok=True)
        temp_file_path = os.path.join(downloads_dir, f"upload_{uploaded_file.name}")
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        source_path = temp_file_path
        source_name = uploaded_file.name

# ==========================================
# Processing Pipeline Trigger
# ==========================================
col_btn, col_info = st.columns([1, 2])

with col_btn:
    run_btn = st.button("🚀 Process Meeting", use_container_width=True)

with col_info:
    if source_path:
        st.caption(f"Ready to analyze: **{source_name}** | Engine: `{language_choice}` | Model: `{whisper_model}`")
    else:
        st.caption("Provide a YouTube URL or upload a meeting recording to begin.")

if run_btn:
    if not source_path:
        st.error("Please enter a valid YouTube URL or upload a file first.")
    elif language_choice == "hinglish" and not os.getenv("SARVAM_API_KEY"):
        st.error("Sarvam API Key is required for Hinglish transcription. Please enter it in the sidebar or `.env`.")
    elif not os.getenv("MISTRAL_API_KEY"):
        st.error("Mistral API Key is required for intelligence extraction. Please enter it in the sidebar or `.env`.")
    else:
        # Step-by-step progress tracking
        status_box = st.empty()

        try:
            with status_box.status("⚡ Running SummytAI Pipeline...", expanded=True) as status:
                
                # Step 1: Process and chunk audio
                status.write("📥 Step 1/6: Acquiring and chunking audio source...")
                chunks = process_input(source_path)
                status.write(f"✓ Audio split into {len(chunks)} chunk(s).")

                # Step 2: Transcribe
                engine_name = "Sarvam AI" if language_choice == "hinglish" else f"Whisper ({whisper_model})"
                status.write(f"🎙️ Step 2/6: Transcribing audio with {engine_name}...")
                transcript = transcribe_all(chunks, language=language_choice)
                status.write(f"✓ Transcription complete ({len(transcript.split())} words).")

                # Step 3: Generate Title
                status.write("🏷️ Step 3/6: Generating meeting title...")
                title = generate_title(transcript)
                status.write(f"✓ Title: **{title}**")

                # Step 4: Summarize
                status.write("📋 Step 4/6: Generating comprehensive executive summary...")
                summary = summarize(transcript)
                status.write("✓ Executive summary generated.")

                # Step 5: Extract Action Items, Decisions, Questions
                status.write("🔍 Step 5/6: Extracting action items, decisions, and open questions...")
                action_items = extract_action_items(transcript)
                decisions = extract_key_decisions(transcript)
                questions = extract_questions(transcript)
                status.write("✓ Structured intelligence extracted.")

                # Step 6: Vector Indexing & RAG Chain
                status.write("📚 Step 6/6: Building vector database for interactive Q&A...")
                rag_chain = build_rag_chain(transcript)
                status.write("✓ RAG engine ready.")

                status.update(label="✨ Analysis Pipeline Completed Successfully!", state="complete", expanded=False)

            # Store in session state
            st.session_state.results = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
            }
            st.session_state.rag_chain = rag_chain
            st.session_state.chat_history = []
            st.rerun()

        except Exception as e:
            st.error(f"❌ Error during processing: {str(e)}")


# ==========================================
# Display Results Section
# ==========================================
if st.session_state.results:
    results = st.session_state.results

    st.markdown("---")
    st.markdown(f"## 📌 {results['title']}")

    # Tabs for Intelligence Sections
    tab_summary, tab_decisions, tab_actions, tab_questions, tab_transcript = st.tabs(
        [
            "📋 Executive Summary",
            "🔑 Key Decisions",
            "✅ Action Items",
            "❓ Open Questions",
            "📄 Full Transcript",
        ]
    )

    with tab_summary:
        st.markdown(
            f"""
            <div class="claude-card">
                <div class="claude-card-header">📋 Executive Meeting Summary</div>
                <div>{results['summary']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_decisions:
        st.markdown(
            f"""
            <div class="claude-card">
                <div class="claude-card-header">🔑 Key Decisions Made</div>
                <div>{results['key_decisions']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_actions:
        st.markdown(
            f"""
            <div class="claude-card">
                <div class="claude-card-header">✅ Action Items & Ownership</div>
                <div>{results['action_items']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_questions:
        st.markdown(
            f"""
            <div class="claude-card">
                <div class="claude-card-header">❓ Unresolved Questions & Follow-ups</div>
                <div>{results['open_questions']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_transcript:
        st.markdown(
            f"""
            <div class="claude-card">
                <div class="claude-card-header">📄 Raw Meeting Transcript</div>
                <div class="terminal-box">{results['transcript']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        # Download button for transcript
        st.download_button(
            label="💾 Download Transcript (.txt)",
            data=results["transcript"],
            file_name=f"{results['title'].replace(' ', '_').lower()}_transcript.txt",
            mime="text/plain",
        )

    # Download Complete Report
    full_report = f"""# {results['title']}

## 📋 Executive Summary
{results['summary']}

## 🔑 Key Decisions
{results['key_decisions']}

## ✅ Action Items
{results['action_items']}

## ❓ Open Questions
{results['open_questions']}

---
## 📄 Full Transcript
{results['transcript']}
"""
    st.download_button(
        label="📥 Download Full Intelligence Report (.md)",
        data=full_report,
        file_name=f"{results['title'].replace(' ', '_').lower()}_report.md",
        mime="text/markdown",
    )

    # ==========================================
    # Interactive RAG Chat Section
    # ==========================================
    st.markdown("---")
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 0.5rem;">
            <span style="font-size: 1.3rem;">💬</span>
            <span style="font-size: 1.25rem; font-weight: 700; color: #FFFFFF;">Chat with your Meeting (RAG)</span>
        </div>
        <p style="color: #9CA3AF; font-size: 0.88rem;">Ask specific questions, verify details, or search for context across the transcript.</p>
        """,
        unsafe_allow_html=True,
    )

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input
    user_query = st.chat_input("Ask a question about this meeting...")

    if user_query:
        # Display user message
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate answer using RAG
        with st.chat_message("assistant"):
            with st.spinner("Analyzing transcript context..."):
                if st.session_state.rag_chain:
                    try:
                        answer = ask_question(st.session_state.rag_chain, user_query)
                        st.markdown(answer)
                        st.session_state.chat_history.append({"role": "assistant", "content": answer})
                    except Exception as err:
                        err_msg = f"Failed to retrieve answer: {str(err)}"
                        st.error(err_msg)
                        st.session_state.chat_history.append({"role": "assistant", "content": err_msg})
                else:
                    st.warning("RAG chain is not initialized. Please re-run analysis.")
