import json
import re
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from groq import Groq

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CodePulse AI — Debugger & Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom Colorful Cyber-Neon CSS
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Deep Midnight Gradient Canvas */
    .stApp {
        background: linear-gradient(135deg, #060b19 0%, #0f172a 48%, #091526 100%);
        color: #f1f5f9;
    }

    /* Vibrant Hero Banner */
    .hero-banner {
        background: linear-gradient(120deg, #06b6d4 0%, #3b82f6 45%, #8b5cf6 80%, #10b981 100%);
        padding: 2rem 2.3rem;
        border-radius: 20px;
        box-shadow: 0 12px 34px rgba(6, 182, 212, 0.28);
        margin-bottom: 1.5rem;
        color: #ffffff;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.5rem 0 0 0;
        font-size: 1.05rem;
        opacity: 0.96;
        color: #ffffff;
    }

    /* Glassmorphic Cards */
    .glass-panel {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 6px 20px rgba(2, 6, 23, 0.45);
    }

    /* Metric Pill Cards */
    .stat-card {
        background: linear-gradient(145deg, rgba(6, 182, 212, 0.16), rgba(139, 92, 246, 0.14));
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stat-label {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        font-weight: 700;
    }
    .stat-value {
        font-size: 1.35rem;
        font-weight: 800;
        color: #38bdf8;
        margin-top: 0.25rem;
    }
    .stat-value-green {
        font-size: 1.35rem;
        font-weight: 800;
        color: #34d399;
        margin-top: 0.25rem;
    }

    /* Monospace Textareas */
    textarea {
        font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace !important;
        font-size: 0.92rem !important;
    }

    /* Neon Gradient Primary Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #06b6d4 0%, #3b82f6 50%, #8b5cf6 100%);
        color: #ffffff;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        padding: 0.65rem 1.3rem;
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.38);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 26px rgba(6, 182, 212, 0.55);
    }

    /* Colorful Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 10px 20px;
        color: #cbd5e1;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #06b6d4 0%, #3b82f6 100%) !important;
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Constants & Helper Functions
# -----------------------------------------------------------------------------
DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

EXCLUDED_MODEL_KEYWORDS = ("whisper", "orpheus", "guard", "safeguard")

LANGUAGE_MAP = {
    "Auto-Detect": None,
    "Python": "python",
    "C++": "cpp",
    "JavaScript": "javascript",
    "TypeScript": "typescript",
    "Java": "java",
    "C#": "csharp",
    "Go": "go",
    "Rust": "rust",
    "SQL": "sql",
    "HTML / CSS": "html",
    "Bash / Shell": "bash",
}


def get_groq_api_key() -> Tuple[Optional[str], bool]:
    """Load GROQ_API_KEY from Streamlit secrets if configured."""
    try:
        key = st.secrets.get("GROQ_API_KEY")
        if key and str(key).strip():
            return str(key).strip(), True
    except Exception:
        pass
    return None, False


@st.cache_data(ttl=300, show_spinner=False)
def fetch_available_groq_models(api_key: str) -> List[str]:
    """Fetch active chat models available on the user's Groq account."""
    if not api_key:
        return DEFAULT_GROQ_MODELS
    try:
        client = Groq(api_key=api_key)
        response = client.models.list()
        models = [
            m.id
            for m in getattr(response, "data", [])
            if getattr(m, "id", None)
            and not any(kw in m.id.lower() for kw in EXCLUDED_MODEL_KEYWORDS)
        ]
        if not models:
            return DEFAULT_GROQ_MODELS

        preferred = [m for m in DEFAULT_GROQ_MODELS if m in models]
        others = sorted([m for m in models if m not in preferred])
        return preferred + others
    except Exception:
        return DEFAULT_GROQ_MODELS


def parse_json_safely(raw_text: str) -> Dict[str, Any]:
    """Extract and parse JSON even if wrapped in markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def analyze_and_optimize_code(
    api_key: str,
    model: str,
    code: str,
    error_msg: str,
    language: str,
    focus: str,
) -> Dict[str, Any]:
    """Use Groq to debug, fix, and optimize the provided code."""
    client = Groq(api_key=api_key)

    lang_instruction = (
        "Auto-detect the programming language."
        if language == "Auto-Detect"
        else f"The programming language is {language}."
    )
    error_context = (
        f"Error Message / Stack Trace / Issue Described:\n{error_msg.strip()}"
        if error_msg.strip()
        else "No explicit error message provided; inspect for logic bugs, runtime issues, edge cases, and inefficiencies."
    )

    prompt = (
        f"You are a Principal Software Engineer. {lang_instruction}\n"
        f"Optimization Priority: {focus}.\n\n"
        f"{error_context}\n\n"
        f"SOURCE CODE:\n```\n{code[:16000]}\n```\n\n"
        "Analyze the code and return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "detected_language": "lowercase syntax highlighter name like python, cpp, javascript, java, sql",\n'
        '  "health_score_before": 55,\n'
        '  "health_score_after": 96,\n'
        '  "time_complexity_before": "e.g. O(n^2)",\n'
        '  "time_complexity_after": "e.g. O(n)",\n'
        '  "bug_summary": "Clear 1-2 sentence explanation of what was broken or suboptimal.",\n'
        '  "root_cause_steps": ["Step-by-step point 1", "Step-by-step point 2"],\n'
        '  "fixed_code": "Complete, runnable fixed version of the code",\n'
        '  "optimization_notes": ["Improvement 1", "Improvement 2"],\n'
        '  "optimized_code": "Complete, cleaner, faster refactored version of the code",\n'
        '  "edge_cases": ["Edge case or pitfall 1", "Edge case or pitfall 2"]\n'
        "}"
    )

    messages = [
        {
            "role": "system",
            "content": "You are an expert code debugger and performance engineer. Output valid JSON only.",
        },
        {"role": "user", "content": prompt},
    ]

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.25,
            max_tokens=3000,
        )
    except Exception:
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.25,
            max_tokens=3000,
        )

    raw = completion.choices[0].message.content or ""
    return parse_json_safely(raw)


def ask_code_followup(
    api_key: str, model: str, code: str, error_msg: str, question: str
) -> str:
    """Answer a follow-up question about the user's code snippet."""
    client = Groq(api_key=api_key)
    prompt = (
        f"User Question: {question}\n\n"
        f"Error Context: {error_msg or 'None'}\n\n"
        f"CODE:\n```\n{code[:14000]}\n```"
    )
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful senior developer. Give concise, clear explanations with code examples in Markdown.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.35,
        max_tokens=1500,
    )
    return completion.choices[0].message.content


# -----------------------------------------------------------------------------
# Session State
# -----------------------------------------------------------------------------
if "code_input_text" not in st.session_state:
    st.session_state.code_input_text = ""
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "followup_answer" not in st.session_state:
    st.session_state.followup_answer = None

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚡ CodePulse Settings")

    secret_key, has_secret = get_groq_api_key()
    if has_secret:
        st.success("Groq API key loaded from Secrets.")
        override = st.text_input(
            "Override Groq API Key (optional)",
            type="password",
            placeholder="gsk_...",
        )
        groq_api_key = override.strip() if override.strip() else secret_key
    else:
        groq_api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get a free key at console.groq.com",
        ).strip()
        if not groq_api_key:
            st.info("Enter your Groq API key here or add `GROQ_API_KEY` in Streamlit Secrets.")

    available_models = fetch_available_groq_models(groq_api_key or "")
    groq_model = st.selectbox(
        "Groq Model",
        options=available_models,
        index=0,
        help="Automatically populated with active models on your Groq account.",
    )

    st.divider()
    st.markdown("### 🛠️ Code Preferences")
    selected_lang = st.selectbox(
        "Language",
        options=list(LANGUAGE_MAP.keys()),
        index=0,
    )
    optimization_focus = st.selectbox(
        "Optimization Priority",
        options=[
            "Balanced (Readability + Speed)",
            "Maximum Performance & Big-O",
            "Clean Code & Best Practices",
            "Beginner-Friendly with Comments",
        ],
        index=0,
    )

# -----------------------------------------------------------------------------
# Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>⚡ CodePulse AI — Code Debugger & Optimizer</h1>
        <p>Paste your code and optional error trace to pinpoint bugs, compare Big-O complexity, and get a clean, production-ready refactored version powered by Groq.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Code & Error Input Section
# -----------------------------------------------------------------------------
left_col, right_col = st.columns([1.45, 1], gap="large")

with left_col:
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.subheader("💻 Paste Code or Upload File")
    uploaded_code_file = st.file_uploader(
        "Optional: Upload a source file",
        type=["py", "cpp", "c", "h", "js", "ts", "java", "cs", "go", "rs", "sql", "html", "css", "txt"],
    )
    if uploaded_code_file is not None:
        file_content = uploaded_code_file.getvalue().decode("utf-8", errors="replace")
        st.session_state.code_input_text = file_content

    code_text = st.text_area(
        "Source Code",
        value=st.session_state.code_input_text,
        height=260,
        placeholder="Paste your Python, C++, JavaScript, or other code here...",
    )
    st.session_state.code_input_text = code_text
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.subheader("🚨 Error Message / Goal (Optional)")
    error_text = st.text_area(
        "Paste traceback, compiler error, or describe what's going wrong",
        height=175,
        placeholder="e.g., IndexError: list index out of range\nor: Make this loop faster for 100,000 items...",
    )
    st.caption("Leave blank if you just want a full code review and speed optimization.")
    st.markdown("</div>", unsafe_allow_html=True)

analyze_clicked = st.button("🚀 Debug & Optimize Code", type="primary", use_container_width=True)

if analyze_clicked:
    if not groq_api_key:
        st.warning("Please enter your Groq API key in the sidebar or configure `GROQ_API_KEY` in Secrets.")
    elif not code_text.strip():
        st.warning("Please paste some code or upload a source file first.")
    else:
        with st.spinner("Analyzing bugs, complexity, and optimizations with Groq..."):
            try:
                result = analyze_and_optimize_code(
                    api_key=groq_api_key,
                    model=groq_model,
                    code=code_text,
                    error_msg=error_text,
                    language=selected_lang,
                    focus=optimization_focus,
                )
                st.session_state.analysis_result = result
                st.session_state.followup_answer = None
            except Exception as e:
                st.error(f"Groq API error: {e}")

# -----------------------------------------------------------------------------
# Results Display
# -----------------------------------------------------------------------------
if st.session_state.analysis_result:
    res = st.session_state.analysis_result
    st.divider()

    syntax_lang = LANGUAGE_MAP.get(selected_lang) or str(res.get("detected_language", "python")).lower()

    # Top Metric Cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Code Health Before</div>'
            f'<div class="stat-value">{res.get("health_score_before", "N/A")}/100</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Code Health After</div>'
            f'<div class="stat-value-green">{res.get("health_score_after", "N/A")}/100</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Complexity Before</div>'
            f'<div class="stat-value">{res.get("time_complexity_before", "N/A")}</div></div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Complexity After</div>'
            f'<div class="stat-value-green">{res.get("time_complexity_after", "N/A")}</div></div>',
            unsafe_allow_html=True,
        )

    tab_bug, tab_opt, tab_edge, tab_ask = st.tabs(
        ["🩺 Bug Diagnosis & Fix", "⚡ Optimized Code", "🛡️ Edge Cases & Tips", "💬 Ask Follow-up"]
    )

    with tab_bug:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.subheader("What Broke & Why")
        st.info(res.get("bug_summary", "Analysis complete."))
        for idx, step in enumerate(res.get("root_cause_steps", []), start=1):
            st.markdown(f"**{idx}.** {step}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.subheader("✅ Fixed Code")
        fixed_code = res.get("fixed_code", "")
        st.code(fixed_code, language=syntax_lang)
        st.download_button(
            label="⬇️ Download Fixed Code",
            data=fixed_code,
            file_name=f"fixed_code.{syntax_lang if len(syntax_lang) <= 4 else 'txt'}",
            mime="text/plain",
        )

    with tab_opt:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.subheader("Performance & Clean-Code Improvements")
        for note in res.get("optimization_notes", []):
            st.markdown(f"✨ {note}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.subheader("🚀 Refactored & Optimized Code")
        opt_code = res.get("optimized_code", "")
        st.code(opt_code, language=syntax_lang)
        st.download_button(
            label="⬇️ Download Optimized Code",
            data=opt_code,
            file_name=f"optimized_code.{syntax_lang if len(syntax_lang) <= 4 else 'txt'}",
            mime="text/plain",
            type="primary",
        )

    with tab_edge:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.subheader("Edge Cases & Pitfalls to Watch Out For")
        for edge in res.get("edge_cases", []):
            st.warning(edge)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_ask:
        st.subheader("Ask a Follow-up Question About This Code")
        q_input = st.text_input(
            "Ask anything",
            placeholder="e.g., How would I add unit tests for the optimized version?",
        )
        if st.button("Ask Groq", type="primary"):
            if not q_input.strip():
                st.warning("Please enter a question first.")
            else:
                with st.spinner("Generating answer..."):
                    try:
                        st.session_state.followup_answer = ask_code_followup(
                            api_key=groq_api_key,
                            model=groq_model,
                            code=res.get("optimized_code") or code_text,
                            error_msg=error_text,
                            question=q_input.strip(),
                        )
                    except Exception as e:
                        st.error(f"Groq API error: {e}")

        if st.session_state.followup_answer:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.markdown(st.session_state.followup_answer)
            st.markdown("</div>", unsafe_allow_html=True)
