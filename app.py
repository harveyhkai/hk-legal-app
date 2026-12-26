import os
import re
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types

from agent import run_legal_agent

load_dotenv()

AUTHORITIES_DIR = Path("authorities")
COURT_CODES = ("HKCFA", "HKCA", "HKCFI", "HKDC", "HKFC")

st.set_page_config(
    page_title="HK Legal Agent Studio",
    page_icon="⚖️",
    layout="wide",
)


def extract_file_text(uploaded_file) -> str:
    """Extract text from an uploaded PDF or TXT file."""
    uploaded_file.seek(0)
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {idx}]\n{text}")
        return "\n\n".join(pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


def save_authority_to_txt(uploaded_file) -> tuple[Path, int]:
    """Extract uploaded PDF/TXT into authorities/<name>.txt so agent.py can search it."""
    AUTHORITIES_DIR.mkdir(exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    out_path = AUTHORITIES_DIR / f"{Path(safe_name).stem}.txt"
    text = extract_file_text(uploaded_file)
    out_path.write_text(text, encoding="utf-8")
    return out_path, len(text.strip())


def extract_hklii_links(text: str) -> list[tuple[str, str]]:
    """Detect HK neutral citations and Cap. references and build direct HKLII URLs."""
    links = []
    seen = set()

    cit_re = re.compile(
        r"\[(\d{4})\]\s*(" + "|".join(COURT_CODES) + r")\s*(\d+)",
        re.IGNORECASE,
    )
    for year, court, num in cit_re.findall(text):
        label = f"[{year}] {court.upper()} {num}"
        url = f"https://www.hklii.hk/en/cases/{court.lower()}/{year}/{num}"
        if url not in seen:
            seen.add(url)
            links.append((label, url))

    cap_re = re.compile(r"\bCap\.?\s*(\d+)\b", re.IGNORECASE)
    for cap in cap_re.findall(text):
        label = f"Cap. {cap}"
        url = f"https://www.hklii.hk/en/legis/ord/{cap}"
        if url not in seen:
            seen.add(url)
            links.append((label, url))

    return links


# --- Sidebar ---

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Reads GEMINI_API_KEY from .env automatically if present.",
    )

    st.divider()
    st.subheader("Quick HKLII Jump")
    col1, col2, col3 = st.columns(3)
    jump_year = col1.text_input("Year", value="2025")
    jump_court = col2.selectbox("Court", COURT_CODES, index=2)
    jump_num = col3.text_input("No.", value="3680")
    if jump_year.isdigit() and jump_num.isdigit():
        jump_url = f"https://www.hklii.hk/en/cases/{jump_court.lower()}/{jump_year}/{jump_num}"
        st.link_button(f"Open [{jump_year}] {jump_court} {jump_num}", jump_url)

    st.divider()
    st.subheader("Local Authorities Folder")
    AUTHORITIES_DIR.mkdir(exist_ok=True)
    saved_txt = sorted(p.name for p in AUTHORITIES_DIR.glob("*.txt"))
    if saved_txt:
        for name in saved_txt:
            st.caption(f"• {name}")
    else:
        st.caption("No saved judgments yet. Upload PDFs/TXTs in the Agent tab.")

# --- Main Interface ---

st.title("HK Legal Agent Studio")
st.caption(
    "Local-first Hong Kong legal research workflow. Always verify quotes and "
    "citations against the primary judgment or official legislation."
)

tab_agent, tab_direct = st.tabs([
    "Agent Workflow",
    "Direct Judgment Q&A",
])

# --- Tab 1: Multi-Step Agent Workflow (calls agent.py) ---

with tab_agent:
    st.write(
        "Add any PDF or TXT judgments you have saved locally, then run the agent "
        "to search your `authorities/` folder, check local legislation (if built), "
        "and generate clickable HKLII links for any authorities to verify manually."
    )

    auth_uploads = st.file_uploader(
        "Save judgments to local authorities/ folder (PDF text is extracted to .txt for searching)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="auth_uploader",
    )
    if auth_uploads and st.button("Save Uploaded Files to authorities/"):
        for f in auth_uploads:
            out_path, char_count = save_authority_to_txt(f)
            if char_count < 50:
                st.warning(
                    f"`{out_path.name}` has very little text ({char_count} chars). "
                    "If the PDF is a scanned image, run OCR first."
                )
            else:
                st.success(f"Saved `{out_path.name}` ({char_count:,} chars).")

    with st.form("agent_form"):
        agent_question = st.text_area(
            "Research question",
            height=110,
            placeholder="e.g., Summarise the legal principles on notice requirements for extension of time in Hong Kong construction contracts using my saved authorities, and list candidate HKLII citations to check.",
        )
        enable_web = st.checkbox(
            "Allow grounded web search to discover candidate citations (preview)",
            value=True,
        )
        submitted_agent = st.form_submit_button("Run Agent Workflow", type="primary")

    if submitted_agent:
        if not api_key:
            st.error("Enter your Gemini API key in the sidebar or save it in `.env`.")
        elif not agent_question.strip():
            st.warning("Enter a research question first.")
        else:
            try:
                with st.status("Running Hong Kong legal research workflow...", expanded=True) as status:
                    answer = run_legal_agent(
                        api_key=api_key,
                        question=agent_question.strip(),
                        use_web_search=enable_web,
                        log_callback=status.write,
                    )
                    status.update(label="Workflow complete", state="complete")

                st.markdown(answer)

                links = extract_hklii_links(answer)
                if links:
                    st.markdown("**Detected HKLII Links (verify on click):**")
                    st.markdown(" · ".join(f"[{lbl}]({url})" for lbl, url in links))
            except Exception as exc:
                st.error(f"Agent error: {exc}")

# --- Tab 2: Single-Shot Q&A on Uploaded or Pasted Text ---

with tab_direct:
    st.write(
        "Paste text or drop PDFs/TXTs for a direct paragraph-level reading without running the multi-step tool loop."
    )
    col_a, col_b = st.columns(2)
    direct_model = col_a.selectbox(
        "Model",
        options=["gemini-3.5-flash-lite", "gemini-3.6-flash"],
        index=0,
    )
    direct_thinking = col_b.selectbox(
        "Reasoning Effort",
        options=["minimal", "low", "medium", "high"],
        index=2,
    )

    direct_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="direct_uploader",
    )
    pasted = st.text_area("Or paste judgment / ordinance text directly", height=140)

    with st.form("direct_form"):
        direct_q = st.text_area(
            "Specific question",
            height=90,
            placeholder="e.g., Which paragraphs set out the Court's holding on causation?",
        )
        submitted_direct = st.form_submit_button("Analyze Text", type="primary")

    if submitted_direct:
        if not api_key:
            st.error("Enter your Gemini API key in the sidebar or save it in `.env`.")
        elif not direct_files and not pasted.strip():
            st.warning("Upload a file or paste some text first.")
        elif not direct_q.strip():
            st.warning("Enter a question first.")
        else:
            parts = []
            for f in direct_files or []:
                parts.append(f"=== SOURCE: {f.name} ===\n{extract_file_text(f)}")
            if pasted.strip():
                parts.append(f"=== PASTED TEXT ===\n{pasted.strip()}")
            context = "\n\n".join(parts)

            with st.spinner("Analyzing provided text..."):
                try:
                    client = genai.Client(api_key=api_key)
                    resp = client.models.generate_content(
                        model=direct_model,
                        contents=f"SOURCES:\n{context}\n\nQUESTION:\n{direct_q.strip()}",
                        config=types.GenerateContentConfig(
                            system_instruction=(
                                "You are a Hong Kong legal research assistant. Reply in English "
                                "or Traditional Chinese to match the user's question. Cite exact "
                                "paragraph and section numbers. State clearly if a point is not "
                                "supported by the provided text."
                            ),
                            thinking_config=types.ThinkingConfig(
                                thinking_level=direct_thinking
                            ),
                        ),
                    )
                    answer = resp.text or "No response returned."
                    st.markdown(answer)

                    links = extract_hklii_links(answer)
                    if links:
                        st.markdown("**Detected HKLII References:**")
                        st.markdown(" · ".join(f"[{lbl}]({url})" for lbl, url in links))
                except Exception as exc:
                    st.error(f"API error: {exc}")