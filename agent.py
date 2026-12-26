import json
import re
import sqlite3
from pathlib import Path
from google import genai

AUTHORITIES_DIR = Path("authorities")  # Drop manually saved PDF/TXT judgments here
LEGIS_DB = Path("hk_legislation.db")   # Optional SQLite DB built from data.gov.hk XML
COURT_CODES = ("HKCFA", "HKCA", "HKCFI", "HKDC", "HKFC")
MODEL_ID = "gemini-3.8-flash"          # Or "gemini-helium" for faster, lighter sub-tasks

# --- Local Tool Implementations ---

def list_local_authorities() -> dict:
    """List judgment files currently saved in the local authorities/ folder."""
    AUTHORITIES_DIR.mkdir(exist_ok=True)
    files = sorted(p.name for p in AUTHORITIES_DIR.glob("*") if p.suffix.lower() in {".pdf", ".txt"})
    return {"files": files, "count": len(files)}


def lookup_local_legislation(cap_number: str, section: str = "") -> dict:
    """Look up a Hong Kong Ordinance (and optional section) from a local data.gov.hk SQLite DB."""
    if not LEGIS_DB.exists():
        return {
            "found": False,
            "note": "hk_legislation.db not built yet. Download official XML from data.gov.hk first.",
            "hklii_url": f"https://www.hklii.hk/en/legis/ord/{cap_number}",
        }
    with sqlite3.connect(LEGIS_DB) as conn:
        if section:
            row = conn.execute(
                "SELECT title, text, effective_date FROM sections WHERE cap = ? AND section = ? LIMIT 1",
                (str(cap_number), str(section)),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT title, text, effective_date FROM sections WHERE cap = ? LIMIT 1",
                (str(cap_number),),
            ).fetchone()
    if not row:
        return {"found": False, "cap": cap_number, "section": section}
    return {
        "found": True,
        "cap": cap_number,
        "section": section,
        "title": row[0],
        "text": row[1][:8000],
        "effective_date": row[2],
    }


def search_local_authorities(keyword: str) -> dict:
    """Search TXT judgments inside authorities/ for a keyword or neutral citation."""
    AUTHORITIES_DIR.mkdir(exist_ok=True)
    matches = []
    kw_lower = keyword.lower()
    for path in AUTHORITIES_DIR.glob("*.txt"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        idx = text.lower().find(kw_lower)
        if idx != -1:
            start = max(0, idx - 300)
            end = min(len(text), idx + 700)
            matches.append({"file": path.name, "excerpt": text[start:end]})
    return {"keyword": keyword, "matches": matches[:5]}


def build_hklii_links(text_with_citations: str) -> dict:
    """Convert HK neutral citations and Cap. references into direct HKLII URLs for manual checking."""
    results = []
    seen = set()

    cit_re = re.compile(r"\[(\d{4})\]\s*(" + "|".join(COURT_CODES) + r")\s*(\d+)", re.IGNORECASE)
    for year, court, num in cit_re.findall(text_with_citations):
        url = f"https://www.hklii.hk/en/cases/{court.lower()}/{year}/{num}"
        if url not in seen:
            seen.add(url)
            results.append({"label": f"[{year}] {court.upper()} {num}", "url": url})

    cap_re = re.compile(r"\bCap\.?\s*(\d+)\b", re.IGNORECASE)
    for cap in cap_re.findall(text_with_citations):
        url = f"https://www.hklii.hk/en/legis/ord/{cap}"
        if url not in seen:
            seen.add(url)
            results.append({"label": f"Cap. {cap}", "url": url})

    return {"links": results}


# --- Tool Declarations for the Interactions API ---

CUSTOM_TOOLS = [
    {
        "type": "function",
        "name": "list_local_authorities",
        "description": "List judgment files saved locally in the user's authorities/ folder.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "lookup_local_legislation",
        "description": "Query a Hong Kong Ordinance Cap. number and optional section from the local data.gov.hk database.",
        "parameters": {
            "type": "object",
            "properties": {
                "cap_number": {"type": "string", "description": "Ordinance chapter number, e.g. '609' or '571'."},
                "section": {"type": "string", "description": "Optional section number, e.g. '81'."},
            },
            "required": ["cap_number"],
        },
    },
    {
        "type": "function",
        "name": "search_local_authorities",
        "description": "Search locally saved TXT judgments for a keyword, principle, or neutral citation.",
        "parameters": {
            "type": "object",
            "properties": {"keyword": {"type": "string"}},
            "required": ["keyword"],
        },
    },
    {
        "type": "function",
        "name": "build_hklii_links",
        "description": "Extract HK neutral citations and Cap. numbers and generate HKLII URLs for user verification.",
        "parameters": {
            "type": "object",
            "properties": {"text_with_citations": {"type": "string"}},
            "required": ["text_with_citations"],
        },
    },
]

TOOL_DISPATCH = {
    "list_local_authorities": list_local_authorities,
    "lookup_local_legislation": lookup_local_legislation,
    "search_local_authorities": search_local_authorities,
    "build_hklii_links": build_hklii_links,
}

SYSTEM_INSTRUCTION = (
    "You are a Hong Kong legal research workflow agent. Follow this sequence: "
    "1) Decompose the legal question into sub-issues. "
    "2) Check local authorities and local legislation via tools first. "
    "3) If primary judgment text is missing locally, use web search (if enabled) only to identify "
    "candidate authorities, then call build_hklii_links so the user can download and verify the "
    "primary text manually from HKLII. "
    "4) Never invent paragraph numbers, section wording, or holdings. Clearly flag any authority "
    "that still needs manual verification against the primary judgment."
)


# --- Agent Loop ---

def run_legal_agent(
    api_key: str,
    question: str,
    use_web_search: bool = True,
    max_turns: int = 6,
    log_callback=None,
) -> str:
    client = genai.Client(api_key=api_key)

    # Note: combining built-in google_search + custom tools is a preview feature on Gemini 3/4.
    tools = list(CUSTOM_TOOLS)
    if use_web_search:
        tools.append({"type": "google_search"})

    gen_config = {"thinking_level": "medium"}

    interaction = client.interactions.create(
        model=MODEL_ID,
        system_instruction=SYSTEM_INSTRUCTION,
        input=question,
        tools=tools,
        generation_config=gen_config,
    )

    for _ in range(max_turns):
        fc_steps = [s for s in interaction.steps if s.type == "function_call"]
        if not fc_steps:
            return interaction.output_text or "No answer generated."

        tool_results = []
        for fc in fc_steps:
            if log_callback:
                log_callback(f"Calling `{fc.name}({fc.arguments})`")
            fn = TOOL_DISPATCH.get(fc.name)
            try:
                output = fn(**fc.arguments) if fn else {"error": f"Unknown tool: {fc.name}"}
            except Exception as exc:
                output = {"error": str(exc)}

            tool_results.append({
                "type": "function_result",
                "name": fc.name,
                "call_id": fc.id,
                "result": [{"type": "text", "text": json.dumps(output, ensure_ascii=False)}],
            })

        # tools, system_instruction, and generation_config are turn-scoped—re-send each turn.
        interaction = client.interactions.create(
            model=MODEL_ID,
            system_instruction=SYSTEM_INSTRUCTION,
            input=tool_results,
            tools=tools,
            generation_config=gen_config,
            previous_interaction_id=interaction.id,
        )

    return (interaction.output_text or "") + "\n\n*(Reached max workflow turns.)*"