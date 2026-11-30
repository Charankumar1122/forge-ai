"""Complete public frontend for ForgeAI."""
from __future__ import annotations

import os
import re
from pathlib import Path

import streamlit as st

from forgeai.chat import load_agent
from forgeai.factory import build

st.set_page_config(
    page_title="Meridian Policy Intelligence",
    page_icon=":material/support_agent:",
    layout="wide",
)

ALLOWED_EXTENSIONS = {"pdf", "txt", "md", "csv", "docx"}
PROJECT_ROOT = Path(os.environ.get("FORGEAI_PROJECT_ROOT", Path(__file__).resolve().parent)).resolve()
UPLOADS_ROOT = Path(os.environ.get("FORGEAI_UPLOADS_DIR", PROJECT_ROOT / "uploads")).resolve()
RUNS_ROOT = Path(os.environ.get("FORGEAI_RUNS_DIR", PROJECT_ROOT / "runs")).resolve()


@st.cache_resource(max_entries=8)
def get_agent(bundle: str):
    return load_agent(bundle)


def safe_name(name: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("._")
    return result or "my_agent"


def safe_upload_name(name: str) -> str:
    filename = Path(name).name
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("._")
    return filename or "document"


def agent_bundles() -> list[str]:
    return sorted(str(path.parent) for path in RUNS_ROOT.glob("*/agent/definition.json"))


st.markdown("""
<style>
[data-testid="stSidebar"] { min-width: 248px; }
[data-testid="stChatInput"] { border-radius: 14px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Meridian")
    st.caption("Policy Intelligence")
    st.divider()
    page = st.segmented_control(
        "Workspace",
        ["Overview", "Build", "Assistant"],
        selection_mode="single",
        default="Overview",
        label_visibility="collapsed",
    )
    st.divider()
    bundles = agent_bundles()
    st.caption(f"**Agents:** {len(bundles)}")
    model_ready = all((PROJECT_ROOT / "models" / name).exists() for name in (
        "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "llama-3.2-3b-instruct-q4_k_m.gguf",
    ))
    st.caption("**Runtime:** " + ("Local models" if model_ready else "Hosted model mode"))

st.title("Meridian Policy Intelligence")
st.caption("Grounded HR policy answers with auditable sources")

if page == "Overview":
    c1, c2, c3 = st.columns(3)
    c1.metric("Available agents", len(bundles), help="Agent bundles discovered from the runs directory")
    c2.metric("Runtime", "Online" if bundles else "Ready", help="Backend and retrieval runtime status")
    c3.metric("Model mode", "Hosted GGUF" if not model_ready else "Local GGUF")

    st.subheader("How it works")
    step1, step2, step3 = st.columns(3)
    step1.info("**1. Add evidence**\nUpload policy PDFs or text documents.")
    step2.info("**2. Build safely**\nForgeAI generates requirements, evaluations, and a grounded agent.")
    step3.info("**3. Ask questions**\nAnswers are checked against policy evidence and cited.")

    st.subheader("Available agent bundles")
    if bundles:
        for bundle in bundles:
            name = Path(bundle).parent.name
            st.markdown(f":material/check_circle: **{name}**  `{bundle}`")
    else:
        st.info("No agent bundles are available yet. Open Build to create one.")

elif page == "Build":
    st.subheader("Build a document-grounded agent")
    st.caption("Upload policy evidence, define the scope, and run the groundedness pipeline.")

    brief = st.text_area(
        "Brief",
        height=140,
        placeholder="Example: Answer leave, travel, expense, and working-hours questions for Meridian shore staff.",
    )
    files = st.file_uploader(
        "Policy documents",
        type=sorted(ALLOWED_EXTENSIONS),
        accept_multiple_files=True,
    )

    c1, c2, c3 = st.columns(3)
    max_iter = c1.number_input("Optimizer iterations", 0, 3, 3)
    tournament = c2.checkbox("Prompt tournament", True)
    max_minutes = c3.number_input("Time budget (minutes)", 0, 600, 0)
    run_name = st.text_input("Agent name", "meridian_hr")

    if st.button("Build agent", type="primary", width="stretch", disabled=not (brief and files)):
        run_name = safe_name(run_name)
        docs_dir = UPLOADS_ROOT / run_name / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)

        for uploaded in files:
            extension = Path(uploaded.name).suffix.lower().lstrip(".")
            if extension not in ALLOWED_EXTENSIONS:
                st.error(f"Unsupported file type: {uploaded.name}")
                st.stop()
            if uploaded.size > 20 * 1024 * 1024:
                st.error(f"Upload exceeds 20 MB: {uploaded.name}")
                st.stop()
            (docs_dir / safe_upload_name(uploaded.name)).write_bytes(uploaded.getvalue())

        started = st.status(":shimmer[Starting ForgeAI build]", expanded=True)
        lines = []

        def log(message: str) -> None:
            lines.append(message)
            started.write("\n".join(lines[-12:]))

        try:
            build(
                brief,
                str(docs_dir),
                str(RUNS_ROOT / run_name),
                "none",
                None,
                None,
                None,
                int(max_iter),
                0.9,
                tournament,
                "auto",
                None,
                (max_minutes * 60) or None,
                log=log,
            )
            started.update(label="Agent build completed", state="complete")
            st.success("The agent bundle is ready.", icon=":material/check_circle:")
            report = RUNS_ROOT / run_name / "report.md"
            if report.exists():
                with st.expander("Build quality report", expanded=True):
                    st.markdown(report.read_text(encoding="utf-8"))
        except Exception as exc:
            started.update(label="Agent build failed", state="error")
            st.error("The agent could not be built.")
            st.caption(f"Error: {type(exc).__name__}: {exc}")

else:
    st.subheader("Policy assistant")
    bundles = agent_bundles()

    if not bundles:
        st.info("No agent bundle is available. Open Build to create one.")
    else:
        labels = {bundle: Path(bundle).parent.name for bundle in bundles}
        selected = st.selectbox("Agent", bundles, format_func=lambda value: labels[value])

        if st.session_state.get("bundle") != selected:
            st.session_state.update(bundle=selected, agent=get_agent(selected), history=[])

        agent = st.session_state["agent"]
        history = st.session_state["history"]

        st.caption(f"Scope: {agent.d['name']} · Evidence-grounded · Tools: {agent.tool_names or 'none'}")

        if not history:
            st.pills(
                "Suggested questions",
                [
                    "How many annual leave days do full-time shore staff receive?",
                    "What are the standard working hours?",
                    "How should I submit an expense claim?",
                    "What is the travel and mileage policy?",
                ],
                selection_mode="single",
                key="suggestions",
            )

        for item in history:
            with st.chat_message("user"):
                st.write(item["question"])
            with st.chat_message("assistant", avatar=":material/support_agent:"):
                st.write(item["response"]["answer"])
                sources = item["response"].get("sources", [])
                if sources:
                    st.caption("Sources: " + " · ".join(sources))

        prompt = st.chat_input("Ask about leave, travel, expenses, or working hours", submit_mode="disable")
        if prompt:
            with st.chat_message("user"):
                st.write(prompt)
            with st.chat_message("assistant", avatar=":material/support_agent:"):
                with st.status(":shimmer[Retrieving policy evidence]", type="compact") as status:
                    result = agent.respond(
                        prompt,
                        [(item["question"], item["response"]["answer"]) for item in history],
                    )
                    status.update(label="Evidence check complete", state="complete")
                st.write(result["answer"])
                sources = result.get("sources", [])
                if sources:
                    st.caption("Sources: " + " · ".join(sources))
                elif result.get("refused"):
                    st.caption("No policy source claimed for this refusal.")
            history.append({"question": prompt, "response": result})
            st.session_state.history = history
