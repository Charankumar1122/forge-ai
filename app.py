"""ForgeAI Streamlit application."""
from pathlib import Path

import streamlit as st

from forgeai.chat import load_agent
from forgeai.factory import build

st.set_page_config(page_title="Meridian HR Policy Assistant", page_icon=":material/support_agent:", layout="wide")

st.title("Meridian HR Policy Assistant")
st.caption("Evidence-grounded answers from Meridian Marine Services policy documents")

build_tab, chat_tab = st.tabs(["Build an agent", "Policy assistant"])

with build_tab:
    brief = st.text_area("One-paragraph brief", height=120)
    files = st.file_uploader("Policy documents", accept_multiple_files=True)
    c1, c2, c3 = st.columns(3)
    max_iter = c1.number_input("Maximum optimizer iterations", 0, 3, 3)
    tournament = c2.checkbox("Prompt tournament", True)
    max_minutes = c3.number_input("Time budget (minutes, 0 = none)", 0, 600, 0)
    name = st.text_input("Run name", "my_agent")

    if st.button("Build agent", type="primary", disabled=not (brief and files)):
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name).strip("._") or "my_agent"
        docs_dir = Path("uploads") / safe_name / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        for uploaded in files:
            (docs_dir / uploaded.name).write_bytes(uploaded.getvalue())

        box = st.container(border=True)
        lines = []

        def log(message):
            lines.append(message)
            box.code("\n".join(lines[-25:]))

        try:
            build(brief, str(docs_dir), f"runs/{safe_name}", "none", None, None, None,
                  int(max_iter), 0.9, tournament, "auto", None,
                  (max_minutes * 60) or None, log=log)
            st.success("Agent build completed.")
        except Exception as exc:
            st.error("The agent could not be built. Check the server log for details.")
            st.caption(f"Error: {type(exc).__name__}: {exc}")

        report = Path("runs") / safe_name / "report.md"
        if report.exists():
            st.markdown(report.read_text(encoding="utf-8"))

with chat_tab:
    bundles = sorted(str(path.parent) for path in Path("runs").glob("*/agent/definition.json"))
    if not bundles:
        st.info("No agent is available yet. Build an agent or use an existing run.")
    else:
        pick = st.selectbox("Agent bundle", bundles)
        if st.session_state.get("bundle") != pick:
            st.session_state.update(bundle=pick, agent=load_agent(pick), history=[])

        agent = st.session_state["agent"]
        history = st.session_state["history"]

        for item in history:
            st.chat_message("user").write(item["question"])
            st.chat_message("assistant").write(item["response"]["answer"])

        prompt = st.chat_input("Ask a policy question")
        if prompt:
            st.chat_message("user").write(prompt)
            result = agent.respond(prompt, [(item["question"], item["response"]["answer"]) for item in history])
            st.chat_message("assistant").write(result["answer"])
            history.append({"question": prompt, "response": result})
            st.session_state.history = history
