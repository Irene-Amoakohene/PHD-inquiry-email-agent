import re
import streamlit as st

from main import (
    email_draft_agent,
    email_sender,
    find_professor_candidates,
    search_agent,
    summarize_agent,
    topics_agent,
)


def parse_topic_lines(topics_text: str):
    topic_options = []
    for line in topics_text.splitlines():
        match = re.match(r"^\s*(\d+)\s*[\).:-]\s*(.+)$", line.strip())
        if match:
            topic_options.append((int(match.group(1)), match.group(2).strip()))
    return topic_options


st.set_page_config(page_title="PhD Email Agent", page_icon="📧", layout="centered")
st.title("PhD Inquiry Email Agent")
st.caption("Generate a personalized PhD inquiry email from professor research topics.")


def reset_search_flow():
    st.session_state.workflow_state = {}
    st.session_state.topic_options = []
    st.session_state.email_draft = ""
    st.session_state.professor_candidates = []
    st.session_state.recipient_email_input = ""
    st.session_state.professor_name_input = ""
    st.session_state.school_input = ""
    st.session_state.your_name_input = ""
    st.session_state.your_background_input = ""

if "workflow_state" not in st.session_state:
    st.session_state.workflow_state = {}
if "topic_options" not in st.session_state:
    st.session_state.topic_options = []
if "email_draft" not in st.session_state:
    st.session_state.email_draft = ""
if "professor_candidates" not in st.session_state:
    st.session_state.professor_candidates = []
if "recipient_email_input" not in st.session_state:
    st.session_state.recipient_email_input = ""
if "professor_name_input" not in st.session_state:
    st.session_state.professor_name_input = ""
if "school_input" not in st.session_state:
    st.session_state.school_input = ""
if "your_name_input" not in st.session_state:
    st.session_state.your_name_input = ""
if "your_background_input" not in st.session_state:
    st.session_state.your_background_input = ""

if st.button("Start New Search"):
    reset_search_flow()
    st.rerun()

professor_name_input = st.text_input("Professor name", key="professor_name_input")
school_input = st.text_input("School/University (optional)", key="school_input")

if st.button("Find Professor Profiles"):
    if not professor_name_input.strip():
        st.error("Please enter professor name.")
    else:
        try:
            candidates = find_professor_candidates(professor_name_input.strip(), school_input.strip())
            st.session_state.professor_candidates = candidates
            st.session_state.topic_options = []
            st.session_state.email_draft = ""
            st.session_state.workflow_state = {}

            if not candidates:
                st.error("Professor profile not found on Google Scholar. Please try again with a different spelling or add school.")
            else:
                st.session_state.workflow_state = {
                    "professor_name": professor_name_input.strip(),
                    "school": school_input.strip(),
                }
                st.success(f"Found {len(candidates)} matching professor profile(s). Select one and load topics.")
        except Exception as exc:
            st.session_state.workflow_state = {}
            st.session_state.professor_candidates = []
            st.session_state.topic_options = []
            st.error(f"Failed to search Google Scholar: {exc}")

if st.session_state.professor_candidates:
    candidates = st.session_state.professor_candidates
    selected_idx = st.selectbox(
        "Select professor profile",
        options=list(range(len(candidates))),
        format_func=lambda i: f"{candidates[i].get('name', 'Professor')}"
        + (f" — {candidates[i].get('affiliation', '')}" if candidates[i].get("affiliation") else ""),
    )

    if st.button("Load Selected Professor Topics"):
        with st.spinner("Fetching publications and generating topics..."):
            try:
                selected = candidates[selected_idx]
                state = {
                    "professor_name": professor_name_input.strip(),
                    "school": school_input.strip(),
                    "selected_profile_url": selected.get("profile_url", ""),
                }
                state = search_agent(state)
                state = summarize_agent(state)
                state = topics_agent(state)

                st.session_state.workflow_state = state
                st.session_state.topic_options = parse_topic_lines(state.get("topics_list", ""))
                st.session_state.email_draft = ""
            except Exception as exc:
                st.error(f"Failed to load topics for selected professor. Please try again: {exc}")

state = st.session_state.workflow_state
recipient_name = state.get("recipient_name", "Professor")

if state.get("publications"):
    st.success(f"Loaded topics for {recipient_name}.")

if st.session_state.topic_options:
    display_options = [f"{num}. {topic}" for num, topic in st.session_state.topic_options]
    selected_display = st.selectbox("Choose one research topic", display_options)
    selected_num = int(selected_display.split(".", 1)[0].strip())

    your_name = st.text_input("Your name", key="your_name_input")
    your_background = st.text_input("Your background (optional)", key="your_background_input")

    if st.button("Generate Email Draft"):
        if not your_name.strip():
            st.error("Please enter your name.")
        else:
            state["your_name"] = your_name.strip()
            state["background"] = your_background.strip()
            state["selected_topic_numbers"] = [selected_num]
            state = email_draft_agent(state)
            st.session_state.workflow_state = state
            st.session_state.email_draft = state.get("email_draft", "")

if st.session_state.email_draft:
    st.subheader("Generated Email")
    edited_email = st.text_area(
        "Review and edit before sending",
        value=st.session_state.email_draft,
        height=360,
    )
    st.session_state.workflow_state["email_draft"] = edited_email

    receiver_email = st.text_input("Recipient email", key="recipient_email_input")
    st.session_state.workflow_state["receiver_email"] = receiver_email.strip()

    approve_send = st.checkbox("Approve and send email")
    if st.button("Send Email"):
        if not approve_send:
            st.error("Please approve before sending.")
        elif not receiver_email.strip() or "@" not in receiver_email.strip():
            st.error("Please enter a valid recipient email.")
        else:
            try:
                st.session_state.workflow_state["approved"] = True
                email_sender(st.session_state.workflow_state)
                st.success("Email sent successfully.")
            except Exception as exc:
                st.error(f"Failed to send email: {exc}")

if state.get("publications") and not st.session_state.topic_options:
    st.warning("No topics were parsed. Try loading topics again.")
