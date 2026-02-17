# LangGraph Multi-Agent PhD Email System 

This project implements a professional agentic workflow using LangGraph with four agents. The application helps prospective PhD students generate personalized inquiry emails from a professor’s Google Scholar profile.

## Agents Included
- SearchAgent (BS4 scraping)
- ResearchSummaryAgent (LLM reasoning)
- EmailDraftAgent (LLM drafting)
- HITLApprovalNode (Human-in-the-loop)
- EmailSenderNode (SMTP Gmail)

## Highlights

> **What this app does**
- Finds professor profiles from Google Scholar (generated from professor name and optional school/university)
- If multiple professor profiles are found, you can select the correct one before topics are loaded.
- If no profile is found, the app shows a failure message so you can try again.
- Extracts publication titles and infers key research topics
- Drafts a tailored inquiry email based on selected topic(s)
- Allows edit + approval before sending via SMTP

## How the Platform Works

1. Enter professor name (and optionally school/university).
2. Click **Find Professor Profiles**.
3. Select the correct matched profile.
4. Load topics inferred from publication history.
5. Choose a research topic.
6. Enter your details:
   - Your name (required)
   - Your background (optional)
7. Generate and edit email draft.
8. Enter recipient email, approve, and send.


## 🚀 Setup Using uv

1. Install uv (if not installed):
   pip install uv

2. Create virtual environment and install dependencies:
   uv venv
   uv pip install -e .

3. Copy .env.template to .env and fill in your keys.

4. Run the system:
   uv run python main.py

5. Run the Streamlit app:
   uv run app

   Alternative (also works):
   uv run python -m streamlit run streamlit_app.py

## Architecture

Search → Summarize → Topics → Topic Choice → User Info → Draft → HITL → Send

Built using:
- LangGraph (workflow orchestration)
- OpenAI API (reasoning)
- BeautifulSoup (scraping)
- SMTP Gmail (execution)