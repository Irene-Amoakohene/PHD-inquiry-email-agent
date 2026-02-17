import os
import re
import requests
import smtplib
import ssl
from difflib import SequenceMatcher
from urllib.parse import quote_plus, urljoin
from bs4 import BeautifulSoup
from email.message import EmailMessage
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")


def _normalize_text(value):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (value or "").lower())).strip()


def _school_tokens(school):
    drop_words = {
        "the",
        "of",
        "and",
        "at",
        "in",
        "university",
        "college",
        "school",
        "institute",
        "department",
        "faculty",
    }
    normalized = _normalize_text(school)
    return [token for token in normalized.split() if len(token) > 2 and token not in drop_words]


def _similarity(a, b):
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _token_overlap_score(tokens_a, tokens_b):
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return inter / union if union else 0.0


def _name_match_score(candidate_name, target_name):
    candidate_norm = _normalize_text(candidate_name)
    target_norm = _normalize_text(target_name)
    if not candidate_norm or not target_norm:
        return 0.0

    candidate_tokens = candidate_norm.split()
    target_tokens = target_norm.split()

    full_score = _similarity(candidate_norm, target_norm)
    token_score = _token_overlap_score(candidate_tokens, target_tokens)

    first_initial_bonus = 0.0
    if candidate_tokens and target_tokens and candidate_tokens[0][0] == target_tokens[0][0]:
        first_initial_bonus = 1.0

    score = (0.65 * full_score) + (0.25 * token_score) + (0.10 * first_initial_bonus)
    if candidate_tokens and target_tokens and candidate_tokens[-1] != target_tokens[-1]:
        score *= 0.45

    return score


def _school_match_score(affiliation, school):
    school_norm = _normalize_text(school)
    aff_norm = _normalize_text(affiliation)
    if not school_norm:
        return 1.0
    if not aff_norm:
        return 0.0

    full_score = _similarity(school_norm, aff_norm)
    school_tokens = _school_tokens(school)
    aff_tokens = aff_norm.split()
    token_score = _token_overlap_score(school_tokens, aff_tokens)
    contains_bonus = 1.0 if school_norm in aff_norm else 0.0
    return max((0.55 * full_score) + (0.35 * token_score) + (0.10 * contains_bonus), full_score)


def _filter_candidates_fuzzy(candidates, professor_name, school):
    if not candidates:
        return []

    school = (school or "").strip()
    has_school = bool(school)

    ranked = []
    for candidate in candidates:
        name_score = _name_match_score(candidate.get("name", ""), professor_name)
        school_score = _school_match_score(candidate.get("affiliation", ""), school)

        if has_school:
            passes = name_score >= 0.50 and school_score >= 0.35
            combined = (0.65 * name_score) + (0.35 * school_score)
        else:
            passes = name_score >= 0.55
            combined = name_score

        if not passes:
            continue

        ranked.append((combined, candidate))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [candidate for _, candidate in ranked]

def _google_headers():
    return {"User-Agent": "Mozilla/5.0"}

def find_professor_candidates(professor_name, school=""):
    professor_name = (professor_name or "").strip()
    school = (school or "").strip()
    if not professor_name:
        return []

    candidates = []
    seen = set()

    def add_candidate(name, profile_url, affiliation=""):
        if not profile_url:
            return
        user_match = re.search(r"[?&]user=([^&]+)", profile_url)
        user_id = user_match.group(1) if user_match else ""
        dedupe_key = user_id or profile_url or (name or "").lower()
        if dedupe_key in seen:
            return
        seen.add(dedupe_key)
        candidates.append(
            {
                "name": name or professor_name,
                "affiliation": affiliation,
                "profile_url": profile_url,
                "user_id": user_id,
            }
        )

    search_queries = []
    combined_query = " ".join(part for part in [professor_name, school] if part).strip()
    if combined_query:
        search_queries.append(combined_query)
    if professor_name not in search_queries:
        search_queries.append(professor_name)

    for query in search_queries:
        for start in (0, 10, 20):
            search_url = (
                "https://scholar.google.com/citations?hl=en&view_op=search_authors"
                f"&mauthors={quote_plus(query)}&astart={start}"
            )
            response = requests.get(search_url, headers=_google_headers(), timeout=20)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            cards = soup.select("div.gs_ai_t")

            if not cards:
                break

            for card in cards:
                name_anchor = card.select_one("h3.gs_ai_name a")
                if not name_anchor:
                    continue

                name = name_anchor.get_text(strip=True)
                href = name_anchor.get("href", "")
                profile_url = urljoin("https://scholar.google.com", href) if href else ""
                affiliation_tag = card.select_one("div.gs_ai_aff")
                affiliation = affiliation_tag.get_text(strip=True) if affiliation_tag else ""
                add_candidate(name, profile_url, affiliation)

    if candidates:
        for candidate in candidates:
            if candidate.get("affiliation"):
                continue
            profile_url = candidate.get("profile_url", "")
            if not profile_url:
                continue
            try:
                profile_response = requests.get(profile_url, headers=_google_headers(), timeout=20)
                profile_response.raise_for_status()
                profile_soup = BeautifulSoup(profile_response.text, "html.parser")
                affiliation_tag = profile_soup.select_one("div.gsc_prf_il")
                if affiliation_tag:
                    candidate["affiliation"] = affiliation_tag.get_text(strip=True)
            except Exception:
                pass

        fuzzy_filtered = _filter_candidates_fuzzy(candidates, professor_name, school)
        if fuzzy_filtered:
            return fuzzy_filtered
        return candidates if not school else []

    for query in search_queries:
        generic_search_url = f"https://scholar.google.com/scholar?hl=en&q={quote_plus(query)}"
        generic_response = requests.get(generic_search_url, headers=_google_headers(), timeout=20)
        generic_response.raise_for_status()
        generic_soup = BeautifulSoup(generic_response.text, "html.parser")

        for anchor in generic_soup.find_all("a", href=True):
            href = anchor.get("href", "")
            if "/citations?user=" not in href:
                continue
            profile_url = urljoin("https://scholar.google.com", href)
            name = anchor.get_text(strip=True) or professor_name
            add_candidate(name, profile_url, "")

    for candidate in candidates:
        profile_url = candidate.get("profile_url", "")
        if not profile_url:
            continue
        try:
            profile_response = requests.get(profile_url, headers=_google_headers(), timeout=20)
            profile_response.raise_for_status()
            profile_soup = BeautifulSoup(profile_response.text, "html.parser")
            affiliation_tag = profile_soup.select_one("div.gsc_prf_il")
            if affiliation_tag:
                candidate["affiliation"] = affiliation_tag.get_text(strip=True)
        except Exception:
            pass

    fuzzy_filtered = _filter_candidates_fuzzy(candidates, professor_name, school)
    if fuzzy_filtered:
        return fuzzy_filtered
    return candidates if not school else []

def _remove_duplicate_signature_lines(body, your_name):
    if not your_name:
        return body

    name_pattern = re.compile(rf"^\s*{re.escape(your_name)}\s*\.?\s*$", re.IGNORECASE)
    lines = body.splitlines()

    while lines and not lines[-1].strip():
        lines.pop()

    removed_name = False
    while lines and name_pattern.match(lines[-1]):
        lines.pop()
        removed_name = True
        while lines and not lines[-1].strip():
            lines.pop()

    if removed_name and lines and re.match(r"^\s*(sincerely|best|regards)\s*,?\s*$", lines[-1], re.IGNORECASE):
        lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()

    return "\n".join(lines).strip()

def search_agent(state):
    professor_name = state.get("professor_name", "").strip()
    school = state.get("school", "").strip()
    selected_profile_url = (state.get("selected_profile_url") or "").strip()

    if not professor_name:
        raise ValueError("Professor name is required to search Google Scholar.")

    profile_link = selected_profile_url
    if not profile_link:
        candidates = find_professor_candidates(professor_name, school)
        state["professor_candidates"] = candidates
        if not candidates:
            raise ValueError("No matching Google Scholar professor profile was found. Please try again with a more specific name or add school.")
        if len(candidates) > 1:
            raise ValueError("Multiple professor profiles found. Please select the intended professor profile.")
        profile_link = candidates[0].get("profile_url", "")

    recipient_name = professor_name or "Professor"
    titles = []

    if profile_link:
        profile_response = requests.get(profile_link, headers=_google_headers(), timeout=20)
        profile_response.raise_for_status()
        profile_soup = BeautifulSoup(profile_response.text, "html.parser")

        name_tag = profile_soup.find("div", id="gsc_prf_in")
        recipient_name = name_tag.get_text(strip=True) if name_tag else recipient_name
        titles = [a.get_text(strip=True) for a in profile_soup.find_all("a", class_="gsc_a_at") if a.get_text(strip=True)]

    if not titles:
        raise ValueError("Found a professor profile, but no publication titles were retrieved. Please try another profile.")

    state["publications"] = titles
    state["recipient_name"] = recipient_name
    state["selected_profile_url"] = profile_link
    return state

def summarize_agent(state):
    pubs = state.get("publications", [])
    prompt = f"Summarize the research focus from these publications: {pubs}"
    response = llm.invoke(prompt)
    state["research_summary"] = response.content
    return state

def topics_agent(state):
    pubs = state.get("publications", [])
    prompt = (
        "From these publication titles, infer all distinct research topics you can identify. "
        "Return a numbered list where each item is exactly one line in this format: "
        "<number>. <topic name>: <short summary>. "
        "Use a real topic name (for example: Supply Chain Management). "
        "Do not use placeholders like 'Topic', 'Topic Name', or generic labels. "
        "Do not add bullet subpoints, detailed explanations, or extra lines for any topic.\n"
        f"Titles: {pubs}"
    )
    response = llm.invoke(prompt)
    raw_topics = response.content
    concise_lines = [
        line.strip()
        for line in raw_topics.splitlines()
        if re.match(r"^\s*\d+\s*[\).:-]", line)
    ]

    simplified_lines = []
    for line in concise_lines:
        match = re.match(r"^\s*(\d+)\s*[\).:-]\s*(.*)$", line)
        if not match:
            continue
        number = match.group(1)
        content = match.group(2).strip()

        if ":" in content:
            first_part, remainder = content.split(":", 1)
            first_part = first_part.strip()
            remainder = remainder.strip()
        else:
            first_part, remainder = content, ""

        label_like = {
            "topic",
            "topic name",
            "research topic",
            "area",
            "theme",
        }
        normalized_first = re.sub(r"\s+", " ", first_part.lower()).strip(" -")

        if normalized_first in label_like and remainder:
            topic_name = remainder.split(":", 1)[0].strip()
        else:
            topic_name = first_part

        topic_name = re.sub(r"^(topic|topic name|research topic)\s*[-:]\s*", "", topic_name, flags=re.IGNORECASE).strip()

        if topic_name:
            simplified_lines.append(f"{number}. {topic_name}")

    state["topics_list"] = "\n".join(simplified_lines) if simplified_lines else ("\n".join(concise_lines) if concise_lines else raw_topics)
    return state

def topic_choice_agent(state):
    topics_list = state.get("topics_list", "")
    print("\nMichael's research topics (choose one number):\n")
    print(topics_list)

    available_numbers = []
    for line in topics_list.splitlines():
        match = re.match(r"^\s*(\d+)\s*[\).:-]", line)
        if match:
            num = int(match.group(1))
            if num not in available_numbers:
                available_numbers.append(num)

    selected_num = None
    while selected_num is None:
        raw = input("Enter one topic number (e.g. 1): ").strip()
        if raw.isdigit():
            num = int(raw)
            if not available_numbers or num in available_numbers:
                selected_num = num
                break
        print("Please enter one valid topic number from the list.")

    state["selected_topic_numbers"] = [selected_num]
    return state

def user_info_agent(state):
    print("\nEnter your details.")
    your_name = ""
    while not your_name:
        your_name = input("Your Name: ").strip()
        if not your_name:
            print("Name is required.")
    background = input("Your Background (optional): ").strip()

    receiver_email = ""
    while not receiver_email or "@" not in receiver_email:
        receiver_email = input("Recipient Email: ").strip()
        if not receiver_email or "@" not in receiver_email:
            print("A valid recipient email is required.")

    state["your_name"] = your_name
    state["background"] = background
    state["receiver_email"] = receiver_email
    return state

def email_draft_agent(state):
    summary = state.get("research_summary", "")
    recipient_name = state.get("recipient_name", "Professor")
    your_name = state.get("your_name", "")
    background = state.get("background", "")
    topics_list = state.get("topics_list", "")
    selected_nums = state.get("selected_topic_numbers", [])
    signature_lines = [line for line in [your_name] if line]
    signature_block = "\n".join(signature_lines)
    prompt = f"""Write a professional PhD inquiry email referencing this research summary:
{summary}
Address the recipient as {recipient_name}.
Emphasize the user's selected topics from the list below. The user selected these numbers: {selected_nums}.
The user's name is {your_name}. {('Their background is: ' + background + '.') if background else 'No background information was provided.'}
Topics list:
{topics_list}
Include a proper email greeting and close with a single valediction line: Sincerely,
Do not include sender identity lines, contact details, LinkedIn links, placeholders, or bracketed template text."""
    response = llm.invoke(prompt)
    body = response.content.strip()

    placeholders = [
        "[your name]",
        "[your contact information]",
        "[linkedin profile]",
        "[linkedin profile or personal website]",
    ]
    cleaned_lines = []
    for line in body.splitlines():
        lower_line = line.strip().lower()
        if any(token in lower_line for token in placeholders):
            continue
        cleaned_lines.append(line)

    cleaned_body = "\n".join(cleaned_lines).strip()
    cleaned_body = _remove_duplicate_signature_lines(cleaned_body, your_name)

    intro_line = f"My name is {your_name}."
    if your_name and background:
        intro_line = f"My name is {your_name} and I have a background in {background}."

    has_name_intro = False
    if your_name:
        has_name_intro = re.search(rf"\bmy\s+name\s+is\s+{re.escape(your_name)}\b", cleaned_body, re.IGNORECASE) is not None

    if your_name and not has_name_intro:
        body_lines = cleaned_body.splitlines()
        inserted = False

        for idx, line in enumerate(body_lines):
            if line.strip().lower().startswith("dear "):
                for j in range(idx + 1, len(body_lines)):
                    candidate = body_lines[j].strip()
                    if not candidate:
                        continue

                    sentence_end = re.search(r"[.!?]\s+", body_lines[j])
                    if sentence_end:
                        split_at = sentence_end.end()
                        first_sentence = body_lines[j][:split_at].rstrip()
                        rest = body_lines[j][split_at:].lstrip()
                        combined = f"{first_sentence} {intro_line}"
                        if rest:
                            combined = f"{combined} {rest}"
                        body_lines[j] = combined
                    else:
                        body_lines = body_lines[:j + 1] + [intro_line] + body_lines[j + 1:]

                    inserted = True
                    break
                break

        if not inserted:
            if body_lines:
                body_lines = [body_lines[0], "", intro_line] + body_lines[1:]
            else:
                body_lines = [intro_line]

        cleaned_body = "\n".join(body_lines).strip()

    has_signature_name = False
    if your_name:
        has_signature_name = re.search(
            rf"\b(sincerely|best|regards)\s*,?\s*\n+\s*{re.escape(your_name)}\b",
            cleaned_body,
            re.IGNORECASE,
        ) is not None

    state["email_draft"] = cleaned_body.strip() if has_signature_name else f"{cleaned_body}\n\n{signature_block}".strip()
    return state

def hitl_node(state):
    print("\nGenerated Email:\n")
    print(state["email_draft"])
    approval = input("\nApprove and send? (yes/no): ")
    state["approved"] = approval.lower() == "yes"
    return state

def email_sender(state):
    if not state.get("approved"):
        print("Email not sent.")
        return state

    sender = os.getenv("SENDER_EMAIL")
    receiver = (state.get("receiver_email") or "").strip()
    app_password = os.getenv("APP_PASSWORD")

    if not sender:
        raise ValueError("Missing SENDER_EMAIL environment variable.")
    if not receiver:
        raise ValueError("No recipient email provided. Please enter recipient_email in the app before sending.")
    if not app_password:
        raise ValueError("Missing APP_PASSWORD environment variable.")

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = receiver
    msg["Subject"] = "Prospective PhD Student Inquiry"
    msg.set_content(state["email_draft"])

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(sender, app_password)
        server.send_message(msg)

    print("Email sent successfully!")
    return state

workflow = StateGraph(dict)

workflow.add_node("search", search_agent)
workflow.add_node("summarize", summarize_agent)
workflow.add_node("topics", topics_agent)
workflow.add_node("topic_choice", topic_choice_agent)
workflow.add_node("user_info", user_info_agent)
workflow.add_node("draft", email_draft_agent)
workflow.add_node("hitl", hitl_node)
workflow.add_node("send", email_sender)

workflow.set_entry_point("search")

workflow.add_edge("search", "summarize")
workflow.add_edge("summarize", "topics")
workflow.add_edge("topics", "topic_choice")
workflow.add_edge("topic_choice", "user_info")
workflow.add_edge("user_info", "draft")
workflow.add_edge("draft", "hitl")
workflow.add_edge("hitl", "send")
workflow.add_edge("send", END)

app = workflow.compile()

if __name__ == "__main__":
    print("Enter target professor details for Google Scholar search.")

    professor_name = ""
    while not professor_name:
        professor_name = input("Professor Name: ").strip()
        if not professor_name:
            print("Professor name is required.")

    school = input("School/University (optional): ").strip()

    candidates = find_professor_candidates(professor_name, school)
    if not candidates:
        print("No matching Google Scholar professor profile found. Please try again with a different name or add school.")
        raise SystemExit(1)

    selected_profile_url = candidates[0]["profile_url"]
    if len(candidates) > 1:
        print("\nMultiple professor profiles found. Select one:")
        for idx, candidate in enumerate(candidates, start=1):
            aff = f" - {candidate['affiliation']}" if candidate.get("affiliation") else ""
            print(f"{idx}. {candidate['name']}{aff}")

        selected_idx = None
        while selected_idx is None:
            raw = input("Enter profile number: ").strip()
            if raw.isdigit():
                num = int(raw)
                if 1 <= num <= len(candidates):
                    selected_idx = num - 1
                    break
            print("Please enter a valid profile number.")

        selected_profile_url = candidates[selected_idx]["profile_url"]

    app.invoke({
        "professor_name": professor_name,
        "school": school,
        "selected_profile_url": selected_profile_url,
    })