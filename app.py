import streamlit as st
import os
import json
from openai import OpenAI

# --- Streamlit App ---
st.set_page_config(page_title="AI Research Workflow Engine", layout="wide")
st.title("AI Research Workflow Engine")
st.caption("Clarifying questions → goal planning → search loop → completeness evaluation → cited report")

# --- Retrieve OpenAI API Key from Streamlit Secrets ---
try:
    openai_api_key = st.secrets["openai"]["api_key"]
except Exception:
    st.error("OpenAI API key not found in Streamlit secrets. Please add it to .streamlit/secrets.toml or set it in the Streamlit Cloud secrets UI.")
    st.stop()

os.environ["OPENAI_API_KEY"] = openai_api_key
client = OpenAI()

# --- Configuration ---
MODEL = "gpt-4.1"
MODEL_MINI = "gpt-4.1-mini"
TOOLS = [{"type": "web_search"}]
MAX_RESEARCH_ITERATIONS = 5

developer_message = """
You are an expert research assistant.
You help convert broad topics into a clear research goal, gather evidence, evaluate completeness, and write cited reports.
"""

# --- Session State ---
def init_state():
    defaults = {
        "step": 0,
        "topic": "",
        "questions": [],
        "answers": [],
        "goal": "",
        "queries": [],
        "collected": [],
        "report": "",
        "iterations": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_state():
    for key in ["step", "topic", "questions", "answers", "goal", "queries", "collected", "report", "iterations"]:
        if key in ["questions", "answers", "queries", "collected"]:
            st.session_state[key] = []
        elif key in ["step", "iterations"]:
            st.session_state[key] = 0
        else:
            st.session_state[key] = ""


init_state()


def parse_json_response(text: str, fallback_message: str):
    try:
        return json.loads(text)
    except Exception as exc:
        st.error(f"{fallback_message}\n\nRaw response:\n{text}\n\nError: {exc}")
        st.stop()


def ask_clarifying_questions(topic):
    prompt = f"""
Ask 5 numbered clarifying questions about the topic: {topic}.
The goal of the questions is to understand the intended purpose, audience, scope, and expected output of the research.
Reply only with the questions.
"""
    clarify = client.responses.create(
        model=MODEL_MINI,
        input=prompt,
        instructions=developer_message,
    )
    questions = clarify.output[0].content[0].text.split("\n")
    return [q.strip() for q in questions if q.strip()]


def get_goal_and_queries(questions, answers, topic):
    prompt = f"""
Using the user answers {answers} to questions {questions}, write one clear research goal and 5 web search queries for the topic: {topic}.
Output valid JSON only in this format:
{{"goal": "...", "queries": ["q1", "q2", "q3", "q4", "q5"]}}
"""
    goal_and_queries = client.responses.create(
        model=MODEL,
        input=prompt,
        instructions=developer_message,
    )
    text = goal_and_queries.output[0].content[0].text
    plan = parse_json_response(text, "OpenAI returned invalid JSON while generating the research plan.")
    return plan["goal"], plan["queries"]


def run_search(q):
    web_search = client.responses.create(
        model=MODEL,
        input=f"search: {q}",
        instructions=developer_message,
        tools=TOOLS,
    )
    return {
        "query": q,
        "resp_id": web_search.output[1].id if len(web_search.output) > 1 else None,
        "research_output": web_search.output[1].content[0].text if len(web_search.output) > 1 else web_search.output[0].content[0].text,
    }


def evaluate(collected, goal):
    review = client.responses.create(
        model=MODEL,
        input=[
            {"role": "developer", "content": f"Research goal: {goal}"},
            {"role": "assistant", "content": json.dumps(collected)},
            {"role": "user", "content": "Does this information fully satisfy the goal? Answer Yes or No only."},
        ],
        instructions=developer_message,
    )
    return "yes" in review.output[0].content[0].text.lower()


def get_more_queries(collected, goal):
    more_searches = client.responses.create(
        model=MODEL,
        input=[
            {"role": "assistant", "content": f"Current data: {json.dumps(collected)}"},
            {"role": "user", "content": f"The current data has not met the goal: {goal}. Write 5 additional web searches as a JSON list."},
        ],
        instructions=developer_message,
    )
    text = more_searches.output[0].content[0].text
    queries = parse_json_response(text, "OpenAI returned invalid JSON while generating additional queries.")
    if isinstance(queries, dict):
        queries = queries.get("queries", [])
    if not isinstance(queries, list) or not queries:
        st.error(f"Expected a non-empty JSON list of queries. Raw response: {text}")
        st.stop()
    return queries[:5]


def write_report(goal, collected):
    report = client.responses.create(
        model=MODEL,
        input=[
            {
                "role": "developer",
                "content": (
                    f"Write a complete and detailed report about research goal: {goal}. "
                    "Cite sources inline using [n] and append a reference list mapping [n] to URL."
                ),
            },
            {"role": "assistant", "content": json.dumps(collected)},
        ],
        instructions=developer_message,
    )
    return report.output[0].content[0].text


# --- Streamlit App Flow ---
if st.session_state.step == 0:
    st.subheader("Step 1: Enter Research Topic")
    with st.form("topic_form"):
        topic = st.text_input("What topic do you want to research?")
        submitted = st.form_submit_button("Next")
    if submitted and topic:
        st.session_state.topic = topic
        st.session_state.step = 1
        st.rerun()

elif st.session_state.step == 1:
    st.subheader("Step 2: Clarifying Questions")
    if not st.session_state.questions:
        st.session_state.questions = ask_clarifying_questions(st.session_state.topic)
    with st.form("clarify_form"):
        answers = []
        for i, q in enumerate(st.session_state.questions):
            answers.append(st.text_input(f"Q{i + 1}: {q}"))
        submitted = st.form_submit_button("Next")
    if submitted and all(a.strip() for a in answers):
        st.session_state.answers = answers
        st.session_state.step = 2
        st.rerun()

elif st.session_state.step == 2:
    st.subheader("Step 3: Generate Research Plan")
    if not st.session_state.goal or not st.session_state.queries:
        goal, queries = get_goal_and_queries(
            st.session_state.questions,
            st.session_state.answers,
            st.session_state.topic,
        )
        st.session_state.goal = goal
        st.session_state.queries = queries
    st.write(f"**Research Goal:** {st.session_state.goal}")
    st.write("**Initial Web Search Queries:**")
    for q in st.session_state.queries:
        st.write(f"- {q}")
    if st.button("Start Research"):
        st.session_state.step = 3
        st.rerun()

elif st.session_state.step == 3:
    st.subheader("Step 4: Research in Progress")
    collected = st.session_state.collected
    queries = st.session_state.queries
    goal = st.session_state.goal

    with st.spinner("Running web searches and evaluating results..."):
        for iteration in range(MAX_RESEARCH_ITERATIONS):
            st.session_state.iterations = iteration + 1
            for q in queries:
                collected.append(run_search(q))
            if evaluate(collected, goal):
                break
            queries = get_more_queries(collected, goal)
        else:
            st.warning("Reached the maximum research iteration cap. Generating the best report from collected evidence.")

        st.session_state.collected = collected
        st.session_state.step = 4
        st.rerun()

elif st.session_state.step == 4:
    st.subheader("Step 5: Final Research Report")
    st.caption(f"Research iterations completed: {st.session_state.iterations}")
    if not st.session_state.report:
        with st.spinner("Writing final report..."):
            st.session_state.report = write_report(st.session_state.goal, st.session_state.collected)
    st.markdown(st.session_state.report, unsafe_allow_html=True)
    st.success("Research complete")
    if st.button("Start New Research"):
        reset_state()
        st.rerun()
