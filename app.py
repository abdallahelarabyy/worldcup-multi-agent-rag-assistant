"""
Chat web page for the multi-agent assistant.

Run:  streamlit run app.py

Every chat is saved in chats/ (see chat_store.py) and listed in the sidebar
under "Previous chats", so it can be reopened and continued later.
"""
from datetime import date, timedelta

import groq
import streamlit as st

import chat_store
import config
from agents import StatsAgent
from assistant import WorldCupAssistant, load_vector_store, make_llm

st.set_page_config(page_title="World Cup Assistant", page_icon="⚽")


AGENT_ICONS = {"Router": "🧭", "Stats": "📊", "Research": "📚", "Guide": "💬", "Reviewer": "✅"}


@st.cache_resource   # load the vector database, the models and the sheet only once
def shared_resources():
    llm = make_llm()
    return dict(vector_store=load_vector_store(), llm=llm, stats_agent=StatsAgent(llm),
                router_llm=make_llm(config.ROUTER_MODEL), reviewer_llm=make_llm(config.REVIEWER_MODEL))


def new_bot(memory_type: str) -> WorldCupAssistant:
    return WorldCupAssistant(memory_type, **shared_resources())


# ---------------------------------------------------------------- chat history actions
def start_new_chat():
    st.session_state.update(chat_id=None, chat=[], bot=new_bot(st.session_state.memory_type))


def open_chat(chat_id: str):
    data = chat_store.load_chat(chat_id)
    bot = new_bot(data["memory_mode"])
    bot.memory.load_dict(data["memory"])          # restore what the assistant remembers
    st.session_state.update(chat_id=chat_id, chat=data["turns"], bot=bot,
                            memory_type=data["memory_mode"])


def delete_chat(chat_id: str):
    chat_store.delete_chat(chat_id)
    if st.session_state.chat_id == chat_id:
        start_new_chat()


def day_label(day: date) -> str:
    if day == date.today():
        return "Today"
    if day == date.today() - timedelta(days=1):
        return "Yesterday"
    return day.strftime("%d %b %Y")


def show_details(turn: dict):
    """The 'How I found this' box under an answer: which agents worked, and their sources."""
    steps = turn.get("steps", [])
    if steps:   # e.g.  🧭 Router → 📊 Stats → ✅ Reviewer
        st.caption("  →  ".join(f"{AGENT_ICONS.get(s['agent'], '🤖')} {s['agent']}" for s in steps))
    with st.expander("How I found this"):
        for s in steps:
            st.markdown(f"{AGENT_ICONS.get(s['agent'], '🤖')} **{s['agent']}** {s['did']}")
        if not steps and turn.get("standalone") and turn["standalone"] != turn.get("question"):
            st.markdown(f"**Searched for (rewritten with memory):** {turn['standalone']}")
        for src in turn.get("sources", []):
            st.markdown(f"**{src['title']}** · `{src['source']}`")
            st.caption(src["snippet"] + "...")
        if turn.get("summary"):
            st.markdown(f"**Memory summary:** {turn['summary']}")


# ---------------------------------------------------------------- session start
if "memory_type" not in st.session_state:
    st.session_state.memory_type = config.MEMORY_TYPE if config.MEMORY_TYPE in ("buffer", "summary") else "buffer"
if "use_reviewer" not in st.session_state:
    st.session_state.use_reviewer = config.USE_REVIEWER
if "bot" not in st.session_state:
    start_new_chat()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.button("➕ New chat", on_click=start_new_chat, width="stretch")
    st.radio("Memory type", ["buffer", "summary"], key="memory_type",
             help="buffer = full chat history; summary = recent messages + summary of older ones")

    st.toggle("✅ Reviewer agent (fact-check answers)", key="use_reviewer",
              help="An extra agent checks every answer against its sources before you see it.")

    st.subheader("Previous chats")
    chats = chat_store.list_chats()
    if not chats:
        st.caption("No saved chats yet. Ask a question and it will appear here.")
    last_day = None
    for c in chats:
        if c["updated"].date() != last_day:
            last_day = c["updated"].date()
            st.caption(day_label(last_day))
        left, right = st.columns([5, 1], vertical_alignment="center")
        left.button(c["title"], key=f"open_{c['id']}", on_click=open_chat, args=(c["id"],),
                    width="stretch",
                    type="primary" if c["id"] == st.session_state.chat_id else "secondary",
                    help=f"{c['updated']:%d %b %Y, %H:%M} · {c['questions']} question(s)")
        right.button("🗑", key=f"del_{c['id']}", on_click=delete_chat, args=(c["id"],),
                     help="Delete this chat")

    st.divider()
    st.markdown("**The agent team**\n"
                "- 🧭 **Router** picks who answers\n"
                "- 📊 **Stats** results table + pandas\n"
                "- 📚 **Research** searches the PDFs\n"
                "- 💬 **Guide** greetings & off-topic\n"
                "- ✅ **Reviewer** fact-checks")
    st.caption(f"Answers: {config.GROQ_MODEL}  \nRouter: {config.ROUTER_MODEL}  \n"
               f"Reviewer: {config.REVIEWER_MODEL}  \n"
               f"Embeddings: {config.EMBEDDING_MODEL}")
    st.markdown("**Try:**\n- How many times has Brazil won?\n- And Germany?\n"
                "- Who scored the winning goal in 2014?\n- What was the mascot that year?")

bot = st.session_state.bot
bot.memory.mode = st.session_state.memory_type   # switching memory type keeps the current chat
bot.use_reviewer = st.session_state.use_reviewer

# ---------------------------------------------------------------- chat
st.title("⚽ FIFA World Cup Assistant")
st.caption("A team of AI agents answering from Wikipedia PDFs and a Google Sheet, with conversation memory.")

for turn in st.session_state.chat:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn["role"] == "assistant":
            show_details(turn)

if question := st.chat_input("Ask about any World Cup from 1930 to 2026"):
    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("The agents are working..."):
            try:
                result = bot.ask(question)
            except groq.RateLimitError as e:
                st.session_state.chat.pop()   # forget the unanswered question
                st.error("The free Groq limit for one of the models is used up. Please try again "
                         "later.\n\n" + str(e.body.get("error", {}).get("message", e)
                                              if isinstance(e.body, dict) else e))
                st.stop()
        turn = {"role": "assistant", "content": result["answer"], "question": question,
                "standalone": result["standalone_question"], "summary": bot.memory.summary,
                "route": result["route"], "steps": result["steps"],
                "sources": [{"title": d.metadata["title"], "source": d.metadata["source"],
                             "snippet": d.page_content[:300]} for d in result["sources"]]}
        st.markdown(turn["content"])
        show_details(turn)
    st.session_state.chat.append(turn)

    # save after every answer
    if st.session_state.chat_id is None:
        st.session_state.chat_id = chat_store.new_id()
    chat_store.save_chat(st.session_state.chat_id, st.session_state.chat,
                         bot.memory.mode, bot.memory.to_dict())
    st.rerun()   # refresh the sidebar so the chat shows up in "Previous chats"
