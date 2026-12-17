"""
The team of agents. Each agent is a small class with ONE job and its own prompt.

    Router    - reads the question (+ memory), rewrites follow-ups, and picks who answers
    Stats     - answers from the results table (Google Sheet); pandas does the counting
    Research  - answers from the Wikipedia PDFs (FAISS search = RAG)
    Guide     - greetings, "what can you do?", questions about the chat, off-topic questions
    Reviewer  - fact-checks the draft answer against the evidence before the user sees it

Stats and Guide can say "HANDOFF" when they cannot answer; the question then goes to Research.
The orchestrator that runs the team is in assistant.py.
"""
from typing import Literal

import groq
import pandas as pd
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field

import config
from build_index import load_sheet

HANDOFF = "HANDOFF"   # the word an agent replies with to pass the question on to Research

SCOPE = ("the men's FIFA World Cup tournaments from 1930 to 2026. My knowledge comes only from "
         "the English Wikipedia article about each tournament and a results table (host, "
         "winner, runner-up, final score, venue, attendance and top scorer of every final)")


def history_text(history: list) -> str:
    return "\n".join(f"{m.type}: {m.content}" for m in history) or "(no earlier messages)"


# ================================================================ 1. Router
ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the Router of a FIFA World Cup assistant. Do two things.\n"
     "1. Rewrite the user's latest message as a complete standalone question, replacing words "
     "like 'they', 'that year', 'him' with what they refer to in the chat history. If it is "
     "already standalone, keep it unchanged.\n"
     "2. Choose the ONE agent that should answer:\n"
     "   STATS    - the answer is in the results table: winner, runner-up, final score, final "
     "venue, attendance, host country or top scorer of a tournament, or counting / comparing / "
     "ranking across tournaments (how many titles, which team most, highest attendance...).\n"
     "   RESEARCH - any other World Cup detail from the tournament articles: matches before the "
     "final, who scored in a match, awards, mascots, balls, players, coaches, format, number of "
     "teams, stadiums, controversies.\n"
     "   CHAT     - greetings, questions about the assistant itself, questions about this "
     "conversation (e.g. 'what did I ask first?'), or anything that is NOT about the men's FIFA "
     "World Cup.\n"
     "If the results table can answer it, always choose STATS, even when finding the year takes "
     "a step (e.g. 'when Brazil last won').\n\n"
     "Examples:\n"
     "- Who was the top scorer at the 1986 World Cup? -> STATS\n"
     "- Who was the top scorer when Brazil last won the World Cup? -> STATS\n"
     "- Which country has lost the most finals? -> STATS\n"
     "- Where was the 1966 final played? -> STATS\n"
     "- Who scored the goals in the 1966 final? -> RESEARCH\n"
     "- Who won the Golden Ball in 2018? -> RESEARCH\n"
     "- Which teams reached the 1990 semi-finals? -> RESEARCH\n"
     "- What did I ask you before? -> CHAT\n"
     "- Who won the Euro 2024? -> CHAT"),
    MessagesPlaceholder("history"),
    ("human", "Latest message: {question}"),
])


class RouterDecision(BaseModel):
    """The Router's reply. The LLM must fill in exactly these two fields (structured output)."""
    question: str = Field(description="the latest message rewritten as a standalone question")
    route: Literal["STATS", "RESEARCH", "CHAT"] = Field(description="the agent that should answer")


class RouterAgent:
    name, icon = "Router", "🧭"

    def __init__(self, llm):
        # with_structured_output makes the LLM return a RouterDecision instead of free text
        self.chain = ROUTER_PROMPT | llm.with_structured_output(RouterDecision, method="json_schema")

    def run(self, question: str, history: list) -> tuple[str, str]:
        for _ in range(3):   # the small model rarely sends a badly formed reply: just try again
            try:
                decision = self.chain.invoke({"history": history, "question": question})
                return decision.route, decision.question.strip() or question
            except groq.BadRequestError:
                continue
        return "RESEARCH", question   # still failing -> the safest choice


# ================================================================ 2. Stats
STATS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the Stats agent of a FIFA World Cup assistant. Answer the question using ONLY the "
     "results table and the pre-computed counts below. The counts were calculated with pandas, so "
     "trust them instead of counting yourself. West Germany (1950-1990) and Germany are the same "
     "team for FIFA: when asked about Germany, add both and say so. Be concise and specific "
     "(names, years, scores).\n"
     "If the table cannot answer the question, reply with exactly the word " + HANDOFF + ".\n\n"
     "{table}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


class StatsAgent:
    name, icon = "Stats", "📊"

    def __init__(self, llm):
        self.llm = llm
        try:
            df, self.source = load_sheet()            # the Google Sheet (or the local CSV)
        except Exception:                             # offline -> use the local copy
            df, self.source = pd.read_csv(config.SHEET_CSV), config.SHEET_CSV.name
        self.table = self.describe(df)

    @staticmethod
    def describe(df: pd.DataFrame) -> str:
        """The whole table + counts computed with pandas (LLMs are bad at counting)."""
        def counts(series: pd.Series) -> str:
            return ", ".join(f"{team} {n}" for team, n in series.value_counts().items())

        finals = pd.concat([df["Winners"], df["Runners-up"]])
        return ("RESULTS TABLE (one row per World Cup):\n" + df.to_csv(index=False)
                + "\nPRE-COMPUTED COUNTS:\n"
                + f"- Titles won: {counts(df['Winners'])}\n"
                + f"- Finals lost (runner-up): {counts(df['Runners-up'])}\n"
                + f"- Finals played: {counts(finals)}\n"
                + f"- Tournaments hosted: {counts(df['Host'])}\n"
                + f"- Number of tournaments in the table: {len(df)} "
                + f"({df['Year'].min()}-{df['Year'].max()})")

    def run(self, question: str, history: list) -> tuple[str, list[Document]]:
        answer = (STATS_PROMPT | self.llm).invoke(
            {"table": self.table, "history": history, "question": question}).content.strip()
        evidence = Document(page_content=self.table,
                            metadata={"source": self.source, "title": "Results table + pandas counts"})
        return answer, [evidence]


# ================================================================ 3. Research (RAG)
RESEARCH_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the Research agent of the FIFA World Cup Knowledge Assistant. You cover " + SCOPE + ". "
     "Answer using ONLY the context below and the conversation so far - never use outside "
     "knowledge and never invent facts. Be concise and specific (names, years, scores).\n\n"
     "Never reply with just \"I don't know\". When you cannot answer, explain in 2-3 short "
     "sentences:\n"
     "- If the question is NOT about the men's FIFA World Cup: say politely that it is outside "
     "your scope, explain what you cover and suggest a World Cup question you can answer.\n"
     "- If it IS about the World Cup but the answer is not in the context: say this detail is not "
     "in your sources and explain why (for example, your data stops at the 2026 tournament, or the "
     "Wikipedia articles you were built from do not mention it), then offer related information "
     "you do have.\n\nContext:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


class ResearchAgent:
    name, icon = "Research", "📚"

    def __init__(self, llm, store):
        self.llm, self.store = llm, store

    def run(self, question: str, history: list) -> tuple[str, list[Document]]:
        docs = self.store.similarity_search(question, k=config.TOP_K)
        context = "\n\n---\n\n".join(d.page_content for d in docs)
        answer = (RESEARCH_PROMPT | self.llm).invoke(
            {"context": context, "history": history, "question": question}).content.strip()
        return answer, docs


# ================================================================ 4. Guide
GUIDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the Guide of the FIFA World Cup Knowledge Assistant. You cover " + SCOPE + ". "
     "You handle three kinds of messages:\n"
     "- Greetings or 'what can you do?': introduce yourself and your scope in a few sentences and "
     "suggest two example questions.\n"
     "- Questions about this conversation (e.g. 'what was my first question?'): answer from the "
     "chat history.\n"
     "- Questions that are NOT about the men's FIFA World Cup (other sports, club football, the "
     "Women's World Cup, the Euros, general knowledge, coding...): say politely that it is outside "
     "your scope, explain what you cover and suggest a World Cup question you can answer.\n"
     "Never answer facts from your own knowledge. If the message is actually a question about a "
     "men's World Cup fact, reply with exactly the word " + HANDOFF + "."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


class GuideAgent:
    name, icon = "Guide", "💬"

    def __init__(self, llm):
        self.llm = llm

    def run(self, question: str, history: list) -> tuple[str, list[Document]]:
        answer = (GUIDE_PROMPT | self.llm).invoke({"history": history, "question": question}).content
        return answer.strip(), []


# ================================================================ 5. Reviewer
REVIEWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the Reviewer (fact-checker) of a FIFA World Cup assistant. Check the draft answer "
     "against the evidence and the conversation. You look for ONE problem only: a name, year, "
     "score or number that is wrong or not supported by them. Style, length and missing details "
     "are NOT problems. An explanation that something is outside the assistant's scope or not in "
     "its sources is correct - approve it.\n"
     "- If you find no wrong or unsupported fact, reply with exactly: APPROVED\n"
     "- Otherwise reply with the corrected answer only (no comments about the review): fix or "
     "remove the wrong facts and keep everything else from the draft as it is."),
    ("human", "Conversation so far:\n{history}\n\nEvidence:\n{evidence}\n\n"
              "Question: {question}\n\nDraft answer:\n{draft}"),
])


class ReviewerAgent:
    name, icon = "Reviewer", "✅"

    def __init__(self, llm):
        self.llm = llm

    def run(self, question: str, draft: str, evidence: list[Document], history: list) -> tuple[str, bool]:
        """Returns (final answer, approved?)."""
        reply = (REVIEWER_PROMPT | self.llm).invoke({
            "history": history_text(history), "question": question, "draft": draft,
            "evidence": "\n\n---\n\n".join(d.page_content for d in evidence),
        }).content.strip()
        if not reply or reply.upper().startswith("APPROVED"):
            return draft, True
        return reply, False
