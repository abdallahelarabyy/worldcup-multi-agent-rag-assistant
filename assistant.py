"""
STEP 3 + 4 - The multi-agent RAG assistant with conversation memory.

How one question is answered (see agents.py for the agents):
  1. Router    - rewrites a follow-up like "who was their captain?" into a standalone
                 question using the memory, and picks the agent that should answer
  2. Answer    - Stats (results table), Research (PDF search) or Guide (chat / off-topic)
                 writes a draft. Stats and Guide can hand off to Research if they can't answer.
  3. Review    - the Reviewer fact-checks the draft against the evidence (can be turned off)
  4. Remember  - the question and final answer are saved in memory

Run in the terminal:  python assistant.py
"""
import groq
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import config
from agents import HANDOFF, GuideAgent, ResearchAgent, ReviewerAgent, RouterAgent, StatsAgent
from build_index import get_embeddings

# ---------------------------------------------------------------- memory
SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Summarise the conversation below in a few sentences. First list the user's "
               "questions in the order they were asked (quote them), then the key facts from the "
               "answers. Keep every name, year, team and number that was mentioned."),
    ("human", "Previous summary:\n{summary}\n\nNew messages:\n{messages}"),
])


class ChatMemory:
    """
    buffer  : keeps every message of the session (full history).
    summary : keeps the last few messages word-for-word and squeezes older ones
              into a running summary written by the LLM (for long chats).
    """

    def __init__(self, llm, mode: str = "buffer", keep_last: int = config.SUMMARY_KEEP_LAST):
        self.llm, self.mode, self.keep_last = llm, mode, keep_last
        self.messages = []   # HumanMessage / AIMessage objects
        self.summary = ""

    def add(self, question: str, answer: str) -> None:
        self.messages += [HumanMessage(question), AIMessage(answer)]
        if self.mode == "summary" and len(self.messages) > self.keep_last:
            old, self.messages = self.messages[:-self.keep_last], self.messages[-self.keep_last:]
            old_text = "\n".join(f"{m.type}: {m.content}" for m in old)
            chain = SUMMARY_PROMPT | self.llm
            self.summary = chain.invoke({"summary": self.summary or "(none)",
                                         "messages": old_text}).content

    def history(self) -> list:
        """What the LLM sees as 'the conversation so far'."""
        if self.summary:
            return [SystemMessage(f"Summary of the earlier conversation: {self.summary}")] + self.messages
        return list(self.messages)

    def clear(self) -> None:
        self.messages, self.summary = [], ""

    def to_dict(self) -> dict:
        """Plain data, so the memory can be saved with the chat (see chat_store.py)."""
        return {"summary": self.summary,
                "messages": [{"role": m.type, "content": m.content} for m in self.messages]}

    def load_dict(self, data: dict) -> None:
        self.summary = data.get("summary", "")
        self.messages = [HumanMessage(m["content"]) if m["role"] == "human" else AIMessage(m["content"])
                         for m in data.get("messages", [])]


# ---------------------------------------------------------------- assistant
def load_vector_store():
    return FAISS.load_local(str(config.INDEX_DIR), get_embeddings(),
                            allow_dangerous_deserialization=True)  # safe: we built this file ourselves


def make_llm(model: str = config.GROQ_MODEL):
    if not config.GROQ_API_KEY:
        raise SystemExit("GROQ_API_KEY is missing. Copy .env.example to .env and paste your key.")
    extra = {}
    if "gpt-oss" in model:   # reasoning model: keep its thinking short and fast
        extra["reasoning_effort"] = "low"
    if "qwen3" in model:     # reasoning model: answer directly, no thinking text
        extra["reasoning_effort"] = "none"
    return ChatGroq(model=model, api_key=config.GROQ_API_KEY,
                    temperature=0, max_retries=6, **extra)


class WorldCupAssistant:
    """The orchestrator: runs the team of agents for every question."""

    def __init__(self, memory_type: str = config.MEMORY_TYPE, vector_store=None, llm=None,
                 router_llm=None, reviewer_llm=None, stats_agent=None,
                 use_reviewer: bool = config.USE_REVIEWER):
        self.llm = llm or make_llm()                                        # writes the answers
        self.router_llm = router_llm or make_llm(config.ROUTER_MODEL)
        self.reviewer_llm = reviewer_llm or make_llm(config.REVIEWER_MODEL)
        self.store = vector_store or load_vector_store()
        self.memory = ChatMemory(self.llm, mode=memory_type)
        self.use_reviewer = use_reviewer

        self.router = RouterAgent(self.router_llm)
        self.answerers = {"STATS": stats_agent or StatsAgent(self.llm),
                          "RESEARCH": ResearchAgent(self.llm, self.store),
                          "CHAT": GuideAgent(self.llm)}
        self.reviewer = ReviewerAgent(self.reviewer_llm)

    def ask(self, question: str) -> dict:
        history = self.memory.history()
        steps = []   # what each agent did - shown under the answer in the app

        # 1. Router: rewrite the follow-up and choose an agent
        route, standalone = self.router.run(question, history)
        router_choice = route
        steps.append({"agent": "Router", "did": f"sent it to {route}"
                      + (f" · searched for: {standalone}" if standalone != question else "")})

        # 2. The chosen agent writes a draft (Stats / Guide hand off to Research if they can't)
        agent = self.answerers[route]
        draft, sources = agent.run(standalone, history)
        if draft.strip().upper().startswith(HANDOFF) and route != "RESEARCH":
            steps.append({"agent": agent.name, "did": "could not answer → handed off to Research"})
            route, agent = "RESEARCH", self.answerers["RESEARCH"]
            draft, sources = agent.run(standalone, history)
        steps.append({"agent": agent.name, "did": "wrote the answer"
                      + (f" from {len(sources)} source(s)" if sources else "")})

        # 3. Reviewer: fact-check answers that are based on evidence
        answer = draft
        if self.use_reviewer and sources:
            try:
                answer, approved = self.reviewer.run(standalone, draft, sources, history)
                steps.append({"agent": "Reviewer", "did": "approved the answer" if approved
                              else "corrected the answer"})
            except groq.RateLimitError:   # the reviewer is optional: skip it instead of failing
                steps.append({"agent": "Reviewer", "did": "skipped (its model's free limit is used up)"})

        # 4. Remember
        self.memory.add(question, answer)
        return {"answer": answer, "standalone_question": standalone, "sources": sources,
                "route": route, "router_choice": router_choice, "steps": steps, "draft": draft}


# ---------------------------------------------------------------- terminal chat
def main():
    bot = WorldCupAssistant()
    print(f"World Cup Assistant - multi-agent (answers: {config.GROQ_MODEL}, router: "
          f"{config.ROUTER_MODEL}, reviewer: {config.REVIEWER_MODEL}, "
          f"{bot.memory.mode} memory, reviewer {'on' if bot.use_reviewer else 'off'})")
    print("Commands: /history  /reset  /exit\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question == "/exit":
            break
        if question == "/reset":
            bot.memory.clear()
            print("(memory cleared)\n")
            continue
        if question == "/history":
            for m in bot.memory.history():
                print(f"  {m.type}: {m.content[:120]}")
            print()
            continue
        result = bot.ask(question)
        for step in result["steps"]:
            print(f"  [{step['agent']}] {step['did']}")
        print(f"Bot: {result['answer']}")
        sources = sorted({d.metadata['source'] for d in result['sources']})
        if sources:
            print(f"  sources: {', '.join(sources)}")
        print()


if __name__ == "__main__":
    main()
