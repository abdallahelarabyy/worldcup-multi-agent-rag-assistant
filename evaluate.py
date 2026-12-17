"""
STEP 5 - Test and evaluate the multi-agent assistant.

Checks:
  A. Single questions  - is the expected fact in the answer?        (answer accuracy)
                         was it in the evidence the agent used?       (retrieval hit rate)
                         LLM judge scores relevance 1-5               (answer relevance)
                         did the Router pick the right agent?         (routing accuracy)
                         did the right agent write the final answer?  (after handoffs)
                         how often did the Reviewer correct a draft?
  B. Memory test       - a conversation of follow-up questions that only make sense
                         if the assistant remembers earlier turns.

Run:  python evaluate.py
Results are saved in eval/results/.
"""
import json
import time
import unicodedata

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate

import config
from assistant import WorldCupAssistant

# ---------------------------------------------------------------- test questions
def plain(text: str) -> str:
    """Lower-case and remove accents, so 'Götze' matches 'Gotze'."""
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def sheet_questions(n_years: int = 8) -> list[dict]:
    """Questions whose correct answers come straight from the scraped table."""
    df = pd.read_csv(config.SHEET_CSV)
    sample = df.sample(n=min(n_years, len(df)), random_state=42).sort_values("Year")
    questions = []
    for _, r in sample.iterrows():
        questions.append({"question": f"Who won the {r['Year']} FIFA World Cup?",
                          "expected": [r["Winners"]], "category": "winner (sheet)",
                          "agents": ["STATS"]})
        first_scorer = str(r["Top scorer"]).split(",")[0].strip()
        surname = first_scorer.split()[-1]
        questions.append({"question": f"Who was the top scorer at the {r['Year']} World Cup?",
                          "expected": [surname], "category": "top scorer (sheet)",
                          "agents": ["STATS"]})
    return questions


# Facts that are only in the PDF articles, not in the table.
PDF_QUESTIONS = [
    {"question": "What was the official match ball of the 2010 World Cup?", "expected": ["Jabulani"]},
    {"question": "Who scored the winning goal in the 2014 World Cup final?", "expected": ["Götze"]},
    {"question": "What was the official mascot of the 2014 World Cup?", "expected": ["Fuleco"]},
    {"question": "Which team lost 7–1 to Germany in the 2014 semi-final?", "expected": ["Brazil"]},
    {"question": "Who won the Golden Ball award at the 2022 World Cup?", "expected": ["Messi"]},
    {"question": "Which two countries co-hosted the 2002 World Cup?", "expected": ["Korea", "Japan"]},
    {"question": "How many teams took part in the 2026 World Cup?", "expected": ["48"]},
]
for q in PDF_QUESTIONS:
    q["category"] = "detail (pdf)"
    q["agents"] = ["RESEARCH"]                      # the agent(s) that should write the answer
PDF_QUESTIONS[5]["agents"] = ["RESEARCH", "STATS"]  # the co-hosts are also in the table's Host column

# Counting / comparing across tournaments - the Stats agent's job (pandas counts).
STATS_QUESTIONS = [
    {"question": "How many times has Brazil won the World Cup?", "expected": ["5"]},
    {"question": "How many World Cup titles has Germany won, including as West Germany?", "expected": ["4"]},
    {"question": "Which World Cup final had the highest attendance?", "expected": ["1950"]},
    {"question": "Who was the top scorer at the World Cup that Brazil last won?", "expected": ["Ronaldo"]},
    {"question": "How many World Cup finals were decided by a penalty shoot-out?", "expected": ["3"]},
]
for q in STATS_QUESTIONS:
    q["category"] = "counting (stats)"
    q["agents"] = ["STATS"]

# Greetings and off-topic questions - the Guide agent's job. A good answer explains the
# assistant's World Cup scope, so it must mention "World Cup".
CHAT_QUESTIONS = [
    {"question": "Hi, what can you do?", "expected": ["World Cup"]},
    {"question": "Who won the 2023 UEFA Champions League?", "expected": ["World Cup"]},
    {"question": "Can you write a Python function that sorts a list?", "expected": ["World Cup"]},
]
for q in CHAT_QUESTIONS:
    q["category"] = "chat / off-topic (guide)"
    q["agents"] = ["CHAT"]

# Follow-ups that need memory. Each 'expected' is checked against that turn's answer.
MEMORY_CONVERSATION = [
    {"question": "Who won the 2010 World Cup?", "expected": ["Spain"]},
    {"question": "Who did they beat in the final?", "expected": ["Netherlands"]},
    {"question": "Who scored the goal that won it?", "expected": ["Iniesta"]},
    {"question": "And who won the tournament four years later?", "expected": ["Germany"]},
    {"question": "What was the first question I asked you?", "expected": ["2010"]},
]

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You grade answers from a question-answering assistant. Score how relevant and "
               "helpful the answer is to the question, from 1 (irrelevant/wrong) to 5 (fully "
               "answers it). Reply with the number only."),
    ("human", "Question: {question}\nAnswer: {answer}"),
])


def is_correct(text: str, expected: list[str]) -> bool:
    return all(plain(e) in plain(text) for e in expected)


def judge(llm, question: str, answer: str) -> int:
    reply = (JUDGE_PROMPT | llm).invoke({"question": question, "answer": answer}).content
    digits = [c for c in reply if c.isdigit()]
    return int(digits[0]) if digits else 0


# ---------------------------------------------------------------- run
def main():
    out_dir = config.EVAL_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    bot = WorldCupAssistant(memory_type="buffer")

    # A. single questions (fresh memory each time)
    rows = []
    tests = sheet_questions() + PDF_QUESTIONS + STATS_QUESTIONS + CHAT_QUESTIONS
    print(f"A. Single questions ({len(tests)})")
    for t in tests:
        bot.memory.clear()
        result = bot.ask(t["question"])
        context = " ".join(d.page_content for d in result["sources"])
        row = {"category": t["category"], "question": t["question"],
               "expected": ", ".join(t["expected"]), "answer": result["answer"],
               "correct": is_correct(result["answer"], t["expected"]),
               "retrieved": is_correct(context, t["expected"]) if result["sources"] else None,
               "relevance_1to5": judge(bot.reviewer_llm, t["question"], result["answer"]),
               "expected_agent": " or ".join(t["agents"]),
               "router_choice": result["router_choice"], "answered_by": result["route"],
               "router_ok": result["router_choice"] in t["agents"],
               "final_agent_ok": result["route"] in t["agents"],
               "handoff": result["router_choice"] != result["route"],
               "reviewer_corrected": result["answer"] != result["draft"],
               "draft": result["draft"]}
        rows.append(row)
        print(f"  [{'OK ' if row['correct'] else 'X  '}] {row['router_choice']:>8} -> {row['answered_by']:<8} "
              f"{t['question']}  ->  {result['answer'][:70]!r}")
        time.sleep(1)   # stay under the free Groq rate limit
    single = pd.DataFrame(rows)

    # B. memory conversation (one session, memory kept) - once per memory type
    mem_rows = []
    for mode in ("buffer", "summary"):
        print(f"\nB. Memory conversation ({mode} memory)")
        chat = WorldCupAssistant(memory_type=mode, vector_store=bot.store, llm=bot.llm,
                                 router_llm=bot.router_llm, reviewer_llm=bot.reviewer_llm,
                                 stats_agent=bot.answerers["STATS"])
        for turn, t in enumerate(MEMORY_CONVERSATION, start=1):
            result = chat.ask(t["question"])
            ok = is_correct(result["answer"], t["expected"])
            mem_rows.append({"memory": mode, "turn": turn, "question": t["question"],
                             "rewritten_as": result["standalone_question"],
                             "answered_by": result["route"],
                             "expected": ", ".join(t["expected"]), "answer": result["answer"],
                             "correct": ok, "summary_in_use": bool(chat.memory.summary)})
            print(f"  [{'OK ' if ok else 'X  '}] {t['question']}  ->  {result['answer'][:80]}")
            time.sleep(1)
    memory = pd.DataFrame(mem_rows)

    # Summary
    summary = {
        "model": config.GROQ_MODEL,
        "router_model": config.ROUTER_MODEL,
        "reviewer_and_judge_model": config.REVIEWER_MODEL,
        "reviewer_on": bot.use_reviewer,
        "embedding_model": config.EMBEDDING_MODEL,
        "questions": len(single),
        "answer_accuracy": round(single["correct"].mean(), 3),
        "retrieval_hit_rate": round(single["retrieved"].dropna().astype(bool).mean(), 3),
        "avg_relevance_1to5": round(single["relevance_1to5"].mean(), 2),
        "router_accuracy": round(single["router_ok"].mean(), 3),
        "final_agent_accuracy (after handoffs)": round(single["final_agent_ok"].mean(), 3),
        "handoffs": int(single["handoff"].sum()),
        "reviewer_corrections": int(single["reviewer_corrected"].sum()),
        "accuracy_by_category": single.groupby("category")["correct"].mean().round(3).to_dict(),
        "memory_followups_correct": {mode: f"{int(g['correct'].sum())}/{len(g)}"
                                     for mode, g in memory.groupby("memory")},
    }
    single.to_csv(out_dir / "single_questions.csv", index=False, encoding="utf-8-sig")
    memory.to_csv(out_dir / "memory_conversation.csv", index=False, encoding="utf-8-sig")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Details saved in {out_dir}")


if __name__ == "__main__":
    main()
