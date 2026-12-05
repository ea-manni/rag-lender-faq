import json
import os

import httpx
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
API = "http://127.0.0.1:8000/query"
JUDGE_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
llm = OpenAI()

JUDGE = """You check whether an answer is fully supported by the context.

Context:
{context}

Answer:
{answer}

Reply with JSON: {{"faithful": true or false, "reason": "short reason"}}"""

tests = json.load(open("eval_set.json", encoding="utf-8"))
hits = faithful = 0

for t in tests:
    r = httpx.post(API, json={"question": t["question"], "k": 3}, timeout=60).json()
    hit = t["expected_doc"] in [s["doc"] for s in r["sources"]]
    context = "\n\n".join(s["text"] for s in r["sources"])
    j = llm.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": JUDGE.format(context=context, answer=r["answer"])}],
    )
    verdict = json.loads(j.choices[0].message.content)
    hits += hit
    faithful += bool(verdict["faithful"])
    print(f"{'HIT ' if hit else 'MISS'} | {'FAITHFUL  ' if verdict['faithful'] else 'UNFAITHFUL'} | {t['question']}")

n = len(tests)
print(f"\nHit rate@3:   {hits / n:.0%}")
print(f"Faithfulness: {faithful / n:.0%}")