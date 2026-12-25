
import random
import os
import json
import time

from google import genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"

PROMPT = """Here is a passage from a document:
---
{chunk}
---
Write 2 questions a real user might ask that this passage answers.
Rules:
- Don't copy whole phrases from the passage.
- One question should use different words than the passage.
- Return one question per line.
"""

random.seed(0)

with open("index.json", "r", encoding="utf-8") as f:
    records = json.load(f)["records"]

for r in records:
    r["id"] = f"{r['source']}#{r['chunk_id']}"

with open("chunks.json", "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

print(len(records), "chunks frozen")

sample = random.sample(records, min(20, len(records)))

eval_set = []

for i, r in enumerate(sample, start=1):

    try:
        print(f"Processing chunk {i}/{len(sample)}...")

        response = client.models.generate_content(
            model=MODEL,
            contents=PROMPT.format(chunk=r["text"])
        )

        out = response.text

        if not out:
            print("Empty response. Skipping.")
            continue

        for line in out.splitlines():
            q = line.strip("-•1234567890. ").strip()

            if q:
                eval_set.append({
                    "query": q,
                    "relevant": [r["id"]],
                    "origin": "llm"
                })

        time.sleep(4.5)

    except Exception as e:
        print(f"Error processing chunk {i}: {e}")

with open("eval_set.json", "w", encoding="utf-8") as f:
    json.dump(eval_set, f, indent=2, ensure_ascii=False)

print(f"\nGenerated {len(eval_set)} evaluation questions")
print(eval_set[:5])
