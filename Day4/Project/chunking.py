import json
records = json.load(open("index.json"))["records"]
for r in records:
    r["id"] = f"{r['source']}#{r['chunk_id']}"
json.dump(records, open("chunks.json", "w"))
print(len(records), "chunks frozen")