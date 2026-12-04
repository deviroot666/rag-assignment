import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import collections
import retriever as R
rows = R._load_chunks()
e = [r for r in rows if not r["clause"]]
print(len(rows), "빈 조항:", len(e))
cnt = collections.Counter(r["section"] for r in e)
tot = collections.Counter(r["section"] for r in rows)
for k in tot:
    print(k, cnt[k], "/", tot[k])
for p in (19, 44, 78, 111, 123, 126):
    for r in rows:
        if r["page"] == p:
            print(p, "|", r["clause"], "|", repr(r["text"][:40]))
