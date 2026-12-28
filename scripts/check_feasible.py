"""Check that every cell has enough lineage blocks for its pools. Uses no scores beyond the zero filter."""
import numpy as np, study as S
bad = 0
for c in S.cells(0):
    D = S.load(c["suite"], c.get("zeros", False), c.get("block", "primary"), c.get("level", "family")); b, d = D["block"], D["date"]
    ok = np.ones(len(b), bool); pan = ok
    if c.get("band"): ok = (D["size"] >= c["band"][0]) & (D["size"] <= c["band"][1])
    if c.get("age"):
        q = np.argsort(np.argsort(d, kind="stable")) / len(d); ok = q >= .5; pan = q < .25 if c["age"] == "old" else q >= .75
    left = len(np.unique(b[ok])) - c["panel"]                      # worst case: the whole panel falls in the pool's blocks
    flag = "" if left >= c["m"] and len(np.unique(b[pan])) >= c["panel"] else "  <-- TOO FEW"; bad += bool(flag)
    print(f"{c['name']:18s} models={ok.sum():5d} pool blocks={len(np.unique(b[ok])):4d} panel blocks={len(np.unique(b[pan])):4d} spare={left - c['m']}{flag}")
print("infeasible cells:", bad)
