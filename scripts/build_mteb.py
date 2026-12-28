"""Build the MTEB(eng, v2) model x task matrix from mteb/results (revision 7924dcbb).

usage: build_mteb.py PARQUET_DIR MTEB_SOURCE_DIR OUT_DIR
Task list, task types and model lineage (adapted_from) are read from the mteb source tree by AST,
without importing it.
"""
import sys, ast, glob, os
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc

PQ, SRC, OUT = sys.argv[1:4]


def const(n):
    try: return ast.literal_eval(n)
    except Exception: return None


def calls(root, pred):
    for p in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        for n in ast.walk(ast.parse(open(p, encoding="utf-8").read())):
            if isinstance(n, ast.Call) and pred(getattr(n.func, "id", getattr(n.func, "attr", ""))):
                yield {k.arg: const(k.value) for k in n.keywords if k.arg}


bench = ast.parse(open(os.path.join(SRC, "mteb/benchmarks/benchmarks/benchmarks.py"), encoding="utf-8").read())
node = next(n.value for n in bench.body if isinstance(n, (ast.Assign, ast.AnnAssign))
            and getattr(n.targets[0] if isinstance(n, ast.Assign) else n.target, "id", "") == "MTEB_EN")
tasks = []
for n in ast.walk(node):
    if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "get_tasks":
        tasks += next(const(k.value) for k in n.keywords if k.arg == "tasks")
SUB = {"AmazonCounterfactualClassification": "en", "STS17": "en-en", "STS22.v2": "en"}
tasks = sorted(set(tasks) | set(SUB))
ttype = {k["name"]: k["type"] for k in calls(os.path.join(SRC, "mteb/tasks"), lambda f: f == "TaskMetadata")
         if k.get("name") in tasks and k.get("type")}
DIR = {"retrieval": "Retrieval", "reranking": "Reranking", "classification": "Classification", "clustering": "Clustering",
       "sts": "STS", "pair_classification": "PairClassification", "summarization": "Summarization"}
for p in glob.glob(os.path.join(SRC, "mteb/tasks/**/*.py"), recursive=True):  # metadata built from variables: use the folder
    txt = open(p, encoding="utf-8").read()
    for t in set(tasks) - set(ttype):
        if f'name="{t}"' in txt or f'"{t}"' in txt and "name=" in txt:
            ttype[t] = DIR.get(os.path.relpath(p, os.path.join(SRC, "mteb/tasks")).split(os.sep)[0], "NA")
fr = []
for p in sorted(glob.glob(os.path.join(PQ, "*.parquet"))):
    f = pq.ParquetFile(p)
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["task_name", "split", "subset", "score", "model_name", "model_revision", "experiments"])
        t = t.filter(pc.is_in(t["task_name"], value_set=pa.array(tasks, t["task_name"].type)))
        if t.num_rows: fr.append(t.to_pandas())
d = pd.concat(fr)
d = d[(d.split == "test") & d.experiments.fillna("").isin(["", "{}"])]
want = d.task_name.map(SUB)
multi = d.task_name.isin(["MTOPDomainClassification", "MassiveIntentClassification",
                          "MassiveScenarioClassification"])
d = d[np.where(want.notna(), d.subset == want, np.where(multi, d.subset == "en", True))]
r = d.groupby(["model_name", "model_revision", "task_name"], as_index=False).score.mean()
cov = r.groupby(["model_name", "model_revision"]).task_name.nunique().rename("n").reset_index()
best = cov.sort_values(["n", "model_revision"]).drop_duplicates("model_name", keep="last")
r = r.merge(best[["model_name", "model_revision"]])
M = 100 * r.pivot(index="model_name", columns="task_name", values="score")
print("models", len(M), "tasks", M.shape[1], "of", len(tasks), "missing type", sorted(set(tasks) - set(ttype)))
print("models with >= k tasks:", {k: int((M.notna().sum(1) >= k).sum()) for k in (33, 37, 39, 40, len(tasks))})
print("tasks most often missing among models with >=33:", M[M.notna().sum(1) >= 33].isna().sum().sort_values(ascending=False).head(6).to_dict())
full = M.dropna()
full.columns = [f"{ttype.get(t, 'NA')}|{t}" for t in full.columns]
full = full.sort_index(axis=1)
mm = {k["name"]: k for k in calls(os.path.join(SRC, "mteb/models"), lambda f: f == "ModelMeta") if k.get("name")}
def root(m):
    seen = set()
    while m in mm and m not in seen:
        seen.add(m); a = mm[m].get("adapted_from")
        if isinstance(a, (list, tuple)): a = a[0] if a else None
        if not a or a == m: break
        m = a
    return m.lower()
meta = pd.DataFrame({"declared_root": [root(m) for m in full.index], "org": [m.split("/")[0].lower() for m in full.index],
                     "date": [str(mm.get(m, {}).get("release_date"))[:10] for m in full.index]}, index=full.index)
full.T.groupby([x.split("|")[0] for x in full.columns]).mean().T.round(4).to_csv(os.path.join(OUT, "mteb_families.csv.gz"))
full.round(4).to_csv(os.path.join(OUT, "mteb_subtasks.csv.gz")); meta.to_csv(os.path.join(OUT, "mteb_models.csv.gz"))
fam = full.T.groupby([x.split("|")[0] for x in full.columns])
print("task types", ttype)
print("complete", len(full), "roots", meta.declared_root.nunique(), "orgs", meta.org.nunique(), fam.size().to_dict())
print(fam.mean().T.describe().loc[["mean", "min", "50%", "max"]].round(1).to_string())
