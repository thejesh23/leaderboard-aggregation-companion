"""Find an illustrative TOPSIS reversal among well-known v1 base models (exhaustive search over 4-model pools). Prints the first pools."""
import itertools, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from study import ROOT, score
f = pd.read_csv(f"{ROOT}/data/v1_families.csv.gz", index_col=0)
want = ["meta-llama/Llama-2-7b-hf", "meta-llama/Llama-2-13b-hf", "meta-llama/Llama-2-70b-hf", "mistralai/Mistral-7B-v0.1", "mistralai/Mixtral-8x7B-v0.1",
        "tiiuae/falcon-7b", "tiiuae/falcon-40b", "tiiuae/falcon-180B", "01-ai/Yi-6B", "01-ai/Yi-34B", "mosaicml/mpt-7b", "EleutherAI/pythia-12b", "EleutherAI/gpt-j-6b",
        "Qwen/Qwen1.5-7B", "Qwen/Qwen1.5-14B", "Qwen/Qwen1.5-72B", "google/gemma-7b", "microsoft/phi-2", "facebook/opt-66b", "bigscience/bloom", "huggyllama/llama-65b",
        "huggyllama/llama-7b", "deepseek-ai/deepseek-llm-7b-base", "deepseek-ai/deepseek-llm-67b-base", "meta-llama/Meta-Llama-3-8B", "meta-llama/Meta-Llama-3-70B", "upstage/SOLAR-10.7B-v1.0", "stabilityai/stablelm-2-1_6b"]
f = f.loc[[m for m in want if m in f.index]]; print(len(f), "models"); print(f.round(1).to_string())
names, X, found = list(f.index), f.to_numpy(float), []
for c in itertools.combinations(range(len(f)), 4):
    Z = X[list(c)][None]; s = score(Z, Z[0], ["topsis"])["topsis"][0]; top = s.argmax()
    for q in range(4):
        k = [i for i in range(4) if i != q]; t = score(Z[:, k], Z[0], ["topsis"])["topsis"][0]
        if q != top and k[t.argmax()] != top:
            new = k[t.argmax()]; found.append((min(s[top] - s[new], t.max() - t[k.index(top)]), names[c[top]], names[c[new]], names[c[q]], [names[i] for i in c], s.round(3), t.round(3)))
for x in sorted(found, key=lambda x: -x[0])[:12]: print(x)
print(len(found), "winner changes")
