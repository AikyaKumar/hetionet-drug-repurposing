import numpy as np
import pandas as pd

c = pd.read_csv("results/candidates_untreated.csv")
s = pd.read_csv("results/candidates_untreated_summary.csv")

top10 = c[c["rank"] <= 10]
freq = top10.groupby("compound").disease.nunique()
hubs = set(freq[freq >= 5].index)

best = s.sort_values("treated_diseases_resembling_it", ascending=False).disease.head(4).tolist()
rest = [d for d in s.disease if d not in best]
rand = np.random.RandomState(0).choice(rest, size=6, replace=False).tolist()

rows = []
for d in best + rand:
    sub = c[c.disease == d].sort_values("rank")
    sub = sub.assign(hub=sub.compound.isin(hubs))
    pick = pd.concat([sub.head(3), sub[~sub.hub].head(2)]).drop_duplicates("rank")
    rows.append(pick.assign(group="best-supported" if d in best else "random"))

out = pd.concat(rows)[["group", "disease", "rank", "compound", "tier", "hub", "evidence"]]
out["outcome"] = ""
out.to_csv("results/literature_check_sample.csv", index=False)
print(out.drop(columns="evidence").to_string(index=False))