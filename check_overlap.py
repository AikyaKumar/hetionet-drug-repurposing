import itertools
import numpy as np
import pandas as pd

c = pd.read_csv("results/candidates_untreated.csv")
top10 = c[c["rank"] <= 10]

freq = top10.groupby("compound").disease.nunique().sort_values(ascending=False)
print("Compounds that appear in the most diseases' top 10:")
print(freq.head(15).to_string())

sets = top10.groupby("disease").compound.apply(set)
j = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
print("\nDiseases:", len(sets))
print("Mean pairwise overlap (Jaccard):", round(float(np.mean(j)), 3))
print("Compounds in >= 5 diseases' top 10:", int((freq >= 5).sum()))
print("Compounds in >= 10 diseases' top 10:", int((freq >= 10).sum()))
print("Distinct compounds in all top-10 lists:", top10.compound.nunique(), "of", len(top10), "slots")