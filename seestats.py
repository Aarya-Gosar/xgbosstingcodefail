import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("stats.csv")
for n in range(20):
	print(df[n*10:n*10+10])