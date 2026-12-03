import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os 
# Load the provided dataset
data1 = pd.read_csv("data/data1/test.csv")
data2 = pd.read_csv("data/data2/test.csv")
# Drop the label column for correlation analysis
corr_data1 = data1.drop(columns=["Label"])
corr_data2 = data2.drop(columns=["Label"])
# Compute correlation matrix
corr_matrix1 = corr_data1.corr()
corr_matrix2 = corr_data2.corr()
os.makedirs("results/heatmap", exist_ok=True)
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix1, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("results/heatmap/data1_heatmap.png")
plt.show()
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix2, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("results/heatmap/data2_heatmap.png")
plt.show()