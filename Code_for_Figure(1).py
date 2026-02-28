import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load your dataset
df = pd.read_csv('winemag-data-130k-v2.csv')

# Create the histogram for points
plt.figure(figsize=(10, 6))
sns.histplot(df['points'], bins=20, kde=True, color='maroon')
plt.title('Distribution of Wine Quality Scores')
plt.xlabel('Points (80 - 100)')
plt.ylabel('Number of Wines')
plt.grid(axis='y', alpha=0.75)
plt.show()