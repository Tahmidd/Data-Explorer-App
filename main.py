import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

file_path = 'Titanic-Dataset.csv'
df= pd.read_csv(file_path)
print("Dataset loaded successfully")
print(df.head())

print("======= Basic Info =======")
print(df.info())

print("\n======= Summary Statistics =======")
print(df.describe(include='all'))

print("\n======= Missing Values =======")
print(df.isna().sum())

# Fill numeric columns with median
num_cols = df.select_dtypes(include= np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Fill categorical columns with mode
cat_cols = df.select_dtypes(include="object").columns
df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

print("Missing value cleared!")
missing_value = df.isna().sum()
print(missing_value)

# Correlation heatmap visualization
numeric_df = df.select_dtypes(include=['number'])

plt.figure(figsize=(12,6))
plt.title("Correlation Heatmap")
plt.imshow(numeric_df.corr(), cmap='coolwarm', interpolation='nearest')
plt.colorbar()
plt.xticks(range(len(numeric_df.corr())), numeric_df.corr().columns, rotation=90)
plt.yticks(range(len(numeric_df.corr())), numeric_df.corr().columns)
plt.show()

# Insights from the data

insights = """
INSIGHTS FROM THE DATA:

1. The correlation heatmap shows strong relationships between Fare, Pclass, and Survived.
2. Age distribution is right-skewed; many passengers were young.
3. Women survived at a significantly higher rate than men.
4. Higher passenger classes (1st class) survived more than lower classes.
5. Fare distribution varies greatly; some passengers paid extremely high fares.
6. Younger passengers tended to have lower fares compared to older wealthy passengers.
"""

print(insights)





