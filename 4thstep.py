import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")
pd.set_option("display.max_columns", None)

df = pd.read_csv(r"c:\Users\Zaaf6\OneDrive\Documents\Chocolate_Sales (1).csv")
print(df.head(10))

# check data type
print(df.dtypes)

# Check for missing values
print(df.isna().sum())

# task 1 
"""
Date is stored as object instead of datetime
Amount is stored as object instead of numeric (because it has $ and , symbols)
No actual missing values exist in the dataset
"""

df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df['Amount'] = df['Amount'].replace(r'[\$,]', '', regex=True)
df['Amount'] = pd.to_numeric(df['Amount'])

print(df.dtypes)

#Introduce Artificial Missing Values
df_missing = df.copy()
df_missing.loc[0:5, 'Amount'] = np.nan
print(df_missing.isna().sum())
# now I will fix it using Median imputation because the Amount column contains outliers,
# which makes the mean unreliable.

df_imputed_median = df_missing.copy()
df_imputed_median['Amount'] = df_imputed_median['Amount'].fillna(df_imputed_median['Amount'].median())
print(df_imputed_median.isna().sum())

# task 3
plt.figure(figsize=(6,4))
sns.boxplot(x=df['Amount'])
plt.title("Boxplot of Amount")
plt.show()

Q1 = df['Amount'].quantile(0.25)
Q3 = df['Amount'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df_capped = df.copy()
df_capped['Amount'] = df_capped['Amount'].clip(lower, upper)

print("Original shape:", df.shape)
print("After capping:", df_capped.shape)
print(df_capped['Amount'].describe())
# i choose copping instead of remove to avoid lossing of data

#task 4
#  Min-Max Normalization:
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
df_scaled = df[['Amount', 'Boxes Shipped']].copy()
df_scaled[['Amount', 'Boxes Shipped']] = scaler.fit_transform(df_scaled)

print(df_scaled.head())

# Z-score Normalization:
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df_standardized = df[['Amount', 'Boxes Shipped']].copy()
df_standardized[['Amount', 'Boxes Shipped']] = scaler.fit_transform(df_standardized)

print(df_standardized.head())

#task 5

corr = df_standardized[['Amount', 'Boxes Shipped']].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# The correlation between Amount and Boxes Shipped is close to 0 (-0.013)
# This means there is no significant linear relationship between the features.
# Therefore, PCA is not necessary, but we apply it for demonstration purposes.

from sklearn.decomposition import PCA

X = df_standardized[['Amount', 'Boxes Shipped']]
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X)

print("Explained Variance Ratio:", pca.explained_variance_ratio_)




