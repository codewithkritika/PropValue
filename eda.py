
# 1. Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Load cleaned dataset
data = pd.read_csv("Pune_House_Cleaned.csv")
# Create BHK column from size
data["bhk"] = data["size"].str.extract(r"(\d+)").astype(float)

# 3. Display dataset information
print("DATASET INFORMATION:")
print(data.info())

print("\nFIRST 5 RECORDS:")
print(data.head())


# 4. Distribution of House Prices

plt.figure(figsize=(10, 6))

sns.histplot(data=data, x="price", bins=50, kde=True)

plt.title("Distribution of House Prices")
plt.xlabel("House Price")
plt.ylabel("Number of Properties")

plt.tight_layout()
plt.show()

print("\nALL COLUMN NAMES:")
print(data.columns.tolist())

# 5. BHK vs House Price

# Filter properties with BHK up to 10
filtered_data = data[data["bhk"] <= 10].copy()

# Check filtered BHK values
print("BHK values after filtering:")
print(sorted(filtered_data["bhk"].dropna().unique()))

# Create boxplot
plt.figure(figsize=(10, 6))

sns.boxplot(data=filtered_data, x="bhk", y="price")

plt.title("BHK vs House Price (Up to 10 BHK)")
plt.xlabel("Number of Bedrooms (BHK)")
plt.ylabel("House Price")

plt.tight_layout()
plt.show()

# 6. Correlation Analysis

plt.figure(figsize=(10, 6))

correlation = data.select_dtypes(include="number").corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.show()

# 7. Check Dataset Columns

print("Dataset Columns:")
print(data.columns.tolist())


# 8. Location vs Average House Price

location_price = (
    data.groupby("site_location")["price"]
    .mean()
    .sort_values(ascending=False)
)

print("\nTop 10 Expensive Locations:")
print(location_price.head(10))

plt.figure(figsize=(12, 6))

sns.barplot(
    x=location_price.head(10).index,
    y=location_price.head(10).values
)

plt.title("Top 10 Locations by Average House Price")
plt.xlabel("Location")
plt.ylabel("Average Price")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 9. Area Type vs Average Price

area_price = data.groupby("area_type")["price"].mean()

print("\nAverage Price by Area Type:")
print(area_price)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=area_price.index,
    y=area_price.values
)

plt.title("Area Type vs Average House Price")
plt.xlabel("Area Type")
plt.ylabel("Average Price")

plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
