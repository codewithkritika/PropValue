
import pandas as pd

data = pd.read_csv("dataset/Pune_House_Data.csv")

# 1. Check missing values
print("MISSING VALUES:")
print(data.isnull().sum())

# 2. Check duplicate records
print("\nDUPLICATE RECORDS:")
print(data.duplicated().sum())

# 3. Check data types
print("\nDATA TYPES:")
print(data.dtypes)

# 4. Check unique locations
print("\nNUMBER OF LOCATIONS:")
print(data["site_location"].nunique())

# 5. Check property locations
print("\nAVAILABLE LOCATIONS:")
print(data["site_location"].value_counts().head(15))

# 6. Check unusual bathroom values
print("\nBATHROOM COUNTS:")
print(data["bath"].value_counts().sort_index())


# Investigate properties with unusually high bathrooms

print("\nPROPERTIES WITH MORE THAN 6 BATHROOMS:")

unusual = data[data["bath"] > 6]

print(unusual[
    ["site_location", "size", "total_sqft", "bath", "price"]
].to_string(index=False))

print("\nTOTAL UNUSUAL RECORDS:")
print(len(unusual))


# 7. Check duplicate records
print("\nDUPLICATE RECORDS:")
print(data.duplicated().sum())

# 8. Remove duplicate records
data = data.drop_duplicates()

print("\nDATA AFTER REMOVING DUPLICATES:")
print(data.shape)

# 9. Check missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())

# 10. Save cleaned dataset
data.to_csv("Pune_House_Cleaned.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")


# 13. Handle missing values

# Remove society column for our first prediction model
data = data.drop(columns=["society"])

# Fill missing numerical values with median
data["bath"] = data["bath"].fillna(data["bath"].median())

data["balcony"] = data["balcony"].fillna(data["balcony"].median())

# Fill missing size with mode
data["size"] = data["size"].fillna(data["size"].mode()[0])

# Fill missing location with mode
data["site_location"] = data["site_location"].fillna(data["site_location"].mode()[0])

# Check missing values again
print("\nMISSING VALUES AFTER CLEANING:")
print(data.isnull().sum())

# Save final cleaned dataset
data.to_csv("Pune_House_Cleaned.csv", index=False)

print("\nFINAL CLEANED DATASET SAVED!")
print("Dataset Shape:", data.shape)
