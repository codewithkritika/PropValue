
import pandas as pd

# Read the CSV file
data = pd.read_csv("dataset/Pune_House_Data.csv")

# Display first five records
print("FIRST FIVE RECORDS")
print(data.head())

# Display number of rows and columns
print("\nDATASET SHAPE")
print(data.shape)

# Display column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# Display information about columns
print("\nDATASET INFORMATION")
data.info()

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Display basic statistics
print("\nSTATISTICAL SUMMARY")
print(data.describe())
