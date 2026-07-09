import pandas as pd

# Load datasets
application = pd.read_csv("dataset/application_record.csv")
credit = pd.read_csv("dataset/credit_record.csv")

# Check missing values
print("Missing Values in Application Dataset:")
print(application.isnull().sum())

print("\nMissing Values in Credit Dataset:")
print(credit.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows in Application Dataset:", application.duplicated().sum())
print("Duplicate Rows in Credit Dataset:", credit.duplicated().sum())

# Merge datasets using ID
merged_data = pd.merge(application, credit, on="ID", how="inner")

print("\nMerged Dataset Shape:", merged_data.shape)

print("\nMerged Dataset Preview:")
print(merged_data.head())

# Save merged dataset
merged_data.to_csv("dataset/merged_data.csv", index=False)

print("\nMerged dataset saved successfully!")

# Create target label from STATUS

def create_label(status):
    if status in ['1', '2', '3', '4', '5']:
        return 1
    else:
        return 0

merged_data["TARGET"] = merged_data["STATUS"].apply(create_label)

print("\nTarget Value Counts:")
print(merged_data["TARGET"].value_counts())

# Save updated dataset
merged_data.to_csv("dataset/final_dataset.csv", index=False)

print("\nFinal dataset saved successfully!")