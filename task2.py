import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')

# Clean missing values
df.dropna(subset=['Age', 'Embarked'], inplace=True)

# Written summary
total_passengers = len(df)
survived = df['Survived'].sum()
survival_rate = round((survived / total_passengers) * 100, 2)

print("🛳️ Titanic Dataset EDA")
print(f"Total Passengers (after cleaning): {total_passengers}")
print(f"Survivors: {survived} ({survival_rate}%)")
print("\nGender Breakdown:")
print(df['Sex'].value_counts())
print("\nEmbarkation Ports:")
print(df['Embarked'].value_counts())

# Plot survival by gender
sns.countplot(x='Survived', hue='Sex', data=df)
plt.title("Survival Count by Gender")
plt.tight_layout()
plt.show()

# Plot age distribution
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution of Passengers")
plt.tight_layout()
plt.show()
