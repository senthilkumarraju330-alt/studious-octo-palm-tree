import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

url = "https://raw.githubusercontent.com/AchilleasDeli/titanic-dataset/main/train.csv"

df = pd.read_csv(url)

print("Dataset Shape:", df.shape)
print(df.dtypes)
print(df.isnull().sum())
print(df.describe())

sns.countplot(data=df, x="Survived")
plt.title("Titanic Survival Count")
plt.show()

sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival by Class")
plt.show()

sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.show()

sns.heatmap(df.select_dtypes(include="number").corr(),
            annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
