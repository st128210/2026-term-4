import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("="*60)
print("LOADING CAR PRICES DATASET")
print("="*60)

url = 'https://raw.githubusercontent.com/plotly/datasets/master/imports-85.csv'
df = pd.read_csv(url)

print("\nDataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\nBasic statistics:")
print(df.describe(include='all'))
print("\nMissing values:")
print(df.isnull().sum())

print("\nFeature descriptions:")
print("symboling: Insurance risk rating (-3 to +3)")
print("normalized-losses: Relative average loss payment per vehicle")
print("make: Car manufacturer (audi, bmw, mercedes, etc.)")
print("fuel-type: diesel or gas")
print("aspiration: std or turbo")
print("num-of-doors: four or two")
print("body-style: hardtop, wagon, sedan, hatchback, convertible")
print("drive-wheels: 4wd, fwd, rwd")
print("engine-location: front or rear")
print("wheel-base: Distance between front and rear wheels")
print("length, width, height: Car dimensions")
print("curb-weight: Weight of the car")
print("engine-type, num-of-cylinders, engine-size")
print("fuel-system")
print("bore, stroke: Engine cylinder dimensions")
print("compression-ratio")
print("horsepower, peak-rpm")
print("city-mpg, highway-mpg")
print("price: Car price (TARGET VARIABLE)")

print("\n" + "="*60)
print("PREDICTION TASK")
print("="*60)
print("Predict 'price' (car price) based on all other features")
print("This is a regression problem - estimating numerical value of car price")

print("\n" + "="*60)
print("DATA CLEANING")
print("="*60)

for col in df.columns:
    df[col] = df[col].replace('?', np.nan)

numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if df[col].isnull().any():
        df[col].fillna(df[col].median(), inplace=True)

categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if df[col].isnull().any():
        df[col].fillna(df[col].mode()[0], inplace=True)

df['price'] = pd.to_numeric(df['price'], errors='coerce')
df['price'].fillna(df['price'].median(), inplace=True)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\n" + "="*60)
print("VISUAL ANALYSIS")
print("="*60)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

df['price'].hist(ax=axes[0,0], bins=30, edgecolor='black')
axes[0,0].set_title('Price Distribution')

df.boxplot(column='price', by='make', ax=axes[0,1], rot=90)
axes[0,1].set_title('Price by Manufacturer')
axes[0,1].set_xlabel('Make')
axes[0,1].set_ylabel('Price')

sns.scatterplot(data=df, x='engine-size', y='price', alpha=0.6, ax=axes[0,2])
axes[0,2].set_title('Price vs Engine Size')

sns.scatterplot(data=df, x='horsepower', y='price', alpha=0.6, ax=axes[1,0])
axes[1,0].set_title('Price vs Horsepower')

sns.boxplot(data=df, y='price', x='fuel-type', ax=axes[1,1])
axes[1,1].set_title('Price by Fuel Type')

sns.scatterplot(data=df, x='curb-weight', y='price', alpha=0.6, ax=axes[1,2])
axes[1,2].set_title('Price vs Curb Weight')

plt.tight_layout()
plt.savefig('car_analysis_plots.png', dpi=100, bbox_inches='tight')
print("\nSaved plots to 'car_analysis_plots.png'")

print("\n" + "="*60)
print("CONCLUSIONS FOR PREDICTION")
print("="*60)
print("1. Engine size, horsepower, and curb weight have strong positive correlation with price")
print("2. Luxury brands (BMW, Mercedes, Audi) have higher prices on average")
print("3. Fuel type: diesel cars tend to be more expensive than gas")
print("4. City/Highway MPG have negative correlation with price (higher MPG = lower price)")
print("5. Turbo aspiration cars are generally more expensive than standard")

print("\n" + "="*60)
print("CORRELATION ANALYSIS")
print("="*60)

numeric_df = df.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('car_correlation_matrix.png', dpi=100, bbox_inches='tight')
print("Saved correlation matrix to 'car_correlation_matrix.png'")

print("\nKey correlations with price (top 5 positive and negative):")
price_corr = corr_matrix['price'].sort_values(ascending=False)
print(price_corr)

print("\n" + "="*60)
print("FEATURE ENGINEERING")
print("="*60)

df['engine_size_squared'] = df['engine-size'] ** 2
df['power_to_weight'] = df['horsepower'] / df['curb-weight']
df['engine_efficiency'] = df['horsepower'] / df['engine-size']
df['size_category'] = pd.cut(df['curb-weight'], bins=3, labels=['Light', 'Medium', 'Heavy'])
df['mpg_avg'] = (df['city-mpg'] + df['highway-mpg']) / 2
df['is_turbo'] = (df['aspiration'] == 'turbo').astype(int)

df = pd.get_dummies(df, columns=['fuel-type', 'aspiration', 'drive-wheels'], drop_first=True)

df_clean = df.drop(['symboling', 'normalized-losses', 'num-of-doors', 
                     'engine-type', 'fuel-system', 'engine-location', 
                     'bore', 'stroke', 'peak-rpm', 'compression-ratio'], axis=1)

print("Added features:")
print("- engine_size_squared: Quadratic term for engine size")
print("- power_to_weight: Horsepower per unit weight")
print("- engine_efficiency: Horsepower per engine size unit")
print("- size_category: Light/Medium/Heavy based on curb weight")
print("- mpg_avg: Average of city and highway MPG")
print("- is_turbo: Binary flag for turbo aspiration")
print("\nRemoved features with many missing values or low predictive value")
print("\nFinal dataset shape:", df_clean.shape)
print("Final columns:", list(df_clean.columns)[:15], "...")

print("\n" + "="*60)
print("PROGRAM COMPLETED SUCCESSFULLY!")
print("Plots saved as: 'car_analysis_plots.png' and 'car_correlation_matrix.png'")
print("="*60)

print("\nPress Enter to exit...")
input()