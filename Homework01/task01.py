import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

try:
    print("Starting program...")
    
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    np.random.seed(42)
    missing_mask = np.random.random(df.shape) < 0.05
    for col in df.columns:
        df.loc[missing_mask[:, df.columns.get_loc(col)], col] = np.nan

    print("Dataset shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nBasic statistics:")
    print(df.describe(include='all'))
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFeature descriptions:")
    print("MedInc: Median income in block group")
    print("HouseAge: Median house age in block group")
    print("AveRooms: Average number of rooms per household")
    print("AveBedrms: Average number of bedrooms per household")
    print("Population: Block group population")
    print("AveOccup: Average household occupancy")
    print("Latitude: Block group latitude")
    print("Longitude: Block group longitude")
    print("MedHouseVal: Median house value (target)")

    print("\nPrediction task: Predict 'MedHouseVal' (median house value) based on other features")

    for col in df.columns:
        if df[col].isnull().any():
            if col == 'MedInc':
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mean(), inplace=True)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nSaving plots to files instead of displaying...")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    df['MedInc'].hist(ax=axes[0,0], bins=30, edgecolor='black')
    axes[0,0].set_title('Median Income Distribution')

    df.boxplot(column='MedHouseVal', by='HouseAge', ax=axes[0,1])
    axes[0,1].set_title('House Value by House Age')
    axes[0,1].set_xlabel('House Age')
    axes[0,1].set_ylabel('MedHouseVal')

    sns.scatterplot(data=df, x='MedInc', y='MedHouseVal', alpha=0.5, ax=axes[0,2])
    axes[0,2].set_title('MedHouseVal vs MedInc')

    sns.scatterplot(data=df, x='Latitude', y='Longitude', hue=pd.cut(df['MedHouseVal'], bins=5), alpha=0.6, ax=axes[1,0])
    axes[1,0].set_title('Geographic Distribution by House Value')

    df['AveRooms'].hist(ax=axes[1,1], bins=30, edgecolor='black')
    axes[1,1].set_title('Average Rooms Distribution')

    sns.boxplot(data=df, y='MedHouseVal', x=pd.qcut(df['MedInc'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4']), ax=axes[1,2])
    axes[1,2].set_title('House Value by Income Quartile')

    plt.tight_layout()
    plt.savefig('analysis_plots.png', dpi=100, bbox_inches='tight')
    print("Saved plot 1 to 'analysis_plots.png'")

    print("\nConclusions for prediction:")
    print("1. Median income (MedInc) has strong positive correlation with house value")
    print("2. House value varies significantly by geographic location")
    print("3. Higher house values are concentrated in coastal areas")
    print("4. Average rooms per household shows moderate positive relationship with house value")
    print("5. House age has weak relationship with house value")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig('correlation_matrix.png', dpi=100, bbox_inches='tight')
    print("Saved plot 2 to 'correlation_matrix.png'")

    print("\nKey correlations with MedHouseVal:")
    print(corr_matrix['MedHouseVal'].sort_values(ascending=False))

    df['rooms_per_bedroom'] = df['AveRooms'] / df['AveBedrms']
    df['income_per_room'] = df['MedInc'] / df['AveRooms']
    df['population_density'] = df['Population'] / (df['AveOccup'] * 100)
    df['house_age_bin'] = pd.cut(df['HouseAge'], bins=5, labels=['0-10', '10-20', '20-30', '30-40', '40+'])
    df['rooms_bin'] = pd.qcut(df['AveRooms'], q=4, labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
    df['income_bin'] = pd.qcut(df['MedInc'], q=4, labels=['Low', 'Medium-Low', 'Medium-High', 'High'])

    df = pd.get_dummies(df, columns=['house_age_bin', 'rooms_bin', 'income_bin'], drop_first=True)

    df_clean = df.drop(['AveBedrms', 'Latitude', 'Longitude'], axis=1)

    print("\nFeature Engineering completed:")
    print("Added: rooms_per_bedroom, income_per_room, population_density, house_age_bin, rooms_bin, income_bin (encoded)")
    print("Removed: AveBedrms, Latitude, Longitude")
    print("\nFinal dataset shape:", df_clean.shape)
    print("Final columns (first 15):", list(df_clean.columns)[:15])
    
    print("\n" + "="*50)
    print("PROGRAM COMPLETED SUCCESSFULLY!")
    print("Plots saved as: 'analysis_plots.png' and 'correlation_matrix.png'")
    print("="*50)

except Exception as e:
    print(f"\nERROR OCCURRED: {e}")
    import traceback
    traceback.print_exc()

finally:
    print("\nPress Enter to exit...")
    input()
