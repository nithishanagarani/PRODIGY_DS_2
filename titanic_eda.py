"""
Titanic Data Cleaning and EDA Script
Usage:
    python titanic_eda.py --input path/to/train.csv --outdir output_folder

This script performs data loading, cleaning, feature engineering, exploratory data analysis (EDA),
and saves visualization images to the output folder.
"""

import argparse
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno

from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
sns.set(style="whitegrid")


def load_data(path):
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns from {path}")
    return df


def quick_overview(df):
    print("\n--- Data Overview ---")
    print(df.info())
    print("\n--- Head ---")
    print(df.head())
    print("\n--- Describe ---")
    print(df.describe(include='all'))


def missing_values_table(df, outdir):
    miss = df.isnull().sum().sort_values(ascending=False)
    miss_pct = (miss / len(df) * 100).round(2)
    miss_table = pd.concat([miss, miss_pct], axis=1, keys=['Missing', 'Percent'])
    miss_table = miss_table[miss_table['Missing'] > 0]
    print("\n--- Missing Values ---")
    print(miss_table)

    # missingno visualization
    fig = plt.figure(figsize=(10, 4))
    msno.bar(df, figsize=(10, 4), fontsize=12)
    plt.title('Missing values by column')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'missing_bar.png'))
    plt.close()

    fig = plt.figure(figsize=(10, 6))
    msno.matrix(df, figsize=(10, 6))
    plt.title('Missing matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'missing_matrix.png'))
    plt.close()


def extract_title(name):
    if pd.isnull(name):
        return 'Unknown'
    # Titles: Mr, Mrs, Miss, Master, Rare
    import re
    m = re.search(r",\s*([^.]*)\.", name)
    if m:
        return m.group(1).strip()
    return 'Unknown'


def fill_age_using_title(df):
    df['Title'] = df['Name'].apply(extract_title)
    # Group less common titles
    rare_titles = ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
    df['Title'] = df['Title'].replace(rare_titles, 'Rare')
    df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')

    # Fill Age by median age for each title
    title_age_median = df.groupby('Title')['Age'].median()
    def fill_age(row):
        if pd.isnull(row['Age']):
            return title_age_median.get(row['Title'], df['Age'].median())
        else:
            return row['Age']
    df['Age'] = df.apply(fill_age, axis=1)
    return df


def clean_data(df):
    # Drop Ticket (complex) and Cabin (many missing) or reduce Cabin to deck
    # We'll extract deck letter from Cabin where available
    df['Deck'] = df['Cabin'].apply(lambda x: str(x)[0] if pd.notnull(x) and x != 'nan' else 'Unknown')

    # Fill Embarked with mode
    if 'Embarked' in df.columns:
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # Fill Fare with median
    if 'Fare' in df.columns:
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    # Fill Age using title-based median
    df = fill_age_using_title(df)

    # Create family size
    if 'SibSp' in df.columns and 'Parch' in df.columns:
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # Fare binning
    df['FareBin'] = pd.qcut(df['Fare'], 4, labels=False)

    # Age binning
    df['AgeBin'] = pd.cut(df['Age'].astype(int), bins=[0, 12, 20, 40, 60, 120], labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])

    return df


def encode_features(df):
    # Encode Sex, Embarked, Title, Deck
    le = LabelEncoder()
    for col in ['Sex', 'Embarked', 'Title', 'Deck']:
        if col in df.columns:
            df[col] = df[col].astype(str)
            df[col + '_enc'] = le.fit_transform(df[col])
    return df


def plot_overview(df, outdir):
    # Survival counts
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Survived', data=df)
    plt.title('Survival Counts')
    plt.xticks([0, 1], ['No', 'Yes'])
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'survival_counts.png'))
    plt.close()

    # Survival by sex
    plt.figure(figsize=(6, 4))
    sns.barplot(x='Sex', y='Survived', data=df)
    plt.title('Survival Rate by Sex')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'survival_by_sex.png'))
    plt.close()

    # Survival by Pclass
    plt.figure(figsize=(6, 4))
    sns.barplot(x='Pclass', y='Survived', data=df)
    plt.title('Survival Rate by Pclass')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'survival_by_pclass.png'))
    plt.close()

    # Age distribution by survival
    plt.figure(figsize=(8, 5))
    sns.kdeplot(df[df['Survived'] == 0]['Age'], label='Died', shade=True)
    sns.kdeplot(df[df['Survived'] == 1]['Age'], label='Survived', shade=True)
    plt.title('Age Distribution by Survival')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'age_dist_by_survival.png'))
    plt.close()

    # Fare by Pclass
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='Pclass', y='Fare', data=df)
    plt.yscale('log')
    plt.title('Fare Distribution by Pclass (log scale)')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'fare_by_pclass.png'))
    plt.close()

    # Correlation heatmap for numeric features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'correlation_heatmap.png'))
    plt.close()


def more_plots(df, outdir):
    # Survival rate by Embarked
    if 'Embarked' in df.columns:
        plt.figure(figsize=(6, 4))
        sns.barplot(x='Embarked', y='Survived', data=df)
        plt.title('Survival Rate by Embarked')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'survival_by_embarked.png'))
        plt.close()

    # Survival vs FamilySize
    if 'FamilySize' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.pointplot(x='FamilySize', y='Survived', data=df)
        plt.title('Survival Rate by Family Size')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'survival_by_family_size.png'))
        plt.close()

    # Survival by Title
    if 'Title' in df.columns:
        plt.figure(figsize=(10, 5))
        order = df.groupby('Title')['Survived'].mean().sort_values(ascending=False).index
        sns.barplot(x='Title', y='Survived', data=df, order=order)
        plt.title('Survival Rate by Title')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'survival_by_title.png'))
        plt.close()

    # Pairplot for selected features (small sample to speed up)
    sample = df.sample(frac=0.25, random_state=42) if len(df) > 400 else df
    cols = ['Age', 'Fare', 'Pclass', 'FamilySize']
    cols = [c for c in cols if c in df.columns]
    if len(cols) >= 2:
        sns.pairplot(sample[cols + ['Survived']], hue='Survived', corner=True, plot_kws={'alpha':0.5})
        plt.savefig(os.path.join(outdir, 'pairplot_sample.png'))
        plt.close()


def save_cleaned(df, outdir):
    outpath = os.path.join(outdir, 'titanic_cleaned.csv')
    df.to_csv(outpath, index=False)
    print(f"Saved cleaned data to {outpath}")


def main(args):
    path = args.input
    outdir = args.outdir
    Path(outdir).mkdir(parents=True, exist_ok=True)

    df = load_data(path)
    quick_overview(df)
    missing_values_table(df, outdir)

    df = clean_data(df)
    df = encode_features(df)

    print('\nAfter cleaning:')
    print(df.info())

    plot_overview(df, outdir)
    more_plots(df, outdir)

    save_cleaned(df, outdir)
    print('\nCompleted EDA and saved plots in', outdir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Titanic EDA and cleaning')
    parser.add_argument('--input', required=True, help='Path to input CSV (train.csv)')
    parser.add_argument('--outdir', default='eda_output', help='Directory to save plots and cleaned data')
    args = parser.parse_args()
    main(args)
