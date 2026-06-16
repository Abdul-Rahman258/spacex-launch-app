import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(df):
    """Perform exploratory data analysis and save visualizations."""
    if not os.path.exists('static/plots'):
        os.makedirs('static/plots')
    
    # Success rate by launch site (before encoding)
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='launch_site', hue='success')
    plt.title('Launch Success by Launch Site')
    plt.xticks(rotation=45)
    plt.savefig('static/plots/success_by_site.png')
    plt.close()
    
    # Correlation heatmap
    plt.figure(figsize=(12, 8))
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.savefig('static/plots/correlation_heatmap.png')
    plt.close()
    
    # Payload mass vs success
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='success', y='payload_mass', data=df)
    plt.title('Payload Mass vs Launch Success')
    plt.savefig('static/plots/payload_vs_success.png')
    plt.close()

if __name__ == "__main__":
    df = pd.read_csv('data/processed_launches.csv')
    perform_eda(df)
    print("EDA completed. Plots saved to static/plots/")