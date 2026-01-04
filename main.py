"""
Mall Customer Segmentation using K-means Clustering

This script loads the Mall Customers dataset, preprocesses the data,
applies K-means clustering, and visualizes the resulting customer segments.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the Mall Customers dataset from a CSV file.

    Args:
        filepath (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded data.
    """
    return pd.read_csv(filepath)

def main():
    # 1. Load data
    data_path = "mall_customer_segmentation/data/Mall_Customers.csv"
    logger.info("Loading data from %s", data_path)
    df = load_data(data_path)
    logger.info("First 5 rows of the dataset:\n%s", df.head())

    # 2. Data exploration and preprocessing
    logger.info("Dataset info:\n%s", df.info())
    logger.info("Summary statistics:\n%s", df.describe())

    # Check for missing values
    logger.info("Missing values per column:\n%s", df.isnull().sum())

    # Encode Gender as numeric
    logger.info("Encoding 'Gender' column as numeric.")
    df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

    # Select features for clustering
    features = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
    logger.info("Features used for clustering:\n%s", features.head())

    # 3. K-means clustering

    # Elbow method to find optimal number of clusters
    logger.info("Running elbow method to determine optimal number of clusters.")
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(features)
        wcss.append(kmeans.inertia_)

    import os
    os.makedirs("mall_customer_segmentation/plots", exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, 11), wcss, marker='o')
    plt.title('Elbow Method')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.tight_layout()
    elbow_plot_path = "mall_customer_segmentation/plots/elbow_method.png"
    plt.savefig(elbow_plot_path)
    plt.close()
    logger.info("Elbow method plot saved to %s", elbow_plot_path)

    # Fit KMeans with optimal clusters (e.g., 5)
    optimal_clusters = 5
    logger.info("Fitting KMeans with %d clusters.", optimal_clusters)
    kmeans = KMeans(n_clusters=optimal_clusters, init='k-means++', random_state=42)
    cluster_labels = kmeans.fit_predict(features)
    df['Cluster'] = cluster_labels

    logger.info("Cluster assignment counts:\n%s", df['Cluster'].value_counts())

    # 4. Visualization

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=features['Annual Income (k$)'],
        y=features['Spending Score (1-100)'],
        hue=df['Cluster'],
        palette='Set1',
        s=80,
        alpha=0.8
    )
    plt.title('Customer Segments (K-means Clustering)')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.legend(title='Cluster')
    plt.tight_layout()
    cluster_plot_path = "mall_customer_segmentation/plots/customer_segments.png"
    plt.savefig(cluster_plot_path)
    plt.close()
    logger.info("Cluster visualization plot saved to %s", cluster_plot_path)

if __name__ == "__main__":
    main()
