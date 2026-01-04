# Mall Customer Segmentation using K-means Clustering

This project applies K-means clustering to segment customers of a retailer's store based on their purchase history, using the [Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python).

## Project Structure

- `main.py` — Main script for data loading, preprocessing, clustering, and visualization
- `requirements.txt` — Python dependencies
- `data/` — Contains the dataset (`Mall_Customers.csv`)

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Run the analysis:
   ```
   python main.py
   ```

## Methodology

- **Data Exploration:** Basic statistics and missing value checks.
- **Preprocessing:** Gender encoding and feature selection (`Age`, `Annual Income (k$)`, `Spending Score (1-100)`).
- **Clustering:** K-means with the optimal number of clusters determined by the elbow method.
- **Visualization:** 2D scatter plot of customer segments.

## Results

- The script visualizes customer segments, helping the retailer understand different customer groups based on income and spending score.

## References

- [Kaggle Dataset: Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
