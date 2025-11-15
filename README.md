# K-Means Clustering Project

This project implements K-Means clustering algorithm in Python with CSV file import functionality, including web data import capabilities.

## Features

- Load data from local CSV files
- Load data from web URLs
- Preprocess data (handle missing values, scaling)
- Find optimal number of clusters using the elbow method
- Perform K-Means clustering
- Visualize clustering results
- Analyze cluster statistics

## Requirements

- Python 3.7+
- Libraries listed in [requirements.txt](requirements.txt)

## Installation

1. Clone or download this repository
2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

Run the main script:
```
python kmeans_clustering.py
```

The script will:
1. Download the Iris dataset from a web URL
2. Load the data
3. Preprocess it
4. Find the optimal number of clusters
5. Perform clustering with K=3
6. Display visualizations and statistics

## Custom Data

### Using Local CSV Files
To use your own CSV file:
1. Modify the `main()` function in `kmeans_clustering.py`
2. Replace the web URL with the path to your CSV file
3. Adjust column selection if needed

Example:
```python
# Initialize K-means clustering
kmeans = KMeansClustering()

# Load your local data
kmeans.load_csv('your_data.csv')

# Preprocess specific columns (optional)
kmeans.preprocess_data(['column1', 'column2', 'column3'])

# Continue with analysis...
```

### Using Web CSV Files
To use a CSV file from the web:
1. Modify the `main()` function in `kmeans_clustering.py`
2. Replace the URL with your web CSV URL
3. Adjust column selection if needed

Example:
```python
# Initialize K-means clustering
kmeans = KMeansClustering()

# Load data from web
kmeans.load_csv_from_web('https://example.com/your_data.csv')

# Preprocess specific columns (optional)
kmeans.preprocess_data(['column1', 'column2', 'column3'])

# Continue with analysis...
```

## Files

- `kmeans_clustering.py`: Main implementation
- `requirements.txt`: Dependencies

## Class Methods

- `load_csv(file_path)`: Load data from a local CSV file
- `load_csv_from_web(url)`: Load data from a web CSV URL
- `preprocess_data(columns=None)`: Preprocess the data
- `find_optimal_clusters(max_k=10)`: Find optimal number of clusters
- `fit(n_clusters=3)`: Perform K-Means clustering
- `plot_clusters(x_col=0, y_col=1)`: Visualize clusters
- `plot_cluster_summary()`: Show cluster statistics
- `get_cluster_centers()`: Get cluster centers in original scale