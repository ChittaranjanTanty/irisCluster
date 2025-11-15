import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import urllib.request
import warnings
warnings.filterwarnings('ignore')

class KMeansClustering:
    def __init__(self):
        self.data = None
        self.scaled_data = None
        self.model = None
        self.labels = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.processed_data = None
    
    def load_csv(self, file_path):
        """Load data from a CSV file"""
        try:
            self.data = pd.read_csv(file_path)
            print(f"Data loaded successfully. Shape: {self.data.shape}")
            print(self.data.head())
            return True
        except Exception as e:
            print(f"Error loading CSV file: {e}")
            return False
    
    def load_csv_from_web(self, url):
        """Load data from a CSV file on the web"""
        try:
            self.data = pd.read_csv(url)
            print(f"Data loaded successfully from web. Shape: {self.data.shape}")
            print(self.data.head())
            return True
        except Exception as e:
            print(f"Error loading CSV from web: {e}")
            return False
    
    def preprocess_data(self, columns=None):
        """Preprocess the data for clustering"""
        if self.data is None:
            print("No data loaded. Please load data first.")
            return False
        
        # Select only numeric columns if not specified
        if columns is None:
            numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_columns) < 2:
                print("Not enough numeric columns for clustering.")
                return False
            self.processed_data = self.data[numeric_columns]
            self.feature_names = numeric_columns
        else:
            self.processed_data = self.data[columns]
            self.feature_names = columns
        
        # Handle missing values
        self.processed_data = self.processed_data.dropna()
        
        # Scale the data
        self.scaled_data = self.scaler.fit_transform(self.processed_data)
        print(f"Data preprocessed. Shape: {self.scaled_data.shape}")
        return True
    
    def find_optimal_clusters(self, max_k=10):
        """Find optimal number of clusters using elbow method"""
        if self.scaled_data is None:
            print("No preprocessed data available. Please preprocess data first.")
            return None
        
        inertias = []
        k_range = range(1, min(max_k + 1, len(self.scaled_data)))
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42)
            kmeans.fit(self.scaled_data)
            inertias.append(kmeans.inertia_)
        
        # Plot elbow curve
        plt.figure(figsize=(10, 6))
        plt.plot(k_range, inertias, 'bo-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method for Optimal k')
        plt.grid(True)
        plt.show()
        
        return k_range, inertias
    
    def fit(self, n_clusters=3):
        """Fit K-means clustering model"""
        if self.scaled_data is None or self.processed_data is None:
            print("No preprocessed data available. Please preprocess data first.")
            return False
        
        self.model = KMeans(n_clusters=n_clusters, random_state=42)
        self.labels = self.model.fit_predict(self.scaled_data)
        
        print(f"K-means clustering completed with {n_clusters} clusters.")
        print(f"Inertia: {self.model.inertia_:.2f}")
        
        # Add cluster labels to original data
        if self.data is not None:
            self.data['Cluster'] = -1
            self.data.loc[self.processed_data.index, 'Cluster'] = self.labels
        
        return True
    
    def plot_clusters(self, x_col=0, y_col=1):
        """Plot the clusters"""
        if self.labels is None or self.scaled_data is None or not self.feature_names:
            print("No clustering results available. Please fit the model first.")
            return
        
        plt.figure(figsize=(10, 8))
        
        # If we have more than 2 dimensions, we'll plot the specified columns
        if self.scaled_data.shape[1] >= 2:
            x_data = self.scaled_data[:, x_col]
            y_data = self.scaled_data[:, y_col]
            
            scatter = plt.scatter(x_data, y_data, c=self.labels, cmap='viridis', alpha=0.7)
            if len(self.feature_names) > x_col:
                plt.xlabel(self.feature_names[x_col])
            if len(self.feature_names) > y_col:
                plt.ylabel(self.feature_names[y_col])
            plt.title('K-means Clustering Results')
            plt.colorbar(scatter)
        else:
            # For 1D data, plot against index
            x_data = range(len(self.scaled_data))
            y_data = self.scaled_data[:, 0]
            
            plt.scatter(x_data, y_data, c=self.labels, cmap='viridis', alpha=0.7)
            if len(self.feature_names) > 0:
                plt.xlabel('Index')
                plt.ylabel(self.feature_names[0])
            plt.title('K-means Clustering Results')
        
        plt.grid(True)
        plt.show()
    
    def plot_cluster_summary(self):
        """Plot cluster summary statistics"""
        if self.labels is None or self.processed_data is None:
            print("No clustering results available. Please fit the model first.")
            return
        
        # Create a summary dataframe
        cluster_summary = self.processed_data.copy()
        cluster_summary['Cluster'] = self.labels
        
        # Plot pairplot for all features
        if len(self.feature_names) > 1 and len(cluster_summary) > 0:
            # Ensure we're passing a DataFrame to pairplot
            if isinstance(cluster_summary, pd.DataFrame):
                plt.figure(figsize=(12, 10))
                sns.pairplot(cluster_summary, hue='Cluster', palette='viridis')
                plt.suptitle('Pairplot of Features by Cluster', y=1.02)
                plt.show()
        
        # Print cluster statistics
        print("\nCluster Summary Statistics:")
        print(cluster_summary.groupby('Cluster').describe())
    
    def get_cluster_centers(self):
        """Get the cluster centers in original scale"""
        if self.model is None or not self.feature_names:
            print("No model fitted. Please fit the model first.")
            return None
        
        # Transform cluster centers back to original scale
        centers_original = self.scaler.inverse_transform(self.model.cluster_centers_)
        
        # Create DataFrame with center information
        centers_df = pd.DataFrame(centers_original)
        # Add column names if we have them
        if self.feature_names and len(self.feature_names) > 0:
            centers_df.columns = self.feature_names
        centers_df.index = [f'Cluster_{i}' for i in range(len(centers_df))]
        
        return centers_df

def main():
    # Example usage with web data import
    print("K-Means Clustering Implementation with Web Data Import")
    print("=" * 55)
    
    # Initialize K-means clustering
    kmeans = KMeansClustering()
    
    # Load data from web (Iris dataset)
    iris_url = "https://gist.githubusercontent.com/curran/a08a1080b88344b0c8a7/raw/639388c2cbc2120a14dcf466e85730eb8be498bb/iris.csv"
    print(f"Loading Iris dataset from: {iris_url}")
    
    if kmeans.load_csv_from_web(iris_url):
        # For the Iris dataset, we want to use only the numeric columns
        numeric_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
        print(f"\nUsing columns: {numeric_columns}")
        
        # Preprocess data
        if kmeans.preprocess_data(numeric_columns):
            # Find optimal number of clusters
            print("\nFinding optimal number of clusters...")
            kmeans.find_optimal_clusters(max_k=10)
            
            # Fit with 3 clusters (since we know there are 3 species)
            kmeans.fit(n_clusters=3)
            
            # Plot clusters (using petal_length and petal_width for better visualization)
            kmeans.plot_clusters(x_col=2, y_col=3)  # petal_length and petal_width
            
            # Show cluster summary
            kmeans.plot_cluster_summary()
            
            # Get cluster centers
            centers = kmeans.get_cluster_centers()
            if centers is not None:
                print("\nCluster Centers:")
                print(centers)
            
            # Compare with actual species if available
            if kmeans.data is not None and 'species' in kmeans.data.columns:
                print("\nActual Species Distribution:")
                print(kmeans.data['species'].value_counts())
                
                print("\nCluster vs Species Comparison:")
                comparison = pd.crosstab(kmeans.data['Cluster'], kmeans.data['species'])
                print(comparison)

if __name__ == "__main__":
    main()