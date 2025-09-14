import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import os
import shutil
from glob import glob
from tqdm import tqdm


class ImageClusterClassifier:
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def extract_features(self, image_paths, target_size=(224, 224)):
        """Extract color and texture features from images"""
        features = []
        valid_paths = []  # Keep track of paths that were successfully processed

        for image_path in tqdm(image_paths, desc="Extracting features"):
            try:
                # Read and resize image
                img = cv2.imread(image_path)
                if img is None:
                    print(f"Could not read image: {image_path}")
                    continue

                img = cv2.resize(img, target_size)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Color features (mean and std of each channel)
                color_features = []
                for channel in range(3):
                    color_features.append(np.mean(img[:, :, channel]))
                    color_features.append(np.std(img[:, :, channel]))

                # Texture features (using Sobel filters)
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
                sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)

                texture_features = [
                    np.mean(sobelx), np.std(sobelx),
                    np.mean(sobely), np.std(sobely)
                ]

                # Combine all features
                all_features = color_features + texture_features
                features.append(all_features)
                valid_paths.append(image_path)

            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue

        return np.array(features), valid_paths

    def fit(self, image_paths):
        """Train the clustering model"""
        print("Extracting features...")
        features, self.valid_paths = self.extract_features(image_paths)

        if len(features) == 0:
            raise ValueError("No valid images found for clustering")

        print("Scaling features...")
        features_scaled = self.scaler.fit_transform(features)

        print("Clustering...")
        self.kmeans.fit(features_scaled)
        self.is_fitted = True

        # Calculate silhouette score
        score = silhouette_score(features_scaled, self.kmeans.labels_)
        print(f"Silhouette Score: {score:.3f}")

        return self.kmeans.labels_

    def predict(self, image_paths):
        """Predict clusters for new images"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        features, valid_paths = self.extract_features(image_paths)
        features_scaled = self.scaler.transform(features)
        return self.kmeans.predict(features_scaled), valid_paths

    def split_into_folders(self, image_paths, labels, output_base_dir):
        """Split images into separate folders based on cluster labels"""
        # Create output directory if it doesn't exist
        if not os.path.exists(output_base_dir):
            os.makedirs(output_base_dir)

        # Create cluster folders
        cluster_folders = []
        for i in range(self.n_clusters):
            cluster_dir = os.path.join(output_base_dir, f'cluster_{i}')
            if not os.path.exists(cluster_dir):
                os.makedirs(cluster_dir)
            cluster_folders.append(cluster_dir)

        # Copy images to respective cluster folders
        print("Splitting images into clusters...")
        for img_path, cluster_id in tqdm(zip(image_paths, labels), total=len(image_paths)):
            try:
                # Get filename and create destination path
                filename = os.path.basename(img_path)
                dest_path = os.path.join(cluster_folders[cluster_id], filename)

                # Copy the file
                shutil.copy2(img_path, dest_path)

            except Exception as e:
                print(f"Error copying {img_path}: {e}")

        print(f"Images successfully split into {self.n_clusters} clusters in: {output_base_dir}")

        # Print cluster statistics
        self.print_cluster_stats(cluster_folders)

    def print_cluster_stats(self, cluster_folders):
        """Print statistics about each cluster"""
        print("\nCluster Statistics:")
        print("-" * 30)
        for i, folder in enumerate(cluster_folders):
            num_images = len([f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            print(f"Cluster {i}: {num_images} images")

    def visualize_clusters(self, image_paths, labels, n_samples=5):
        """Visualize sample images from each cluster"""
        fig, axes = plt.subplots(self.n_clusters, n_samples, figsize=(15, 10))
        if self.n_clusters == 1:
            axes = axes.reshape(1, -1)

        for cluster_id in range(self.n_clusters):
            cluster_images = [img for img, label in zip(image_paths, labels) if label == cluster_id]
            sample_images = cluster_images[:n_samples]

            for j, img_path in enumerate(sample_images):
                if j < n_samples:
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        if self.n_clusters > 1:
                            axes[cluster_id, j].imshow(img)
                            axes[cluster_id, j].set_title(f'Cluster {cluster_id}')
                            axes[cluster_id, j].axis('off')
                        else:
                            axes[j].imshow(img)
                            axes[j].set_title(f'Cluster {cluster_id}')
                            axes[j].axis('off')

        plt.tight_layout()
        plt.show()


# Example usage
if __name__ == "__main__":
    # Input directory containing images
    input_dir = r"D:\DiabeticRetinopathy_Exp\Aptos Dataset\APTOS IMAGES\class_0"

    # Output directory where clustered folders will be created
    output_dir = r"D:\DiabeticRetinopathy_Exp\Aptos Dataset\APTOS IMAGES\clustered_class_0"

    # Get all images from input directory
    image_paths = glob(os.path.join(input_dir, "*.jpeg")) + \
                  glob(os.path.join(input_dir, "*.jpg")) + \
                  glob(os.path.join(input_dir, "*.png"))

    # Limit to a reasonable number for demonstration
    image_paths = image_paths[:]

    if not image_paths:
        print("No images found! Check your input directory path.")
        print("Current working directory:", os.getcwd())
    else:
        print(f"Found {len(image_paths)} images")

        # Initialize and train classifier
        classifier = ImageClusterClassifier(n_clusters=3)
        labels = classifier.fit(image_paths)

        # Visualize results
        classifier.visualize_clusters(image_paths, labels)

        # Split images into separate folders based on clusters
        classifier.split_into_folders(image_paths, labels, output_dir)

        # Show cluster distribution
        unique, counts = np.unique(labels, return_counts=True)
        print("\nFinal Cluster Distribution:")
        for cluster_id, count in zip(unique, counts):
            print(f"Cluster {cluster_id}: {count} images")