import numpy as np
import matplotlib.pyplot as plt


class KMeans:
    def __init__(self, K, max_iters= 100, plot_steps = False):
        self.K = K 
        self.max_iters = max_iters
        self.plot_steps = plot_steps
        self.clusters = [[] for _ in range(self.K)]
        self.centroids= []

    def predict(self, X):
        self.X = X
        self.n_samples , self.n_features = X.shape

        # random centroids
        random_samples_idx = np.random.choice( self.n_samples, self.K, replace = False)
        self.centroids = [self.X[idx] for idx in random_samples_idx ]

        for _ in range(self.max_iters):
            # assign samples to closet cenntroids
            self.clusters = self.create_clusters(self.centroids)

            if self.plot_steps:
                self.plot()
            # calculate new centroids
            old_centroids = self.centroids
            self.centroids = self._get_centroids(self.clusters)
            
            if self._is_converged(old_centroids,self.centroids):
                break

            if self.plot_steps:
                self.plot()
        
        # return  labels 
        return self._get_cluster_labels(self.clusters)
    

    def _get_cluster_labels(self, clusters):
        labels = np.empty(self.n_samples)
        for cluster_idx , c in enumerate(clusters):
            for sample_idx in c:
                labels[sample_idx] = cluster_idx

        return labels


        
    def create_clusters(self, centroids):
        clusters = [[] for _ in range(self.K)]
        for idx, sample in enumerate(self.X):
            centroids_idx = self._closet_centroids(sample, centroids)
            clusters[centroids_idx].append(idx)
        return clusters

    def _closet_centroids(self, sample , centroids):
        distance = [self.euclidian_distance(sample , point) for point in centroids]
        closet_idx = np.argmin(distance)
        return closet_idx

    def euclidian_distance(self , sample, point):
        return np.sqrt(np.sum((sample - point)**2))
    

    def _get_centroids(self, clusters):
        # assign mean value for cluster  to centriod
        centroids = np.zeros ( (self.K , self.n_features))
        for cluster_idx, cluster in enumerate(clusters):
            cluster_mean = np.mean(self.X[cluster], axis = 0)
            centroids[cluster_idx] = cluster_mean

        return centroids
    


    def _is_converged(self, old_centriods, centroids):
        distances = [self.euclidian_distance(old_centriods[i],centroids[i]) for i in range(self.K)]
        return sum(distances) == 0 
    

    def plot(self):
        fig, ax = plt.subplots(figsize=(12, 8))

        for i, index in enumerate(self.clusters):
            point = self.X[index].T
            ax.scatter(*point)

        for point in self.centroids:
            ax.scatter(*point, marker="x", color="black", linewidth=2)

        plt.show()


# if __name__ == "__main__":
#     from sklearn.datasets import make_blobs

#     X, y = make_blobs(
#         centers=3, n_samples=500, n_features=2, shuffle=True, random_state=40)
#     print(X.shape)

#     clusters = len(np.unique(y))
#     print(clusters)

#     k = KMeans(K=clusters, max_iters=150, plot_steps=True)
#     y_pred = k.predict(X)

#     k.plot()