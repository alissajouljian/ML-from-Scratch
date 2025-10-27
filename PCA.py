import numpy as np 


class PCA:
    def __init__(self, n_components= 2):
        self.n_components = n_components
        self.components = None
        self.mean = None 


    def fit(self, X, y ):
        self.mean = np.mean(X, axis= 0)
        X = X -  self.mean 

        # Relationship between features so we do X.T 
        cov = np.cov(X.T)

        eigenvalue, eigenvector = np.linalg.eig(cov)

        # decreasing order 
        idx = np.argsort(eigenvalue)[::-1]

        eigenvalue, eigenvector = np.linalg.eig(cov)
        eigenvalue = eigenvalue[idx]
        eigenvector = eigenvector[:, idx]

        self.components = eigenvector[:, :self.n_components] 


    def transform(self, X):
        return np.dot((X - self.mean ), self.components)
    




if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn import datasets
    import matplotlib.pyplot as plt


    iris = datasets.load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

    pca = PCA(2)
    pca.fit(X_train, y_train)
    y_pred = pca.transform(X_test)

    x1 = y_pred[:,0]
    x2 = y_pred[:,1] 

    plt.scatter( x1, x2, c=np.array(y_test), edgecolor="none", alpha=0.8, cmap=plt.cm.get_cmap("viridis", 3) )
    plt.colorbar( )
    plt.show()




