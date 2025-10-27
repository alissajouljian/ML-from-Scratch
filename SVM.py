import numpy as np
from cvxopt import matrix, solvers
solvers.options['show_progress'] = False

# kernals as global 
def linear_kernel(x, y):
    return np.dot(x, y)

def polynomial_kernel(x, y, p=3):
    return (1 + np.dot(x, y)) ** p

def rbf_kernel(x, y, sigma=1.0):
    return np.exp(-np.linalg.norm(x - y) ** 2 / (2 * sigma ** 2))


class SVM_grad:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        n_samples, n_features = X.shape

        y_ = np.where(y <= 0, -1, 1)

        # init weights
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.w) - self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.lr * (2 * self.lambda_param * self.w - np.dot(x_i, y_[idx]))
                    self.b -= self.lr * y_[idx]


    def predict(self, X):
        approx = np.dot(X, self.w) - self.b
        return np.sign(approx)

    def accuracy(self, y_true, y_pred):
        return np.sum(y_true == y_pred) / len(y_true)



class SVM_min:
    def __init__(self, C=None, kernel=linear_kernel):
        self.C = C
        self.kernel = kernel
        self.alpha = None
        self.b = 0
        self.X_train = None
        self.y_train = None
        self.sv_idx = None

    def fit(self, X, y):
        n_samples = X.shape[0]
        self.X_train = X
        #  Binary case: convert labels to -1/+1 
        self.y_train = np.where(y <= 0, -1, 1).astype(float)

        #  kernel 
        K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                K[i, j] = self.kernel(X[i], X[j])

        P = matrix(np.outer(self.y_train, self.y_train) * K)
        q = matrix(-np.ones(n_samples))

        if self.C is None:
            G = matrix(-np.eye(n_samples))
            h = matrix(np.zeros(n_samples))
        else:
            G = matrix(np.vstack((-np.eye(n_samples), np.eye(n_samples))))
            h = matrix(np.hstack((np.zeros(n_samples), np.ones(n_samples) * self.C)))

        A = matrix(self.y_train.reshape(1, -1))
        b = matrix(np.zeros(1))

        sol = solvers.qp(P, q, G, h, A, b)
        alpha = np.ravel(sol['x'])

        # support vectors
        sv = alpha > 1e-5
        self.alpha = alpha[sv]
        self.sv_idx = np.arange(len(alpha))[sv]

        self.b = np.mean([self.y_train[i] - np.sum(self.alpha * self.y_train[sv] * K[i, sv])
                          for i in range(n_samples) if sv[i]])



    def project(self, X):
        y_proj = np.zeros(X.shape[0])
        for i in range(X.shape[0]):
            s = 0
            for a, y_i, x_i in zip(self.alpha, self.y_train[self.sv_idx], self.X_train[self.sv_idx]):
                s += a * y_i * self.kernel(x_i, X[i])
            y_proj[i] = s
        return y_proj + self.b

    def predict(self, X):
        return np.sign(self.project(X))
    
    def accuracy(self, y_true, y_pred):
        return np.sum(y_true == y_pred) / len(y_true)


if __name__ == "__main__":
    from sklearn.datasets import make_blobs
    from sklearn.model_selection import train_test_split
    import matplotlib.pyplot as plt

    X, y = make_blobs(n_samples=100, n_features=10, centers=2, cluster_std=1.05, random_state=123)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)
    # grad 
    svm_grad = SVM_grad()
    svm_grad.fit(X_train, y_train)
    y_pred_grad = svm_grad.predict(X_test)
    print("Gradient SVM Accuracy (Linear Kernel):", svm_grad.accuracy(y_test, y_pred_grad))
    # min 
    svm_min = SVM_min(C=1.0, kernel=lambda x, y: rbf_kernel(x, y, sigma=1.0))
    svm_min.fit(X_train, y_train)
    y_pred_qp = svm_min.predict(X_test)
    print("QP Kernel SVM Accuracy (RBF Kernel):", svm_min.accuracy(y_test, y_pred_qp))
    # Visualization 
    # def plot_decision_boundary(clf, X, y, title):
    #     x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    #     y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    #     xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
    #                          np.linspace(y_min, y_max, 200))
    #     grid = np.c_[xx.ravel(), yy.ravel()]
    #     Z = clf.predict(grid)
    #     Z = Z.reshape(xx.shape)
    #     plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    #     plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors="k")
    #     plt.title(title)
    #     plt.show()

    # plot_decision_boundary(svm_grad, X_test, y_test, "Gradient SVM (Linear Kernel)")
    # plot_decision_boundary(svm_min, X_test, y_test, "QP Kernel SVM (RBF Kernel)")
