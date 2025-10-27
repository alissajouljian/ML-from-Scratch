import numpy as np


class LinearRegression:
    def __init__(self, learning_rate=0.01, n_iters=200):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weight = None
        self.bias = None

    def fit(self, X, y):
        n_sample, n_feature = X.shape
        self.weight = np.zeros(n_feature)
        self.bias = 0

        for i in range(self.n_iters):
            y_pred = np.dot(X, self.weight) + self.bias
            dw = (1 / n_sample) * np.dot(X.T, (y_pred - y))
            db = (1 / n_sample) * np.sum(y_pred - y)

            self.weight -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        y_pred = np.dot(X, self.weight) + self.bias
        return y_pred

    def score(self, X, y):
        y_pred = self.predict(X)
        score = np.mean((y - y_pred) ** 2)
        return score


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn import datasets
    import matplotlib.pyplot as plt

    X, y = datasets.make_regression(n_samples=1000, n_features=1, noise=20, random_state=4)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

    reg = LinearRegression()
    reg.fit(X_train, y_train)
    predictions = reg.predict(X_test)

    # plt.figure(figsize=(8, 6))
    # # Actual data
    # plt.scatter(X_test, y_test, color='blue', label='Actual data')

    # # Predicted line
    # plt.plot(X_test, predictions, color='red', linewidth=2, label='Predicted line')

    # plt.xlabel('Feature')
    # plt.ylabel('Target')
    # plt.title('Linear Regression Fit')
    # plt.legend()
    # plt.show()

    print(reg.score(X_test, y_test))
