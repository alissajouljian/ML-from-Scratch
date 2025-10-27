import numpy as np


class LogisticRegression:
    def __init__(self, learning_rate=0.1, n_iters=2000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weight = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            linear = np.dot(X, self.weight) + self.bias
            y_pred = self._sigmoid(linear)

            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            self.weight -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_proba(self, X):
        linear = np.dot(X, self.weight) + self.bias
        return self._sigmoid(linear)

    def predict(self, X):
        y_pred_proba = self.predict_proba(X)
        y_pred = [1 if i > 0.5 else 0 for i in y_pred_proba]
        return np.array(y_pred)

    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn import datasets

    bc = datasets.load_breast_cancer()
    X, y = bc.data, bc.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

    logist = LogisticRegression()
    logist.fit(X_train, y_train)
    y_pred = logist.predict(X_test)
    print(logist.score(X_test, y_test))
