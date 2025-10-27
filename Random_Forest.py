from decision_tree import DecisionTree
import numpy as np
from collections import Counter


class RandomForest:
    def __init__(self, n_trees=10, max_depth=100, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = []

    def _bootstrap_sampling(self, X, y):
        n_samples = X.shape[0]
        idx = np.random.choice(n_samples, n_samples, replace=True)
        return X[idx], y[idx]

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n_trees):
            tree = DecisionTree(self.max_depth, self.min_samples_split, self.n_features)
            X_sample, y_sample = self._bootstrap_sampling(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]

    def predict(self, X):
        all_predictions = np.array([tree.predict(X) for tree in self.trees])
        # all prediction from all trees for a sample to be in a list 
        tree_preds = np.swapaxes(all_predictions, 0, 1)
        predictions = np.array([self._most_common_label(preds) for preds in tree_preds])
        return predictions

    def score(self, X, y):
        y_pred = self.predict(X)
        accuracy = np.sum(y_pred == y) / len(y)
        return accuracy


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn import datasets

    bc = datasets.load_breast_cancer()
    X, y = bc.data, bc.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

    rf = RandomForest(n_trees=10, max_depth=10)
    rf.fit(X_train, y_train)
    print("Random Forest Accuracy:", rf.score(X_test, y_test))
