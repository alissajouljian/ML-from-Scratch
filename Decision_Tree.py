import numpy as np
from collections import Counter


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # shows the most common value of the node

    def is_leaf_node(self):
        return self.value is not None


class DecisionTree:
    def __init__(self, max_depth=100, min_samples_split=2, n_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.root = None

    def fit(self, X, y):
        self.n_features = X.shape[1] if not self.n_features else min(self.n_features, X.shape[1])
        self.root = self._grow_tree(X, y)

    def _most_common_label(self, y):
        counter = Counter(y)
        value = counter.most_common(1)[0][0]
        return value

    def _entropy(self, y):
        ps = np.bincount(y) / len(y)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])

    def _split(self, X_column, threshold):
        left_indx = np.argwhere(X_column <= threshold).flatten()
        right_indx = np.argwhere(X_column > threshold).flatten()
        return left_indx, right_indx

    def information_gain(self, y, X_column, threshold):
        parent_entropy = self._entropy(y)
        left_indx, right_indx = self._split(X_column, threshold)
        if len(left_indx) == 0 or len(right_indx) == 0:
            return 0
        n = len(y)
        n_l, n_r = len(left_indx), len(right_indx)
        e_l = self._entropy(y[left_indx])
        e_r = self._entropy(y[right_indx])
        child_entropy = (n_l / n) * e_l + (n_r / n) * e_r
        info_gain = parent_entropy - child_entropy
        return info_gain

    def _best_split(self, X, y, feat_idx):
        best_gain = -1
        split_idx, split_threshold = None, None
        for i in feat_idx:
            X_column = X[:, i]
            thresholds = np.unique(X_column)
            for t in thresholds:
                gain = self.information_gain(y, X_column, t)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = i
                    split_threshold = t
        return split_idx, split_threshold

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))
        if depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split:
            label_value = self._most_common_label(y)
            return Node(value=label_value)
        feat_idx = np.random.choice(n_features, self.n_features, replace=False)
        best_feature, best_threshold = self._best_split(X, y, feat_idx)
        left_indx, right_indx = self._split(X[:, best_feature], best_threshold)
        left = self._grow_tree(X[left_indx, :], y[left_indx], depth + 1)
        right = self._grow_tree(X[right_indx, :], y[right_indx], depth + 1)
        return Node(best_feature, best_threshold, left, right)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def score(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return np.sum(y_test == y_pred) / len(y_pred)


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn import datasets

    bc = datasets.load_breast_cancer()
    X, y = bc.data, bc.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

    tree = DecisionTree()
    tree.fit(X_train, y_train)
    y_pred = tree.predict(X_test)

    print(tree.score(X_test, y_test))
