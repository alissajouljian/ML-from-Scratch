import numpy as np


class NaiveBayes:
    def fit(self, X, y):
        n_samples, n_feautures = X.shape
        self._classes = np.unique(y)
        n_classes =  len(self._classes)

        self._mean = np.zeros((n_classes,n_feautures)) 
        self._var = np.zeros((n_classes,n_feautures)) 
        self._prior = np.zeros((n_classes)) 

        for idx, c in enumerate(self._classes):
            X_c = X[y == c]
            # all samples with the label x   mean var, prior 
            self._mean[idx, :] = X_c.mean(axis = 0)
            self._var[idx, :] = X_c.var(axis = 0)
            self._prior[idx] = X_c.shape[0] / float(n_samples)


    def predict(self, X):
        y_pred = [self._predict(x) for x in X]
        return np.array(y_pred)
    
    def _predict(self, x):
        posteriors = []

        for idx, c in enumerate(self._classes):
            prior = np.log (self._prior[idx])
            posterior = np.sum(np.log(self._pdf(x ,idx)))
            posterior += prior 
            posteriors.append(posterior)

        return self._classes[np.argmax(posteriors)]


    def _pdf(self, x ,class_idx):
        mean = self._mean[class_idx]
        var = self._var[class_idx]
        numerator = np.exp(-(x - mean) ** 2 / (2 * var))
        denumerator = np.sqrt(2* np.pi * var )
        return numerator / denumerator
    
    def score(self, X, y):
        y_pred = self.predict(X)
        accuracy = np.sum(y_pred == y) / len(y)
        return accuracy


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn import datasets

    
    X, y = datasets.make_classification(n_samples=100, n_features=10, n_classes=2, random_state=123 )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)

    NB = NaiveBayes()
    NB.fit(X_train, y_train)
    y_pred = NB.predict(X_test)
    print(NB.score(X_test, y_test))








        







