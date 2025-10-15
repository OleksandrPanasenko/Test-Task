class MnistClassifier:
    def __init__(self, algorithm):
        if algorithm == 'rf':
            from random_forest_mnist import RandomForestMnist
            self.classifier = RandomForestMnist()
        elif algorithm == 'nn':
            from nn_mnist import FeedForwardMnist
            self.classifier = FeedForwardMnist()
        elif algorithm == 'cnn':
            from cnn_mnist import CnnMnist
            self.classifier = CnnMnist()
        else:
            raise ValueError("Unknown algorithm. Use 'rf', 'nn', or 'cnn'.")

    def train(self, X_train, y_train):
        self.classifier.train(X_train, y_train)

    def predict(self, X_test):
        return self.classifier.predict(X_test)