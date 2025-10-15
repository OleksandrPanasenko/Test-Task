from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from mnist_classifier_interface import MnistClassifierInterface

class FeedForwardMnist(MnistClassifierInterface):
    def __init__(self):
        self.model = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(10, activation='softmax')
    ])

    def train(self, X_train, y_train):
        y_train = to_categorical(y_train, 10)
        self.model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)

    def predict(self, X_test):
        preds = self.model.predict(X_test)
        return preds.argmax(axis=1)