from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from mnist_classifier_interface import MnistClassifierInterface

class CnnMnist(MnistClassifierInterface):
    def __init__(self):
        self.model = Sequential([
            Conv2D(32, kernel_size=(3,3), activation='relu', input_shape=(28,28,1)),
            MaxPooling2D(pool_size=(2,2)),
            Flatten(),
            Dense(128, activation='relu'),
            Dense(10, activation='softmax')
        ])
        self.model.compile(optimizer='adam',
                           loss='categorical_crossentropy',
                           metrics=['accuracy'])

    def train(self, X_train, y_train):
        y_train = to_categorical(y_train, 10)
        self.model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=1)

    def predict(self, X_test):
        preds = self.model.predict(X_test)
        return preds.argmax(axis=1)