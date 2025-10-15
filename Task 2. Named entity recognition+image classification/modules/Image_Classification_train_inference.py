from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.data import AUTOTUNE
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.preprocessing import image_dataset_from_directory
from json import dump, load

class ImageTrainer ():
    def __init__(self, modelSavePath):
        self.modelSavePath = modelSavePath
    def train_model(self):
        # ---- Download dataset ----
        import kagglehub

        from os.path import join
        # Download latest version
        path = kagglehub.dataset_download("alessiocorrado99/animals10")

        dir_path = join(path, 'raw-img')

        translate = {"cane": "dog", "cavallo": "horse", "elefante": "elephant", "farfalla": "butterfly", "gallina": "chicken", "gatto": "cat", "mucca": "cow", "pecora": "sheep", "scoiattolo": "squirrel", "ragno": "spider"}
        from os import rename, listdir
        for dirname in listdir(dir_path):
            if dirname in translate:
                rename(join(dir_path, dirname), join(dir_path, translate[dirname]))

        # ---- Load dataset ----
        train_ds = image_dataset_from_directory(
            dir_path,
            image_size=(160, 160),   # MobileNetV2 default input size
            batch_size=32,
            label_mode='int',
            validation_split=0.2,
            subset='training',
            seed=42
        )

        val_ds = image_dataset_from_directory(
            dir_path,
            image_size=(160, 160),
            batch_size=32,
            label_mode='int',
            validation_split=0.2,
            subset='validation',
            seed=42
        )

        class_names = train_ds.class_names
        
        with open('class_names.json', 'w') as f:
            dump(class_names, f)

        # ---- Preprocess and optimize pipeline ----

        train_ds = (
            train_ds
            .map(lambda x, y: (preprocess_input(x), y))
            .cache()
            .shuffle(1000)
            .prefetch(buffer_size=AUTOTUNE)
        )

        val_ds = (
            val_ds
            .map(lambda x, y: (preprocess_input(x), y))
            .cache()
            .prefetch(buffer_size=AUTOTUNE)
        )

        # ---- Load pretrained MobileNetV2 ----
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(160, 160, 3))

        # Freeze the convolutional base to train only the new classifier
        base_model.trainable = False

        # ---- Build the classifier ----
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),       # much faster than Flatten()
            Dense(64, activation='relu'),   # fewer parameters than 128
            Dropout(0.3),
            Dense(len(class_names), activation='softmax')
        ])

        # ---- Compile ----
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # ---- Train (1 epoch for demo) ----
        model.fit(train_ds, validation_data=val_ds, epochs=1, verbose=1)
        
        model.save(self.modelSavePath)

class ImageInferer ():
    def __init__(self, modelPath, class_names_file='class_names.json'):
        try:
            with open(class_names_file, 'r') as f:
                self.class_names = load(f)
        except FileNotFoundError:
            ImageTrainer(modelSavePath=modelPath).train_model()
            with open(class_names_file, 'r') as f:
                self.class_names=load(f)
        self.modelPath = modelPath
    def classify_image(self, imagePath):
        
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing import image
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        from numpy import expand_dims, argmax
        try:
            model_loaded=load_model(self.modelPath)
        except:
            ImageTrainer(modelSavePath=self.modelPath).train_model()
            model_loaded=load_model(self.modelPath)

        # Load and preprocess the image
        img = image.load_img(imagePath, target_size=(160, 160))
        img_array = image.img_to_array(img)
        img_array = expand_dims(img_array, axis=0)  # add batch dimension
        img_array = preprocess_input(img_array)
        result=model_loaded.predict(img_array)

        predicted_class = self.class_names[argmax(result)]

        return predicted_class



