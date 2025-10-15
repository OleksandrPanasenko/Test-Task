
from modules.Image_Classification_train_inference import ImageTrainer, ImageInferer
from modules.NER_infer import AnimalClassifyNER as NERInferer
from os import makedirs

class Pipeline:
    def __init__(self):
        makedirs("models/animals_model/", exist_ok=True)
        self.image_inferer = ImageInferer(modelPath="models/animals_model/model.h5", class_names_file='class_names.json')

        self.ner_inferer = NERInferer(class_names=self.image_inferer.class_names)
    def classify_image(self, imagePath, text):
        animal = self.image_inferer.classify_image(imagePath)
        entities = self.ner_inferer.extract(text)
        return animal in entities
    
if __name__ == "__main__":
    image_address=input("Enter image path (e.g., samples/example_dog.jpeg): ")
    text_input=input("Enter text (e.g., there is a dog): ")
    result = Pipeline().classify_image(image_address, text_input)
    print(result)