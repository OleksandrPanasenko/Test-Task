from modules.NER_train import SyntheticAnimalData, AnimalNER

class AnimalClassifyNER:
    def __init__(self, class_names):
        self.classifier = AnimalNER()
        self.class_names = class_names
        try:
            self.classifier.load()
        except:
            self.classifier.train(SyntheticAnimalData(self.class_names).generate(n_samples=20))

    def extract(self, text: str):
        results = self.classifier.predict(text)
        return [r.lower() for r in results if r in self.class_names]