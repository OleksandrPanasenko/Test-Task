import random
import spacy
from spacy.training.example import Example
import os

# -------------------------------
# Synthetic Data Generator
# -------------------------------
class SyntheticAnimalData:
    def __init__(self, class_names):
        self.animals = class_names
        self.templates = [
            "There is a {animal} in the picture.",
            "I think I see a {animal} here.",
            "The photo clearly shows a {animal}.",
            "Is that a {animal} over there?",
            "Looks like a {animal} to me.",
            "A {animal} is standing in the field.",
            "In this image, there’s a {animal}.",
            "We can observe a {animal} in the photo.",
            "Seems like the image contains a {animal}.",
            "That’s definitely a {animal}."
        ]

    def generate(self, n_samples=200):
        data = []
        for _ in range(n_samples):
            animal = random.choice(self.animals)
            text = random.choice(self.templates).format(animal=animal)
            start = text.index(animal)
            end = start + len(animal)
            data.append((text, {"entities": [(start, end, "ANIMAL")]}))
        return data

# -------------------------------
# NER Trainer
# -------------------------------
class AnimalNER:
    def __init__(self, model_dir="models/spacy_ner"):
        self.model_dir = model_dir
        self.nlp = spacy.blank("en")  # blank English model
        if "ner" not in self.nlp.pipe_names:
            ner = self.nlp.add_pipe("ner")
        else:
            ner = self.nlp.get_pipe("ner")
        ner.add_label("ANIMAL")  # our entity label

    def train(self, train_data, n_iter=20):
        optimizer = self.nlp.begin_training()
        for itn in range(n_iter):
            random.shuffle(train_data)
            losses = {}
            for text, annotations in train_data:
                doc = self.nlp.make_doc(text)
                example = Example.from_dict(doc, annotations)
                self.nlp.update([example], sgd=optimizer, losses=losses)
            print(f"Iteration {itn+1}/{n_iter}, Losses: {losses}")
        os.makedirs(self.model_dir, exist_ok=True)
        self.nlp.to_disk(self.model_dir)

    def load(self):
        self.nlp = spacy.load(self.model_dir)

    def predict(self, text):
        doc = self.nlp(text)
        animals = [ent.text for ent in doc.ents if ent.label_ == "ANIMAL"]
        return animals