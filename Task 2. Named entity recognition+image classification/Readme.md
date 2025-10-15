# Animal Understanding & Verification Pipeline

## Overview

This project builds a **complete multi-modal ML pipeline** that:

1. Understands which animal is mentioned in a user’s sentence (using  **Named Entity Recognition — NER** ).
2. Checks whether that animal appears in an image (using  **Image Classification** ).
3. Returns a single  **boolean value** : `True` if the text matches the image, otherwise `False`.

The goal is to integrate **Natural Language Processing (NLP)** and **Computer Vision (CV)** into one unified system.

---

## Repository Contents

* **`NER_train.py`** — Generates a synthetic dataset and trains a DistilBERT-based model to recognize animal names in text.
* **`NER_infer.py`** — Performs inference with the trained NER model, extracting animal entities from input sentences.
* **`Image_classification_train_inference.py`** — Trains and performs inference with a ResNet18-based classifier that identifies animals in images.
* **`Exploratory data analysis.ipynb`** — Jupyter notebook for exploring and visualizing dataset structure, balance, and example outputs.
* **`Pipeline_boolean.py`** — The  **main runnable file**. Automatically checks if models exist, trains them if missing, and outputs a boolean result comparing text and image content.
* **`requirements.txt`** — List of required Python libraries.
* **`README.md`** — Documentation and setup guide.

---

## Model Overview

### Named Entity Recognition (NER)

* **Model:** DistilBERT (transformer encoder — not an LLM)
* **Task:** Identify animal names in text.
* **Data:** Synthetic dataset automatically created in `NER_train.py`.

### Image Classification

* **Model:** ResNet18 (pretrained on ImageNet, fine-tuned on 10 animal categories)
* **Task:** Classify the animal in the given image.

### Combined Pipeline

* **Input:** A text string and an image path.
* **Output:** `True` if the NER-detected animal matches the image classification result, otherwise `False`.
* **Behavior:** If models are missing, the system trains them automatically before inference.

---

## How to Run

<pre class="overflow-visible!" data-start="2309" data-end="2497"><div class="contain-inline-size rounded-2xl relative bg-token-sidebar-surface-primary"><div class="sticky top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span># Install dependencies</span><span>
pip install -r requirements.txt

</span><span># Run the full pipeline</span><span>
python Pipeline_boolean.py --text </span><span>"There is a cat in the picture."</span><span> --image </span><span>"test_images/cat.jpg"</span><span>
</span></span></code></div></div></pre>

The pipeline will:

1. Check if NER and image classification models exist.
2. Train them if they are missing.
3. Perform inference using the provided text and image.
4. Print and return a single boolean result (`True` or `False`).

---

## Unique class names

["butterfly", "cat", "chicken", "cow", "dog", "elephant", "horse", "sheep", "spider", "squirrel"]

---

## Edge cases

Since the NER model was trained on limited amount of similar sentences and doesn't employ tokenization, name of the animal should either be the first word of the sentence, or have 'a' article immediately before
