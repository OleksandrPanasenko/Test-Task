# MNIST Classifier

## Overview

This project implements a classifier for MNIST image dataset (hand-written digits), using following methods: 

* random forest classifier
* fast forward Neural Network
* Convoluted Neural Network

## Folder Structure

- `mnist_classifier_interface.py` – Interface for implementing model classes
- `random_forest_mnist.py` – Random Forest model class
- `nn_mnist.py` – Forward Neual Network model class
- `cnn_mnist.py` – Convoluted Neual Network model class
- `mnist_classifier.py` – general Classifier Class
- `utils.py` – dataset preprocessing and helper functions
- `main.ipynb` – demo of classifier use
- `requirements.txt` – all Python dependencies

## How to Run

1. Install dependencies: `pip install -r requirements.txt`
2. Open `main.ipynb`
3. Run first two cells (import libraries+data)
4. Run cells with desired model
