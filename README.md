# Flower Image Classifier 🌸

This project is part of the Udacity AI Programming with Python Nanodegree.  
The objective of the project is to train an image classifier using transfer learning on a dataset of flower images.

## Features
- Uses pretrained torchvision models (VGG16, ResNet)
- Trainable classifier
- GPU/CPU support
- Model checkpoint saving & loading
- Command line inference (predict.py)
- Notebook training workflow

## Files
- ImageClassifier.ipynb  – development notebook
- train.py – training script
- predict.py – inference script
- checkpoint.pth – saved trained model
- cat_to_name.json – class-to-flower mapping

## Example usage

Training:


python train.py flowers/ --gpu --epochs 5 --arch vgg --learning_rate 0.002 --hidden_units 512


Prediction:


python predict.py image.jpg checkpoint.pth --top_k 5 --category_names cat_to_name.json --gpu


## Results
- Validation accuracy: ~%
- Test accuracy: ~%

## Author
Rinad Mohammed Alghamdi
