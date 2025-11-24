import argparse
import json
import torch
from torchvision import models
import numpy as np
from PIL import Image

def process_image(image_path):
    img = Image.open(image_path)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return transform(img).unsqueeze(0)

def load_checkpoint(filepath):
    checkpoint = torch.load(filepath)

    if checkpoint['arch'] == 'resnet':
        model = models.resnet50(pretrained=True)
    else:
        model = models.vgg16(pretrained=True)

    model.load_state_dict(checkpoint['state_dict'])
    model.class_to_idx = checkpoint['class_to_idx']
    return model

def predict(image_path, checkpoint, top_k=5):
    model = load_checkpoint(checkpoint)
    model.eval()

    img = process_image(image_path)
    logps = model(img)
    ps = torch.exp(logps)
    top_p, top_class = ps.topk(top_k, dim=1)

    return top_p.detach().numpy()[0], top_class.detach().numpy()[0]

