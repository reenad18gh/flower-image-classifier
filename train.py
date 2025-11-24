import argparse
import torch
from torch import nn, optim
from torchvision import datasets, transforms, models
import json
import os

def get_input_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', type=str)
    parser.add_argument('--save_dir', type=str, default='checkpoint.pth')
    parser.add_argument('--arch', type=str, default='vgg')
    parser.add_argument('--learning_rate', type=float, default=0.002)
    parser.add_argument('--hidden_units', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--gpu', action='store_true')
    return parser.parse_args()

def train_model(args):
    data_transforms = {
        'train': transforms.Compose([transforms.RandomRotation(30),
                                     transforms.RandomResizedCrop(224),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.ToTensor(),
                                     transforms.Normalize([0.485, 0.456, 0.406],
                                                          [0.229, 0.224, 0.225])]),
        'valid': transforms.Compose([transforms.Resize(255),
                                     transforms.CenterCrop(224),
                                     transforms.ToTensor(),
                                     transforms.Normalize([0.485, 0.456, 0.406],
                                                          [0.229, 0.224, 0.225])])
    }

    image_datasets = {
        'train': datasets.ImageFolder(args.data_dir + '/train', transform=data_transforms['train']),
        'valid': datasets.ImageFolder(args.data_dir + '/valid', transform=data_transforms['valid']),
    }

    dataloaders = {
        'train': torch.utils.data.DataLoader(image_datasets['train'], batch_size=64, shuffle=True),
        'valid': torch.utils.data.DataLoader(image_datasets['valid'], batch_size=64)
    }

    if args.arch == 'resnet':
        model = models.resnet50(pretrained=True)
        input_size = model.fc.in_features
    else:
        model = models.vgg16(pretrained=True)
        input_size = model.classifier[0].in_features

    for param in model.parameters():
        param.requires_grad = False

    classifier = nn.Sequential(nn.Linear(input_size, args.hidden_units),
                               nn.ReLU(),
                               nn.Dropout(0.2),
                               nn.Linear(args.hidden_units, 102),
                               nn.LogSoftmax(dim=1)
                              )

    if args.arch == 'resnet':
        model.fc = classifier
    else:
        model.classifier = classifier

    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(classifier.parameters(), lr=args.learning_rate)

    for epoch in range(args.epochs):
        running_loss = 0
        for inputs, labels in dataloaders['train']:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            logps = model(inputs)
            loss = criterion(logps, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{args.epochs}.. Training loss: {running_loss/len(dataloaders['train']):.3f}")

    checkpoint = {
        'state_dict': model.state_dict(),
        'class_to_idx': image_datasets['train'].class_to_idx,
        'arch': args.arch
    }
    torch.save(checkpoint, args.save_dir)
    print("Checkpoint Saved.")

if __name__ == '__main__':
    args = get_input_args()
    train_model(args)
