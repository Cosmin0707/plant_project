import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import argparse

def get_model(model_name, num_classes):
    """Recreates the architecture identical to train.py"""
    if model_name == "resnet50":
        model = models.resnet50()
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.fc.in_features, num_classes)
        )
    elif model_name == "mobilenet":
        model = models.mobilenet_v3_large()
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif model_name == "efficientnet":
        model = models.efficientnet_b0()
        model.classifier[1] = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.classifier[1].in_features, num_classes)
        )
    elif model_name == "vit":
        model = models.vit_b_16()
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model

def predict(image_path, model_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Get classes from your actual folder structure
    train_dir = "./data_split/train"
    classes = sorted(os.listdir(train_dir))
    
    # 2. Load Model
    weights_path = f"models/{model_name}/best_{model_name}.pth"
    model = get_model(model_name, len(classes))
    
    if not os.path.exists(weights_path):
        print(f"Error: Weights not found at {weights_path}")
        return

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # 3. Preprocess Image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)

    # 4. Run Inference
    with torch.no_grad():
        output = model(img_tensor)
        percentage = torch.nn.functional.softmax(output, dim=1)[0] * 100
        _, predicted = torch.max(output, 1)
        
    class_name = classes[predicted.item()]
    confidence = percentage[predicted.item()].item()
    
    # Clean up the folder name for a nice display
    display_name = class_name.replace('___', ' ').replace('__', ' ').replace('_', ' ')
    
    print("-" * 30)
    print(f"Model:      {model_name}")
    print(f"Prediction: {display_name}")
    print(f"Confidence: {confidence:.2f}%")
    print("-" * 30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to leaf image")
    parser.add_argument("--model", type=str, default="resnet50", help="resnet50, vit, mobilenet, or efficientnet")
    args = parser.parse_args()

    predict(args.image, args.model)