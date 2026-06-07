import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import argparse

def get_model(model_name, num_classes):
    if model_name == "resnet50":
        model = models.resnet50()
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "mobilenet":
        model = models.mobilenet_v3_large()
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif model_name == "efficientnet":
        model = models.efficientnet_b0()
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "vit":
        model = models.vit_b_16()
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model

def run_tournament(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Setup Data info
    classes = sorted(os.listdir("./data_split/train"))
    model_names = ["resnet50", "mobilenet", "efficientnet", "vit"]
    
    # 2. Preprocess Image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)

    results = []

    print(f"\n Running Tournament for: {os.path.basename(image_path)}")
    print("=" * 60)

    for name in model_names:
        weights_path = f"models/{name}/latest.pth"
        
        if not os.path.exists(weights_path):
            results.append([name, "N/A", "Weights missing"])
            continue

        # Load and Predict
        model = get_model(name, len(classes))
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        model.to(device)
        model.eval()

        with torch.no_grad():
            output = model(img_tensor)
            prob = torch.nn.functional.softmax(output, dim=1)[0]
            confidence, predicted = torch.max(prob, 0)
        
        display_name = classes[predicted.item()].replace('___', ' ').replace('_', ' ')
        results.append([name, f"{confidence.item()*100:.2f}%", display_name])
        
        # Clean up VRAM for next model
        del model
        torch.cuda.empty_cache()

    # 3. Print Results Table
    print(f"{'Architecture':<15} | {'Confidence':<12} | {'Prediction'}")
    print("-" * 60)
    for res in results:
        print(f"{res[0]:<15} | {res[1]:<12} | {res[2]}")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, help="Path to image in one_shot_detection")
    args = parser.parse_args()

    # If no image provided, pick a random one from the one_shot folder
    if not args.image:
        import random, glob
        images = glob.glob("one_shot_detection/*.*")
        if not images:
            print("Error: No images found in one_shot_detection folder.")
        else:
            for _ in range(5):
                run_tournament(random.choice(images))
    else:
        run_tournament(args.image)