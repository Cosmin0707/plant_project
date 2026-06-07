import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import random

# Reuse the model factory from your training script
def get_model(model_name, num_classes):
    """Factory to handle different architecture head modifications."""
    if model_name == "resnet50":
        model = models.resnet50()
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    elif model_name == "mobilenet":
        model = models.mobilenet_v3_large()
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif model_name == "efficientnet":
        model = models.efficientnet_b0()
        model.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, num_classes))
    elif model_name == "vit":
        model = models.vit_b_16()
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model

def test_one_shot_folder(detection_folder, data_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Setup paths and dynamic class discovery
    # Crucial: Use your training directory to get the correct class indexing (alphabetical)
    train_path = os.path.join(data_dir, "train")
    if not os.path.exists(train_path):
        print(f"Error: Could not find training data at {train_path}. Class names are required.")
        return
    class_names = sorted(os.listdir(train_path))
    num_classes = len(class_names)

    # 2. Pick a random image from the one-shot folder
    if not os.path.exists(detection_folder):
        print(f"Error: {detection_folder} not found.")
        return
        
    all_images = [img for img in os.listdir(detection_folder) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not all_images:
        print(f"No valid images found in {detection_folder}")
        return
        
    random_image_name = random.choice(all_images)
    image_path = os.path.join(detection_folder, random_image_name)

    # 3. Derive Ground Truth from filename
    # Example: 'potato_healthy_1.jpg' -> Ground Truth: 'potato_healthy'
    # We remove the trailing '_X.jpg'
    filename_base = os.path.splitext(random_image_name)[0]
    derived_ground_truth = '_'.join(filename_base.split('_')[:-1])

    # 4. Preprocessing (Must match val/test transforms)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    # 5. Model configurations and inference loop
    configs = [
        ("ResNet-50", "resnet50", f"models/resnet50/best_resnet50.pth"),
        ("MobileNet", "mobilenet", f"models/mobilenet/best_mobilenet.pth"),
        ("EffNet-B0", "efficientnet", f"models/efficientnet/best_efficientnet.pth"),
        ("ViT-B16", "vit", f"models/vit/best_vit.pth"),
    ]

    print("-" * 65)
    print(f"Random Image:       {random_image_name}")
    print(f"File Path:          {image_path}")
    print(f"Derived Label:      {derived_ground_truth}")
    print("-" * 65)
    print(f"{'Architecture':<15} | {'Prediction':<25} | {'Confidence'}")
    print("-" * 65)

    for display_name, m_type, w_path in configs:
        if not os.path.exists(w_path):
            print(f"{display_name:<15} | {'MISSING WEIGHTS':<25} | ---")
            continue

        # Initialize model architecture and load weights
        model = get_model(m_type, num_classes).to(device)
        model.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        model.eval()

        with torch.no_grad():
            output = model(img_tensor)
            prob = torch.nn.functional.softmax(output[0], dim=0)
            conf, pred_idx = torch.max(prob, 0)
            
        pred_label = class_names[pred_idx.item()]
        
        # Check against derived ground truth (case-insensitive for robustness)
        status = "✅" if pred_label.lower() == derived_ground_truth.lower() else "❌"
        
        print(f"{display_name:<15} | {pred_label:<25} | {conf.item()*100:.2f}% {status}")

if __name__ == "__main__":
    # Point this to your new flat folder
    test_one_shot_folder("./one_shot_detection", "./data_split")