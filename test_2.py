import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import random

def get_model(model_name, num_classes):
    """Reconstructs the model architecture exactly as per training."""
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

def test_random_image(data_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Setup paths and classes
    test_path = os.path.join(data_dir, "test")
    train_path = os.path.join(data_dir, "train") # Used to get class names
    class_names = sorted(os.listdir(train_path))
    num_classes = len(class_names)

    # 2. Pick a random image
    # Choose a random subfolder (class)
    random_class = random.choice(os.listdir(test_path))
    class_folder = os.path.join(test_path, random_class)
    
    # Choose a random image from that subfolder
    all_images = [img for img in os.listdir(class_folder) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not all_images:
        print(f"No images found in {class_folder}")
        return
    
        
    random_image_name = random.choice(all_images)
    image_path = os.path.join(class_folder, random_image_name)

    # 3. Preprocessing
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    # 4. Model Configurations
    configs = [
        ("ResNet-50", "resnet50", f"models/resnet50/best_resnet50.pth"),
        ("MobileNet", "mobilenet", f"models/mobilenet/best_mobilenet.pth"),
        ("EffNet-B0", "efficientnet", f"models/efficientnet/best_efficientnet.pth"),
        ("ViT-B16", "vit", f"models/vit/best_vit.pth"),
    ]

    print("-" * 60)
    print(f"Ground Truth Label: {random_class}")
    print(f"Selected Image:     {image_path}")
    print("-" * 60)
    print(f"{'Architecture':<15} | {'Prediction':<20} | {'Confidence'}")
    print("-" * 60)

    for display_name, m_type, w_path in configs:
        if not os.path.exists(w_path):
            print(f"{display_name:<15} | {'MISSING WEIGHTS':<20} | ---")
            continue

        model = get_model(m_type, num_classes).to(device)
        model.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        model.eval()

        with torch.no_grad():
            output = model(img_tensor)
            prob = torch.nn.functional.softmax(output[0], dim=0)
            conf, pred_idx = torch.max(prob, 0)
            
        pred_label = class_names[pred_idx.item()]
        status = "✅" if pred_label == random_class else "❌"
        
        print(f"{display_name:<15} | {pred_label:<20} | {conf.item()*100:.2f}% {status}")

if __name__ == "__main__":
    test_random_image("./data_split")