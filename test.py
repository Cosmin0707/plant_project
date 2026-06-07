import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# Re-using your factory function from the training script
def get_model(model_name, num_classes):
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

def test_all_models(image_path, data_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = sorted(os.listdir(os.path.join(data_dir, "train")))
    num_classes = len(class_names)

    # Standard val transforms
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    model_configs = [
        ("resnet50", f"models/resnet50/best_resnet50.pth"),
        ("mobilenet", f"models/mobilenet/best_mobilenet.pth"),
        ("efficientnet", f"models/efficientnet/best_efficientnet.pth"),
        ("vit", f"models/vit/best_vit.pth"),
    ]

    print(f"\n--- Testing Image: {image_path} ---")
    print(f"{'Model':<15} | {'Prediction':<20} | {'Confidence'}")
    print("-" * 50)

    for name, weight_path in model_configs:
        if not os.path.exists(weight_path):
            print(f"{name:<15} | {'Weights not found':<20} | N/A")
            continue

        model = get_model(name, num_classes).to(device)
        model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
        model.eval()

        with torch.no_grad():
            output = model(img_tensor)
            prob = torch.nn.functional.softmax(output[0], dim=0)
            conf, pred = torch.max(prob, 0)
            
        print(f"{name:<15} | {class_names[pred.item()]:<20} | {conf.item()*100:.2f}%")

if __name__ == "__main__":
    test_all_models("./data_split/test/RANDOM_FOLDER/RANDOM_IMG", "./data_split")