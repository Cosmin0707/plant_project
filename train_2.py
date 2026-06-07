import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import argparse
import os
from tqdm import tqdm

def get_model(model_name, num_classes):
    """Factory to handle different architecture head modifications."""
    if model_name == "resnet50":
        model = models.resnet50(weights="DEFAULT")
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.fc.in_features, num_classes)
        )
    elif model_name == "mobilenet":
        model = models.mobilenet_v3_large(weights="DEFAULT")
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif model_name == "efficientnet":
        model = models.efficientnet_b0(weights="DEFAULT")
        model.classifier[1] = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.classifier[1].in_features, num_classes)
        )
    elif model_name == "vit":
        model = models.vit_b_16(weights="DEFAULT")
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"Model {model_name} not supported.")
    return model

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(f"models/{args.model_name}", exist_ok=True)

    # 1. Advanced Augmentation
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. Data Loading
    train_dataset = datasets.ImageFolder(os.path.join(args.data_path, "train"), train_transforms)
    val_dataset = datasets.ImageFolder(os.path.join(args.data_path, "val"), val_transforms)
    
    # Adjusted num_workers for better compatibility across systems
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    num_classes = len(train_dataset.classes)
    model = get_model(args.model_name, num_classes).to(device)

    # 3. Loss & Optimization
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)

    best_acc = 0.0
    # Enable scaler only if using CUDA
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # 4. Training Loop
    for epoch in range(args.epochs):
        model.train()
        # FIXED: iterate directly over the tqdm object
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=True) 
        
        epoch_loss = 0
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            # FIXED: Handle autocast for CPU/GPU flexibility
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            # Scale and step
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        # Validation
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        acc = 100. * correct / total
        print(f'Val Loss: {avg_val_loss:.4f} | Acc: {acc:.2f}%')

        # Update Scheduler
        scheduler.step(avg_val_loss)

        # Save Best Model Only
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), f"models/{args.model_name}/best_{args.model_name}.pth")
            print(f"--> Best model saved with {acc:.2f}% accuracy")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True, choices=["resnet50", "mobilenet", "efficientnet", "vit"])
    parser.add_argument("--data_path", type=str, default="./data_split")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4) 
    
    args = parser.parse_args()
    main(args)