from torchvision import datasets
import os

data_path = "./data_split/train" # Path to your training folders
dataset = datasets.ImageFolder(data_path)

# This prints the mapping: {'folder_name': index}
print("Correct Class Order:")
print(dataset.class_to_idx)

# To get the list for app.py:
print("\nCopy this list into your app.py LABELS:")
print(sorted(dataset.class_to_idx, key=dataset.class_to_idx.get))