import os
import shutil
import random
from glob import glob

def split_plantdoc_three_way(src_root, dest_root):
    # Ratios
    train_perc = 0.8
    val_perc = 0.1
    # Test perc will be the remaining 0.1

    categories = os.listdir(src_root)

    for cat in categories:
        src_cat_path = os.path.join(src_root, cat)
        if not os.path.isdir(src_cat_path): continue

        # Paths to your current structure
        train_dest = os.path.join(dest_root, "train", cat)
        val_dest = os.path.join(dest_root, "val", cat)
        test_dest = os.path.join(dest_root, "test", cat)

        # Skip if you haven't renamed/created these folders yet
        if not os.path.exists(train_dest):
            print(f"Skipping {cat}: Target folders not found.")
            continue

        images = glob(os.path.join(src_cat_path, "*.*"))
        random.shuffle(images)

        # Calculate indices
        train_idx = int(len(images) * train_perc)
        val_idx = int(len(images) * (train_perc + val_perc))

        # Split
        train_imgs = images[:train_idx]
        val_imgs = images[train_idx:val_idx]
        test_imgs = images[val_idx:]

        # Helper to copy
        for img, dest in [(train_imgs, train_dest), (val_imgs, val_dest), (test_imgs, test_dest)]:
            for i in img:
                shutil.copy(i, dest)

        print(f"Merged {cat}: {len(train_imgs)} Train | {len(val_imgs)} Val | {len(test_imgs)} Test")

if __name__ == "__main__":
    split_plantdoc_three_way("./data_raw/PlantDoc", "./data_split")