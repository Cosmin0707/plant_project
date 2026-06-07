import os
import kaggle
import splitfolders

# 1. Configuration
dataset_slug = "emmarex/plantdisease"
raw_data_path = "./data_raw"
final_data_path = "./data_split"

# 2. Download and Unzip from Kaggle
print("--- Downloading Dataset ---")
kaggle.api.dataset_download_files(
    dataset_slug, 
    path=raw_data_path, 
    unzip=True
)

# 3. Handle specific folder nesting if necessary
# The emmarex dataset unzips into 'data_raw/PlantVillage'
input_folder = os.path.join(raw_data_path, "PlantVillage")

# 4. Perform Train/Val/Test Split
print("--- Splitting Data (80/10/10) ---")
splitfolders.ratio(
    input_folder,
    output=final_data_path,
    seed=42,
    ratio=(.8, .1, .1),
    move=False
)

print(f"--- Done! Data ready in: {final_data_path} ---")