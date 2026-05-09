import os
import random
import pandas as pd
from itertools import combinations
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from sklearn.model_selection import train_test_split


GENUINE_DIR = "MCYT_Signature_100originalConvertedGenuine"
FORGED_DIR  = "MCYT_Signature_100originalConvertedForged"

default_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])


def get_person_images(root: str, subfolder: str) -> dict:
    person_images = {}
    base = os.path.join(root, subfolder)

    if not os.path.exists(base):
        raise FileNotFoundError(f"Directory not found: {base}")

    for person_id in sorted(os.listdir(base)):
        person_dir = os.path.join(base, person_id)
        if not os.path.isdir(person_dir):
            continue

        images = sorted([
            os.path.join(person_dir, f)
            for f in os.listdir(person_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ])

        if images:
            person_images[person_id] = images

    return person_images


def generate_pairs(
    root: str,
    genuine_pairs_per_person: int = 100,
    forged_pairs_per_person: int = 100,
) -> pd.DataFrame:

    genuine_map = get_person_images(root, GENUINE_DIR)
    forged_map  = get_person_images(root, FORGED_DIR)

    rows = []

    for person_id in genuine_map:
        genuine_imgs = genuine_map[person_id]
        forged_imgs  = forged_map.get(person_id, [])

        # Genuine pairs
        all_combos = list(combinations(genuine_imgs, 2))
        sampled = random.sample(all_combos, min(genuine_pairs_per_person, len(all_combos)))

        for img1, img2 in sampled:
            rows.append((img1, img2, 0))

        # Forged pairs
        if forged_imgs:
            for _ in range(forged_pairs_per_person):
                img1 = random.choice(genuine_imgs)
                img2 = random.choice(forged_imgs)
                rows.append((img1, img2, 1))

    df = pd.DataFrame(rows, columns=["img1", "img2", "label"])

    # Shuffle (random every time)
    df = df.sample(frac=1).reset_index(drop=True)

    print(f"Total pairs      : {len(df)}")
    print(f"  Genuine (0)    : {(df['label'] == 0).sum()}")
    print(f"  Forged  (1)    : {(df['label'] == 1).sum()}")

    return df


# RANDOM SPLIT EVERY TIME
def create_train_val_test_split(
    root: str,
    genuine_pairs_per_person: int = 100,
    forged_pairs_per_person: int = 100,
    test_size: float = 0.2,
    val_size: float = 0.1,
    
):

    df = generate_pairs(root, genuine_pairs_per_person, forged_pairs_per_person)

    # Train + Temp
    train_df, temp_df = train_test_split(
        df,
        test_size=(test_size + val_size),
        stratify=df["label"],
        
    )

    # Validation + Test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_size / (test_size + val_size),
        stratify=temp_df["label"],
        
    )

    print(f"\nSplit:")
    print(f"  Train : {len(train_df)}")
    print(f"  Val   : {len(val_df)}")
    print(f"  Test  : {len(test_df)}")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


class MCYTDataset(Dataset):
    def __init__(self, pairs_df: pd.DataFrame, transform=None):
        self.pairs = pairs_df.reset_index(drop=True)
        self.transform = transform or default_transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs.iloc[idx]

        img1 = Image.open(row["img1"]).convert("L")
        img2 = Image.open(row["img2"]).convert("L")
        label = float(row["label"])

        img1 = self.transform(img1)
        img2 = self.transform(img2)

        return img1, img2, torch.tensor(label, dtype=torch.float32)


if __name__ == "__main__":
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\siddh\Downloads\MCYT 100"

    print(f"Dataset root: {root}\n")

    # ✅ Every run → different split
    train_df, val_df, test_df = create_train_val_test_split(root)

    ds = MCYTDataset(train_df)

    img1, img2, label = ds[0]
    print(f"\nSample — img1: {img1.shape}, img2: {img2.shape}, label: {label.item()}")