import os
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ClassificationDataset(Dataset):
    def __init__(self, root_dir="/data1/lifeng/10755/Classification", split="train", transform=None):
        super().__init__()

        if split not in ["train", "val", "test"]:
            raise ValueError(f"split must be one of ['train', 'val', 'test'], got {split}")

        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.split_dir = os.path.join(self.root_dir, self.split)

        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        self.class_to_idx = {"0": 0, "1": 1}
        self.samples = []

        for class_name, label in self.class_to_idx.items():
            class_dir = os.path.join(self.split_dir, class_name)

            if not os.path.isdir(class_dir):
                raise FileNotFoundError(f"Class directory not found: {class_dir}")

            for file_name in sorted(os.listdir(class_dir)):
                file_path = os.path.join(class_dir, file_name)

                if not os.path.isfile(file_path):
                    continue

                if not self._is_image_file(file_name):
                    continue

                self.samples.append(
                    {
                        "image_path": file_path,
                        "image_name": file_name,
                        "label": label,
                    }
                )

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid image files found in: {self.split_dir}")

    @staticmethod
    def _is_image_file(file_name):
        valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
        return file_name.lower().endswith(valid_exts)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image = Image.open(sample["image_path"]).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(sample["label"], dtype=torch.long)

        return {
            "image": image,
            "label": label,
            "image_name": sample["image_name"],
            "image_path": sample["image_path"],
        }


def build_transforms(img_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    return train_transform, eval_transform


def build_dataloaders(
    root_dir="/data1/lifeng/10755/Classification",
    img_size=224,
    batch_size=64,
    num_workers=4,
):
    train_transform, eval_transform = build_transforms(img_size)

    train_dataset = ClassificationDataset(
        root_dir=root_dir,
        split="train",
        transform=train_transform
    )

    val_dataset = ClassificationDataset(
        root_dir=root_dir,
        split="val",
        transform=eval_transform
    )

    test_dataset = ClassificationDataset(
        root_dir=root_dir,
        split="test",
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = build_dataloaders(
        root_dir="/data1/lifeng/10755/Classification",
        img_size=224,
        batch_size=8,
        num_workers=4,
    )

    batch = next(iter(train_loader))
    print("image shape:", batch["image"].shape)
    print("label shape:", batch["label"].shape)
    print("labels:", batch["label"][:8])
    print("image_name:", batch["image_name"][:3])
    print("image_path:", batch["image_path"][:3])