import os
import time
from collections import Counter

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR

from Layers import DermContrastiveLoss
from Mymodel import mymodel
from Loader import build_dataloaders


def seed_everything(seed=42):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_class_weights_from_dataset(train_dataset, device):
    labels = [sample["label"] for sample in train_dataset.samples]
    counter = Counter(labels)
    num_classes = len(set(labels))
    total = len(labels)

    weights = []
    for i in range(num_classes):
        count_i = counter[i]
        weight_i = total / max(count_i, 1)
        weights.append(weight_i)

    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    return weights


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    running_correct = 0
    running_total = 0

    all_preds = []
    all_labels = []
    con_loss = DermContrastiveLoss()

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad()

        logits, feature = model(images)
        loss = criterion(logits, labels) + 0.1 * con_loss(logits, labels)

        loss.backward()
        optimizer.step()

        preds = torch.argmax(logits, dim=1)

        bs = labels.size(0)
        running_loss += loss.item() * bs
        running_correct += (preds == labels).sum().item()
        running_total += bs

        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total
    epoch_f1 = f1_score(all_labels, all_preds, average="weighted")

    return epoch_loss, epoch_acc, epoch_f1


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    running_correct = 0
    running_total = 0

    all_preds = []
    all_labels = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        logits, _ = model(images)
        loss = criterion(logits, labels)

        preds = torch.argmax(logits, dim=1)

        bs = labels.size(0)
        running_loss += loss.item() * bs
        running_correct += (preds == labels).sum().item()
        running_total += bs

        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total
    epoch_f1 = f1_score(all_labels, all_preds, average="weighted")
    cm = confusion_matrix(all_labels, all_preds)

    return epoch_loss, epoch_acc, epoch_f1, cm, all_labels, all_preds


def save_checkpoint(save_path, model, optimizer, scheduler, epoch, best_acc, best_f1):
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_acc": best_acc,
        "best_f1": best_f1,
    }

    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(state, save_path)
    print(f"[Save] {save_path}")


def main():
    root_dir = "/data1/lifeng/10755/Classification"
    seed = 2048
    img_size = 224
    batch_size = 32
    num_workers = 4
    epochs = 60
    lr = 1e-3
    weight_decay = 1e-3
    pretrained = True
    # Supported:
    # resnet50_se | resnet50_cbam | resnet50_eca |
    # densenet121_se | densenet121_cbam | densenet121_eca
    backbone_name = "resnet50_se"
    save_dir = f"/data1/lifeng/10755/model/{backbone_name}"

    os.makedirs(save_dir, exist_ok=True)

    use_class_weights = True
    num_classes = None

    resume_path = None
    # resume_path = "./checkpoints_ph2/latest.pth"

    seed_everything(seed)
    device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = build_dataloaders(
        root_dir=root_dir,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    train_labels = [sample["label"] for sample in train_dataset.samples]
    val_labels = [sample["label"] for sample in val_dataset.samples]
    test_labels = [sample["label"] for sample in test_dataset.samples]

    print("train label dist:", Counter(train_labels))
    print("val   label dist:", Counter(val_labels))
    print("test  label dist:", Counter(test_labels))

    if num_classes is None:
        all_labels = train_labels + val_labels + test_labels
        num_classes = len(set(all_labels))

    print("num_classes =", num_classes)

    model = mymodel(num_classes=num_classes, pretrained=pretrained, backbone_name=backbone_name)
    model = model.to(device)

    if use_class_weights:
        class_weights = build_class_weights_from_dataset(train_dataset, device)
        print("class_weights:", class_weights)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.1)

    start_epoch = 1
    best_acc = 0.0
    best_f1 = 0.0

    if resume_path is not None and os.path.isfile(resume_path):
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        best_acc = checkpoint.get("best_acc", 0.0)
        best_f1 = checkpoint.get("best_f1", 0.0)

        print(f"Resume from {resume_path}")
        print(f"start_epoch={start_epoch}, best_acc={best_acc:.4f}, best_f1={best_f1:.4f}")

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()

        train_loss, train_acc, train_f1 = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_loss, val_acc, val_f1, val_cm, val_labels_all, val_preds_all = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] | "
            f"lr={current_lr:.6f} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, train_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_f1={val_f1:.4f} | "
            f"time={elapsed:.1f}s"
        )

        print("Val Confusion Matrix:")
        print(val_cm)

        latest_path = os.path.join(save_dir, "latest.pth")
        save_checkpoint(
            save_path=latest_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_acc=best_acc,
            best_f1=best_f1,
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_acc_path = os.path.join(save_dir, "best_acc.pth")
            save_checkpoint(
                save_path=best_acc_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_acc=best_acc,
                best_f1=best_f1,
            )
            print(f"[Best Acc Updated] epoch={epoch}, best_acc={best_acc:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_f1_path = os.path.join(save_dir, "best_f1.pth")
            save_checkpoint(
                save_path=best_f1_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_acc=best_acc,
                best_f1=best_f1,
            )
            print(f"[Best F1 Updated] epoch={epoch}, best_f1={best_f1:.4f}")

    print("\nTraining Finished.")
    print(f"Best Acc = {best_acc:.4f}")
    print(f"Best F1  = {best_f1:.4f}")

    best_f1_path = os.path.join(save_dir, "best_f1.pth")
    if os.path.isfile(best_f1_path):
        checkpoint = torch.load(best_f1_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"\nLoaded best_f1 model from: {best_f1_path}")

        test_loss, test_acc, test_f1, test_cm, test_labels_all, test_preds_all = validate_one_epoch(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
        )

        print(f"Test Loss = {test_loss:.4f}")
        print(f"Test Acc  = {test_acc:.4f}")
        print(f"Test F1   = {test_f1:.4f}")
        print("Test Confusion Matrix:")
        print(test_cm)

        print("\nClassification Report:")
        print(classification_report(test_labels_all, test_preds_all, digits=4))


if __name__ == "__main__":
    main()
