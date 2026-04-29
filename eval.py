import os
import json
import math
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score,
    roc_curve,
    precision_recall_curve,
    classification_report,
)
from sklearn.calibration import calibration_curve
from sklearn.manifold import TSNE

from Mymodel import mymodel
from Loader import build_dataloaders


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def compute_specificity_from_cm(cm):
    if cm.shape != (2, 2):
        return None
    tn, fp, fn, tp = cm.ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


@torch.no_grad()
def evaluate_binary(model, loader, device):
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []
    all_names = []
    all_images_denorm = []
    all_features = []

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        names = batch["image_name"]

        logits, _ = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        feats, _ = model.forward_features(images)
        feats = torch.flatten(feats, 1)

        images_denorm = images * std + mean
        images_denorm = torch.clamp(images_denorm, 0, 1)

        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs.extend(probs[:, 1].cpu().numpy().tolist())
        all_names.extend(list(names))
        all_features.append(feats.cpu().numpy())
        all_images_denorm.append(images_denorm.cpu())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_features = np.concatenate(all_features, axis=0)
    all_images_denorm = torch.cat(all_images_denorm, dim=0)

    cm = confusion_matrix(all_labels, all_preds)
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    ap = average_precision_score(all_labels, all_probs)
    bacc = balanced_accuracy_score(all_labels, all_preds)
    specificity = compute_specificity_from_cm(cm)

    report_text = classification_report(all_labels, all_preds, digits=4, zero_division=0)
    report_dict = classification_report(
        all_labels, all_preds, digits=4, zero_division=0, output_dict=True
    )

    return {
        "y_true": all_labels,
        "y_pred": all_preds,
        "y_prob": all_probs,
        "image_names": all_names,
        "images_denorm": all_images_denorm,
        "features": all_features,
        "cm": cm,
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "ap": ap,
        "bacc": bacc,
        "specificity": specificity,
        "report_text": report_text,
        "report_dict": report_dict,
    }


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    plt.figure(figsize=(6, 5), dpi=300)
    ax = plt.gca()
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)

    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title(title, fontsize=13)

    ax.set_xticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.6, alpha=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:d}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
            )

    plt.tight_layout()
    plt.savefig(save_path, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close()


def plot_roc_curve(y_true, y_prob, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(6, 5), dpi=300)
    plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve", fontsize=13)
    plt.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close()


def plot_pr_curve(y_true, y_prob, save_path):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(6, 5), dpi=300)
    plt.plot(recall, precision, linewidth=2, label=f"AP = {ap:.4f}")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curve", fontsize=13)
    plt.legend(frameon=False, loc="lower left")
    plt.tight_layout()
    plt.savefig(save_path, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close()


def plot_calibration_curve(y_true, y_prob, save_path, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    plt.figure(figsize=(6, 5), dpi=300)
    plt.plot(prob_pred, prob_true, marker="o", linewidth=2, label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Perfect calibration")
    plt.xlabel("Mean predicted probability", fontsize=12)
    plt.ylabel("Fraction of positives", fontsize=12)
    plt.title("Calibration Curve", fontsize=13)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(save_path, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close()


def plot_probability_histogram(y_true, y_prob, save_path, class_names=None):
    if class_names is None or len(class_names) < 2:
        class_names = ["Class 0", "Class 1"]

    neg_probs = y_prob[y_true == 0]
    pos_probs = y_prob[y_true == 1]

    plt.figure(figsize=(7, 5), dpi=300)
    plt.hist(neg_probs, bins=20, alpha=0.7, density=False, label=class_names[0])
    plt.hist(pos_probs, bins=20, alpha=0.7, density=False, label=class_names[1])
    plt.xlabel("Predicted probability for class 1", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Probability Distribution", fontsize=13)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(save_path, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close()


def plot_metric_bar(metrics_dict, save_path):
    names = ["ACC", "Precision", "Recall", "F1", "Specificity", "AUC", "AP", "BACC"]
    values = [
        metrics_dict["acc"],
        metrics_dict["precision"],
        metrics_dict["recall"],
        metrics_dict["f1"],
        metrics_dict["specificity"],
        metrics_dict["auc"],
        metrics_dict["ap"],
        metrics_dict["bacc"],
    ]

    plt.figure(figsize=(8, 5), dpi=300)
    bars = plt.bar(names, values)
    plt.ylim(0, 1.05)
    plt.ylabel("Score", fontsize=12)
    plt.title("Evaluation Metrics", fontsize=13)

    for bar, v in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.01,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(save_path, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close()


def plot_tsne(features, labels, save_path, class_names=None):
    n_samples = features.shape[0]
    perplexity = min(30, max(5, n_samples // 5))

    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
    )
    emb = tsne.fit_transform(features)

    unique_labels = sorted(np.unique(labels).tolist())
    if class_names is None:
        class_names = [str(i) for i in unique_labels]

    plt.figure(figsize=(6, 5), dpi=300)
    for cls in unique_labels:
        idx = labels == cls
        cls_name = class_names[cls] if cls < len(class_names) else str(cls)
        plt.scatter(
            emb[idx, 0],
            emb[idx, 1],
            s=18,
            alpha=0.8,
            label=cls_name,
        )

    plt.xlabel("t-SNE 1", fontsize=12)
    plt.ylabel("t-SNE 2", fontsize=12)
    plt.title("t-SNE of Deep Features", fontsize=13)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(save_path, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close()


def save_error_cases(results, save_path, max_per_type=8):
    y_true = results["y_true"]
    y_pred = results["y_pred"]
    y_prob = results["y_prob"]
    names = results["image_names"]
    images = results["images_denorm"]

    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]

    fp_idx = fp_idx[np.argsort(-y_prob[fp_idx])] if len(fp_idx) > 0 else fp_idx
    fn_idx = fn_idx[np.argsort(y_prob[fn_idx])] if len(fn_idx) > 0 else fn_idx

    fp_idx = fp_idx[:max_per_type]
    fn_idx = fn_idx[:max_per_type]
    selected = list(fp_idx) + list(fn_idx)

    if len(selected) == 0:
        plt.figure(figsize=(6, 3), dpi=300)
        plt.text(0.5, 0.5, "No misclassified samples", ha="center", va="center", fontsize=14)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(save_path, format="jpg", bbox_inches="tight", facecolor="white")
        plt.close()
        return

    cols = 4
    rows = math.ceil(len(selected) / cols)
    plt.figure(figsize=(4 * cols, 3.6 * rows), dpi=300)

    for i, idx in enumerate(selected, start=1):
        img = images[idx].permute(1, 2, 0).numpy()
        plt.subplot(rows, cols, i)
        plt.imshow(img)
        plt.axis("off")
        plt.title(
            f"{names[idx]}\nT:{y_true[idx]} P:{y_pred[idx]} Prob:{y_prob[idx]:.3f}",
            fontsize=9,
        )

    plt.suptitle("Misclassified Examples", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close()


def save_metrics_text_json_csv(results, checkpoint_path, save_dir, split_name):
    txt_path = os.path.join(save_dir, f"{split_name}_metrics.txt")
    json_path = os.path.join(save_dir, f"{split_name}_metrics.json")
    csv_path = os.path.join(save_dir, f"{split_name}_metrics.csv")
    report_path = os.path.join(save_dir, f"{split_name}_classification_report.txt")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Accuracy   : {results['acc']:.6f}\n")
        f.write(f"Precision  : {results['precision']:.6f}\n")
        f.write(f"Recall     : {results['recall']:.6f}\n")
        f.write(f"F1-score   : {results['f1']:.6f}\n")
        f.write(f"Specificity: {results['specificity']:.6f}\n")
        f.write(f"AUC        : {results['auc']:.6f}\n")
        f.write(f"AP         : {results['ap']:.6f}\n")
        f.write(f"BACC       : {results['bacc']:.6f}\n")
        f.write("Confusion Matrix:\n")
        f.write(np.array2string(results["cm"]))
        f.write("\n")

    payload = {
        "checkpoint": checkpoint_path,
        "accuracy": float(results["acc"]),
        "precision": float(results["precision"]),
        "recall": float(results["recall"]),
        "f1_score": float(results["f1"]),
        "specificity": float(results["specificity"]),
        "auc": float(results["auc"]),
        "ap": float(results["ap"]),
        "bacc": float(results["bacc"]),
        "confusion_matrix": results["cm"].tolist(),
        "classification_report": results["report_dict"],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["checkpoint", checkpoint_path])
        writer.writerow(["accuracy", f"{results['acc']:.6f}"])
        writer.writerow(["precision", f"{results['precision']:.6f}"])
        writer.writerow(["recall", f"{results['recall']:.6f}"])
        writer.writerow(["f1_score", f"{results['f1']:.6f}"])
        writer.writerow(["specificity", f"{results['specificity']:.6f}"])
        writer.writerow(["auc", f"{results['auc']:.6f}"])
        writer.writerow(["ap", f"{results['ap']:.6f}"])
        writer.writerow(["bacc", f"{results['bacc']:.6f}"])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(results["report_text"])

    return txt_path, json_path, csv_path, report_path


def main():
    root_dir = "/data1/lifeng/10755/Classification"
    eval_split = "test"

    batch_size = 1
    num_workers = 4
    img_size = 224
    pretrained = False
    num_classes = 2
    # Must match the checkpoint backbone.
    # Supported:
    # resnet50_se | resnet50_cbam | resnet50_eca |
    # densenet121_se | densenet121_cbam | densenet121_eca
    backbone_name = "resnet50_se"
    resume_path = f"/data1/lifeng/10755/model/checkpoints_SL/{backbone_name}/latest.pth"
    save_dir = f"/data1/lifeng/10755/metrics/SL/{backbone_name}/"

    ensure_dir(save_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Checkpoint not found: {resume_path}")

    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = build_dataloaders(
        root_dir=root_dir,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    class_names = ["0", "1"]

    if eval_split == "test":
        eval_loader = test_loader
    elif eval_split == "val":
        eval_loader = val_loader
    else:
        raise ValueError("eval_split must be 'test' or 'val'")

    model = mymodel(num_classes=num_classes, pretrained=pretrained, backbone_name=backbone_name).to(device)

    checkpoint = torch.load(resume_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        if "epoch" in checkpoint:
            print("checkpoint epoch:", checkpoint["epoch"])
    else:
        model.load_state_dict(checkpoint)

    results = evaluate_binary(model, eval_loader, device)

    print(f"Accuracy   : {results['acc']:.4f}")
    print(f"Precision  : {results['precision']:.4f}")
    print(f"Recall     : {results['recall']:.4f}")
    print(f"F1-score   : {results['f1']:.4f}")
    print(f"Specificity: {results['specificity']:.4f}")
    print(f"AUC        : {results['auc']:.4f}")
    print(f"AP         : {results['ap']:.4f}")
    print(f"BACC       : {results['bacc']:.4f}")
    print("Confusion Matrix:")
    print(results["cm"])

    txt_path, json_path, csv_path, report_path = save_metrics_text_json_csv(
        results, resume_path, save_dir, eval_split
    )

    plot_confusion_matrix(
        results["cm"],
        class_names,
        os.path.join(save_dir, f"{eval_split}_confusion_matrix.jpg"),
        title=f"{eval_split.capitalize()} Confusion Matrix",
    )
    plot_roc_curve(
        results["y_true"],
        results["y_prob"],
        os.path.join(save_dir, f"{eval_split}_roc_curve.jpg"),
    )
    plot_pr_curve(
        results["y_true"],
        results["y_prob"],
        os.path.join(save_dir, f"{eval_split}_pr_curve.jpg"),
    )
    plot_calibration_curve(
        results["y_true"],
        results["y_prob"],
        os.path.join(save_dir, f"{eval_split}_calibration_curve.jpg"),
    )
    plot_probability_histogram(
        results["y_true"],
        results["y_prob"],
        os.path.join(save_dir, f"{eval_split}_probability_distribution.jpg"),
        class_names=class_names,
    )
    plot_metric_bar(
        results,
        os.path.join(save_dir, f"{eval_split}_metric_bar.jpg"),
    )
    plot_tsne(
        results["features"],
        results["y_true"],
        os.path.join(save_dir, f"{eval_split}_tsne.jpg"),
        class_names=class_names,
    )
    save_error_cases(
        results,
        os.path.join(save_dir, f"{eval_split}_misclassified_examples.jpg"),
    )

    print("\nSaved files:")
    print(txt_path)
    print(json_path)
    print(csv_path)
    print(report_path)
    print(os.path.join(save_dir, f"{eval_split}_confusion_matrix.jpg"))
    print(os.path.join(save_dir, f"{eval_split}_roc_curve.jpg"))
    print(os.path.join(save_dir, f"{eval_split}_pr_curve.jpg"))
    print(os.path.join(save_dir, f"{eval_split}_calibration_curve.jpg"))
    print(os.path.join(save_dir, f"{eval_split}_probability_distribution.jpg"))
    print(os.path.join(save_dir, f"{eval_split}_metric_bar.jpg"))
    print(os.path.join(save_dir, f"{eval_split}_tsne.jpg"))
    print(os.path.join(save_dir, f"{eval_split}_misclassified_examples.jpg"))


if __name__ == "__main__":
    main()
