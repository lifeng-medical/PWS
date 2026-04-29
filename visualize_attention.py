import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def resolve_path(path):
    """Allow the same default /data1 paths to run on the Windows Z: mirror."""
    p = Path(path)
    if p.exists():
        return p
    text = str(path).replace("\\", "/")
    if text.startswith("/data1/lifeng/"):
        mirror = Path("Z:/lifeng") / text[len("/data1/lifeng/") :]
        if mirror.exists() or mirror.parent.exists():
            return mirror
    return p


class LegacyLDSE(nn.Module):
    """LDSE block used by the saved resnet50+Att checkpoint."""

    def __init__(self, channels, reduction=16, min_hidden=32):
        super().__init__()
        hidden = max(channels // reduction, min_hidden)
        self.fc1 = nn.Linear(channels * 2, hidden)
        self.fc_global = nn.Linear(hidden, channels)
        self.fc_local = nn.Linear(hidden, channels)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.last_channel_attn = None

    def forward(self, x):
        b, c, _, _ = x.size()
        avg = F.adaptive_avg_pool2d(x, 1).view(b, c)
        mx = F.adaptive_max_pool2d(x, 1).view(b, c)
        h = self.relu(self.fc1(torch.cat([avg, mx], dim=1)))
        s_g = self.sigmoid(self.fc_global(h))
        s_l = self.sigmoid(self.fc_local(h))
        s = self.sigmoid(self.alpha * s_g + self.beta * s_l).view(b, c, 1, 1)
        self.last_channel_attn = s.detach()
        return x + x * s, s


class LegacyLBSA(nn.Module):
    """Spatial attention block used by the saved resnet50+Att checkpoint."""

    def __init__(self, kernel_size=7, use_directional_edge=True):
        super().__init__()
        assert kernel_size in (3, 7)
        padding = 3 if kernel_size == 7 else 1
        self.use_directional_edge = use_directional_edge
        if use_directional_edge:
            self.edge_h = nn.Conv2d(1, 1, kernel_size=(1, 3), padding=(0, 1), bias=False)
            self.edge_v = nn.Conv2d(1, 1, kernel_size=(3, 1), padding=(1, 0), bias=False)
        else:
            self.edge_conv = nn.Sequential(
                nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(1),
                nn.ReLU(inplace=True),
            )
        self.fuse = nn.Conv2d(3, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.last_spatial_attn = None

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        if self.use_directional_edge:
            edge_map = self.edge_h(avg_map) + self.edge_v(avg_map)
        else:
            edge_map = self.edge_conv(avg_map)
        attn = self.sigmoid(self.fuse(torch.cat([avg_map, max_map, edge_map], dim=1)))
        self.last_spatial_attn = attn.detach()
        return x + x * attn, attn


class LegacyDSCSA(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel=7, use_directional_edge=True):
        super().__init__()
        self.channel_att = LegacyLDSE(channels, reduction=reduction)
        self.spatial_att = LegacyLBSA(
            kernel_size=spatial_kernel,
            use_directional_edge=use_directional_edge,
        )

    def forward(self, x):
        x_c, ch_attn = self.channel_att(x)
        x_s, sp_attn = self.spatial_att(x_c)
        return x_s

    def get_attention(self):
        return {
            "channel": self.channel_att.last_channel_attn,
            "spatial": self.spatial_att.last_spatial_attn,
        }


class LegacyResNet50Att(nn.Module):
    """Architecture matching checkpoints saved under checkpoints_SL/resnet50+Att."""

    def __init__(self, num_classes=2):
        super().__init__()
        backbone = models.resnet50(weights=None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.fc = nn.Linear(2048, num_classes)
        self.att = LegacyDSCSA(2048)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(2048, 512)

    def forward_features(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.att(x)
        x = self.avgpool(x)
        flat = torch.flatten(x, 1)
        feat = self.proj(flat)
        return flat, feat

    def forward(self, x):
        flat, feat = self.forward_features(x)
        logits = self.fc(flat)
        return logits, feat


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model = LegacyResNet50Att(num_classes=2).to(device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"Warning: missing keys={missing}, unexpected keys={unexpected}")
    model.eval()
    return model


def collect_images(data_root, split, image_path, max_images):
    if image_path:
        return [resolve_path(image_path)]

    root = resolve_path(data_root) / split
    if not root.exists():
        raise FileNotFoundError(f"Image folder not found: {root}")

    images = []
    for item in sorted(root.rglob("*")):
        if item.is_file() and item.suffix.lower() in IMAGE_EXTS:
            images.append(item)
            if len(images) >= max_images:
                break
    if not images:
        raise RuntimeError(f"No image files found under: {root}")
    return images


def build_transform(img_size):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def normalize_map(arr):
    arr = arr - arr.min()
    denom = arr.max()
    if denom > 1e-8:
        arr = arr / denom
    return arr


def save_attention_figure(image_path, spatial_attn, logits, output_dir, img_size):
    image = Image.open(image_path).convert("RGB")
    resized = image.resize((img_size, img_size))
    attn = F.interpolate(
        spatial_attn,
        size=(img_size, img_size),
        mode="bilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()
    attn = normalize_map(attn)

    prob = torch.softmax(logits, dim=1)[0].detach().cpu()
    pred = int(prob.argmax().item())
    conf = float(prob[pred].item())

    rel = image_path.parent.name + "_" + image_path.stem
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in rel)
    overlay_path = output_dir / f"{safe_name}_attention_overlay.png"
    heatmap_path = output_dir / f"{safe_name}_attention_heatmap.png"

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=180)
    axes[0].imshow(resized)
    axes[0].set_title("Original")
    axes[1].imshow(attn, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Attention")
    axes[2].imshow(resized)
    axes[2].imshow(attn, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[2].set_title(f"Overlay | pred={pred}, p={conf:.3f}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(overlay_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    plt.figure(figsize=(4, 4), dpi=180)
    plt.imshow(attn, cmap="jet", vmin=0, vmax=1)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(heatmap_path, bbox_inches="tight", pad_inches=0)
    plt.close()

    return overlay_path, heatmap_path, pred, conf


def main():
    parser = argparse.ArgumentParser(description="Visualize attention maps for resnet50+Att checkpoint.")
    parser.add_argument(
        "--checkpoint",
        default="/data1/lifeng/10755/model/checkpoints_SL/resnet50+Att/latest.pth",
        help="Path to latest.pth or another resnet50+Att checkpoint.",
    )
    parser.add_argument(
        "--data-root",
        default="/data1/lifeng/10755/Classification",
        help="Classification dataset root containing train/val/test folders.",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--image-path", default=None, help="Visualize one image instead of scanning data-root/split.")
    parser.add_argument("--output-dir", default=None, help="Default: checkpoint folder/attention_maps.")
    parser.add_argument("--max-images", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint_path = resolve_path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_dir = resolve_path(args.output_dir) if args.output_dir else checkpoint_path.parent / "attention_maps"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    model = load_model(checkpoint_path, device)
    transform = build_transform(args.img_size)
    images = collect_images(args.data_root, args.split, args.image_path, args.max_images)

    print(f"checkpoint: {checkpoint_path}")
    print(f"output_dir: {output_dir}")
    print(f"images: {len(images)}")

    with torch.no_grad():
        for image_path in images:
            image = Image.open(image_path).convert("RGB")
            x = transform(image).unsqueeze(0).to(device)
            logits, _ = model(x)
            attn = model.att.get_attention()["spatial"]
            overlay_path, heatmap_path, pred, conf = save_attention_figure(
                image_path=image_path,
                spatial_attn=attn,
                logits=logits,
                output_dir=output_dir,
                img_size=args.img_size,
            )
            print(f"{image_path} -> pred={pred}, prob={conf:.4f}")
            print(f"  saved: {overlay_path}")
            print(f"  saved: {heatmap_path}")


if __name__ == "__main__":
    main()
