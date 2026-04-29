import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models




def _get_weights(pretrained, weights_enum):
    return weights_enum.DEFAULT if pretrained else None





class mymodel(nn.Module):
    """
    Image classifier for six comparison settings:
    ResNet50+SE/CBAM/ECA and DenseNet121+SE/CBAM/ECA.
    """

    def __init__(self, num_classes=2, pretrained=True, backbone_name="resnet50_se"):
        super().__init__()
        self.model_name = backbone_name.lower()
        self.backbone_name, self.attention_name = _split_model_name(backbone_name)
        self.num_classes = int(num_classes)

        if self.backbone_name == "resnet50":
            backbone = models.resnet50(weights=_get_weights(pretrained, models.ResNet50_Weights))
            self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4
            self.feat_dim = 2048
        elif self.backbone_name == "densenet121":
            backbone = models.densenet121(weights=_get_weights(pretrained, models.DenseNet121_Weights))
            self.features = backbone.features
            self.feat_dim = 1024
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")

        self.att = _make_attention(self.attention_name, self.feat_dim)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.feat_dim, self.num_classes)
        self.proj = nn.Linear(self.feat_dim, 512)

    def forward_features(self, x):
        if self.backbone_name == "resnet50":
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
        elif self.backbone_name == "densenet121":
            x = self.features(x)
            x = F.relu(x, inplace=True)
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")

        x = self.att(x)
        x = self.avgpool(x)
        flat = torch.flatten(x, 1)
        feat = self.proj(flat)
        return flat, feat

    def forward(self, x):
        x, feat = self.forward_features(x)
        out = self.fc(x)
        return out, feat


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x = torch.randn(2, 3, 224, 224).to(device)

    for name in SUPPORTED_MODELS:
        model = mymodel(num_classes=2, pretrained=False, backbone_name=name).to(device)
        logits, feat = model(x)
        print(name, logits.shape, feat.shape)
