import torch
import torch.nn as nn
import torchvision.models as models


class SliceCNN(nn.Module):
    """Baseline 2.5D model: a shared 2D CNN backbone runs on every sampled
    slice independently, then per-slice features are mean-pooled across the
    slice dimension before the multi-label head."""

    def __init__(self, n_labels=12, backbone="resnet18", pretrained=True, pool="mean",
                 conv1_init="random", input_norm=False, in_channels=1, head_dropout=0.0, dinov2_config=None):
        super().__init__()
        assert pool in ("mean", "meanmax") and conv1_init in ("random", "pretrained")
        self.pool = pool
        self.input_norm = input_norm  # standardize [0,1] input roughly like ImageNet-normalized grayscale
        self.is_dinov2 = backbone.startswith("dinov2")
        if self.is_dinov2:
            # Self-supervised ViT from Meta (Apache-2.0). Pretrained weights are fetched from the HF hub when
            # pretrained=True (needs internet, i.e. training only); for inference the architecture is rebuilt
            # from its config and the fine-tuned weights come from our own state_dict. Gray slices are
            # repeated to 3 channels. Features = [CLS token, mean of patch tokens].
            from transformers import AutoModel, AutoConfig, Dinov2Config
            hub_id = {"dinov2_small": "facebook/dinov2-small", "dinov2_base": "facebook/dinov2-base"}[backbone]
            if pretrained:
                net = AutoModel.from_pretrained(hub_id)
            else:
                # offline rebuild: pass the config dict saved at training time (backbone.config.to_dict())
                cfg = Dinov2Config.from_dict(dinov2_config) if dinov2_config is not None else AutoConfig.from_pretrained(hub_id)
                net = AutoModel.from_config(cfg)
            self.feature_dim = 2 * net.config.hidden_size
            self.backbone = net
            self.head = nn.Linear(self.feature_dim * (2 if pool == "meanmax" else 1), n_labels)
            self.head_dropout = nn.Dropout(head_dropout)
            return
        net = getattr(models, backbone)(weights="DEFAULT" if pretrained else None)
        if backbone.startswith("convnext"):
            # ConvNeXt: patchify stem is features[0][0]; the head is classifier = [LayerNorm2d, Flatten, Linear].
            # Keep the final norm, drop the Linear so the net returns the pooled feature vector.
            stem = net.features[0][0]
            if in_channels != 3:
                rgb_filters = stem.weight.data.sum(dim=1, keepdim=True)
                new_stem = nn.Conv2d(1, stem.out_channels, kernel_size=stem.kernel_size, stride=stem.stride, padding=stem.padding)
                if pretrained and conv1_init == "pretrained":
                    new_stem.weight.data.copy_(rgb_filters)
                    new_stem.bias.data.copy_(stem.bias.data)
                net.features[0][0] = new_stem
            self.feature_dim = net.classifier[2].in_features
            net.classifier[2] = nn.Identity()
        else:
            if in_channels == 3:
                pass  # keep the pretrained RGB first layer exactly as is (input = 3 adjacent slices)
            else:
                rgb_filters = net.conv1.weight.data.sum(dim=1, keepdim=True)  # (64, 1, 7, 7)
                net.conv1 = nn.Conv2d(1, net.conv1.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
                if pretrained and conv1_init == "pretrained":
                    net.conv1.weight.data.copy_(rgb_filters)  # keep the pretrained edge/blob detectors
            self.feature_dim = net.fc.in_features
            net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Linear(self.feature_dim * (2 if pool == "meanmax" else 1), n_labels)
        self.head_dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        # x: (B, 1, n_slices, H, W)
        b, c, n, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b * n, c, h, w)  # same as view() when c == 1
        if self.input_norm:
            x = (x - 0.45) / 0.225
        if self.is_dinov2:
            tokens = self.backbone(pixel_values=x.expand(-1, 3, -1, -1)).last_hidden_state  # (B*N, 1+P, D)
            feats = torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1)
        else:
            feats = self.backbone(x)
        feats = feats.view(b, n, self.feature_dim)
        if self.pool == "meanmax":
            # max keeps a finding that only shows on a few slices from being averaged away
            feats = torch.cat([feats.mean(dim=1), feats.amax(dim=1)], dim=1)
        else:
            feats = feats.mean(dim=1)
        return self.head(self.head_dropout(feats))  # (B, n_labels) logits



class MultiPlaneCNN(nn.Module):
    """Shared 2D backbone over every slice of the sagittal/coronal/axial
    series, mean+max pooled per plane, planes concatenated. Input is
    (B, P, 1, N, H, W); an all-zero plane is treated as missing."""

    def __init__(self, n_labels=12, backbone="resnet18", pretrained=True, n_planes=3, dropout=0.3):
        super().__init__()
        net = getattr(models, backbone)(weights="DEFAULT" if pretrained else None)
        net.conv1 = nn.Conv2d(1, net.conv1.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.feature_dim = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.n_planes = n_planes
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(n_planes * 2 * self.feature_dim, n_labels)

    def forward(self, x):
        b, p, c, n, h, w = x.shape
        present = (x.amax(dim=(2, 3, 4, 5)) > 0).float()  # (B, P)
        feats = self.backbone(x.reshape(b * p * n, c, h, w)).view(b, p, n, self.feature_dim)
        feats = torch.cat([feats.mean(dim=2), feats.amax(dim=2)], dim=2)  # (B, P, 2D)
        feats = feats * present.unsqueeze(-1)
        return self.head(self.dropout(feats.reshape(b, -1)))
