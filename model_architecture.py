import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vit_b_16, ViT_B_16_Weights

class ViTEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        weights = ViT_B_16_Weights.DEFAULT
        self.model = vit_b_16(weights=weights)
        self.model.heads = nn.Identity()
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        features = self.model(x)
        return features

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(768, 512 * 7 * 7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            nn.Conv2d(64, 3, kernel_size=3, padding=1)
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 512, 7, 7)
        return self.decoder(x)

def adaptive_instance_normalization(content_feat, style_feat, alpha=1.0):
    content_mean, content_std = content_feat.mean(dim=1, keepdim=True), content_feat.std(dim=1, keepdim=True)
    style_mean, style_std = style_feat.mean(dim=1, keepdim=True), style_feat.std(dim=1, keepdim=True)
    normalized = (content_feat - content_mean) / (content_std + 1e-5)
    t = normalized * style_std + style_mean
    return alpha * t + (1 - alpha) * content_feat

class StyleTransferNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ViTEncoder()
        self.decoder = Decoder()

    def forward(self, content, style, alpha):
        content_feat = self.encoder(content)
        style_feat = self.encoder(style)
        t = adaptive_instance_normalization(content_feat, style_feat, alpha)
        return self.decoder(t)