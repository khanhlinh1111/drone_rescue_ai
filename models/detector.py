import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class SiamCenterNet(nn.Module):
    def __init__(self, backbone_name='efficientnet_b0', pretrained=True):
        super(SiamCenterNet, self).__init__()
        
        # 1. Backbone: EfficientNet-B0
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)
        
        self.feature_extractor = self.backbone.features
        self.out_channels = 1280 

        # 2. Fusion Module
        self.reduce_conv = nn.Conv2d(self.out_channels, 256, kernel_size=1)
        
        # 3. Detection Head
        self.head_heatmap = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid()
        )
        
        self.head_wh = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1, stride=1, padding=0, bias=True)
        )
        
        self.head_offset = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1, stride=1, padding=0, bias=True)
        )

    def forward_backbone(self, x):
        return self.feature_extractor(x)

    def forward(self, query_img, ref_imgs):
        B = query_img.size(0)
        
        # Extract Query
        q_feat = self.forward_backbone(query_img)
        q_feat = self.reduce_conv(q_feat)
        
        # Extract Reference
        ref_imgs_flat = ref_imgs.view(-1, 3, ref_imgs.shape[-2], ref_imgs.shape[-1])
        r_feat = self.forward_backbone(ref_imgs_flat)
        
        r_feat = F.adaptive_avg_pool2d(r_feat, (1, 1))
        r_feat = self.reduce_conv(r_feat)
        
        r_feat = r_feat.view(B, 3, 256, 1, 1)
        r_vec = torch.mean(r_feat, dim=1)
        
        # Fusion
        fusion_feat = q_feat * r_vec
        
        # Heads
        hm = self.head_heatmap(fusion_feat)
        wh = self.head_wh(fusion_feat)
        offset = self.head_offset(fusion_feat)
        
        return hm, wh, offset
