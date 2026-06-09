"""
Disentangled Dual-Branch U-Net for Cross-Modal Segmentation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import BasicUNet
from utils.codebook import SharedCodebook


class ChannelAttentionFusion(nn.Module):
    """Channel attention for adaptive feature weighting"""
    def __init__(self, in_channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.fc = nn.Sequential(
            nn.Conv3d(in_channels * 2, in_channels // 2, 1),
            nn.ReLU(),
            nn.Conv3d(in_channels // 2, in_channels * 2, 1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, global_feat, local_feat):
        cat_feat = torch.cat([global_feat, local_feat], dim=1)
        avg_out = self.fc(self.avg_pool(cat_feat))
        max_out = self.fc(self.max_pool(cat_feat))
        out = self.sigmoid(avg_out + max_out)
        global_weights, local_weights = torch.chunk(out, 2, dim=1)
        return global_weights * global_feat + local_weights * local_feat


class SpatialAttentionGate(nn.Module):
    """Spatial attention for feature enhancement"""
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels * 2, 1, kernel_size=7, padding=3),
            nn.BatchNorm3d(1),
            nn.Sigmoid()
        )

    def forward(self, global_feat, local_feat):
        attention = self.conv(torch.cat([global_feat, local_feat], dim=1))
        enhanced_local = local_feat * attention
        return enhanced_local + local_feat


class HierarchicalAttentionFusion(nn.Module):
    """Hierarchical attention fusion combining channel and spatial attention"""
    def __init__(self, channels):
        super().__init__()
        self.channel_attention = ChannelAttentionFusion(channels)
        self.spatial_attention = SpatialAttentionGate(channels)

    def forward(self, global_feat, local_feat):
        channel_fused = self.channel_attention(global_feat, local_feat)
        spatial_enhanced = self.spatial_attention(channel_fused, local_feat)
        return spatial_enhanced


class DisentangledSegUNet(nn.Module):
    """
    Disentangled Segmentation U-Net with dual-branch architecture.

    - Global Branch: Learns modality-invariant anatomical features
    - Local Branch: Learns modality-specific appearance features
    - Hierarchical Fusion: Combines features with attention mechanism
    """
    def __init__(
        self,
        spatial_dims=3,
        in_channels=1,
        out_channels=8,
        features=(32, 64, 128, 256, 320, 32),
        act=("LeakyReLU", {"negative_slope": 0.1, "inplace": True}),
        norm=("instance", {"affine": True}),
        dropout=0.2,
    ):
        super().__init__()

        # Shared initial layer
        base_model = BasicUNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            features=features,
            act=act,
            norm=norm,
            dropout=dropout,
        )
        self.shared_init = base_model.conv_0

        # Global Branch (modality-invariant)
        self.global_branch = nn.ModuleDict({
            'down_1': base_model.down_1,
            'down_2': base_model.down_2,
            'down_3': base_model.down_3,
            'down_4': base_model.down_4,
            'bottleneck': nn.Sequential(
                nn.Conv3d(features[4], features[4], 3, padding=1),
                nn.InstanceNorm3d(features[4]),
                nn.LeakyReLU(0.2),
            )
        })

        # Local Branch (modality-specific)
        local_model = BasicUNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            features=features,
            act=act,
            norm=norm,
            dropout=dropout,
        )
        self.local_branch = nn.ModuleDict({
            'down_1': local_model.down_1,
            'down_2': local_model.down_2,
            'down_3': local_model.down_3,
            'down_4': local_model.down_4,
            'bottleneck': nn.Sequential(
                nn.Conv3d(features[4], features[4], 3, padding=1),
                nn.InstanceNorm3d(features[4]),
                nn.LeakyReLU(0.2),
            )
        })

        # Feature fusion modules
        self.fusion = nn.ModuleDict({
            'fusion_1': HierarchicalAttentionFusion(features[1]),
            'fusion_2': HierarchicalAttentionFusion(features[2]),
            'fusion_3': HierarchicalAttentionFusion(features[3]),
            'fusion_4': HierarchicalAttentionFusion(features[4])
        })

        # Main decoder
        decoder_model = BasicUNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            features=features,
            act=act,
            norm=norm,
            dropout=dropout,
        )
        self.decoder = nn.ModuleDict({
            'upcat_4': decoder_model.upcat_4,
            'upcat_3': decoder_model.upcat_3,
            'upcat_2': decoder_model.upcat_2,
            'upcat_1': decoder_model.upcat_1,
            'final_conv': base_model.final_conv
        })

        # Global decoder (auxiliary)
        global_decoder = BasicUNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            features=features,
            act=act,
            norm=norm,
            dropout=dropout,
        )
        self.global_seg_decoder = nn.ModuleDict({
            'upcat_4': global_decoder.upcat_4,
            'upcat_3': global_decoder.upcat_3,
            'upcat_2': global_decoder.upcat_2,
            'upcat_1': global_decoder.upcat_1,
            'final_conv': global_decoder.final_conv
        })

        self.use_codebook = True
        self.codebook = SharedCodebook(num_codes=512, code_dim=features[4])

    def forward(self, x, get_features=False):
        # Shared initial features
        x0 = self.shared_init(x)

        # Global branch path
        g1 = self.global_branch['down_1'](x0)
        g2 = self.global_branch['down_2'](g1)
        g3 = self.global_branch['down_3'](g2)
        g4 = self.global_branch['down_4'](g3)
        g4 = self.global_branch['bottleneck'](g4)

        if self.use_codebook:
            g4, codebook_losses, indices = self.codebook(g4)

        # Local branch path
        l1 = self.local_branch['down_1'](x0)
        l2 = self.local_branch['down_2'](l1)
        l3 = self.local_branch['down_3'](l2)
        l4 = self.local_branch['down_4'](l3)
        l4 = self.local_branch['bottleneck'](l4)

        # Hierarchical feature fusion
        f1 = self.fusion['fusion_1'](g1, l1)
        f2 = self.fusion['fusion_2'](g2, l2)
        f3 = self.fusion['fusion_3'](g3, l3)
        f4 = self.fusion['fusion_4'](g4, l4)

        # Main decoder path
        u4 = self.decoder['upcat_4'](f4, f3)
        u3 = self.decoder['upcat_3'](u4, f2)
        u2 = self.decoder['upcat_2'](u3, f1)
        u1 = self.decoder['upcat_1'](u2, x0)
        out = self.decoder['final_conv'](u1)

        # Global decoder path (auxiliary supervision)
        u4_global = self.global_seg_decoder['upcat_4'](g4, g3)
        u3_global = self.global_seg_decoder['upcat_3'](u4_global, g2)
        u2_global = self.global_seg_decoder['upcat_2'](u3_global, g1)
        u1_global = self.global_seg_decoder['upcat_1'](u2_global, x0)
        out_global = self.global_seg_decoder['final_conv'](u1_global)

        if get_features:
            return out, g4, l4, out_global
        return out
