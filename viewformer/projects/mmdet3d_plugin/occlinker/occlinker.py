"""OccLinker: a lightweight plug-in that refines the occupancy logits of a
vision-based occupancy network (VON) using historical static cues and
intermediate motion cues.

Given the static features of the current keyframe s_t (from the frozen
static encoder of the base VON), the static features of L previous keyframes
s_{t-L:t-1}, and the frame differences between the intermediate frames of
each interval M_{t-L:t-1}, OccLinker predicts a correction Delta O_t that is
added to the initial occupancy logits O'_t of the base network (Eq. 4).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MotionEncoder(nn.Module):
    """Motion feature encoder Phi_ME (Eq. 8).

    A lightweight three-layer CNN with batch normalization that encodes the
    (downsampled) frame-difference images of one interval, followed by
    adaptive pooling to the resolution of the static features.
    """

    def __init__(self,
                 in_channels=2,
                 channels=(4, 16, 32),
                 strides=(1, 1, 2),
                 out_size=(116, 200)):
        super().__init__()
        c1, c2, c3 = channels
        s1, s2, s3 = strides
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=s1, padding=1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=s2, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=s3, padding=1)
        self.bn3 = nn.BatchNorm2d(c3)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d(out_size)

    def forward(self, x):
        """x: (V, in_channels, h, w) -> (V, channels[-1], *out_size)."""
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        return self.pool(x)


class TokenizationEncoder(nn.Module):
    """Sparse tokenization encoder phi (Eq. 9).

    A 1x1 convolution reduces the channel dimension to the token dimension,
    then each camera view is unfolded into p x p patches and the features
    within each patch are averaged into one token.
    """

    def __init__(self, in_channels, token_dim=32, patch_size=6):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, token_dim, kernel_size=1, stride=1, padding=0)
        self.patch_size = patch_size

    def forward(self, x):
        """x: (V, C, H, W) -> tokens: (V * floor(H/p) * floor(W/p), token_dim)."""
        p = self.patch_size
        x = self.proj(x)
        x = x.unfold(2, p, p).unfold(3, p, p)  # (V, D, H/p, W/p, p, p)
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()  # (V, H/p, W/p, D, p, p)
        return x.mean(dim=(4, 5)).flatten(0, 2)


class CrossAttentionStream(nn.Module):
    """One stream of the dual cross-attention (Eq. 10).

    The tokens of the historical inputs serve as queries, and the tokens of
    the current static features serve as keys and values. Each component has
    its own tokenization encoder, i.e. its own learnable projection.
    """

    def __init__(self, query_channels, key_channels, token_dim=32, patch_size=6, num_heads=1):
        super().__init__()
        self.query_tokenizer = TokenizationEncoder(query_channels, token_dim, patch_size)
        self.key_tokenizer = TokenizationEncoder(key_channels, token_dim, patch_size)
        self.value_tokenizer = TokenizationEncoder(key_channels, token_dim, patch_size)
        self.attn = nn.MultiheadAttention(token_dim, num_heads)

    def forward(self, history, current):
        """
        Args:
            history (list[Tensor]): L historical inputs, each (V, C_q, H, W).
            current (Tensor): current static features, (V, C, H, W).

        Returns:
            Tensor: attention output averaged over tokens and frames, (token_dim,).
        """
        query = torch.stack([self.query_tokenizer(x) for x in history], dim=1)  # (N, L, D)
        key = self.key_tokenizer(current).unsqueeze(1).expand_as(query)
        value = self.value_tokenizer(current).unsqueeze(1).expand_as(query)
        out, _ = self.attn(query, key, value)
        return out.mean(dim=(0, 1))


class VoxelizationDecoder(nn.Module):
    """Decoding head of Theta_D.

    Lifts a token-space vector to a 3D correction volume with 3D
    deconvolutions followed by ReLU activations.
    """

    def __init__(self, token_dim=32, num_classes=17, occ_size=(200, 200, 16), base_size=(40, 40, 4)):
        super().__init__()
        self.token_dim = token_dim
        self.base_size = tuple(base_size)
        self.occ_size = tuple(occ_size)
        self.fc = nn.Linear(token_dim, token_dim * base_size[0] * base_size[1] * base_size[2])
        self.deconv1 = nn.ConvTranspose3d(
            token_dim, token_dim, kernel_size=(1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
        self.deconv2 = nn.ConvTranspose3d(
            token_dim, token_dim, kernel_size=(3, 3, 5), stride=(2, 2, 2), padding=(0, 0, 2))
        self.deconv3 = nn.ConvTranspose3d(
            token_dim, num_classes, kernel_size=(3, 3, 5), stride=(2, 2, 1), padding=(0, 0, 2))

    def forward(self, x):
        """x: (token_dim,) -> (1, num_classes, *occ_size)."""
        x = self.fc(x).view(-1, self.token_dim, *self.base_size)
        x = F.relu(self.deconv1(x))
        x = F.relu(self.deconv2(x))
        x = F.relu(self.deconv3(x))
        return F.interpolate(x, size=self.occ_size, mode='trilinear', align_corners=False)


class OccLinker(nn.Module):
    """OccLinker plug-in.

    Args:
        in_channels (int): channels of the static features s_t.
        num_classes (int): number of occupancy classes C of the base network.
        token_dim (int): token dimension d_token.
        patch_size (int): patch size p of the tokenization encoder.
        num_heads (int): number of attention heads.
        motion_in_channels (int): channels of the motion cue of one interval.
        motion_channels (tuple[int]): output channels of the three layers of Phi_ME.
        motion_strides (tuple[int]): strides of the three layers of Phi_ME.
        feat_size (tuple[int]): spatial size (h, w) of the static features.
        occ_size (tuple[int]): size (H, W, D) of the occupancy volume.
    """

    def __init__(self,
                 in_channels=512,
                 num_classes=17,
                 token_dim=32,
                 patch_size=6,
                 num_heads=1,
                 motion_in_channels=2,
                 motion_channels=(4, 16, 32),
                 motion_strides=(1, 1, 2),
                 feat_size=(116, 200),
                 occ_size=(200, 200, 16)):
        super().__init__()
        self.motion_encoder = MotionEncoder(
            motion_in_channels, motion_channels, motion_strides, feat_size)
        self.static_stream = CrossAttentionStream(
            in_channels, in_channels, token_dim, patch_size, num_heads)
        self.motion_stream = CrossAttentionStream(
            motion_channels[-1], in_channels, token_dim, patch_size, num_heads)
        self.current_tokenizer = TokenizationEncoder(in_channels, token_dim, patch_size)
        self.static_decoder = VoxelizationDecoder(token_dim, num_classes, occ_size)
        self.motion_decoder = VoxelizationDecoder(token_dim, num_classes, occ_size)
        self.current_decoder = VoxelizationDecoder(token_dim, num_classes, occ_size)
        # Theta_{3x3x3} in Eq. (11)
        self.aggregation = nn.Conv3d(
            3 * num_classes, num_classes, kernel_size=3, stride=1, padding=1)
        self.init_weights()

    def init_weights(self):
        # Start from a zero correction so that training begins from the base prediction.
        nn.init.zeros_(self.aggregation.weight)
        nn.init.zeros_(self.aggregation.bias)

    def forward(self, cur_feats, prev_feats, motion_cues):
        """
        Args:
            cur_feats (Tensor): static features of the current keyframe s_t,
                (1, V, C, h, w).
            prev_feats (list[Tensor]): static features of the L previous
                keyframes s_{t-L:t-1}, each (1, V, C, h, w).
            motion_cues (Tensor): frame differences M_{t-L:t-1}, (1, L, V, 2, h', w').

        Returns:
            Tensor: occupancy correction Delta O_t, (1, num_classes, H, W, D).
        """
        assert cur_feats.size(0) == 1, 'OccLinker expects one sample per GPU.'
        current = cur_feats[0]
        history = [feats[0] for feats in prev_feats]
        motion = [self.motion_encoder(motion_cues[0, i]) for i in range(motion_cues.size(1))]

        f_sta = self.static_stream(history, current)
        f_mot = self.motion_stream(motion, current)
        f_cur = self.current_tokenizer(current).mean(dim=0)

        delta = torch.cat([
            self.static_decoder(f_sta),
            self.motion_decoder(f_mot),
            self.current_decoder(f_cur),
        ], dim=1)
        return self.aggregation(delta)
