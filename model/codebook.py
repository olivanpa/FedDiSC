import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedCodebook(nn.Module):
    """VQ codebook for federated cross-modal alignment."""

    def __init__(self, num_codes=512, code_dim=320, beta=0.25,
                 use_ema=True, ema_decay=0.9):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.beta = beta
        self.use_ema = use_ema
        self.ema_decay = ema_decay

        self.embedding = nn.Embedding(num_codes, code_dim)
        self.embedding.weight.data.uniform_(-1 / num_codes, 1 / num_codes)

        if use_ema:
            self.embedding.weight.requires_grad = False

            self.register_buffer('ema_cluster_size', torch.zeros(num_codes))
            self.register_buffer('ema_w', self.embedding.weight.data.clone())
            self.register_buffer('round_delta_N', torch.zeros(num_codes))
            self.register_buffer('round_delta_m', torch.zeros(num_codes, code_dim))

        self.register_buffer('code_usage', torch.zeros(num_codes))
        self.register_buffer('code_modality_affinity', torch.zeros(num_codes, 2))

    def forward(self, z):
        z_shape = z.shape  # [B, C, H', W', D']
        z_flat = z.permute(0, 2, 3, 4, 1).contiguous().view(-1, self.code_dim)

        distances = torch.cdist(z_flat[None, :, :],
                                self.embedding.weight[None, :, :], p=2)[0]
        indices = distances.argmin(dim=1)
        z_q_flat = self.embedding(indices)
        if self.use_ema and self.training:
            with torch.no_grad():
                indices_onehot = F.one_hot(indices, self.num_codes).float()
                # Use float32 to avoid precision drift under AMP.
                self.round_delta_N += indices_onehot.sum(0).to(self.round_delta_N.dtype)
                self.round_delta_m += (indices_onehot.t() @ z_flat.detach().float()).to(
                    self.round_delta_m.dtype
                )

        # Reshape back to [B, C, H', W', D'].
        z_q = z_q_flat.view(z_shape[0], z_shape[2], z_shape[3], z_shape[4], z_shape[1])
        z_q = z_q.permute(0, 4, 1, 2, 3).contiguous()

        commitment_loss = F.mse_loss(z, z_q.detach())

        embedding_loss = torch.tensor(0.0, device=z.device)
        z_q = z + (z_q - z).detach()

        if self.training:
            self._update_usage(indices)

        return z_q, (commitment_loss, embedding_loss), indices

    def _update_usage(self, indices):
        with torch.no_grad():
            self.code_usage.index_add_(
                0, indices, torch.ones_like(indices, dtype=self.code_usage.dtype)
            )

    @torch.no_grad()
    def apply_server_ema_update(self, delta_N_sum, delta_m_sum):
        gamma = self.ema_decay
        self.ema_cluster_size.mul_(gamma).add_(delta_N_sum, alpha=(1.0 - gamma))
        self.ema_w.mul_(gamma).add_(delta_m_sum, alpha=(1.0 - gamma))
        n = self.ema_cluster_size.sum()
        cluster_size = (self.ema_cluster_size + 1e-5) / (n + self.num_codes * 1e-5) * n
        self.embedding.weight.data.copy_(self.ema_w / cluster_size.unsqueeze(1))

    def get_modality_shared_codes(self, threshold=0.3):
        modality_usage = self.code_modality_affinity / (
            self.code_modality_affinity.sum(dim=1, keepdim=True) + 1e-8
        )
        shared_mask = (modality_usage[:, 0] > threshold) & (modality_usage[:, 1] > threshold)
        return torch.where(shared_mask)[0].tolist()