import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class VAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dim: Optional[int] = None,
        beta_min: float = 0.1,
        beta_max: float = 1.0,
        use_batch_norm: bool = True  
    ):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim or (input_dim + latent_dim) // 2

        # Beta annealing parameters
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.beta_current = beta_min

        encoder_layers = [
            nn.Linear(input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),  
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        ]

        self.encoder_base = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(self.hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dim, latent_dim)
        decoder_layers = [
            nn.Linear(latent_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),  
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, input_dim)
        ]

        self.decoder = nn.Sequential(*decoder_layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.constant_(self.fc_logvar.bias, -2.0)

    def encode(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder_base(x)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        mu = torch.clamp(mu, min=-10.0, max=10.0)
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std

        return z, mu, logvar

    def decode(
        self,
        z: torch.Tensor
    ) -> torch.Tensor:
        return self.decoder(z)

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z, mu, logvar = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z, mu, logvar

    def kl_divergence(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor
    ) -> torch.Tensor:
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        kl = torch.clamp(kl, min=0.0, max=100.0)  
        return self.beta_current * kl

    def reconstruction_loss(
        self,
        x_recon: torch.Tensor,
        x: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        return F.mse_loss(x_recon, x, reduction=reduction)

    def variance_regularization(
        self,
        mu: torch.Tensor,
        weight: float = 0.01
    ) -> torch.Tensor:
        if mu.size(0) < 2:
            return torch.tensor(0.0, device=mu.device, requires_grad=True)
        latent_var = torch.var(mu, dim=0, unbiased=False)
        var_loss = -torch.log(latent_var + 1e-8).mean()

        return weight * var_loss

    def anneal_beta(self, step: int, total_steps: int):
        if total_steps > 0:
            progress = min(1.0, step / total_steps)
            self.beta_current = self.beta_min + (self.beta_max - self.beta_min) * progress
        else:
            self.beta_current = self.beta_max

    def set_beta(self, beta: float):
        self.beta_current = beta