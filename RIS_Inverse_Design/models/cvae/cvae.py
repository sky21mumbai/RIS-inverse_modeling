"""
Full Conditional Variational Autoencoder (CVAE) Model for RIS Inverse Design.

Provides end-to-end forward pass, joint encoding, reparameterization trick,
conditional decoding, and candidate sampling.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn

from .encoder import CVAEEncoder
from .decoder import CVAEDecoder
from models.gumbel_sinkhorn.operator import GumbelSinkhornOperator


class RIS_CVAE(nn.Module):
    """
    Conditional Variational Autoencoder (CVAE) Generative Model with Gumbel-Sinkhorn Discretization.
    """

    def __init__(
        self,
        pattern_dim: int = 32,
        s11_dim: int = 402,
        latent_dim: int = 64,
        decoder_output_dim: int = 1024,
    ):
        super(RIS_CVAE, self).__init__()

        self.pattern_dim = pattern_dim
        self.s11_dim = s11_dim
        self.latent_dim = latent_dim
        self.decoder_output_dim = decoder_output_dim

        self.encoder = CVAEEncoder(pattern_dim=pattern_dim, s11_dim=s11_dim, latent_dim=latent_dim)
        self.decoder = CVAEDecoder(latent_dim=latent_dim, s11_dim=s11_dim, output_dim=decoder_output_dim)
        self.gumbel_sinkhorn = GumbelSinkhornOperator(n_iters=20, num_ones=16, num_zeros=16)

        # Mapping layer from 1024 continuous decoder outputs to 32 continuous pixel values
        self.output_to_pattern = nn.Sequential(
            nn.Linear(decoder_output_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, pattern_dim),
            nn.Sigmoid(),
        )

    def encode(self, pattern: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes pattern + S11 condition into latent Gaussian parameters (mu, logvar)."""
        return self.encoder(pattern, condition)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + sigma * epsilon."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decodes latent vector z and S11 condition into 1024 continuous matrix variables
        and 32 continuous pixel pattern probabilities.
        """
        raw_dec = self.decoder(z, condition)
        recon_pattern = self.output_to_pattern(raw_dec)
        return recon_pattern, raw_dec

    def forward(
        self, pattern: torch.Tensor, condition: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            pattern: (batch_size, 32) true pattern vector.
            condition: (batch_size, 402) target S11 condition.

        Returns:
            Tuple of (recon_pattern, mu, logvar, raw_decoder_output).
        """
        mu, logvar = self.encode(pattern, condition)
        z = self.reparameterize(mu, logvar)
        recon_pattern, raw_dec = self.decode(z, condition)
        return recon_pattern, mu, logvar, raw_dec

    def sample(self, condition: torch.Tensor, num_samples: int = 1) -> torch.Tensor:
        """
        Generates candidate continuous RIS patterns for a given target S11 condition.

        Args:
            condition: (batch_size, 402) or (402,) target S11 condition.
            num_samples: Number of latent samples per target condition.

        Returns:
            (batch_size * num_samples, 32) continuous pattern predictions in [0, 1].
        """
        if condition.dim() == 1:
            condition = condition.unsqueeze(0)

        batch_size = condition.size(0)
        cond_expanded = condition.repeat_interleave(num_samples, dim=0)

        device = condition.device
        z = torch.randn(batch_size * num_samples, self.latent_dim, device=device)

        recon_pattern, _ = self.decode(z, cond_expanded)
        return recon_pattern

    def sample_binary(
        self,
        condition: torch.Tensor,
        num_samples: int = 1,
        temperature: float = 1.0,
        hard: bool = True,
    ) -> torch.Tensor:
        """
        Generates discrete binary RIS pixel topologies via Gumbel-Sinkhorn operator.

        Args:
            condition: (batch_size, 402) or (402,) target S11 condition.
            num_samples: Number of latent samples per target condition.
            temperature: Temperature parameter tau.
            hard: Whether to return exact binary values in {0, 1}.

        Returns:
            (batch_size * num_samples, 32) binary tensor in {0, 1}.
        """
        if condition.dim() == 1:
            condition = condition.unsqueeze(0)

        batch_size = condition.size(0)
        cond_expanded = condition.repeat_interleave(num_samples, dim=0)

        device = condition.device
        z = torch.randn(batch_size * num_samples, self.latent_dim, device=device)

        raw_dec = self.decoder(z, cond_expanded)
        binary_pattern = self.gumbel_sinkhorn(raw_dec, temperature=temperature, hard=hard)
        return binary_pattern
