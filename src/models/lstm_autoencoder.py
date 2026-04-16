"""LSTM-Autoencoder for user behaviour anomaly detection.

Architecture (fixed — see CLAUDE.md Component Specifications):
    Encoder: [batch, seq_len, feature_dim]
             → 2-layer unidirectional LSTM (hidden=64, dropout=0.2)
             → last hidden state of top layer
             → Linear → [batch, latent_dim=32]

    Decoder: [batch, latent_dim=32]
             → repeat latent seq_len times → [batch, seq_len, latent_dim]
             → 2-layer unidirectional LSTM (hidden=64, dropout=0.2)
             → Linear → [batch, seq_len, feature_dim]

Persistence: MLflow only — never torch.save().
"""

import logging
import os

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ── Environment-driven hyper-parameters ───────────────────────────────────────
_SEQ_LEN: int = int(os.getenv("LSTM_SEQUENCE_LENGTH", "50"))
_FEATURE_DIM: int = int(os.getenv("LSTM_FEATURE_DIM", "5"))
_HIDDEN_DIM: int = int(os.getenv("LSTM_HIDDEN_DIM", "64"))
_LATENT_DIM: int = int(os.getenv("LSTM_LATENT_DIM", "32"))
_NUM_LAYERS: int = int(os.getenv("LSTM_NUM_LAYERS", "2"))
_DROPOUT: float = float(os.getenv("LSTM_DROPOUT", "0.2"))


class Encoder(nn.Module):
    """Encodes a padded event sequence into a fixed-size latent vector.

    Args:
        input_size: Number of features per timestep (default 5).
        hidden_dim: LSTM hidden size (default 64).
        latent_dim: Output latent dimension (default 32).
        num_layers: Number of stacked LSTM layers (default 2).
        dropout: Dropout probability between LSTM layers (default 0.2).
    """

    def __init__(
        self,
        input_size: int = _FEATURE_DIM,
        hidden_dim: int = _HIDDEN_DIM,
        latent_dim: int = _LATENT_DIM,
        num_layers: int = _NUM_LAYERS,
        dropout: float = _DROPOUT,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input sequence.

        Args:
            x: Input tensor of shape [batch, seq_len, input_size].

        Returns:
            Latent tensor of shape [batch, latent_dim].
        """
        _, (h_n, _) = self.lstm(x)
        # h_n: [num_layers, batch, hidden_dim] — take top layer
        latent: torch.Tensor = self.fc(h_n[-1])
        return latent


class Decoder(nn.Module):
    """Reconstructs an event sequence from a latent vector.

    The latent vector is repeated seq_len times to form the LSTM input,
    producing a reconstruction of the original sequence.

    Args:
        latent_dim: Input latent dimension (default 32).
        hidden_dim: LSTM hidden size (default 64).
        output_size: Number of features per timestep (default 5).
        num_layers: Number of stacked LSTM layers (default 2).
        dropout: Dropout probability between LSTM layers (default 0.2).
        seq_len: Length of the reconstructed sequence (default 50).
    """

    def __init__(
        self,
        latent_dim: int = _LATENT_DIM,
        hidden_dim: int = _HIDDEN_DIM,
        output_size: int = _FEATURE_DIM,
        num_layers: int = _NUM_LAYERS,
        dropout: float = _DROPOUT,
        seq_len: int = _SEQ_LEN,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_fc = nn.Linear(hidden_dim, output_size)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector into a sequence.

        Args:
            z: Latent tensor of shape [batch, latent_dim].

        Returns:
            Reconstructed tensor of shape [batch, seq_len, output_size].
        """
        # Expand latent to [batch, seq_len, latent_dim]
        z_repeated = z.unsqueeze(1).expand(-1, self.seq_len, -1)
        out, _ = self.lstm(z_repeated)  # [batch, seq_len, hidden_dim]
        # sigmoid bounds output to [0, 1] — matching the [0, 1] input feature range
        # so MSE reconstruction error stays in [0, 1] and the percentile curve is valid.
        reconstruction: torch.Tensor = torch.sigmoid(self.output_fc(out))
        return reconstruction


class LSTMAutoencoder(nn.Module):
    """Two-layer unidirectional LSTM autoencoder for anomaly detection.

    Trains on normal session sequences; reconstruction error at inference
    indicates anomalousness.  Persistence is via MLflow only.

    Args:
        input_size: Feature dimension per timestep (default 5).
        hidden_dim: LSTM hidden dimension (default 64).
        latent_dim: Bottleneck latent dimension (default 32).
        num_layers: Stacked LSTM layers in encoder and decoder (default 2).
        dropout: Inter-layer dropout (default 0.2).
        seq_len: Fixed sequence length after padding/truncation (default 50).
    """

    def __init__(
        self,
        input_size: int = _FEATURE_DIM,
        hidden_dim: int = _HIDDEN_DIM,
        latent_dim: int = _LATENT_DIM,
        num_layers: int = _NUM_LAYERS,
        dropout: float = _DROPOUT,
        seq_len: int = _SEQ_LEN,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(input_size, hidden_dim, latent_dim, num_layers, dropout)
        self.decoder = Decoder(latent_dim, hidden_dim, input_size, num_layers, dropout, seq_len)

        logger.info(
            "LSTMAutoencoder initialised — input=%d hidden=%d latent=%d "
            "layers=%d dropout=%.2f seq_len=%d",
            input_size, hidden_dim, latent_dim, num_layers, dropout, seq_len,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input sequence to latent vector.

        Args:
            x: [batch, seq_len, input_size]

        Returns:
            [batch, latent_dim]
        """
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to reconstructed sequence.

        Args:
            z: [batch, latent_dim]

        Returns:
            [batch, seq_len, input_size]
        """
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode then decode — used during training.

        Args:
            x: [batch, seq_len, input_size]

        Returns:
            Reconstructed tensor of same shape as x.
        """
        return self.decode(self.encode(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Compute per-sample MSE reconstruction error.

        Args:
            x: [batch, seq_len, input_size]

        Returns:
            1-D tensor of shape [batch] with per-sample MSE values.
        """
        with torch.no_grad():
            x_hat = self.forward(x)
            # Mean over seq_len and feature dimensions → scalar per sample
            error: torch.Tensor = ((x - x_hat) ** 2).mean(dim=(1, 2))
        return error
