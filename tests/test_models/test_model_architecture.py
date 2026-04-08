"""Tests for src/models/lstm_autoencoder.py — TEST 4.2

Covers:
- Encoder: output shape [batch, latent_dim]
- Decoder: output shape [batch, seq_len, feature_dim]
- LSTMAutoencoder: forward shape, encode/decode shapes,
  reconstruction_error shape and non-negativity
- Architecture invariants: 2-layer LSTM, dropout configured, unidirectional
- Module safety: torch.save() must not appear in the source

No running Docker services required.
"""

import inspect

import pytest
import torch

import src.models.lstm_autoencoder as lstm_module
from src.models.lstm_autoencoder import Decoder, Encoder, LSTMAutoencoder

# Small dimensions keep tests fast while exercising the full forward path
_BATCH = 4
_SEQ_LEN = 10
_FEATURE_DIM = 5
_HIDDEN_DIM = 16
_LATENT_DIM = 8
_NUM_LAYERS = 2
_DROPOUT = 0.2


def _make_encoder() -> Encoder:
    return Encoder(
        input_size=_FEATURE_DIM,
        hidden_dim=_HIDDEN_DIM,
        latent_dim=_LATENT_DIM,
        num_layers=_NUM_LAYERS,
        dropout=_DROPOUT,
    )


def _make_decoder() -> Decoder:
    return Decoder(
        latent_dim=_LATENT_DIM,
        hidden_dim=_HIDDEN_DIM,
        output_size=_FEATURE_DIM,
        num_layers=_NUM_LAYERS,
        dropout=_DROPOUT,
        seq_len=_SEQ_LEN,
    )


def _make_model() -> LSTMAutoencoder:
    return LSTMAutoencoder(
        input_size=_FEATURE_DIM,
        hidden_dim=_HIDDEN_DIM,
        latent_dim=_LATENT_DIM,
        num_layers=_NUM_LAYERS,
        dropout=_DROPOUT,
        seq_len=_SEQ_LEN,
    )


# ── Encoder ───────────────────────────────────────────────────────────────────

class TestEncoder:
    """Tests for the Encoder module."""

    def test_output_shape_is_batch_by_latent_dim(self) -> None:
        encoder = _make_encoder()
        x = torch.randn(_BATCH, _SEQ_LEN, _FEATURE_DIM)
        z = encoder(x)
        assert z.shape == (_BATCH, _LATENT_DIM)

    def test_forward_runs_without_error(self) -> None:
        encoder = _make_encoder()
        x = torch.randn(_BATCH, _SEQ_LEN, _FEATURE_DIM)
        _ = encoder(x)

    def test_output_is_2d(self) -> None:
        encoder = _make_encoder()
        x = torch.randn(_BATCH, _SEQ_LEN, _FEATURE_DIM)
        z = encoder(x)
        assert z.dim() == 2

    def test_lstm_is_unidirectional(self) -> None:
        encoder = _make_encoder()
        assert not encoder.lstm.bidirectional

    def test_lstm_has_correct_num_layers(self) -> None:
        encoder = _make_encoder()
        assert encoder.lstm.num_layers == _NUM_LAYERS

    def test_lstm_dropout_configured(self) -> None:
        encoder = _make_encoder()
        assert encoder.lstm.dropout == pytest.approx(_DROPOUT)


# ── Decoder ───────────────────────────────────────────────────────────────────

class TestDecoder:
    """Tests for the Decoder module."""

    def test_output_shape_is_batch_by_seq_len_by_feature_dim(self) -> None:
        decoder = _make_decoder()
        z = torch.randn(_BATCH, _LATENT_DIM)
        out = decoder(z)
        assert out.shape == (_BATCH, _SEQ_LEN, _FEATURE_DIM)

    def test_forward_runs_without_error(self) -> None:
        decoder = _make_decoder()
        z = torch.randn(_BATCH, _LATENT_DIM)
        _ = decoder(z)

    def test_output_is_3d(self) -> None:
        decoder = _make_decoder()
        z = torch.randn(_BATCH, _LATENT_DIM)
        out = decoder(z)
        assert out.dim() == 3

    def test_lstm_is_unidirectional(self) -> None:
        decoder = _make_decoder()
        assert not decoder.lstm.bidirectional

    def test_lstm_has_correct_num_layers(self) -> None:
        decoder = _make_decoder()
        assert decoder.lstm.num_layers == _NUM_LAYERS

    def test_lstm_dropout_configured(self) -> None:
        decoder = _make_decoder()
        assert decoder.lstm.dropout == pytest.approx(_DROPOUT)


# ── LSTMAutoencoder ───────────────────────────────────────────────────────────

class TestLSTMAutoencoder:
    """Tests for the full LSTMAutoencoder model."""

    def test_forward_output_shape_matches_input(self) -> None:
        model = _make_model()
        x = torch.randn(_BATCH, _SEQ_LEN, _FEATURE_DIM)
        out = model(x)
        assert out.shape == x.shape

    def test_encode_output_shape(self) -> None:
        model = _make_model()
        x = torch.randn(_BATCH, _SEQ_LEN, _FEATURE_DIM)
        z = model.encode(x)
        assert z.shape == (_BATCH, _LATENT_DIM)

    def test_decode_output_shape(self) -> None:
        model = _make_model()
        z = torch.randn(_BATCH, _LATENT_DIM)
        out = model.decode(z)
        assert out.shape == (_BATCH, _SEQ_LEN, _FEATURE_DIM)

    def test_reconstruction_error_shape_is_batch(self) -> None:
        model = _make_model()
        x = torch.randn(_BATCH, _SEQ_LEN, _FEATURE_DIM)
        errors = model.reconstruction_error(x)
        assert errors.shape == (_BATCH,)

    def test_reconstruction_error_is_non_negative(self) -> None:
        model = _make_model()
        x = torch.randn(_BATCH, _SEQ_LEN, _FEATURE_DIM)
        errors = model.reconstruction_error(x)
        assert (errors >= 0).all()

    def test_reconstruction_error_of_zero_input(self) -> None:
        """Zero tensor reconstruction error must be finite and non-negative."""
        model = _make_model()
        x = torch.zeros(_BATCH, _SEQ_LEN, _FEATURE_DIM)
        errors = model.reconstruction_error(x)
        assert torch.isfinite(errors).all()
        assert (errors >= 0).all()

    def test_two_layer_encoder_architecture(self) -> None:
        model = _make_model()
        assert model.encoder.lstm.num_layers == 2

    def test_two_layer_decoder_architecture(self) -> None:
        model = _make_model()
        assert model.decoder.lstm.num_layers == 2

    def test_dropout_configured_on_encoder(self) -> None:
        model = _make_model()
        assert model.encoder.lstm.dropout == pytest.approx(_DROPOUT)

    def test_dropout_configured_on_decoder(self) -> None:
        model = _make_model()
        assert model.decoder.lstm.dropout == pytest.approx(_DROPOUT)

    def test_dropout_zero_when_single_layer(self) -> None:
        """Single-layer LSTM must not have dropout (PyTorch raises if dropout > 0 with 1 layer)."""
        model = LSTMAutoencoder(
            input_size=_FEATURE_DIM, hidden_dim=_HIDDEN_DIM, latent_dim=_LATENT_DIM,
            num_layers=1, dropout=0.5, seq_len=_SEQ_LEN,
        )
        assert model.encoder.lstm.dropout == 0.0
        assert model.decoder.lstm.dropout == 0.0

    def test_encoder_is_unidirectional(self) -> None:
        model = _make_model()
        assert not model.encoder.lstm.bidirectional

    def test_decoder_is_unidirectional(self) -> None:
        model = _make_model()
        assert not model.decoder.lstm.bidirectional

    def test_reconstruction_error_uses_no_grad(self) -> None:
        """reconstruction_error must not accumulate gradients."""
        model = _make_model()
        x = torch.randn(_BATCH, _SEQ_LEN, _FEATURE_DIM, requires_grad=True)
        errors = model.reconstruction_error(x)
        assert not errors.requires_grad

    def test_no_torch_save_in_module_source(self) -> None:
        """MLflow is the only persistence mechanism — torch.save() must not be called."""
        import ast
        source = inspect.getsource(lstm_module)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "save"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "torch"
                ):
                    pytest.fail("torch.save() call found in lstm_autoencoder.py — use MLflow only")
