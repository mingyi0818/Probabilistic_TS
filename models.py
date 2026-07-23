"""
DE-TSF model and baseline models for time series forecasting.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# =============================================================================
# Utility Modules
# =============================================================================

class MovingAverage(nn.Module):
    """Moving average decomposition."""
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x: (B, L, C)
        x_pad = F.pad(x.transpose(1, 2), (self.padding, self.padding),
                      mode='reflect')
        x_avg = self.avg(x_pad).transpose(1, 2)
        return x_avg


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


# =============================================================================
# DER (Deep Evidential Regression) Head
# =============================================================================

class DERHead(nn.Module):
    """
    Deep Evidential Regression head.
    Outputs parameters of a Normal-Inverse-Gamma distribution:
        mu, v (nu), alpha, beta
    """
    def __init__(self, d_model, pred_len):
        super().__init__()
        self.pred_len = pred_len
        self.fc = nn.Linear(d_model, 4 * pred_len)

    def forward(self, x):
        # x: (B, d_model)
        out = self.fc(x)
        B = out.size(0)
        out = out.view(B, self.pred_len, 4)

        mu = out[..., 0]
        v = F.softplus(out[..., 1]) + 1e-6
        alpha = F.softplus(out[..., 2]) + 1.0 + 1e-6
        beta = F.softplus(out[..., 3]) + 1e-6

        return mu, v, alpha, beta


def der_loss(mu, v, alpha, beta, targets, lambda_reg=0.01):
    """
    Compute DER loss: NLL + regularization.
    targets: (B, pred_len)
    """
    # NLL for Normal-Inverse-Gamma
    # L_nll = 0.5*log(pi/v) - alpha*log(2*beta) +
    #         (alpha+0.5)*log(v*(y-mu)^2 + 2*beta) +
    #         log(Gamma(alpha)) - log(Gamma(alpha+0.5))

    pi = math.pi
    error = targets - mu

    nll = (0.5 * torch.log(pi / v)
           - alpha * torch.log(2.0 * beta)
           + (alpha + 0.5) * torch.log(v * error.pow(2) + 2.0 * beta)
           + torch.lgamma(alpha)
           - torch.lgamma(alpha + 0.5))

    # Regularization term
    reg = torch.abs(error) * (2.0 * v + alpha)

    loss = nll.mean() + lambda_reg * reg.mean()
    return loss


def der_point_prediction(mu, v, alpha, beta):
    """Point prediction is the mean mu."""
    return mu


def der_uncertainty(v, alpha, beta):
    """
    Compute aleatoric and epistemic uncertainty.
    Returns total variance = aleatoric + epistemic.
    """
    aleatoric = beta / (alpha - 1.0 + 1e-6)
    epistemic = beta / (v * (alpha - 1.0 + 1e-6))
    total_var = aleatoric + epistemic
    return total_var, aleatoric, epistemic


def der_prediction_interval(mu, v, alpha, beta, confidence=0.95):
    """
    Compute prediction interval using Student-t distribution.
    For NIG, the posterior predictive is a Student-t distribution with:
        df = 2*alpha
        scale = sqrt(beta*(v+1)/(v*alpha))
    """
    from scipy import stats
    df = 2.0 * alpha.cpu().numpy()
    scale = np.sqrt((beta * (v + 1.0) / (v * alpha + 1e-6)).cpu().numpy())

    t_crit = stats.t.ppf((1.0 + confidence) / 2.0, df)
    margin = t_crit * scale

    lower = mu.cpu().numpy() - margin
    upper = mu.cpu().numpy() + margin
    return lower, upper


# =============================================================================
# DE-TSF Model
# =============================================================================

class DE_TSFPredictor(nn.Module):
    """
    Decomposed Evidential Time Series Forecaster (DE-TSF).
    """
    def __init__(self, input_len, pred_len, c_in, d_model=128,
                 n_heads=4, num_layers=2, d_ff=256, dropout=0.1,
                 kernel_size=7, lambda_reg=0.01,
                 use_decomp=True, use_trend=True, use_season=True,
                 use_der=True):
        super().__init__()
        self.input_len = input_len
        self.pred_len = pred_len
        self.c_in = c_in
        self.d_model = d_model
        self.use_decomp = use_decomp
        self.use_trend = use_trend
        self.use_season = use_season
        self.use_der = use_der
        self.lambda_reg = lambda_reg

        # Decomposition
        self.decomp = MovingAverage(kernel_size)

        # Input projection
        self.input_proj_trend = nn.Linear(c_in, d_model)
        self.input_proj_season = nn.Linear(c_in, d_model)

        # Positional encoding
        self.pos_enc = PositionalEncoding(d_model, max_len=input_len + 10)

        # Trend branch
        if use_trend:
            encoder_layer_t = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
                dropout=dropout, batch_first=True
            )
            self.trend_encoder = nn.TransformerEncoder(encoder_layer_t,
                                                        num_layers=num_layers)

        # Season branch
        if use_season:
            encoder_layer_s = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
                dropout=dropout, batch_first=True
            )
            self.season_encoder = nn.TransformerEncoder(encoder_layer_s,
                                                         num_layers=num_layers)

        # Fusion
        fusion_dim = 0
        if use_trend:
            fusion_dim += d_model
        if use_season:
            fusion_dim += d_model
        if fusion_dim == 0:
            fusion_dim = d_model

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Output head
        if use_der:
            self.head = DERHead(d_model, pred_len)
        else:
            self.head = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, pred_len)
            )

    def forward(self, x):
        # x: (B, L, C)
        B, L, C = x.shape

        if self.use_decomp and (self.use_trend or self.use_season):
            x_trend = self.decomp(x)
            x_season = x - x_trend
        else:
            x_trend = x
            x_season = x

        features = []

        if self.use_trend:
            t_proj = self.input_proj_trend(x_trend)
            t_proj = self.pos_enc(t_proj)
            t_out = self.trend_encoder(t_proj)
            t_feat = t_out.mean(dim=1)
            features.append(t_feat)

        if self.use_season:
            s_proj = self.input_proj_season(x_season)
            s_proj = self.pos_enc(s_proj)
            s_out = self.season_encoder(s_proj)
            s_feat = s_out.mean(dim=1)
            features.append(s_feat)

        if not features:
            features = [self.input_proj_trend(x).mean(dim=1)]

        fused = torch.cat(features, dim=-1)
        fused = self.fusion(fused)

        if self.use_der:
            mu, v, alpha, beta = self.head(fused)
            return mu, v, alpha, beta
        else:
            out = self.head(fused)
            return out

    def compute_loss(self, x, targets):
        if self.use_der:
            mu, v, alpha, beta = self.forward(x)
            return der_loss(mu, v, alpha, beta, targets, self.lambda_reg)
        else:
            pred = self.forward(x)
            return F.mse_loss(pred, targets)


# =============================================================================
# Baseline Models
# =============================================================================

class LSTMPredictor(nn.Module):
    """LSTM baseline for point forecasting."""
    def __init__(self, input_len, pred_len, c_in, hidden_size=128,
                 num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(c_in, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, pred_len)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


class GRUPredictor(nn.Module):
    """GRU baseline for point forecasting."""
    def __init__(self, input_len, pred_len, c_in, hidden_size=128,
                 num_layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(c_in, hidden_size, num_layers,
                          batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, pred_len)
        )

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        return self.fc(out)


class TransformerPredictor(nn.Module):
    """Transformer baseline for point forecasting."""
    def __init__(self, input_len, pred_len, c_in, d_model=128,
                 n_heads=4, num_layers=2, d_ff=256, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(c_in, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                              num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len)
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        out = self.encoder(x)
        out = out.mean(dim=1)
        return self.head(out)


class InformerPredictor(nn.Module):
    """Simplified Informer baseline."""
    def __init__(self, input_len, pred_len, c_in, d_model=128,
                 n_heads=4, num_layers=2, d_ff=256, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(c_in, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                              num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len)
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        out = self.encoder(x)
        out = out.mean(dim=1)
        return self.head(out)


class NBEATSPredictor(nn.Module):
    """Simplified N-BEATS baseline."""
    def __init__(self, input_len, pred_len, c_in, hidden_size=128,
                 num_stacks=2, dropout=0.1):
        super().__init__()
        self.stacks = nn.ModuleList()
        for _ in range(num_stacks):
            self.stacks.append(nn.Sequential(
                nn.Linear(input_len * c_in, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, pred_len)
            ))

    def forward(self, x):
        B = x.size(0)
        x_flat = x.view(B, -1)
        out = 0
        for stack in self.stacks:
            out = out + stack(x_flat)
        return out


class DeepARPredictor(nn.Module):
    """Simplified DeepAR baseline with Gaussian output."""
    def __init__(self, input_len, pred_len, c_in, hidden_size=128,
                 num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(c_in, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.mu_fc = nn.Linear(hidden_size, pred_len)
        self.sigma_fc = nn.Linear(hidden_size, pred_len)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        mu = self.mu_fc(out)
        sigma = F.softplus(self.sigma_fc(out)) + 1e-6
        return mu, sigma

    def compute_loss(self, x, targets):
        mu, sigma = self.forward(x)
        nll = 0.5 * torch.log(2 * math.pi * sigma.pow(2)) + \
              (targets - mu).pow(2) / (2 * sigma.pow(2))
        return nll.mean()


class NaivePredictor(nn.Module):
    """Naive baseline: repeat last value."""
    def __init__(self, input_len, pred_len, c_in, mode='last'):
        super().__init__()
        self.pred_len = pred_len
        self.mode = mode

    def forward(self, x):
        B = x.size(0)
        if self.mode == 'last':
            last = x[:, -1, -1:]
            return last.repeat(1, self.pred_len)
        elif self.mode == 'seasonal':
            seasonal = x[:, -self.pred_len:, -1:].squeeze(-1)
            if seasonal.size(1) < self.pred_len:
                seasonal = F.pad(seasonal, (0, self.pred_len - seasonal.size(1)),
                                 mode='replicate')
            return seasonal
        else:
            mean = x[:, :, -1:].mean(dim=1)
            return mean.repeat(1, self.pred_len)


# =============================================================================
# Model Factory
# =============================================================================

def build_model(model_type, input_len, pred_len, c_in, **kwargs):
    """Factory function to build any model."""
    if model_type == 'detsf':
        return DE_TSFPredictor(input_len, pred_len, c_in, **kwargs)
    elif model_type == 'lstm':
        return LSTMPredictor(input_len, pred_len, c_in, **kwargs)
    elif model_type == 'gru':
        return GRUPredictor(input_len, pred_len, c_in, **kwargs)
    elif model_type == 'transformer':
        return TransformerPredictor(input_len, pred_len, c_in, **kwargs)
    elif model_type == 'informer':
        return InformerPredictor(input_len, pred_len, c_in, **kwargs)
    elif model_type == 'nbeats':
        return NBEATSPredictor(input_len, pred_len, c_in, **kwargs)
    elif model_type == 'deepar':
        return DeepARPredictor(input_len, pred_len, c_in, **kwargs)
    elif model_type == 'naive':
        return NaivePredictor(input_len, pred_len, c_in)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
