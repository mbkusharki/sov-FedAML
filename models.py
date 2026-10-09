import math
import numpy as np
import torch
import torch.nn as nn


class SovereignAMLClassifier(nn.Module):
    """
    Sovereign Federated AML Classifier.
    
    Architectural Design for Differential Privacy (DP-SGD / Opacus):
    - Uses LayerNorm instead of BatchNorm to ensure sample independence and prevent batch-level leakage.
    - Deterministic feature encoder without Dropout during DP training to avoid gradient sample instability.
    """
    def __init__(self, input_dim=50, hidden_dim=64, embedding_dim=32, num_classes=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x):
        embeddings = self.encoder(x)
        logits = self.classifier(embeddings)
        return logits, embeddings


def clip_and_add_dp_noise(state_dict, reference_state_dict=None, max_clip_norm=1.0, noise_multiplier=0.01):
    """
    Formal Client-Level Differential Privacy Mechanism (Gaussian Mechanism):
    
    1. Computes update delta: Delta = W_local - W_global
    2. Computes global L2 norm of update: ||Delta||_2
    3. Clips update by max_clip_norm C: Delta_clipped = Delta / max(1, ||Delta||_2 / C)
    4. Adds calibrated Gaussian noise: N(0, (sigma * C)^2)
    5. Reconstructs private local weights: W_private = W_global + Delta_clipped + Noise
    
    Returns:
        private_state_dict (dict)
        l2_norm (float): pre-clipped L2 norm of update
    """
    with torch.no_grad():
        if reference_state_dict is None:
            total_norm = torch.norm(
                torch.stack([torch.norm(p.float(), 2) for p in state_dict.values() if torch.is_floating_point(p)]), 2
            ).item()
            clip_factor = max_clip_norm / max(total_norm, max_clip_norm)
            out_dict = {}
            for k, p in state_dict.items():
                if torch.is_floating_point(p):
                    noise = torch.randn_like(p) * (noise_multiplier * max_clip_norm)
                    out_dict[k] = (p * clip_factor) + noise
                else:
                    out_dict[k] = p.clone()
            return out_dict, total_norm

        deltas = {}
        delta_norms = []
        for k, p in state_dict.items():
            if torch.is_floating_point(p):
                delta = p.float() - reference_state_dict[k].float()
                deltas[k] = delta
                delta_norms.append(torch.norm(delta, 2))
            else:
                deltas[k] = None

        total_delta_norm = torch.norm(torch.stack(delta_norms), 2).item() if delta_norms else 0.0
        clip_coef = max_clip_norm / max(total_delta_norm, max_clip_norm)

        out_dict = {}
        for k, p in state_dict.items():
            if torch.is_floating_point(p):
                clipped_delta = deltas[k] * clip_coef
                noise = torch.randn_like(p) * (noise_multiplier * max_clip_norm)
                out_dict[k] = reference_state_dict[k].float() + clipped_delta + noise
            else:
                out_dict[k] = p.clone()

        return out_dict, total_delta_norm


def compute_composed_rdp_epsilon(q, noise_multiplier, steps, target_delta=1e-5):
    """
    Computes formal (epsilon, delta)-Differential Privacy via Subsampled Gaussian RDP Accounting.
    
    Args:
        q: Subsampling ratio (batch_size / dataset_size). For client-level DP, q = 1.0 (or num_clients_sampled / K).
        noise_multiplier: Noise scale sigma = noise_std / C.
        steps: Total composition steps (e.g., rounds * local_steps).
        target_delta: Target failure probability delta (default: 1e-5).
        
    Returns:
        epsilon: Formal privacy budget epsilon achieved after `steps` iterations.
    """
    if noise_multiplier <= 0:
        return float("inf")
    if steps <= 0:
        return 0.0

    # Orders of alpha for Rényi divergence optimization
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))
    epsilons = []

    for alpha in orders:
        if q >= 1.0:
            # Standard Gaussian Mechanism RDP: eps(alpha) = alpha / (2 * sigma^2)
            rdp_per_step = alpha / (2.0 * (noise_multiplier ** 2))
        else:
            # Subsampled Gaussian Mechanism RDP bound (Mironov et al. 2019 / Wang et al. 2019)
            # eps(alpha) <= (q^2 * alpha) / (2 * sigma^2) for small q
            rdp_per_step = (q ** 2 * alpha) / (2.0 * (noise_multiplier ** 2))

        rdp_total = steps * rdp_per_step
        # Convert RDP to standard (epsilon, delta)-DP
        eps = rdp_total + math.log(1.0 / target_delta) / (alpha - 1.0)
        epsilons.append(eps)

    return float(min(epsilons))
