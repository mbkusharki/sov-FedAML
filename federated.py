import copy
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from models import SovereignAMLClassifier, clip_and_add_dp_noise

try:
    from opacus import PrivacyEngine
    HAS_OPACUS = True
except ImportError:
    HAS_OPACUS = False


class BankClient:
    """
    Sovereign Bank Client node representing an independent financial institution.
    Enforces data sovereignty: local data never leaves the institutional boundary.
    """
    def __init__(
        self,
        client_id,
        name,
        X,
        y,
        input_dim=50,
        batch_size=64,
        class_weighting=True
    ):
        self.client_id = client_id
        self.name = name
        self.input_dim = input_dim
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.num_samples = len(y)
        self.dataset = TensorDataset(self.X, self.y)
        self.batch_size = max(4, min(batch_size, self.num_samples // 2)) if self.num_samples >= 8 else max(1, self.num_samples)
        
        self.model = SovereignAMLClassifier(input_dim=input_dim)
        
        # Compute inverse frequency class weights to counteract AML extreme skew
        if class_weighting and len(y) > 0:
            num_pos = max(1, int((self.y == 1).sum().item()))
            num_neg = max(1, int((self.y == 0).sum().item()))
            w0 = self.num_samples / (2.0 * num_neg)
            w1 = self.num_samples / (2.0 * num_pos)
            self.class_weights = torch.tensor([w0, w1], dtype=torch.float32)
        else:
            self.class_weights = None

        self.cumulative_epsilon = 0.0

    def train_local(
        self,
        global_weights=None,
        epochs=2,
        lr=0.005,
        dp_mode="opacus",
        noise_multiplier=0.5,
        max_grad_norm=1.0,
        target_delta=1e-5
    ):
        """
        Executes local sovereign training on the institution's private dataset.
        
        Args:
            global_weights: Global model state_dict received from orchestrator
            epochs: Number of local training epochs
            lr: Learning rate
            dp_mode: "opacus" (sample-level DP-SGD), "client_dp" (client-level clipped noise), or "none"
            noise_multiplier: Noise scale sigma
            max_grad_norm: Maximum gradient L2 norm for clipping
            target_delta: Privacy failure probability delta
        """
        # Create a fresh local model for this training round
        local_model = SovereignAMLClassifier(input_dim=self.input_dim)
        if global_weights is not None:
            local_model.load_state_dict(copy.deepcopy(global_weights))
        else:
            local_model.load_state_dict(copy.deepcopy(self.model.state_dict()))

        local_model.train()
        criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        optimizer = optim.Adam(local_model.parameters(), lr=lr, weight_decay=1e-4)

        current_eps = 0.0
        dataloader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True)

        if dp_mode == "opacus" and HAS_OPACUS and self.num_samples >= 16:
            # Opacus sample-level DP-SGD
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                privacy_engine = PrivacyEngine()
                model_dp, optimizer_dp, dataloader_dp = privacy_engine.make_private(
                    module=local_model,
                    optimizer=optimizer,
                    data_loader=dataloader,
                    noise_multiplier=noise_multiplier,
                    max_grad_norm=max_grad_norm,
                )

                for _ in range(epochs):
                    for bx, by in dataloader_dp:
                        optimizer_dp.zero_grad()
                        logits, _ = model_dp(bx)
                        loss = criterion(logits, by)
                        loss.backward()
                        optimizer_dp.step()

                try:
                    current_eps = privacy_engine.get_epsilon(target_delta)
                    self.cumulative_epsilon = current_eps
                except Exception:
                    current_eps = 0.0

            # Extract clean state dict without DP wrapper hooks
            raw_module = model_dp._module if hasattr(model_dp, "_module") else model_dp
            local_weights = copy.deepcopy(raw_module.state_dict())
        else:
            # Standard local training
            for _ in range(epochs):
                for bx, by in dataloader:
                    optimizer.zero_grad()
                    logits, _ = local_model(bx)
                    loss = criterion(logits, by)
                    loss.backward()
                    optimizer.step()

            local_weights = copy.deepcopy(local_model.state_dict())

            if dp_mode == "client_dp" and noise_multiplier > 0:
                local_weights, _ = clip_and_add_dp_noise(
                    local_weights,
                    reference_state_dict=global_weights,
                    max_clip_norm=max_grad_norm,
                    noise_multiplier=noise_multiplier
                )

        self.model.load_state_dict(copy.deepcopy(local_weights))
        return local_weights, self.num_samples, current_eps


class FederatedOrchestrator:
    """
    Federated Learning Orchestrator (FedAvg).
    Aggregates model updates securely across sovereign institutions.
    """
    def __init__(self, clients, input_dim=50):
        self.clients = clients
        self.global_model = SovereignAMLClassifier(input_dim=input_dim)

    def aggregate_weights(self, client_updates):
        """
        Performs Federated Averaging (FedAvg) weighted by client sample volume.
        
        Args:
            client_updates: list of tuples (weights_dict, sample_count, [eps])
        """
        total_samples = sum(item[1] for item in client_updates)
        ref = self.global_model.state_dict()
        agg = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in ref.items()}

        for update in client_updates:
            weights = update[0]
            size = update[1]
            factor = size / total_samples
            for k in agg:
                agg[k] += weights[k].float() * factor

        self.global_model.load_state_dict(agg)
        return copy.deepcopy(self.global_model.state_dict())
