"""FeGAN Flower ClientApp with SecAgg+ and client-level DP."""

from pathlib import Path

import numpy as np
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.client.mod import secaggplus_mod
from flwr.common import Context

from elliptic_fegan import EllipticFeGAN


def _arrays(model):
    return [value.detach().cpu().numpy() for value in model.state_dict().values()]


def _load_arrays(model, arrays):
    state = model.state_dict()
    model.load_state_dict({key: torch.as_tensor(value, dtype=state[key].dtype) for key, value in zip(state, arrays)})


class FeGANClient(NumPyClient):
    def __init__(self, silo_file: Path, epochs: int, learning_rate: float, class_weight_power: float,
                 clip_norm: float, noise_multiplier: float):
        with np.load(silo_file) as local:
            self.x = torch.tensor(local["x"], dtype=torch.float32)
            self.y = torch.tensor(local["y"], dtype=torch.long)
            self.edge_index = torch.tensor(local["edge_index"], dtype=torch.long)
        self.model = EllipticFeGAN(input_dim=self.x.shape[1])
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.class_weight_power = class_weight_power
        self.clip_norm = clip_norm
        self.noise_multiplier = noise_multiplier

    def get_parameters(self, config):
        return _arrays(self.model)

    def fit(self, parameters, config):
        _load_arrays(self.model, parameters)
        reference = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        counts = torch.bincount(self.y, minlength=2).float().clamp_min(1)
        weights = (len(self.y) / (2 * counts)).pow(self.class_weight_power)
        weights = weights / weights.mean()
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
        for _ in range(self.epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(self.model(self.x, self.edge_index), self.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

        # Client-level DP is applied before SecAgg+ masks the update.
        with torch.no_grad():
            state = self.model.state_dict()
            deltas = {key: state[key] - reference[key] for key in state}
            delta_norm = torch.sqrt(sum(torch.sum(delta.float() ** 2) for delta in deltas.values()))
            scale = min(1.0, self.clip_norm / max(float(delta_norm), self.clip_norm))
            private_state = {}
            for key, value in state.items():
                delta = deltas[key] * scale
                if self.noise_multiplier > 0:
                    delta = delta + torch.randn_like(delta) * (self.noise_multiplier * self.clip_norm)
                private_state[key] = reference[key] + delta
            self.model.load_state_dict(private_state)
        # SecAgg+ accepts the returned parameters and masks them before upload.
        return _arrays(self.model), 1, {"client_dp": True}


def client_fn(context: Context):
    data_dir = Path(context.run_config["data-dir"])
    partition_id = int(context.node_config["partition-id"])
    silo_file = data_dir / "flower_silos" / f"client_{partition_id + 1:02d}" / "train.npz"
    client = FeGANClient(
        silo_file=silo_file,
        epochs=int(context.run_config["local-epochs"]),
        learning_rate=float(context.run_config["learning-rate"]),
        class_weight_power=float(context.run_config["class-weight-power"]),
        clip_norm=float(context.run_config["clip-norm"]),
        noise_multiplier=float(context.run_config["noise-multiplier"]),
    )
    return client.to_client()


app = ClientApp(client_fn=client_fn, mods=[secaggplus_mod])
