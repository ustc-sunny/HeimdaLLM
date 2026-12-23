"""Exercise the actual client ZO, cloud BP and evaluation calls with padded inputs."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset
import forward_training.tc_transformer_trainer_distribute as trainer_module
from forward_training.utils import fwdgrad_utils

overlay = Path(__file__).resolve().parents[1] / "overlay"
for module in (trainer_module, fwdgrad_utils):
    assert Path(module.__file__).resolve().is_relative_to(overlay)
torch.set_num_threads(1)
torch.manual_seed(57)
observed = []


class CheckMask(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(1, 2)

    def forward(self, input_ids, attention_mask=None):
        assert torch.equal(attention_mask, input_ids.ne(0).long())
        observed.append(True)
        pooled = (input_ids * attention_mask).sum(1) / attention_mask.sum(1)
        return (self.head(pooled.float().unsqueeze(1)),)


ids = torch.tensor([[3, 4, 0, 0], [7, 1, 5, 0]])
mask = ids.ne(0).long()
data = TensorDataset(torch.arange(2), ids, mask, torch.zeros_like(ids), torch.tensor([0, 1]))
loader = DataLoader(data, batch_size=2)
loader.examples = []
args = SimpleNamespace(model_type="bert", num_labels=2, freeze_layers="", perturbation_sampling=False,
                       var_control=False, epochs=1, fl_algorithm="FedFwd", gradient_accumulation_steps=1,
                       is_debug_mode=0, beta=1.0, alpha=1.0, fd_step=0.01, zo_estimator="legacy",
                       evaluate_during_training=False, eval_batch_size=2, pool_size=1)
tr = trainer_module.ForwardTextClassificationTrainer(args, torch.device("cpu"), CheckMask(), loader, loader)
counts = {}
observed.clear()
tr.train_model(args=args)
counts["client_forward_queries"] = len(observed)
assert any(torch.count_nonzero(v) for v in tr.grad)
observed.clear()
tr.train_model_bp()
counts["cloud_bp_forwards"] = len(observed)
assert any(torch.count_nonzero(v) for v in tr.grad_bp)
observed.clear()
result, _, _ = tr.eval_model()
counts["evaluation_forwards"] = len(observed)
assert counts == {"client_forward_queries": 2, "cloud_bp_forwards": 1, "evaluation_forwards": 1}
assert 0 <= result["acc"] <= 1
print(json.dumps(counts))

