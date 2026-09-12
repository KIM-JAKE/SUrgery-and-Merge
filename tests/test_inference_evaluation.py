import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.training import evaluate


class _Fabric:
    @staticmethod
    def setup_dataloaders(loader):
        return loader


class _Network:
    def __init__(self):
        self.params = torch.tensor([99.0])

    def get_params(self):
        return self.params.clone()

    def set_params(self, params):
        self.params = params.clone()


class _Model:
    device = "cpu"

    def __init__(self):
        self.network = _Network()
        self.task_modulators = {0: {}, 1: {}}
        self.applied = []
        self.training = True

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = mode

    def apply_task_for_inference(self, task_id):
        self.applied.append(task_id)
        self.network.set_params(torch.tensor([float(task_id)]))

    def __call__(self, inputs):
        task_id = int(self.network.get_params().item())
        logits = torch.full((inputs.shape[0], 4), -10.0)
        logits[:, task_id * 2] = 10.0
        return logits

    @staticmethod
    def _get_logits(output):
        return output


class _Dataset:
    N_CLASSES_PER_TASK = 2
    IS_TEXT = False

    def __init__(self):
        self.loaders = [
            [DataLoader(TensorDataset(torch.zeros(1, 1), torch.tensor([0])))],
            [DataLoader(TensorDataset(torch.zeros(1, 1), torch.tensor([2])))],
        ]

    @staticmethod
    def test_transform(inputs):
        return inputs

    def get_cur_dataloaders(self, task_id):
        return None, self.loaders[task_id]


def test_evaluate_applies_each_task_module_and_restores_global_model():
    model = _Model()

    result = evaluate(_Fabric(), task=1, model=model, dataset=_Dataset())

    assert result == [100.0, [100.0, 100.0]]
    assert model.applied == [0, 1]
    torch.testing.assert_close(model.network.get_params(), torch.tensor([99.0]))
    assert model.training is True
