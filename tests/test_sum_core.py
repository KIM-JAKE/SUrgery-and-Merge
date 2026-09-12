import pytest
import torch
from torch import nn

from _models.sum import SUM, calculate_TVS_vectors
from _networks._utils import BaseNetwork


class _Fabric:
    @staticmethod
    def setup(network, optimizer):
        return network, optimizer


class _TinyNetwork(BaseNetwork):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(2, 2, bias=False)
        self.classifier = nn.Linear(2, 2, bias=False)

    def forward(self, inputs):
        return self.classifier(self.backbone(inputs))


def test_spatial_surgery_preserves_fedtvs3_sequential_projection():
    vectors = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])

    actual = calculate_TVS_vectors(
        vectors,
        use_pinv=False,
        projection_mode="both",
        log_projection_stats=False,
        enable_trimming=False,
    )

    expected = torch.tensor([[0.5, 1.0, -0.5], [0.5, -0.5, 1.0]])
    torch.testing.assert_close(actual, expected)


def test_elect_unified_uses_majority_sign_and_largest_aligned_magnitude():
    model = object.__new__(SUM)
    model.unified_task_vector = None
    task_vectors = [
        torch.tensor([1.0, -2.0, 0.5]),
        torch.tensor([3.0, -1.0, -4.0]),
        torch.tensor([-2.0, 5.0, 2.0]),
    ]

    actual = model._elect_unified(task_vectors)

    torch.testing.assert_close(actual, torch.tensor([3.0, -2.0, 2.0]))


def test_global_task_activation_matches_fedtvs3_mask_and_scale():
    model = object.__new__(SUM)
    task_vector = torch.tensor([2.0, -1.0, 3.0, -4.0])
    unified = torch.tensor([1.0, 2.0, -5.0, -2.0])

    mask, scale = model._build_mask_lambda_global(task_vector, unified)

    assert mask.tolist() == [True, False, False, True]
    assert scale == pytest.approx(10.0 / 3.0)


def test_mask_pack_roundtrip():
    mask = torch.tensor([True, False, True, True, False, False, True, False, True])

    packed = SUM._pack_mask(mask)
    unpacked = SUM._unpack_mask(packed, mask.numel())

    assert torch.equal(unpacked, mask)


def test_sum_server_lifecycle_builds_applies_and_reloads_inference_module(tmp_path):
    model = SUM(
        _Fabric(),
        _TinyNetwork(),
        device="cpu",
        use_head_regmean=False,
        log_tvs_projection_stats=False,
    )
    model.begin_task(2)
    model.begin_round_server()
    initial = model.network.get_params().clone()

    model.end_round_server(
        [
            {"task_vector": torch.full_like(initial, 0.1), "num_train_samples": 1},
            {"task_vector": torch.full_like(initial, -0.05), "num_train_samples": 1},
        ]
    )
    trained = model.network.get_params().clone()
    model.end_task_server()

    assert 0 in model.task_modulators
    model.apply_task_for_inference(0)
    inferred = model.network.get_params().clone()
    assert inferred.shape == trained.shape

    model.save_inference_modules(str(tmp_path))
    reloaded = SUM(
        _Fabric(),
        _TinyNetwork(),
        device="cpu",
        use_head_regmean=False,
        log_tvs_projection_stats=False,
    )
    reloaded.load_inference_modules(tmp_path / "sum_inference_modules.pt")
    reloaded.apply_task_for_inference(0)

    torch.testing.assert_close(reloaded.network.get_params(), inferred)
