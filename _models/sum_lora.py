import torch
from typing import Dict, List, Tuple

from _models import register_model
from _models._sum_lora_base import SumLoRABase
from _models.sum import calculate_TVS_vectors
from utils.tools import str_to_bool


@register_model("sum_lora")
class SUMLoRA(SumLoRABase):
    """
    LoRA-based SUM variant combining the LoRM parameterization with
    SUM's surgery kernel and inference-ready modules.
    """

    def __init__(
        self,
        fabric,
        network,
        device: str,
        optimizer: str = "AdamW",
        lr: float = 3e-4,
        clip_grad: str_to_bool = False,
        wd_reg: float = 0.1,
        avg_type: str = "none",
        lora_alpha: float = 1.0,
        r: int = 16,
        lora_head: str_to_bool = False,
        cl_merge: str = "individual_mean",
        regmean_all: str_to_bool = True,
        alpha_regmean_head: float = 0.5,
        alpha_regmean_backbone: float = -1.0,
        gram_dtype: str = "32",
        reg_dtype_64: str_to_bool = True,
        lr_B: float = -1.0,
        lr_A: float = -1.0,
        only_square: int = 0,
        train_bias: str = "all",
        train_matrix: str = "alt",
        regmean_rounds: int = 0,
        round_lr_gamma: float = 0.4,
        # --- TVS/EMR options ---
        tvs_type: str = "task-wise",
        z_threshold: float = 4.5,
        tvs_scale_factor: float = 0.4,
        use_pinv: str_to_bool = False,
        intertask_rank_cap: int = 16,
        weights_scaling: float = 1.0,
        owner_k_pct: float = 0.05,
        opt_nonneg: str_to_bool = True,
        emr_granularity: str = "global",
        emr_store_tau_uni_fp16: str_to_bool = False,
        # --- Classifier-head merging ---
        use_head_regmean: str_to_bool = True,
        head_regmean_eps: float = 1e-5,
        head_regmean_dtype: str = "64",
    ) -> None:
        super().__init__(
            fabric,
            network,
            device,
            optimizer,
            lr,
            clip_grad,
            wd_reg,
            avg_type,
            lora_alpha,
            r,
            lora_head,
            cl_merge,
            regmean_all,
            alpha_regmean_head,
            alpha_regmean_backbone,
            gram_dtype,
            reg_dtype_64,
            lr_B,
            lr_A,
            only_square,
            train_bias,
            train_matrix,
            regmean_rounds,
            tvs_type,
            z_threshold,
            tvs_scale_factor,
            use_pinv,
            intertask_rank_cap,
            weights_scaling,
            owner_k_pct,
            opt_nonneg,
            emr_granularity,
            emr_store_tau_uni_fp16,
        )

        def _as_bool(value):
            return str_to_bool(value) if isinstance(value, str) else bool(value)

        self.use_head_regmean = _as_bool(use_head_regmean)
        self.head_regmean_eps = float(head_regmean_eps)

        dtype_key = str(head_regmean_dtype).lower()
        if dtype_key in ("64", "float64", "double"):
            self.head_regmean_dtype = torch.float64
        elif dtype_key in ("16", "float16", "half"):
            self.head_regmean_dtype = torch.float16
        elif dtype_key in ("b16", "bf16", "bfloat16"):
            self.head_regmean_dtype = torch.bfloat16
        else:
            self.head_regmean_dtype = torch.float32
        if self.head_regmean_dtype in (torch.float16, torch.bfloat16):
            self.head_regmean_dtype = torch.float32

        try:
            self._primary_device = torch.device(device)
        except (TypeError, RuntimeError):
            self._primary_device = torch.device("cpu")

        self.base_lr = float(lr)
        self.round_lr_gamma = float(round_lr_gamma)
        self.current_round_lr = float(lr)
        self._broadcast_round_idx = 0

        self._base_lr_back = [float(val) for val in getattr(self, "lr_back", [])]

        self._layer_offsets: Dict[str, Tuple[int, int]] = {}
        self._param_shapes: Dict[str, Tuple[int, ...]] = {}
        self._head_param_keys: List[str] = []
        self._mask_device_cache: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._update_head_merge_cache()

    # ------------------------------------------------------------------
    # Vector / mask helpers
    # ------------------------------------------------------------------
    def _build_vector_structure(self):
        super()._build_vector_structure()
        if getattr(self, "_base_lr_back", None) is None:
            self._base_lr_back = [float(val) for val in getattr(self, "lr_back", [])]
        self._update_head_merge_cache()

    def _update_head_merge_cache(self):
        offsets: Dict[str, Tuple[int, int]] = {}
        shapes: Dict[str, Tuple[int, ...]] = {}
        state = self.network.state_dict()
        for name, key, start, end in self._vector_slices:
            if name != "HEAD":
                continue
            offsets[key] = (start, end)
            tensor = state.get(key)
            shapes[key] = tuple(tensor.shape) if tensor is not None else ()
        self._layer_offsets = offsets
        self._param_shapes = shapes
        self._head_param_keys = sorted(offsets.keys())
        self._mask_device_cache = {}

    def _masks_for_device(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (device.type, device.index if device.type == "cuda" else -1)
        cached = self._mask_device_cache.get(key)
        if cached is not None and cached[0].numel() == self._head_mask.numel():
            return cached
        head = self._head_mask.to(device=device, non_blocking=True)
        back = self._backbone_mask.to(device=device, non_blocking=True)
        self._mask_device_cache[key] = (head, back)
        return head, back

    def _split_head_backbone(self, V: torch.Tensor):
        head_mask, backbone_mask = self._masks_for_device(V.device)
        backbone = V.clone()
        head = V.clone()
        backbone[:, head_mask] = 0
        head[:, backbone_mask] = 0
        return backbone, head

    # ------------------------------------------------------------------
    # Classifier-head RegMean-style merge
    # ------------------------------------------------------------------
    def _merge_head_with_regmean(self, client_head: torch.Tensor, norm_weights: torch.Tensor) -> torch.Tensor:
        if client_head.numel() == 0 or len(self._head_param_keys) == 0:
            return torch.zeros_like(client_head[0])

        target_device = client_head.device
        if target_device.type == "cpu" and self._primary_device.type == "cuda":
            target_device = self._primary_device
            client_head = client_head.to(target_device, non_blocking=True)
        elif target_device.type == "cuda":
            target_device = client_head.device

        dtype = self.head_regmean_dtype
        merged = torch.zeros_like(client_head[0], device=target_device)
        num_clients = client_head.shape[0]
        weights_local = norm_weights.to(device=target_device, dtype=dtype)

        for key in self._head_param_keys:
            start, end = self._layer_offsets[key]
            shape = self._param_shapes.get(key)
            if start == end or not shape:
                continue

            acc_num = None
            acc_den = None
            for idx in range(num_clients):
                weight = float(weights_local[idx].item() if isinstance(weights_local, torch.Tensor) else weights_local[idx])
                if weight <= 0.0:
                    continue
                slice_flat = client_head[idx, start:end]
                if slice_flat.abs().max().item() < 1e-12:
                    continue
                delta = slice_flat.to(device=target_device, dtype=dtype, non_blocking=True).reshape(shape)
                delta_mat = delta.view(1, -1) if delta.ndim <= 1 else delta.reshape(delta.shape[0], -1)
                gram = delta_mat.transpose(0, 1) @ delta_mat
                if acc_num is None:
                    acc_num = torch.zeros_like(delta_mat, dtype=dtype, device=target_device)
                    acc_den = torch.zeros_like(gram, dtype=dtype, device=target_device)
                acc_num.add_(weight * (delta_mat @ gram))
                acc_den.add_(weight * gram)

            if acc_num is None:
                continue

            dim = acc_den.size(0)
            if dim == 0:
                continue
            acc_den = acc_den + self.head_regmean_eps * torch.eye(dim, dtype=dtype, device=target_device)
            try:
                inv = torch.linalg.pinv(acc_den, hermitian=True)
            except RuntimeError:
                inv = torch.linalg.pinv(
                    acc_den + self.head_regmean_eps * torch.eye(dim, dtype=dtype, device=target_device),
                    hermitian=True,
                )
            reg_delta = (acc_num @ inv).reshape(-1)
            merged[start:end] = reg_delta.to(dtype=client_head.dtype, device=target_device)

        return merged.to(device=client_head.device, dtype=client_head.dtype)

    # ------------------------------------------------------------------
    # Task / round lifecycle with LR scheduling
    # ------------------------------------------------------------------
    def begin_task(self, n_classes_per_task: int):
        super().begin_task(n_classes_per_task)
        self.current_round_lr = self.base_lr
        self._broadcast_round_idx = 0
        self.lr = self.base_lr
        if self._base_lr_back:
            self.lr_back = [float(val) for val in self._base_lr_back]

    def begin_round_server(self, info: List[dict] = None):
        super().begin_round_server(info)
        round_idx = max(self.cur_round - 1, 0)
        new_lr = self.base_lr * (self.round_lr_gamma ** round_idx)
        self.current_round_lr = float(new_lr)
        self._broadcast_round_idx = round_idx

    def get_server_info(self):
        info = super().get_server_info()
        info["round_lr"] = self.current_round_lr
        info["round_index"] = self._broadcast_round_idx
        return info

    def begin_round_client(self, dataloader, server_info: dict):
        if server_info is None:
            server_info = {}
        round_lr = server_info.get("round_lr", self.current_round_lr)
        round_idx = server_info.get("round_index", max(self.cur_round - 1, 0))
        self.current_round_lr = float(round_lr)
        self._broadcast_round_idx = int(round_idx)

        if abs(self.base_lr) > 1e-12:
            scale = self.current_round_lr / self.base_lr
        else:
            scale = 1.0

        self.lr = self.current_round_lr
        if self._base_lr_back:
            self.lr_back = [float(val * scale) for val in self._base_lr_back]

        super().begin_round_client(dataloader, server_info)

        if getattr(self, "optimizer", None) is not None:
            for group in self.optimizer.param_groups:
                base_lr = group.get("_base_lr", group["lr"])
                if "_base_lr" not in group:
                    group["_base_lr"] = float(base_lr)
                group["lr"] = float(group["_base_lr"]) * scale
            self.optimizer.defaults["lr"] = self.current_round_lr

    # ------------------------------------------------------------------
    # Round aggregation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def end_round_server(self, client_info: List[dict]):
        if not client_info:
            return

        client_vectors = torch.stack([c["task_vector"] for c in client_info]).to(self.device)
        client_backbone, client_head = self._split_head_backbone(client_vectors)

        resolved_backbone = calculate_TVS_vectors(
            client_backbone,
            z_threshold=self.z_threshold,
            use_pinv=self.use_pinv,
        )

        head_mask = self._head_mask.to(resolved_backbone.device, dtype=torch.bool)
        backbone_mask = (~head_mask)
        b_mask = self._B_mask.to(resolved_backbone.device, dtype=torch.bool)
        a_mask = self._A_mask.to(resolved_backbone.device, dtype=torch.bool)

        if self.cur_train_matrix == "B":
            target_mask = b_mask
        elif self.cur_train_matrix == "A":
            target_mask = a_mask
        else:
            target_mask = backbone_mask

        resolved_component = resolved_backbone.clone()
        if target_mask.any():
            resolved_component[:, ~target_mask] = 0

        sample_counts = [c["num_train_samples"] for c in client_info]
        if self.avg_type == "weighted":
            total_samples = sum(sample_counts) + 1e-12
            norm_weights = [sc / total_samples for sc in sample_counts]
        else:
            raw = [1 if sc > 0 else 0 for sc in sample_counts]
            denom = sum(raw)
            if denom == 0:
                norm_weights = [1.0 / max(len(sample_counts), 1)] * len(sample_counts)
            else:
                norm_weights = [w / denom for w in raw]

        norm_weights_tensor = torch.tensor(
            norm_weights,
            device=resolved_component.device,
            dtype=resolved_component.dtype,
        )

        backbone_delta = (resolved_component * norm_weights_tensor[:, None]).sum(0)
        backbone_delta = self.tvs_scale_factor * backbone_delta
        self._apply_backbone_delta(backbone_delta.cpu())

        if self.use_head_regmean:
            head_delta = self._merge_head_with_regmean(
                client_head,
                norm_weights_tensor.to(self.head_regmean_dtype),
            )
        else:
            head_delta = (client_head * norm_weights_tensor[:, None]).sum(0)

        self._apply_head_delta(head_delta.cpu())
        self.set_optimization()
