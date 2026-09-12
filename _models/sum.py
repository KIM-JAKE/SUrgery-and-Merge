
import gc
from typing import List, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader
import numpy as np
import os

from _models import register_model
from _models._utils import BaseModel
from utils.tools import str_to_bool

# =====================================================================================
# TVS-based Task Vector Calculation Functions (Memory-Optimized)
# =====================================================================================

@torch.no_grad()
def calculate_TVS_vectors(
    Tensor: torch.Tensor,
    z_threshold: float = 3.0,
    chunk_size: int = 500_000,
    use_pinv: bool = True,
    log=None,
    projection_mode: str = "negative",
    log_projection_stats: bool = True,
    enable_trimming: bool = True,
) -> torch.Tensor:
    """
    Memory-optimized TVS (task-wise).
    Notes:
      - Copies the tensor to CPU float32 once (working buffer).
      - Keeps a denoised reference clone (2x memory total).
      - Outliers removed via threshold mask (no z-score tensor allocation).
      - Scalar rescaling (gamma) replaces 1xN pinverse.
    """
    log_fn = log if callable(log) else print
    mode = str(projection_mode).lower()
    if mode not in {"both", "positive", "negative"}:
        log_fn(f"[TVS-task] Invalid projection_mode='{projection_mode}', defaulting to 'both'.")
        mode = "both"
    log_projection_stats = bool(log_projection_stats)

    target_device = Tensor.device
    compute_dtype = torch.float32 if Tensor.dtype != torch.float32 else Tensor.dtype

    # Working buffer ("working") and a denoised snapshot ("reference")
    working = Tensor.to(device=target_device, dtype=compute_dtype, copy=True)
    reference = working.clone()
    num_tasks = working.shape[0]
    eps = 1e-12

    # --- Denoising (threshold mask) ---
    if enable_trimming:
        for i in range(num_tasks):
            vec = reference[i]
            mean = torch.mean(vec)
            var = torch.var(vec, unbiased=False)
            if var > 1e-20:
                std = torch.sqrt(var)
                thr = z_threshold * std
                mask = (vec - mean).abs() > thr
                vec[mask] = 0.0

    # --- Gram-Schmidt style projection across tasks ---
    proj_pos = proj_neg = proj_zero = proj_applied = 0
    for i in range(num_tasks):
        TA_i = working[i]
        for j in range(num_tasks):
            if i == j:
                continue
            TA_j = reference[j]
            denom = torch.dot(TA_j, TA_j)
            if denom > eps:
                proj_scale = torch.dot(TA_i, TA_j) / denom
                if proj_scale > 0:
                    proj_pos += 1
                elif proj_scale < 0:
                    proj_neg += 1
                else:
                    proj_zero += 1

                should_project = False
                if mode == "both":
                    should_project = proj_scale != 0
                elif mode == "positive":
                    should_project = proj_scale > 0
                elif mode == "negative":
                    should_project = proj_scale < 0

                if should_project:
                    TA_i.sub_(proj_scale * TA_j)
                    proj_applied += 1

    # --- Rescaling (gamma), equivalent to 1xN pinverse ---
    if use_pinv:
        for i in range(num_tasks):
            TA_i = working[i]
            TA_i_ori = reference[i]
            for s in range(0, TA_i.numel(), chunk_size):
                e = min(s + chunk_size, TA_i.numel())
                chunk = TA_i[s:e]
                chunk_ori = TA_i_ori[s:e]
                denom = torch.dot(chunk, chunk)
                if denom > eps:
                    gamma = torch.dot(chunk_ori, chunk) / denom
                    chunk.mul_(gamma)

    del reference
    gc.collect()
    if log_projection_stats:
        log_fn(
            f"[TVS-task] projection stats | mode={mode} | pos={proj_pos} neg={proj_neg} "
            f"zero={proj_zero} applied={proj_applied}"
        )
    return working.to(device=Tensor.device, dtype=Tensor.dtype, copy=True)

@torch.no_grad()
def calculate_TVS_vectors_layerwise(
    Tensor: torch.Tensor,
    reference_state_dict: dict,
    z_threshold: float = 4.5,
    chunk_size: int = 500_000,
    use_pinv: bool = True,
    log=None,
    projection_mode: str = "both",
    log_projection_stats: bool = False,
) -> torch.Tensor:
    """
    Memory-optimized TVS (layer-wise).
    Notes:
      - One working copy and one denoised reference kept (2x memory).
      - Avoids explicit z-score tensors and SVD-based pinverse.
      - Processes layer-wise with optional rescaling.
    """
    log_fn = log if callable(log) else print
    mode = str(projection_mode).lower()
    if mode not in {"both", "positive", "negative"}:
        log_fn(f"[TVS-layer] Invalid projection_mode='{projection_mode}', defaulting to 'both'.")
        mode = "both"
    log_projection_stats = bool(log_projection_stats)

    target_device = Tensor.device
    compute_dtype = torch.float32 if Tensor.dtype != torch.float32 else Tensor.dtype

    working = Tensor.to(device=target_device, dtype=compute_dtype, copy=True)
    num_tasks = working.shape[0]
    eps = 1e-12

    # Build layer offsets in the flattened parameter vector
    layer_offsets = {}
    start = 0
    for key, value in reference_state_dict.items():
        n = value.numel()
        layer_offsets[key] = (start, start + n)
        start += n

    # Clone working buffer and denoise per layer
    reference = working.clone()
    for i in range(num_tasks):
        for _, (s, e) in layer_offsets.items():
            sl = reference[i, s:e]
            mean = torch.mean(sl)
            var = torch.var(sl, unbiased=False)
            if var > 1e-20:
                std = torch.sqrt(var)
                thr = z_threshold * std
                mask = (sl - mean).abs() > thr
                sl[mask] = 0.0

    # Layer-wise Gram-Schmidt projection
    proj_pos = proj_neg = proj_zero = proj_applied = 0
    for i in range(num_tasks):
        for _, (s, e) in layer_offsets.items():
            TA_i = working[i, s:e]
            for j in range(num_tasks):
                if i == j:
                    continue
                TA_j = reference[j, s:e]
                denom = torch.dot(TA_j, TA_j)
                if denom > eps:
                    proj_scale = torch.dot(TA_i, TA_j) / denom
                    if proj_scale > 0:
                        proj_pos += 1
                    elif proj_scale < 0:
                        proj_neg += 1
                    else:
                        proj_zero += 1

                    should_project = False
                    if mode == "both":
                        should_project = proj_scale != 0
                    elif mode == "positive":
                        should_project = proj_scale > 0
                    elif mode == "negative":
                        should_project = proj_scale < 0

                    if should_project:
                        TA_i.sub_(proj_scale * TA_j)
                        proj_applied += 1

            # Optional rescaling (gamma)
            if use_pinv:
                TA_i_ori = reference[i, s:e]
                for k in range(0, TA_i.numel(), chunk_size):
                    ke = min(k + chunk_size, TA_i.numel())
                    ch = TA_i[k:ke]
                    ch_ori = TA_i_ori[k:ke]
                    denom = torch.dot(ch, ch)
                    if denom > eps:
                        gamma = torch.dot(ch_ori, ch) / denom
                        ch.mul_(gamma)

    del reference
    gc.collect()
    if log_projection_stats:
        log_fn(
            f"[TVS-layer] projection stats | mode={mode} | pos={proj_pos} neg={proj_neg} "
            f"zero={proj_zero} applied={proj_applied}"
        )
    return working.to(device=Tensor.device, dtype=Tensor.dtype, copy=True)

@register_model("sum")
class SUM(BaseModel):
    """
    Surgery & Merge for federated class-incremental learning.

    Spatial SUM refines client backbone updates within every communication
    round. Temporal SUM builds an online task-vector basis, followed by sparse
    task-specific inference modules based on a shared elected direction.
    """

    HEAD_PREFIXES = ("head", "classifier")

    def __init__(
        self,
        fabric,
        network: nn.Module,
        device: str,
        optimizer: str = "AdamW",
        lr: float = 1e-5,
        wd_reg: float = 0,
        tvs_type: str = "task-wise",          # "task-wise" | "layer-wise"
        avg_type: str = "None",               # "weighted" | "None"
        z_threshold: float = 4.5,
        tvs_scale_factor: float = 0.4,
        use_pinv: str_to_bool = False,
        tvs_enable_trimming: str_to_bool = True,
        tvs_projection_mode: str = "both",    # "both" | "positive" | "negative"
        log_tvs_projection_stats: str_to_bool = True,
        enable_tvs: str_to_bool = True,
        intertask_rank_cap: float = 16,
        weights_scaling: float = 1.0,
        owner_k_pct: float = 0.05,
        round_lr_gamma: float = 0.4,
        # ----- EMR options -----
        emr_granularity: str = "global",      # "global" | "per-layer"
        emr_store_tau_uni_fp16: str_to_bool = True,
        # ----- Head merging (RegMean-style) -----
        use_head_regmean: str_to_bool = True,
        head_regmean_eps: float = 1e-5,
        head_regmean_dtype: str = "64",
        # ----- Inter-task / inference toggles -----
        enable_gs_basis: str_to_bool = True,
        enable_emr: str_to_bool = True,
    ) -> None:
        super().__init__(fabric, network, device, optimizer, lr, wd_reg)
        try:
            self._primary_device = torch.device(device)
        except (TypeError, RuntimeError):
            self._primary_device = torch.device("cpu")
        self.tvs_type = tvs_type
        self.avg_type = avg_type
        self.z_threshold = z_threshold
        self.tvs_scale_factor = tvs_scale_factor
        self.tvs_enable_trimming = bool(tvs_enable_trimming)
        self.use_pinv = use_pinv
        mode = str(tvs_projection_mode).lower()
        if mode not in {"both", "positive", "negative"}:
            print(f"[SUM] Invalid tvs_projection_mode='{tvs_projection_mode}', defaulting to 'both'.")
            mode = "both"
        self.tvs_projection_mode = mode
        self.log_tvs_projection_stats = bool(log_tvs_projection_stats)
        self.enable_tvs = bool(enable_tvs)
        self.enable_gs_basis = bool(enable_gs_basis)
        self.enable_emr = bool(enable_emr)
        self.intertask_rank_cap = intertask_rank_cap
        self.weights_scaling = weights_scaling

        self.use_head_regmean = use_head_regmean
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
            # pinv is unstable / unsupported in low precision; fall back to float32
            self.head_regmean_dtype = torch.float32

        self.base_lr = lr
        self.round_lr_gamma = round_lr_gamma
        self.cur_round = 0
        self.current_round_lr = lr
        self._broadcast_round_idx = 0

        self.pretrained_params = self.network.get_params().clone().cpu()
        self.last_task_params = self.network.get_params().clone().cpu()

        self.global_task_vectors: List[torch.Tensor] = []
        self.resolved_global_task_vectors = None

        self._param_shapes = {}
        self._head_param_keys: List[str] = []
        self._update_structure_caches()

        # Online inter-task orthogonal basis
        self._gs_basis: List[torch.Tensor] = []
        self._gs_weights: List[float] = []

        self.owner_k_pct = owner_k_pct

        # ---------- EMR (inference-time preservation) ----------
        self.emr_granularity = emr_granularity
        self.emr_store_tau_uni_fp16 = emr_store_tau_uni_fp16

        # tau_uni: unified vector after ELECT. cpu float32 (or fp16 for storage)
        self.unified_task_vector: Optional[torch.Tensor] = None  # flat shape (D,)

        # modulators: task_id -> {"mask_bits": bytes or List[bytes per layer],
        #                         "lambda": float or List[float per layer],
        #                         "granularity": "global"|"per-layer"}
        self.task_modulators = {}

        # cache for unpacked masks to reduce CPU time during repeated inference
        self._mask_cache = {}  # (task_id, "global") or (task_id, layer_idx) -> torch.BoolTensor

        merge_device_env = os.environ.get("SUM_SERVER_MERGE_DEVICE")
        try:
            self.server_merge_device = torch.device(merge_device_env) if merge_device_env else torch.device("cpu")
        except (TypeError, ValueError, RuntimeError):
            print(f"[SUM] Invalid SUM_SERVER_MERGE_DEVICE='{merge_device_env}', defaulting to CPU.")
            self.server_merge_device = torch.device("cpu")

    # ---------------------------
    # Helpers (structure/masks)
    # ---------------------------

    def _set_optimizer_lr(self, lr_value: float) -> None:
        lr_value = float(lr_value)
        for group in self.optimizer.param_groups:
            group["lr"] = lr_value
        self.optimizer.defaults["lr"] = lr_value

    def _build_layer_offsets(self):
        offsets = {}
        shapes = {}
        start = 0
        for key, param in self.network.named_parameters():
            n = param.numel()
            offsets[key] = (start, start + n)
            shapes[key] = tuple(param.shape)
            start += n
        self._param_shapes = shapes
        return offsets

    def _update_structure_caches(self) -> None:
        self._layer_offsets = self._build_layer_offsets()
        self._head_mask = self._build_head_mask(self._layer_offsets)
        self._backbone_mask = ~self._head_mask
        self._head_param_keys = [key for key in self._layer_offsets if self._is_head_key(key)]
        self._mask_device_cache = {}

    def _is_head_key(self, key: str) -> bool:
        return any(key.startswith(p) or (p in key) for p in self.HEAD_PREFIXES)

    def _build_head_mask(self, offsets: dict) -> torch.Tensor:
        total = 0
        for _, (s, e) in offsets.items():
            total = max(total, e)
        mask = torch.zeros(total, dtype=torch.bool)
        for key, (s, e) in offsets.items():
            if self._is_head_key(key):
                mask[s:e] = True
        return mask

    def _split_head_backbone(self, V: torch.Tensor):
        """
        V: (K x D) or (D,)
        return: V_backbone, V_head  (same shape as V but masked; non-part zeros)
        """
        single = (V.dim() == 1)
        if single:
            V = V.unsqueeze(0)
        D = V.shape[1]
        if self._head_mask.numel() != D:
            self._update_structure_caches()

        head_mask, backbone_mask = self._masks_for_device(V.device)
        V_backbone = V.clone()
        V_head = V.clone()
        V_backbone[:, head_mask] = 0
        V_head[:, backbone_mask] = 0
        if single:
            return V_backbone.squeeze(0), V_head.squeeze(0)
        return V_backbone, V_head

    def _masks_for_device(self, device: torch.device):
        if not hasattr(self, "_mask_device_cache"):
            self._mask_device_cache = {}
        key = (device.type, device.index)
        cached = self._mask_device_cache.get(key)
        if cached is None or cached[0].numel() != self._head_mask.numel():
            head = self._head_mask.to(device=device, non_blocking=True)
            back = self._backbone_mask.to(device=device, non_blocking=True)
            self._mask_device_cache[key] = (head, back)
            cached = (head, back)
        return cached

    def _merge_head_with_regmean(self, client_head: torch.Tensor, norm_weights: torch.Tensor) -> torch.Tensor:
        if client_head.numel() == 0 or len(self._head_param_keys) == 0:
            return torch.zeros_like(client_head[0])

        target_device = client_head.device
        if (
            target_device.type == "cpu"
            and self._primary_device.type == "cuda"
            and getattr(self, "server_merge_device", torch.device("cpu")).type == "cuda"
        ):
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
            if start == end or shape is None:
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
                if delta.ndim <= 1:
                    delta_mat = delta.view(1, -1)
                else:
                    delta_mat = delta.reshape(delta.shape[0], -1)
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
                inv = torch.linalg.pinv(acc_den + self.head_regmean_eps * torch.eye(dim, dtype=dtype, device=target_device), hermitian=True)
            reg_delta = (acc_num @ inv).reshape(-1)
            merged[start:end] = reg_delta.to(dtype=client_head.dtype, device=target_device)

        return merged.to(device=client_head.device, dtype=client_head.dtype)

    # ---------------------------
    # Client-Side Logic
    # ---------------------------

    def begin_task(self, n_classes_per_task: int):
        super().begin_task(n_classes_per_task)
        self.cur_round = 0
        self._broadcast_round_idx = 0
        self.current_round_lr = self.base_lr
        self._set_optimizer_lr(self.current_round_lr)

    def observe(self, inputs: torch.Tensor, labels: torch.Tensor, update: bool = True) -> float:
        self.optimizer.zero_grad()
        with self.fabric.autocast():
            inputs = self.augment(inputs)
            logits = self._get_logits(self.network(inputs))
            outputs = logits[:, self.cur_offset: self.cur_offset + self.cpt]
            loss = self.loss(outputs, labels - self.cur_offset)
        if update:
            self.fabric.backward(loss)
            self.optimizer.step()
        return loss.item()

    def begin_round_client(self, dataloader: DataLoader, server_info: dict):
        self.network.set_params(server_info["params"])
        self.initial_params = server_info["params"].detach().clone().to(self.device)
        new_lr = server_info.get("round_lr", self.current_round_lr)
        self.current_round_lr = float(new_lr)
        self._set_optimizer_lr(self.current_round_lr)
        if "round_index" in server_info:
            self.cur_round = int(server_info["round_index"])

    def get_client_info(self, dataloader: DataLoader):
        current_params = self.network.get_params()
        initial_params = self.initial_params
        if initial_params.device != current_params.device:
            initial_params = initial_params.to(current_params.device)
        task_vector = (current_params - initial_params).detach()
        if task_vector is None:
            print("Warning: task_vector is None!")
        return {
            "task_vector": task_vector,
            "num_train_samples": len(getattr(dataloader.dataset, "data", dataloader.dataset)),
        }

    def end_task_client(self, dataloader: DataLoader, server_info: dict):
        current_params = self.network.get_params()
        initial_params = self.initial_params
        if initial_params.device != current_params.device:
            initial_params = initial_params.to(current_params.device)
        task_vector = (current_params - initial_params).detach()
        if task_vector is None:
            print("Warning: task_vector is None in end_task_client!")
        return {
            "task_vector": task_vector,
            "num_train_samples": len(getattr(dataloader.dataset, "data", dataloader.dataset)),
        }

    # ---------------------------
    # Server-Side Logic (LOCAL / spatial)
    # ---------------------------

    @torch.no_grad()
    def begin_round_server(self, info: List[dict] = None):
        round_idx = self.cur_round
        new_lr = self.base_lr * (self.round_lr_gamma ** round_idx)
        self.current_round_lr = float(new_lr)
        self._set_optimizer_lr(self.current_round_lr)
        self._broadcast_round_idx = round_idx
        self.cur_round += 1

    @torch.no_grad()
    def end_round_server(self, client_info: List[dict]):
        if not client_info:
            return

        merge_device = getattr(self, "server_merge_device", torch.device("cpu"))
        client_vectors_list = []
        for info in client_info:
            task_vector = info["task_vector"].detach()
            if task_vector.device != merge_device:
                task_vector = task_vector.to(device=merge_device)
            info["task_vector"] = task_vector
            client_vectors_list.append(task_vector)

        client_vectors = torch.stack(client_vectors_list, dim=0)  # (K x D)
        del client_vectors_list

        client_backbone, client_head = self._split_head_backbone(client_vectors)

        # TVS on backbone only (optional)
        if self.enable_tvs:
            if self.tvs_type == "layer-wise":
                resolved_backbone = calculate_TVS_vectors_layerwise(
                    client_backbone, self.network.state_dict(),
                    z_threshold=self.z_threshold, use_pinv=self.use_pinv,
                    projection_mode=self.tvs_projection_mode,
                    log_projection_stats=self.log_tvs_projection_stats,
                )
            else:
                resolved_backbone = calculate_TVS_vectors(
                    client_backbone,
                    z_threshold=self.z_threshold, use_pinv=self.use_pinv,
                    projection_mode=self.tvs_projection_mode,
                    log_projection_stats=self.log_tvs_projection_stats,
                    enable_trimming=self.tvs_enable_trimming,
                )
        else:
            resolved_backbone = client_backbone.clone()

        sample_counts = [c["num_train_samples"] for c in client_info]
        if self.avg_type == "weighted":
            total_samples = sum(sample_counts) + 1e-12
            norm_weights = [sc / total_samples for sc in sample_counts]
        else:
            raw = [1 if sc > 0 else 0 for sc in sample_counts]
            denom = sum(raw)
            if denom == 0:
                norm_weights = [1.0 / len(sample_counts)] * len(sample_counts)
            else:
                norm_weights = [w / denom for w in raw]

        norm_weights_tensor = torch.tensor(
            norm_weights,
            device=resolved_backbone.device,
            dtype=resolved_backbone.dtype,
        )

        if self.avg_type == "weighted":
            backbone_delta = (resolved_backbone * norm_weights_tensor[:, None]).sum(0)
        else:
            backbone_delta = resolved_backbone.sum(0)

        if self.use_head_regmean:
            print("START HEAD REGMEAN!")
            head_delta = self._merge_head_with_regmean(client_head, norm_weights_tensor.to(self.head_regmean_dtype))
        else:
            if self.avg_type == "weighted":
                head_delta = (client_head * norm_weights_tensor[:, None]).sum(0)
            else:
                head_delta = client_head.sum(0)

        backbone_delta = self.tvs_scale_factor * backbone_delta
        merged_delta = backbone_delta + head_delta

        current_global_params = self.network.get_params()
        if merged_delta.device != current_global_params.device:
            merged_delta = merged_delta.to(device=current_global_params.device)
        updated_params = current_global_params + merged_delta
        self.network.set_params(updated_params)

        # Memory cleanup
        del client_vectors, client_backbone, client_head
        del resolved_backbone, merged_delta, updated_params
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------------------
    # Inter-task ONLINE GS basis (rollback merging path)
    # ---------------------------

    @torch.no_grad()
    def _orth_project_and_append(self, v: torch.Tensor, eps: float = 1e-12):
        if v.dtype != torch.float32 or v.device.type != "cpu":
            v = v.to("cpu", dtype=torch.float32, copy=True)
        for b in self._gs_basis:
            denom = torch.dot(b, b)
            if denom > eps:
                v.sub_(torch.dot(v, b) / denom * b)
        n2 = torch.dot(v, v)
        if n2 > eps:
            if len(self._gs_basis) >= self.intertask_rank_cap:
                self._gs_basis.pop(0)
                if self._gs_weights:
                    self._gs_weights.pop(0)
            self._gs_basis.append(v.clone())
            self._gs_weights.append(1.0)

    @torch.no_grad()
    def _sign_conflict_ratio_on_basis(self, V: torch.Tensor) -> float:
        if V.dim() != 2:
            return 0.0
        S = torch.sign(V)                    # {-1,0,1}
        nz = (S != 0).to(torch.int32).sum(0) # (D,)
        S_pos = (S > 0).to(torch.int8)
        S_neg = (S < 0).to(torch.int8)
        mixed = (S_pos.sum(0) > 0) & (S_neg.sum(0) > 0)
        conflict_cols = mixed & (nz >= 2)
        return conflict_cols.float().mean().item()

    @torch.no_grad()
    def _apply_topk_owner_per_row(self, V: torch.Tensor, k_pct: float) -> torch.Tensor:
        if k_pct <= 0 or k_pct >= 1 or V.numel() == 0:
            return V
        m, D = V.shape
        k = max(1, int(D * k_pct))
        V_masked = V.clone()
        with torch.no_grad():
            idx = torch.topk(V.abs(), k=k, dim=1, largest=True, sorted=False).indices  # (m, k)
            keep = torch.zeros_like(V_masked, dtype=torch.bool)
            row_ids = torch.arange(m, device=V.device).unsqueeze(1).expand(-1, k)
            keep[row_ids, idx] = True
            V_masked[~keep] = 0
        return V_masked

    # ---------------------------
    # EMR: ELECT (tau_uni), MASK, RESCALE
    # ---------------------------

    @torch.no_grad()
    def _elect_unified(self, tau_list: List[torch.Tensor]) -> torch.Tensor:
        """
        ELECT: select unified vector tau_uni by sign vote + max magnitude among same sign.
        tau_list: list of (D,) cpu float32 tensors.
        """
        T = len(tau_list)
        assert T > 0
        D = tau_list[0].numel()
        stack = torch.stack(tau_list)  # (T, D)
        sign_sum = torch.sign(stack).sum(0)               # (-T..T)
        gamma = torch.sign(sign_sum)                      # (-1,0,1)

        # If tie (0), keep previous sign if exists
        if self.unified_task_vector is not None:
            prev = torch.sign(self._get_tau_uni_fp32()).to(device=gamma.device, dtype=gamma.dtype)
            gamma[gamma == 0] = prev[gamma == 0]

        abs_stack = stack.abs()
        same_sign = (torch.sign(stack) == gamma.unsqueeze(0))
        abs_stack[~same_sign] = -1.0                      # mask out
        idx = abs_stack.argmax(dim=0)                     # (D,)
        eps_uni = stack[idx, torch.arange(D)].abs()
        tau_uni = gamma * eps_uni
        return tau_uni

    @staticmethod
    def _pack_mask(mask_bool: torch.BoolTensor) -> bytes:
        arr = mask_bool.to(torch.uint8).cpu().numpy()
        packed = np.packbits(arr, bitorder='little')
        return packed.tobytes()

    @staticmethod
    def _unpack_mask(mask_bytes: bytes, D: int) -> torch.BoolTensor:
        packed = np.frombuffer(mask_bytes, dtype=np.uint8)
        bits = np.unpackbits(packed, bitorder='little')[:D]
        return torch.from_numpy(bits.astype(np.bool_))

    @torch.no_grad()
    def _build_mask_lambda_global(self, tau_i: torch.Tensor, tau_uni: torch.Tensor):
        prod = tau_i * tau_uni
        mask = (prod > 0)                     # BoolTensor (D,)
        num = tau_i.abs().sum()
        den = (mask * tau_uni.abs()).sum().clamp_min(1e-12)
        lam = float(num / den)
        return mask, lam

    @torch.no_grad()
    def _build_mask_lambda_per_layer(self, tau_i: torch.Tensor, tau_uni: torch.Tensor):
        masks, lams = [], []
        for _, (s, e) in self._layer_offsets.items():
            a = tau_i[s:e]; b = tau_uni[s:e]
            mask = (a * b > 0)                # BoolTensor (e-s,)
            num = a.abs().sum()
            den = (mask * b.abs()).sum().clamp_min(1e-12)
            lams.append(float(num / den))
            masks.append(mask)
        return masks, lams

    # ---------------------------
    # Server end of task: build basis and EMR modulators
    # ---------------------------

    @torch.no_grad()
    def end_task_server(self, client_info: List[dict] = None):
        """
        Temporal merging (rollback) + EMR (ELECT/MASK/RESCALE).
        """
        current_params = self.network.get_params().cpu()
        incremental_task_vector = current_params - self.pretrained_params

        self.global_task_vectors.append(incremental_task_vector)
        print(f"Task {len(self.global_task_vectors)} finished. Stored PURE INCREMENTAL task vector.")
        print("Applying ONLINE TVS for inter-task merging...")

        basis_source: List[torch.Tensor]
        if self.enable_gs_basis:
            self._orth_project_and_append(incremental_task_vector)
            basis_source = [b.clone() for b in self._gs_basis]
        else:
            basis_source = [vec.to("cpu", dtype=torch.float32, copy=True) for vec in self.global_task_vectors]

        if len(basis_source) == 0:
            basis_source = [incremental_task_vector.to("cpu", dtype=torch.float32, copy=True)]

        basis_mat = torch.stack(basis_source).to(torch.float32)
        basis_topk = self._apply_topk_owner_per_row(basis_mat, getattr(self, "owner_k_pct", 0.2))
        cr_after = self._sign_conflict_ratio_on_basis(basis_topk)

        if not self.enable_emr:
            self.task_modulators.clear()
            self.unified_task_vector = None
            return

        tau_list = [row.clone() for row in basis_topk]
        tau_uni = self._elect_unified(tau_list)
        self.unified_task_vector = tau_uni.half() if self.emr_store_tau_uni_fp16 else tau_uni.clone()

        tid = len(self.global_task_vectors) - 1
        tau_i = self.global_task_vectors[tid].to('cpu', dtype=torch.float32)

        if self.emr_granularity == "per-layer":
            masks, lams = self._build_mask_lambda_per_layer(tau_i, tau_uni)  # masks: List[BoolTensor]
            masks = [m.to(torch.bool).cpu() for m in masks]
            mask_bits = [self._pack_mask(m) for m in masks]
            self.task_modulators[tid] = {
                "mask": masks,
                "lambda": lams,
                "granularity": "per-layer",
                "mask_bits": mask_bits,
            }
        else:
            mask, lam = self._build_mask_lambda_global(tau_i, tau_uni)       # mask: BoolTensor
            mask = mask.to(torch.bool).cpu()
            mask_bits = self._pack_mask(mask)
            self.task_modulators[tid] = {
                "mask": mask,
                "lambda": lam,
                "granularity": "global",
                "mask_bits": mask_bits,
            }

        self._mask_cache.clear()

    def get_server_info(self):
        """Server sends current global parameters. (We don't push EMR modulators to clients by default.)"""
        return {
            "params": self.network.get_params(),
            "round_lr": self.current_round_lr,
            "round_index": self._broadcast_round_idx,
        }

    # ---------------------------
    # Inference application
    # ---------------------------

    @torch.no_grad()
    def _get_tau_uni_fp32(self) -> torch.Tensor:
        assert self.unified_task_vector is not None, "tau_uni not built yet."
        if self.unified_task_vector.dtype == torch.float16:
            return self.unified_task_vector.float()
        return self.unified_task_vector.clone()

    @torch.no_grad()
    def _apply_mask_lambda_global(self, mask: torch.Tensor, lam: float) -> torch.Tensor:
        tau_uni = self._get_tau_uni_fp32()
        return lam * (mask.to(torch.float32) * tau_uni)

    @torch.no_grad()
    def _apply_mask_lambda_per_layer(self, masks: List[torch.Tensor], lams: List[float]) -> torch.Tensor:
        tau_uni = self._get_tau_uni_fp32()
        out = torch.zeros_like(tau_uni)
        for (s, e), m, lam in zip(self._layer_offsets.values(), masks, lams):
            out[s:e] = lam * (m.to(torch.float32) * tau_uni[s:e])
        return out

    @torch.no_grad()
    def apply_task_for_inference(self, task_id: int):
        assert task_id in self.task_modulators, f"Unknown task_id {task_id}."
        mod = self.task_modulators[task_id]
        if mod["granularity"] == "global":
            tau_hat = self._apply_mask_lambda_global(mod["mask"], float(mod["lambda"]))
        else:
            tau_hat = self._apply_mask_lambda_per_layer(mod["mask"], mod["lambda"])
        params = self.pretrained_params.to(self.device) + tau_hat.to(self.device, dtype=self.pretrained_params.dtype)
        self.network.set_params(params)

    @torch.no_grad()
    def apply_mixture_for_inference(self, alpha: dict):
        """
        alpha: dict {task_id: weight} where sum(weights)=1.
        Builds a soft mask mixture for open-world routing without explicit task id.
        """
        assert len(alpha) > 0
        tau_uni = self._get_tau_uni_fp32()
        mix = torch.zeros_like(tau_uni)

        for tid, w in alpha.items():
            if tid not in self.task_modulators or float(w) == 0.0:
                continue
            mod = self.task_modulators[tid]
            gran = mod["granularity"]
            if gran == "global":
                mask_bits = mod["mask_bits"]
                if isinstance(mask_bits, (bytes, bytearray)):
                    mask_tensor = self._unpack_mask(mask_bits, tau_uni.numel())
                elif isinstance(mask_bits, torch.Tensor):
                    mask_tensor = mask_bits
                else:
                    mask_tensor = torch.as_tensor(mask_bits, dtype=torch.bool)
                part = self._apply_mask_lambda_global(mask_tensor, float(mod["lambda"]))
            else:
                stored_masks = mod["mask_bits"]
                masks: List[torch.Tensor] = []
                for bits, (s, e) in zip(stored_masks, self._layer_offsets.values()):
                    length = e - s
                    if isinstance(bits, (bytes, bytearray)):
                        masks.append(self._unpack_mask(bits, length))
                    elif isinstance(bits, torch.Tensor):
                        masks.append(bits)
                    else:
                        masks.append(torch.as_tensor(bits, dtype=torch.bool))
                part = self._apply_mask_lambda_per_layer(masks, mod["lambda"])
            mix.add_(float(w) * part)

        params = (self.pretrained_params.to(self.device) +
                  mix.to(self.device, dtype=self.pretrained_params.dtype))
        self.network.set_params(params)

    # ---------------------------
    # (Optional) serialization of EMR modulators
    # ---------------------------

    def save_inference_modules(self, output_folder: str) -> None:
        """Persist the pretrained anchor and the current inference-ready modules."""
        if self.unified_task_vector is None:
            return
        torch.save(
            {
                "pretrained_params": self.pretrained_params.cpu(),
                "global_task_vectors": [vector.cpu() for vector in self.global_task_vectors],
                "emr": self.serialize_emr(),
            },
            os.path.join(output_folder, "sum_inference_modules.pt"),
        )

    def load_inference_modules(self, path: str) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.pretrained_params = payload["pretrained_params"].cpu()
        self.global_task_vectors = [vector.cpu() for vector in payload["global_task_vectors"]]
        self.load_emr(payload["emr"])

    def serialize_emr(self):
        """Return a CPU-serializable dict of tau_uni + modulators."""
        tau_uni_cpu = self._get_tau_uni_fp32().cpu().half() if self.emr_store_tau_uni_fp16 else self._get_tau_uni_fp32().cpu()
        payload = {
            "tau_uni": tau_uni_cpu,
            "granularity": self.emr_granularity,
            "mods": {},
            "layer_order": list(self._layer_offsets.keys()),
        }
        for tid, mod in self.task_modulators.items():
            if mod["granularity"] == "global":
                payload["mods"][tid] = {
                    "granularity": "global",
                    "lambda": float(mod["lambda"]),
                    "mask": mod["mask_bits"],  # raw bytes
                }
            else:
                payload["mods"][tid] = {
                    "granularity": "per-layer",
                    "lambda": [float(x) for x in mod["lambda"]],
                    "mask": mod["mask_bits"],  # list of bytes
                }
        return payload

    def load_emr(self, payload):
        tau_uni_stored = payload["tau_uni"]
        tau_uni = (
            tau_uni_stored.detach().cpu()
            if isinstance(tau_uni_stored, torch.Tensor)
            else torch.from_numpy(tau_uni_stored)
        )
        if tau_uni.dtype == torch.float16 and not self.emr_store_tau_uni_fp16:
            tau_uni = tau_uni.float()
        self.unified_task_vector = tau_uni.contiguous()
        self.emr_granularity = payload.get("granularity", "global")
        self.task_modulators = {}
        for tid_str, mod in payload["mods"].items():
            tid = int(tid_str) if isinstance(tid_str, str) else tid_str
            gran = mod["granularity"]
            if gran == "global":
                total_params = self.pretrained_params.numel()
                mask_bits = mod["mask"]
                if isinstance(mask_bits, (bytes, bytearray)):
                    mask_tensor = self._unpack_mask(mask_bits, total_params)
                else:
                    mask_tensor = torch.as_tensor(mask_bits, dtype=torch.bool)
                mask_store = mask_tensor
                mask_bits_store = mask_bits
            else:
                mask_bits_list = mod["mask"]
                masks: List[torch.Tensor] = []
                mask_bits_store = []
                for bits, (s, e) in zip(mask_bits_list, self._layer_offsets.values()):
                    length = e - s
                    if isinstance(bits, (bytes, bytearray)):
                        mask_tensor = self._unpack_mask(bits, length)
                    else:
                        mask_tensor = torch.as_tensor(bits, dtype=torch.bool)
                    masks.append(mask_tensor)
                    mask_bits_store.append(bits)
                mask_store = masks
            self.task_modulators[tid] = {
                "granularity": gran,
                "lambda": mod["lambda"],
                "mask_bits": mask_bits_store,
                "mask": mask_store,
            }
        self._mask_cache.clear()
