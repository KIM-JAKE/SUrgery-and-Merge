import gc
import os
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn

from _models.lorm import LoRM
from utils.tools import str_to_bool


@torch.no_grad()
def _calculate_tvs(
    tensor: torch.Tensor,
    z_threshold: float = 3.0,
    chunk_size: int = 500_000,
    use_pinv: bool = True,
) -> torch.Tensor:
    """Task Vector Suppression (TVS) projection with optional pseudo-inverse renorm."""
    working = tensor.to(device="cpu", dtype=torch.float32, copy=True)
    reference = working.clone()
    num_tasks = working.shape[0]
    eps = 1e-12

    for i in range(num_tasks):
        vec = reference[i]
        mean = torch.mean(vec)
        var = torch.var(vec, unbiased=False)
        if var > 1e-20:
            std = torch.sqrt(var)
            thr = z_threshold * std
            mask = (vec - mean).abs() > thr
            vec[mask] = 0.0

    for i in range(num_tasks):
        ta_i = working[i]
        for j in range(num_tasks):
            if i == j:
                continue
            ta_j = reference[j]
            denom = torch.dot(ta_j, ta_j)
            if denom > eps:
                proj_scale = torch.dot(ta_i, ta_j) / denom
                ta_i.sub_(proj_scale * ta_j)

    if use_pinv:
        for i in range(num_tasks):
            ta_i = working[i]
            ta_i_ref = reference[i]
            for s in range(0, ta_i.numel(), chunk_size):
                e = min(s + chunk_size, ta_i.numel())
                chunk = ta_i[s:e]
                chunk_ref = ta_i_ref[s:e]
                denom = torch.dot(chunk, chunk)
                if denom > eps:
                    gamma = torch.dot(chunk_ref, chunk) / denom
                    chunk.mul_(gamma)

    del reference
    gc.collect()
    return working.to(device=tensor.device, dtype=tensor.dtype)


class SumLoRABase(LoRM):
    """LoRM + TVS aggregation (backbone) + EMR inference preservation."""

    HEAD_PREFIXES = ("head", "classifier")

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
        # ---- TVS arguments ----
        tvs_type: str = "task-wise",
        z_threshold: float = 3.0,
        tvs_scale_factor: float = 1.0,
        use_pinv: str_to_bool = False,
        intertask_rank_cap: int = 16,
        weights_scaling: float = 1.0,
        owner_k_pct: float = 0.2,
        opt_nonneg: str_to_bool = True,
        # ---- EMR arguments ----
        emr_granularity: str = "global",
        emr_store_tau_uni_fp16: str_to_bool = True,
    ) -> None:
        def _as_bool(value):
            return str_to_bool(value) if isinstance(value, str) else bool(value)

        clip_grad_flag = _as_bool(clip_grad)
        lora_head_flag = _as_bool(lora_head)
        regmean_all_flag = _as_bool(regmean_all)
        reg_dtype_64_flag = _as_bool(reg_dtype_64)
        use_pinv_flag = _as_bool(use_pinv)
        opt_nonneg_flag = _as_bool(opt_nonneg)
        emr_store_tau_flag = _as_bool(emr_store_tau_uni_fp16)

        super().__init__(
            fabric,
            network,
            device,
            optimizer,
            lr,
            clip_grad_flag,
            wd_reg,
            avg_type,
            lora_alpha,
            r,
            lora_head_flag,
            cl_merge,
            regmean_all_flag,
            alpha_regmean_head,
            alpha_regmean_backbone,
            gram_dtype,
            reg_dtype_64_flag,
            lr_B,
            lr_A,
            only_square,
            train_bias,
            train_matrix,
            regmean_rounds,
        )

        self.tvs_type = tvs_type
        self.z_threshold = z_threshold
        self.tvs_scale_factor = tvs_scale_factor
        self.use_pinv = use_pinv_flag
        self.intertask_rank_cap = intertask_rank_cap
        self.weights_scaling = weights_scaling
        self.owner_k_pct = owner_k_pct
        self.opt_nonneg = opt_nonneg_flag
        self.emr_granularity = emr_granularity
        self.emr_store_tau_uni_fp16 = emr_store_tau_flag

        self.global_task_vectors: List[torch.Tensor] = []
        self.resolved_global_task_vectors: Optional[torch.Tensor] = None
        self._gs_basis: List[torch.Tensor] = []
        self._gs_weights: List[float] = []

        self.unified_task_vector: Optional[torch.Tensor] = None
        self.task_modulators: Dict[int, Dict[str, Any]] = {}
        self._mask_cache: Dict[Tuple[int, str], torch.Tensor] = {}

        self._initial_B: Dict[str, torch.Tensor] = {}
        self._initial_A: Dict[str, torch.Tensor] = {}
        self._initial_head: Dict[str, torch.Tensor] = {}
        self._pre_round_B: Dict[str, torch.Tensor] = {}
        self._pre_round_A: Dict[str, torch.Tensor] = {}
        self._pre_round_head: Dict[str, torch.Tensor] = {}
        self._restore_cache: Optional[torch.Tensor] = None

        self.avg_type = avg_type

        self._build_vector_structure()
        self.pretrained_params = self._flatten_current_params().cpu()
        self.last_task_params = self.pretrained_params.clone()

    # ------------------------------------------------------------------
    # Vector helpers
    # ------------------------------------------------------------------
    def _sync_head_from_network(self):
        if self.lora_head:
            return
        net_state = self.network.state_dict()
        if not getattr(self, "head_keys", None):
            return
        if not hasattr(self, "head"):
            self.head = {}
        for key in self.head_keys:
            tensor = net_state[key].detach().to(self.device)
            if key in self.head:
                self.head[key].data.copy_(tensor)
            else:
                self.head[key] = nn.Parameter(tensor, requires_grad=True)

    def _build_vector_structure(self):
        if not getattr(self, "head_keys", None):
            try:
                self._ensure_head_keys(force_refresh=True)
            except Exception:
                pass
        if not self.lora_head:
            try:
                self._ensure_head_parameters()
            except Exception:
                pass

        self._vector_slices: List[Tuple[str, str, int, int]] = []
        offset = 0
        for key in sorted(self.lora_keys):
            B = self.cur_B[key]
            sz = B.numel()
            self._vector_slices.append(("B", key, offset, offset + sz))
            offset += sz
            A = self.cur_A[key]
            sz = A.numel()
            self._vector_slices.append(("A", key, offset, offset + sz))
            offset += sz
        if not self.lora_head:
            state = self.network.state_dict()
            for key in sorted(self.head_keys):
                tensor = state[key]
                sz = tensor.numel()
                self._vector_slices.append(("HEAD", key, offset, offset + sz))
                offset += sz
        self._total_dim = offset
        mask = torch.zeros(self._total_dim, dtype=torch.bool)
        b_mask = torch.zeros(self._total_dim, dtype=torch.bool)
        a_mask = torch.zeros(self._total_dim, dtype=torch.bool)
        for name, _, s, e in self._vector_slices:
            if name == "HEAD":
                mask[s:e] = True
            elif name == "B":
                b_mask[s:e] = True
            elif name == "A":
                a_mask[s:e] = True
        self._head_mask = mask
        self._backbone_mask = ~mask
        self._B_mask = b_mask
        self._A_mask = a_mask

    def _flatten_current_params(self) -> torch.Tensor:
        vec = torch.zeros(self._total_dim, device=self.device, dtype=torch.float32)
        net_state = self.network.state_dict()
        for name, key, s, e in self._vector_slices:
            if name == "B":
                vec[s:e] = self.cur_B[key].detach().view(-1)
            elif name == "A":
                vec[s:e] = self.cur_A[key].detach().view(-1)
            else:
                tensor = net_state[key].detach().to(self.device)
                vec[s:e] = tensor.view(-1)
        return vec

    def _delta_vector(self) -> torch.Tensor:
        vec = torch.zeros(self._total_dim, device=self.device, dtype=torch.float32)

        net_state = self.network.state_dict()
        for name, key, s, e in self._vector_slices:
            if name == "B":
                cur = self.cur_B[key].detach()
                base = self._initial_B[key].to(cur.device)
                diff = cur - base
                vec[s:e] = diff.to(vec.device).view(-1)
            elif name == "A":
                cur = self.cur_A[key].detach()
                base = self._initial_A[key].to(cur.device)
                diff = cur - base
                vec[s:e] = diff.to(vec.device).view(-1)
            else:
                base = self._initial_head.get(key)
                cur = net_state[key].detach().to(self.device)
                if base is None:
                    vec[s:e] = cur.to(vec.device).view(-1)
                else:
                    base = base.to(cur.device)
                    diff = cur - base
                    vec[s:e] = diff.to(vec.device).view(-1)
        return vec

    def _apply_backbone_delta(self, delta: torch.Tensor) -> None:
        delta = delta.to(self.device) if delta.device != self.device else delta
        for name, key, s, e in self._vector_slices:
            if name == "HEAD":
                continue
            view = delta[s:e]
            if name == "B":
                base = self._pre_round_B[key].to(self.cur_B[key].device)
                upd = base + view.view_as(self.cur_B[key]).to(base.device)
                self.cur_B[key].data.copy_(upd)
            else:
                base = self._pre_round_A[key].to(self.cur_A[key].device)
                upd = base + view.view_as(self.cur_A[key]).to(base.device)
                self.cur_A[key].data.copy_(upd)

    def _apply_head_delta(self, delta: torch.Tensor) -> None:
        if not self.head_keys:
            return
        delta = delta.to(self.device) if delta.device != self.device else delta
        head_state = self.network.state_dict()
        for name, key, s, e in self._vector_slices:
            if name != "HEAD":
                continue
            view = delta[s:e].view(head_state[key].shape)
            base = self._pre_round_head[key].to(head_state[key].device)
            updated = base + view.to(base.device)
            if not self.lora_head and key in getattr(self, "head", {}):
                self.head[key].data.copy_(updated.to(self.head[key].device))
                head_state[key] = self.head[key].detach().to(head_state[key].device)
            else:
                head_state[key] = updated
        self.network.load_state_dict(head_state)
        self._sync_head_from_network()

    def _split_head_backbone(self, V: torch.Tensor):
        head_mask = self._head_mask.to(V.device, dtype=torch.bool)
        backbone_mask = (~head_mask)
        backbone = V.clone()
        head = V.clone()
        backbone[:, head_mask] = 0
        head[:, backbone_mask] = 0
        return backbone, head

    def _vector_to_components(
        self,
        vec: torch.Tensor,
        base_B: Dict[str, torch.Tensor],
        base_A: Dict[str, torch.Tensor],
        base_head: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        out_B: Dict[str, torch.Tensor] = {}
        out_A: Dict[str, torch.Tensor] = {}
        out_head: Dict[str, torch.Tensor] = {}
        for name, key, s, e in self._vector_slices:
            slice_tensor = vec[s:e]
            if name == "B":
                out_B[key] = base_B[key] + slice_tensor.view_as(base_B[key])
            elif name == "A":
                out_A[key] = base_A[key] + slice_tensor.view_as(base_A[key])
            else:
                out_head[key] = base_head[key] + slice_tensor.view_as(base_head[key])
        return out_B, out_A, out_head

    # ------------------------------------------------------------------
    # Round lifecycle overrides
    # ------------------------------------------------------------------
    def begin_task(self, n_classes_per_task: int):
        super().begin_task(n_classes_per_task)
        self._build_vector_structure()

    def begin_round_server(self, info: List[dict] = None):
        super().begin_round_server()
        self._pre_round_B = {k: v.detach().clone().cpu() for k, v in self.cur_B.items()}
        self._pre_round_A = {k: v.detach().clone().cpu() for k, v in self.cur_A.items()}
        if not self.lora_head:
            self._sync_head_from_network()
            self._pre_round_head = {k: self.head[k].detach().clone().cpu() for k in self.head_keys}
        else:
            self._pre_round_head = {}

    def begin_round_client(self, dataloader, server_info: dict):
        super().begin_round_client(dataloader, server_info)
        self._initial_B = {k: v.detach().clone() for k, v in self.cur_B.items()}
        self._initial_A = {k: v.detach().clone() for k, v in self.cur_A.items()}
        if not self.lora_head:
            self._initial_head = {k: self.head[k].detach().clone() for k in self.head_keys}
        else:
            self._initial_head = {}

    def end_round_client(self, dataloader):
        super().end_round_client(dataloader)

    # def end_round_client(self, dataloader):
    #     pass

    def get_client_info(self, dataloader):
        info = super().get_client_info(dataloader)
        if info is None:
            info = {}
        delta_vec = self._delta_vector().cpu()
        info["task_vector"] = delta_vec
        return info

    def end_round_server(self, client_info: List[dict]):
        if not client_info:
            return

        client_vectors = torch.stack([c["task_vector"] for c in client_info]).to(self.device)
        client_backbone, client_head = self._split_head_backbone(client_vectors)

        if self.tvs_type == "layer-wise":
            resolved_backbone = _calculate_tvs(
                client_backbone,
                z_threshold=self.z_threshold,
                use_pinv=self.use_pinv,
            )
        else:
            resolved_backbone = _calculate_tvs(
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

        if self.avg_type == "weighted":
            weights = torch.tensor(
                [c["num_train_samples"] for c in client_info],
                device=resolved_component.device,
                dtype=resolved_component.dtype,
            )
            weights = weights / (weights.sum() + 1e-12)
        else:
            weights = torch.ones(
                resolved_component.shape[0],
                device=resolved_component.device,
                dtype=resolved_component.dtype,
            )

        backbone_delta = (resolved_component * weights[:, None]).sum(0)
        backbone_delta = self.tvs_scale_factor * backbone_delta
        self._apply_backbone_delta(backbone_delta.cpu())

        weights = torch.tensor(
            [c["num_train_samples"] for c in client_info],
            device=resolved_component.device,
            dtype=resolved_component.dtype,
        )
        weights = weights / (weights.sum() + 1e-12)

        dtype = torch.float64 if self.reg_dtype_64 else getattr(torch, self.gram_dtype, torch.float32)
        head_state = self.network.state_dict()
        weights_cpu = weights.cpu()

        for key in head_state.keys():
            if "head" not in key:
                continue
            if self.middle_names.get(key) is not None and "head" in key:
                name = self.middle_names[key]
                E = torch.stack([
                    client["state_dict"][key].to(dtype) @ client["grams"][name].to(dtype)
                    for client in client_info
                ]).sum(0)
                G = torch.stack([client["grams"][name].to(dtype) for client in client_info]).sum(0)
                head_state[key] = (E @ torch.inverse(G)).to(torch.float32)
            else:
                head_state[key] = torch.stack([
                    client["state_dict"][key] * weight
                    for client, weight in zip(client_info, weights_cpu)
                ]).sum(0)

        # for key in head_state.keys():
        #     head_state[key] = torch.stack([
        #                 client["state_dict"][key] * weight
        #                 for client, weight in zip(client_info, weights_cpu)
        #             ]).sum(0)

        self.network.load_state_dict(head_state)
        self._sync_head_from_network()
        self.set_optimization()

    # ------------------------------------------------------------------
    # EMR helpers
    # ------------------------------------------------------------------
    def _flatten_delta_from_pretrained(self) -> torch.Tensor:
        return self._flatten_current_params().cpu() - self.pretrained_params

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

    def _apply_topk_owner_per_row(self, V: torch.Tensor, k_pct: float) -> torch.Tensor:
        if k_pct <= 0 or k_pct >= 1 or V.numel() == 0:
            return V
        m, D = V.shape
        k = max(1, int(D * k_pct))
        V_masked = V.clone()
        idx = torch.topk(V.abs(), k=k, dim=1, largest=True, sorted=False).indices
        keep = torch.zeros_like(V_masked, dtype=torch.bool)
        row_ids = torch.arange(m, device=V.device).unsqueeze(1).expand(-1, k)
        keep[row_ids, idx] = True
        V_masked[~keep] = 0
        return V_masked

    def _elect_unified(self, tau_list: List[torch.Tensor]) -> torch.Tensor:
        stack = torch.stack(tau_list)
        sign_sum = torch.sign(stack).sum(0)
        gamma = torch.sign(sign_sum)
        if self.unified_task_vector is not None:
            prev = torch.sign(self._get_tau_uni_fp32()).to(device=gamma.device, dtype=gamma.dtype)
            gamma[gamma == 0] = prev[gamma == 0]
        abs_stack = stack.abs()
        same_sign = torch.sign(stack) == gamma.unsqueeze(0)
        abs_stack[~same_sign] = -1.0
        idx = abs_stack.argmax(dim=0)
        eps_uni = stack[idx, torch.arange(stack.shape[1])].abs()
        tau_uni = gamma * eps_uni
        return tau_uni

    def _build_mask_lambda_global(self, tau_i: torch.Tensor, tau_uni: torch.Tensor):
        prod = tau_i * tau_uni
        mask = prod > 0
        num = tau_i.abs().sum()
        den = (mask * tau_uni.abs()).sum().clamp_min(1e-12)
        lam = float(num / den)
        return mask, lam

    def _build_mask_lambda_global_parts(
        self, tau_i: torch.Tensor, tau_uni: torch.Tensor
    ) -> Dict[str, Dict[str, Union[torch.Tensor, float]]]:
        parts: Dict[str, Dict[str, Union[torch.Tensor, float]]] = {}
        tau_i = tau_i.to(torch.float32)
        tau_uni = tau_uni.to(torch.float32)
        for label, region_mask in ("backbone", self._backbone_mask), ("head", self._head_mask):
            selector = region_mask.to(tau_i.device, dtype=torch.bool)
            full_mask = torch.zeros_like(tau_i, dtype=torch.bool)
            lam = 0.0
            if selector.any().item():
                a = tau_i[selector]
                b = tau_uni[selector]
                region_mask_local = (a * b) > 0
                full_mask[selector] = region_mask_local
                num = float(a.abs().sum().item())
                den = float((region_mask_local.to(torch.float32) * b.abs()).sum().item())
                if den > 1e-12:
                    lam = num / den
            parts[label] = {"mask": full_mask.clone(), "lambda": float(lam)}
        return parts

    def _build_mask_lambda_per_layer(self, tau_i: torch.Tensor, tau_uni: torch.Tensor):
        masks: List[torch.Tensor] = []
        lams: List[float] = []
        for name, key, s, e in self._vector_slices:
            a = tau_i[s:e]
            b = tau_uni[s:e]
            mask = (a * b > 0)
            num = a.abs().sum()
            den = (mask * b.abs()).sum().clamp_min(1e-12)
            lams.append(float(num / den))
            masks.append(mask)
        return masks, lams

    def _get_tau_uni_fp32(self) -> torch.Tensor:
        assert self.unified_task_vector is not None, "tau_uni not built yet."
        if self.unified_task_vector.dtype == torch.float16:
            return self.unified_task_vector.float()
        return self.unified_task_vector.clone()

    def _apply_mask_lambda_global(self, mask: torch.Tensor, lam: float, tau_uni: Optional[torch.Tensor] = None) -> torch.Tensor:
        base = tau_uni if tau_uni is not None else self._get_tau_uni_fp32()
        base = base.to(torch.float32)
        return lam * (mask.to(torch.float32) * base)

    def _apply_mask_lambda_per_layer(
        self,
        masks: List[torch.Tensor],
        lams: List[float],
        tau_uni: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base = tau_uni if tau_uni is not None else self._get_tau_uni_fp32()
        base = base.to(torch.float32)
        out = torch.zeros_like(base)
        for (name, key, s, e), mask, lam in zip(self._vector_slices, masks, lams):
            mask_f = mask.to(base.device, dtype=torch.float32)
            out[s:e] = float(lam) * (mask_f * base[s:e])
        return out

    # ------------------------------------------------------------------
    # Task lifecycle overrides
    # ------------------------------------------------------------------
    def end_task_server(self, client_info: List[dict] = None):
        current_flat = self._flatten_current_params().cpu()
        tau_total = current_flat - self.pretrained_params

        # if self.global_task_vectors:
        #     prev_sum = torch.stack(self.global_task_vectors, 0).sum(0)
        # else:
        #     prev_sum = torch.zeros_like(tau_total)
        # tau_i = tau_total - prev_sum

        tau_i = tau_total
        self.global_task_vectors.append(tau_i.clone())
        self._orth_project_and_append(tau_total.clone())

        if self._gs_basis:
            basis_mat = torch.stack(self._gs_basis).to(torch.float32)
            basis_topk = self._apply_topk_owner_per_row(basis_mat, self.owner_k_pct)
            tau_list = [row for row in basis_topk]
            tau_list.append(tau_i.clone().to(torch.float32))
        else:
            tau_list = [tau_i.clone().to(torch.float32)]

        tau_uni = self._elect_unified(tau_list)
        self.unified_task_vector = tau_uni.half() if self.emr_store_tau_uni_fp16 else tau_uni.clone()

        tid = len(self.global_task_vectors) - 1

        if tid in self.task_modulators:
            pass
        elif self.emr_granularity == "per-layer":
            masks, lams = self._build_mask_lambda_per_layer(tau_i, tau_uni)
            self.task_modulators[tid] = {
                "mask": masks,
                "lambda": lams,
                "granularity": "per-layer",
            }
        else:
            parts = self._build_mask_lambda_global_parts(tau_i, tau_uni)
            self.task_modulators[tid] = {
                "granularity": "global",
                "parts": {
                    name: {
                        "mask": info["mask"].clone(),
                        "lambda": float(info["lambda"]),
                    }
                    for name, info in parts.items()
                },
            }
        self._mask_cache.clear()
        self.last_task_params = current_flat


    @torch.no_grad()
    def apply_task_for_inference(self, task_id: int):
        assert task_id in self.task_modulators, f"Unknown task_id {task_id}."
        mod = self.task_modulators[task_id]
        tau_uni = self._get_tau_uni_fp32()
        tau_i = self.global_task_vectors[task_id].to(device=tau_uni.device, dtype=torch.float32)

        granularity = mod.get("granularity", "global")
        if granularity == "per-layer":
            masks, lams = self._build_mask_lambda_per_layer(tau_i, tau_uni)
            self.task_modulators[task_id] = {
                "granularity": "per-layer",
                "mask": [m.clone() for m in masks],
                "lambda": [float(l) for l in lams],
            }
            tau_hat = self._apply_mask_lambda_per_layer(masks, lams, tau_uni)
        else:
            parts = self._build_mask_lambda_global_parts(tau_i, tau_uni)
            tau_hat = torch.zeros_like(tau_uni)
            stored_parts = {}
            for name, info in parts.items():
                mask = info["mask"]
                lam = float(info["lambda"])
                tau_hat += self._apply_mask_lambda_global(mask, lam, tau_uni)
                stored_parts[name] = {"mask": mask.clone(), "lambda": lam}
            self.task_modulators[task_id] = {
                "granularity": "global",
                "parts": stored_parts,
            }
        if self._restore_cache is None:
            self._restore_cache = self._flatten_current_params().cpu()
        params = self.pretrained_params.to(self.device, dtype=self.pretrained_params.dtype) + tau_hat.to(self.device, dtype=self.pretrained_params.dtype)
        self._load_from_flat(params)

    def _load_from_flat(self, vec: torch.Tensor):
        assert vec.numel() == self._total_dim
        vec = vec.to(self.device)
        net_state = self.network.state_dict()
        for name, key, s, e in self._vector_slices:
            slice_view = vec[s:e]
            if name == "B":
                self.cur_B[key].data.copy_(slice_view.view_as(self.cur_B[key]))
            elif name == "A":
                self.cur_A[key].data.copy_(slice_view.view_as(self.cur_A[key]))
            else:
                net_state[key] = slice_view.view(net_state[key].shape)
        self.network.load_state_dict(net_state)
        self._sync_head_from_network()
        self.set_optimization()

    def restore_inference_state(self):
        if self._restore_cache is not None:
            self._load_from_flat(self._restore_cache.to(self.device))
            self._restore_cache = None

    def save_inference_modules(self, output_folder: str) -> None:
        """Persist LoRA SUM's inference-ready state."""
        if self.unified_task_vector is None:
            return
        torch.save(
            {
                "pretrained_params": self.pretrained_params.cpu(),
                "global_task_vectors": [vector.cpu() for vector in self.global_task_vectors],
                "unified_task_vector": self.unified_task_vector.cpu(),
                "task_modulators": self.task_modulators,
            },
            os.path.join(output_folder, "sum_lora_inference_modules.pt"),
        )

    def load_inference_modules(self, path: str) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.pretrained_params = payload["pretrained_params"].cpu()
        self.global_task_vectors = [vector.cpu() for vector in payload["global_task_vectors"]]
        self.unified_task_vector = payload["unified_task_vector"].cpu()
        self.task_modulators = payload["task_modulators"]
        self._mask_cache.clear()


    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._restore_cache is not None:
            self._load_from_flat(self._restore_cache.to(self.device))
            self._restore_cache = None
        return self
