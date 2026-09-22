# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositivePrototypeMemoryBank(nn.Module):
    """Class-wise positive prototype memory updated by EMA.

    The bank stores class-wise positive prototypes. For single-class tasks,
    it can also store class-wise negative prototypes updated by EMA.
    """

    def __init__(
        self,
        num_classes=13,
        prototypes_per_class=10,
        feature_dim=1024,
        momentum=0.99,
        # negative_strategy options:
        # - "all": use every prototype from all non-target classes.
        # - "centroid": use one averaged prototype for each non-target class.
        # - "hard": use only top hard negatives selected by current positive memory.
        # - "balanced_hard": concatenate class centroids and hard negatives.
        # - "centroid_hard": alias of "balanced_hard".
        # - "negative_memory": use class-wise negative prototypes.
        negative_strategy="balanced_hard",
        negative_prototypes_per_class=None,
        negative_hard_count=12,
        negative_per_pos_topk=1,
        negative_mean_topk=2,
        eps=1e-6,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.prototypes_per_class = int(prototypes_per_class)
        self.negative_prototypes_per_class = int(
            negative_prototypes_per_class
            if negative_prototypes_per_class is not None
            else prototypes_per_class
        )
        self.feature_dim = int(feature_dim)
        self.momentum = float(momentum)
        self.negative_strategy = str(negative_strategy).lower()
        self.negative_hard_count = int(negative_hard_count)
        self.negative_per_pos_topk = int(negative_per_pos_topk)
        self.negative_mean_topk = int(negative_mean_topk)
        self.eps = float(eps)

        self.register_buffer(
            "memory",
            torch.zeros(self.num_classes, self.prototypes_per_class, self.feature_dim),
        )
        self.register_buffer(
            "initialized",
            torch.zeros(self.num_classes, self.prototypes_per_class, dtype=torch.bool),
        )
        self.register_buffer(
            "update_count",
            torch.zeros(self.num_classes, self.prototypes_per_class, dtype=torch.long),
        )
        self.register_buffer(
            "negative_memory",
            torch.zeros(self.num_classes, self.negative_prototypes_per_class, self.feature_dim),
        )
        self.register_buffer(
            "negative_initialized",
            torch.zeros(self.num_classes, self.negative_prototypes_per_class, dtype=torch.bool),
        )
        self.register_buffer(
            "negative_update_count",
            torch.zeros(self.num_classes, self.negative_prototypes_per_class, dtype=torch.long),
        )

    def extra_repr(self):
        return (
            f"num_classes={self.num_classes}, "
            f"prototypes_per_class={self.prototypes_per_class}, "
            f"negative_prototypes_per_class={self.negative_prototypes_per_class}, "
            f"feature_dim={self.feature_dim}, momentum={self.momentum}, "
            f"negative_strategy={self.negative_strategy}"
        )

    def _prepare_features(self, features):
        if features is None:
            return None
        if features.dim() == 2:
            features = features.unsqueeze(0)
        if features.dim() != 3:
            raise ValueError(f"Expected feature tensor [B, K, C], got {tuple(features.shape)}")
        if features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: bank uses {self.feature_dim}, "
                f"but input has {features.shape[-1]}"
            )
        features = features.detach().float()
        valid = torch.isfinite(features).all(dim=-1) & (features.norm(dim=-1) > self.eps)
        features = F.normalize(features, dim=-1, eps=self.eps)
        return features, valid

    @torch.no_grad()
    def update(self, features, class_ids):
        """Update class memories from offline positive prototypes.

        Args:
            features: Tensor [B, R, C], where R can be 5, 10, or another
                number of offline target-region prototypes for each sample.
            class_ids: Tensor/list [B] with zero-based class ids.
        """
        prepared = self._prepare_features(features)
        if prepared is None:
            return
        features, valid = prepared
        class_ids = torch.as_tensor(class_ids, device=features.device).long().view(-1)
        if class_ids.numel() != features.shape[0]:
            raise ValueError(
                f"class_ids has {class_ids.numel()} entries, "
                f"but features batch size is {features.shape[0]}"
            )

        for b in range(features.shape[0]):
            class_id = int(class_ids[b].item())
            if class_id < 0 or class_id >= self.num_classes:
                continue
            sample_features = features[b][valid[b]]
            if sample_features.numel() == 0:
                continue
            self._update_one_memory(
                self.memory,
                self.initialized,
                self.update_count,
                class_id,
                sample_features,
            )

    @torch.no_grad()
    def update_negatives(self, features, class_ids):
        """Update class memories from offline negative prototypes."""
        prepared = self._prepare_features(features)
        if prepared is None:
            return
        features, valid = prepared
        class_ids = torch.as_tensor(class_ids, device=features.device).long().view(-1)
        if class_ids.numel() != features.shape[0]:
            raise ValueError(
                f"class_ids has {class_ids.numel()} entries, "
                f"but features batch size is {features.shape[0]}"
            )

        for b in range(features.shape[0]):
            class_id = int(class_ids[b].item())
            if class_id < 0 or class_id >= self.num_classes:
                continue
            sample_features = features[b][valid[b]]
            if sample_features.numel() == 0:
                continue
            self._update_one_memory(
                self.negative_memory,
                self.negative_initialized,
                self.negative_update_count,
                class_id,
                sample_features,
            )

    @torch.no_grad()
    def _update_one_memory(self, memory, initialized, update_count, class_id, sample_features):
        class_init = initialized[class_id]
        uninitialized = (~class_init).nonzero(as_tuple=False).flatten()

        next_feature = 0
        while next_feature < sample_features.shape[0] and uninitialized.numel() > 0:
            slot = int(uninitialized[0].item())
            memory[class_id, slot].copy_(sample_features[next_feature])
            initialized[class_id, slot] = True
            update_count[class_id, slot] += 1
            next_feature += 1
            uninitialized = uninitialized[1:]

        if next_feature >= sample_features.shape[0]:
            return

        remaining = sample_features[next_feature:]
        class_memory = F.normalize(memory[class_id], dim=-1, eps=self.eps)
        assignment = remaining @ class_memory.t()
        nearest_slots = assignment.argmax(dim=1)

        for slot in nearest_slots.unique():
            slot = int(slot.item())
            slot_features = remaining[nearest_slots == slot].mean(dim=0)
            updated = self.momentum * memory[class_id, slot] + (1.0 - self.momentum) * slot_features
            memory[class_id, slot].copy_(F.normalize(updated, dim=0, eps=self.eps))
            update_count[class_id, slot] += 1

    def get_references(self, class_ids, fallback_pos=None, fallback_neg=None):
        """Return positive and negative references for a batch.

        Positive references are M[c]. Negative references come from the
        configured negative strategy. Fallback tensors are used only while
        the requested memory slots are still empty.
        """
        device = self.memory.device
        class_ids = torch.as_tensor(class_ids, device=device).long().view(-1)
        batch_size = class_ids.numel()

        fallback_pos = self._normalize_fallback(fallback_pos, batch_size, device)
        fallback_neg = self._normalize_fallback(fallback_neg, batch_size, device)
        use_negative_memory = self.negative_strategy in ["negative_memory", "neg_memory"]
        if self.num_classes < 2 and not use_negative_memory:
            raise ValueError(
                "Single-class prototype memory requires negative_strategy='negative_memory', "
                "because no other class memories exist for negative references."
            )

        pos_refs = []
        neg_refs = []
        for b, class_id_tensor in enumerate(class_ids):
            class_id = int(class_id_tensor.item())
            if class_id < 0 or class_id >= self.num_classes:
                if fallback_pos is None:
                    raise ValueError(f"Invalid class id {class_id}; cannot retrieve prototype memory.")
                pos = self._fit_length(fallback_pos[b], self.prototypes_per_class)
                if use_negative_memory:
                    if fallback_neg is None:
                        raise ValueError("Invalid class id; negative_memory fallback requires fallback_neg.")
                    neg = self._fit_length(fallback_neg[b], self.negative_prototypes_per_class)
                else:
                    if fallback_neg is None:
                        raise ValueError(f"Invalid class id {class_id}; cannot retrieve prototype memory.")
                    neg_by_class = self._fit_length(
                        fallback_neg[b],
                        (self.num_classes - 1) * self.prototypes_per_class,
                    ).view(self.num_classes - 1, self.prototypes_per_class, self.feature_dim)
                    neg = self._select_negative_refs(pos, neg_by_class)
            else:
                pos = self._build_positive_refs(class_id, fallback_pos[b] if fallback_pos is not None else None)
                if use_negative_memory:
                    neg = self._build_negative_memory_refs(
                        class_id,
                        fallback_neg[b] if fallback_neg is not None else None,
                    )
                else:
                    neg_by_class = self._build_negative_refs_by_class(
                        class_id,
                        fallback_neg[b] if fallback_neg is not None else None,
                    )
                    neg = self._select_negative_refs(pos, neg_by_class)

            pos_refs.append(pos)
            neg_refs.append(neg)

        pos_refs = F.normalize(torch.stack(pos_refs, dim=0), dim=-1, eps=self.eps)
        neg_refs = F.normalize(torch.stack(neg_refs, dim=0), dim=-1, eps=self.eps)
        return pos_refs, neg_refs

    def _build_positive_refs(self, class_id, fallback_pos=None):
        class_pos = self.memory[class_id]
        pos_init = self.initialized[class_id]
        if pos_init.any():
            pos = class_pos.clone()
            if (~pos_init).any() and fallback_pos is not None:
                pos[~pos_init] = self._fit_length(fallback_pos, int((~pos_init).sum().item()))
        elif fallback_pos is not None:
            pos = self._fit_length(fallback_pos, self.prototypes_per_class)
        else:
            pos = class_pos.clone()
        return pos

    def _build_negative_memory_refs(self, class_id, fallback_neg=None):
        class_neg = self.negative_memory[class_id]
        neg_init = self.negative_initialized[class_id]
        if neg_init.any():
            neg = class_neg.clone()
            if (~neg_init).any() and fallback_neg is not None:
                neg[~neg_init] = self._fit_length(fallback_neg, int((~neg_init).sum().item()))
        elif fallback_neg is not None:
            neg = self._fit_length(fallback_neg, self.negative_prototypes_per_class)
        else:
            neg = class_neg.clone()
        return neg

    def _build_negative_refs_by_class(self, class_id, fallback_neg=None):
        neg_mask = torch.ones(self.num_classes, dtype=torch.bool, device=self.memory.device)
        neg_mask[class_id] = False
        neg_by_class = self.memory[neg_mask].clone()
        neg_init = self.initialized[neg_mask].clone()
        if neg_init.any():
            uninitialized = ~neg_init.reshape(-1)
            if uninitialized.any() and fallback_neg is not None:
                neg_flat = neg_by_class.reshape(-1, self.feature_dim)
                neg_flat[uninitialized] = self._fit_length(fallback_neg, int(uninitialized.sum().item()))
                neg_by_class = neg_flat.view(self.num_classes - 1, self.prototypes_per_class, self.feature_dim)
        elif fallback_neg is not None:
            neg_by_class = self._fit_length(
                fallback_neg,
                (self.num_classes - 1) * self.prototypes_per_class,
            ).view(self.num_classes - 1, self.prototypes_per_class, self.feature_dim)
        return neg_by_class

    def _select_negative_refs(self, pos, neg_by_class):
        neg_by_class = F.normalize(neg_by_class, dim=-1, eps=self.eps)
        neg_flat = neg_by_class.reshape(-1, self.feature_dim)
        strategy = self.negative_strategy

        if strategy == "all":
            return neg_flat

        centroids = F.normalize(neg_by_class.mean(dim=1), dim=-1, eps=self.eps)
        if strategy == "centroid":
            return centroids

        if strategy == "hard":
            return self._select_hard_negatives(pos, neg_flat)

        if strategy in ["balanced_hard", "centroid_hard"]:
            hard = self._select_hard_negatives(pos, neg_flat)
            return torch.cat([centroids, hard], dim=0)

        raise ValueError(
            "Unsupported negative_strategy '{}'. "
            "Use 'all', 'centroid', 'hard', 'balanced_hard', or 'negative_memory'.".format(strategy)
        )

    def _select_hard_negatives(self, pos, neg_flat):
        target_count = max(0, self.negative_hard_count)
        if target_count == 0:
            return neg_flat.new_zeros(0, self.feature_dim)
        if neg_flat.shape[0] == 0:
            return neg_flat.new_zeros(target_count, self.feature_dim)

        pos = F.normalize(pos, dim=-1, eps=self.eps)
        neg_flat = F.normalize(neg_flat, dim=-1, eps=self.eps)
        mean_query = F.normalize(pos.mean(dim=0, keepdim=True), dim=-1, eps=self.eps)

        candidates = []
        per_pos_topk = min(max(0, self.negative_per_pos_topk), neg_flat.shape[0])
        if per_pos_topk > 0 and pos.shape[0] > 0:
            per_pos_scores = pos @ neg_flat.t()
            per_pos_indices = per_pos_scores.topk(per_pos_topk, dim=1).indices.reshape(-1)
            candidates.extend(int(index.item()) for index in per_pos_indices)

        mean_scores = (mean_query @ neg_flat.t()).squeeze(0)
        mean_ranking = mean_scores.argsort(descending=True)
        mean_topk = min(max(0, self.negative_mean_topk), neg_flat.shape[0])
        candidates.extend(int(index.item()) for index in mean_ranking[:mean_topk])

        selected = []
        seen = set()
        for index in candidates:
            if index not in seen:
                seen.add(index)
                selected.append(index)
            if len(selected) >= target_count:
                break

        if len(selected) < target_count:
            for index_tensor in mean_ranking:
                index = int(index_tensor.item())
                if index not in seen:
                    seen.add(index)
                    selected.append(index)
                if len(selected) >= target_count:
                    break

        if len(selected) == 0:
            return self._fit_length(neg_flat, target_count)

        selected = torch.tensor(selected, dtype=torch.long, device=neg_flat.device)
        hard = neg_flat.index_select(0, selected)
        return self._fit_length(hard, target_count)

    def _normalize_fallback(self, fallback, batch_size, device):
        if fallback is None:
            return None
        fallback = fallback.detach().float().to(device)
        if fallback.dim() == 2:
            fallback = fallback.unsqueeze(0)
        if fallback.shape[0] != batch_size:
            return None
        if fallback.shape[-1] != self.feature_dim:
            return None
        return F.normalize(fallback, dim=-1, eps=self.eps)

    def _fit_length(self, features, length):
        if features.shape[0] == length:
            return features
        if features.shape[0] == 0:
            return features.new_zeros(length, self.feature_dim)
        if features.shape[0] > length:
            return features[:length]
        repeat = (length + features.shape[0] - 1) // features.shape[0]
        return features.repeat(repeat, 1)[:length]

    def initialized_slots(self):
        return int(self.initialized.sum().item())

    def total_slots(self):
        return self.num_classes * self.prototypes_per_class

    def negative_initialized_slots(self):
        return int(self.negative_initialized.sum().item())

    def total_negative_slots(self):
        return self.num_classes * self.negative_prototypes_per_class
