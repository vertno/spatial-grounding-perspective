"""Qwen3-VL patch projection and reuse of repeated photos in a GRPO batch."""

import torch
from torch.nn import functional as F


def patch_projection(vision_patch):
    """Fused GEMM for an already extracted, single-window Qwen3-VL patch."""
    import types

    conv = vision_patch.proj
    assert isinstance(conv, torch.nn.Conv3d) and conv.groups == 1
    assert tuple(conv.kernel_size) == tuple(conv.stride) == (2, 16, 16)

    def project(layer, hidden_states):
        w = layer.proj.weight.flatten(1)
        # Round once, after adding the bias. This matches Conv3d more closely in BF16.
        with torch.autocast(device_type=w.device.type, enabled=False):
            x = hidden_states.reshape(-1, w.shape[1]).to(w.dtype)
            bias = layer.proj.bias
            return F.linear(x.float(), w.float(), None if bias is None else bias.float()).to(
                w.dtype
            )

    vision_patch.forward = types.MethodType(project, vision_patch)


class SingleBatchVision:
    def __init__(self, base):
        # Keep the stock Qwen3 image encoder; the four samples have identical pixels.
        assert not any(p.requires_grad for p in base.visual.parameters())
        assert not any(getattr(m, "attention_dropout", 0) for m in base.visual.modules())
        self.compute = base.get_image_features
        self.dtype = base.visual.dtype
        self.merge = base.visual.spatial_merge_size**2

        self.reset()
        base.get_image_features = self.features

    def reset(self):
        self.index = {}
        self.pixels = []
        self.out = []

    @torch.no_grad()
    def features(self, pixel_values, image_grid_thw):
        x = pixel_values.to(self.dtype)
        grids = image_grid_thw.tolist()
        sizes = [a * b * c for a, b, c in grids]
        parts = x.split(sizes)
        # Short descriptors only choose candidate matches. Reuse needs full tensor equality.
        signatures = torch.stack([p[p.shape[0] // 2, ::64] for p in parts]).tolist()
        order = []
        fresh = []
        for i, (grid, p, sig) in enumerate(zip(grids, parts, signatures)):
            key = tuple(grid + sig)
            candidates = self.index.setdefault(key, [])
            match = next((idx for idx in candidates if torch.equal(p, self.pixels[idx])), None)
            if match is None:
                match = len(self.pixels)
                candidates.append(match)
                self.pixels.append(p.clone())
                fresh.append(i)
            order.append(match)
        if fresh:
            selected = torch.cat([parts[i] for i in fresh])
            unique_grid = image_grid_thw[fresh]
            embeds, deep = self.compute(selected, unique_grid)
            pieces = [v.split([sizes[i] // self.merge for i in fresh]) for v in deep]
            for j, emb in enumerate(embeds):
                self.out.append((emb, [d[j] for d in pieces]))

        features = tuple(self.out[i][0] for i in order)
        stack = [torch.cat([self.out[i][1][j] for i in order]) for j in range(len(self.out[0][1]))]
        return features, stack
