"""Memoize original encoder or patch results only for identical tensor values."""
from collections import OrderedDict
import hashlib

import torch


def fingerprint(tensor):
    payload = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return (tuple(tensor.shape), str(tensor.dtype), hashlib.sha256(memoryview(payload)).digest())


class ExactVisionMemo:
    def __init__(self, inner_model, mode, stats):
        self.inner = inner_model
        self.mode = mode
        self.stats = stats
        self.cache = OrderedDict()
        self.grid = None
        self.encode = inner_model.get_image_features
        self.patch_embed = inner_model.visual.patch_embed
        self.original_patch = self.patch_embed.forward

    def install(self):
        self.inner.get_image_features = self.encode_images
        if self.mode == "patch":
            self.patch_embed.forward = self.embed_patches

    def encode_images(self, pixel_values, image_grid_thw=None):
        if image_grid_thw is None:
            return self.encode(pixel_values, image_grid_thw)
        if self.mode == "batch":
            key = (fingerprint(pixel_values), fingerprint(image_grid_thw))
            if key in self.cache:
                self.stats()["vision_batches_reused"] = 1
                self.cache.move_to_end(key)
                return self.cache[key]
            value = self.encode(pixel_values, image_grid_thw)
            self.cache[key] = value
            while len(self.cache) > 6:
                self.cache.popitem(last=False)
            return value

        self.grid = image_grid_thw
        try:
            return self.encode(pixel_values, image_grid_thw)
        finally:
            self.grid = None

    def embed_patches(self, tensor):
        if self.grid is None:
            return self.original_patch(tensor)
        sizes = self.grid.prod(-1).tolist()
        input_views = tensor.split(sizes)
        keys = [fingerprint(view) for view in input_views]
        found = {}
        missing = {}
        hits = 0
        for key, view in zip(keys, input_views):
            if key in self.cache:
                self.cache.move_to_end(key)
                found[key] = self.cache[key]
                hits += 1
            elif key in missing:
                hits += 1
            else:
                missing[key] = view
        if missing:
            values = self.original_patch(torch.cat(list(missing.values())))
            lengths = [len(view) for view in missing.values()]
            for key, value in zip(missing, values.split(lengths)):
                found[key] = value
                self.cache[key] = value.clone()
            while len(self.cache) > 40:
                self.cache.popitem(last=False)
        self.stats()["patch_images_reused"] = hits
        return torch.cat([found[key] for key in keys])
