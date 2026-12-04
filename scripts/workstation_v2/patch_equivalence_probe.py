import json
from pathlib import Path
from time import perf_counter

from safetensors import safe_open
import torch
import torch.nn.functional as F
from transformers import AutoProcessor


def calculate(name, x, w, b):
    channels, temporal, height, width = w.shape[1:]
    x = x.reshape(-1, channels, temporal, height, width)
    stride = (temporal, height, width)
    if name == "original":
        return F.conv3d(x, w, b, stride=stride).reshape(-1, w.shape[0])
    if name == "channels_last_3d":
        fmt = torch.channels_last_3d
        return F.conv3d(x.contiguous(memory_format=fmt), w.contiguous(memory_format=fmt), b, stride=stride).reshape(-1, w.shape[0])
    if name == "conv2d":
        return F.conv2d(x.flatten(1, 2), w.flatten(1, 2), b, stride=(height, width)).reshape(-1, w.shape[0])
    if name == "linear_bf16":
        return F.linear(x.flatten(1), w.flatten(1), b)
    if name == "linear_fp32":
        return F.linear(x.flatten(1).float(), w.flatten(1).float(), b.float()).to(w.dtype)
    raise ValueError(name)


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    directory = Path("models/workstation-qwen3-vl-8b")
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    key = next(name for name in index if name.endswith("visual.patch_embed.proj.weight"))
    bias_key = key.removesuffix("weight") + "bias"
    with safe_open(directory / index[key], framework="pt", device="cpu") as shard:
        weight = shard.get_tensor(key).to("cuda", torch.bfloat16)
    with safe_open(directory / index[bias_key], framework="pt", device="cpu") as shard:
        bias = shard.get_tensor(bias_key).to("cuda", torch.bfloat16)
    frames_dir = Path("runs/v2-pilot-rank-20261204/2d0b6748-bc9d-405a-ad38-6d6711162211/B3_semantic_map/frames")
    frames = sorted(frames_dir.glob("step-*.png"))[:6]
    assert len(frames) >= 4
    processor = AutoProcessor.from_pretrained(str(directory), local_files_only=True, max_pixels=640 * 360)

    def pixels(paths):
        content = [{"type": "image", "image": str(path.resolve())} for path in paths]
        content.append({"type": "text", "text": "Check the image."})
        packed = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
        return packed["pixel_values"].to("cuda", torch.bfloat16)

    def measure(name, inputs):
        torch.cuda.synchronize()
        t0 = perf_counter()
        with torch.inference_mode():
            encoded = calculate(name, inputs, weight, bias)
        torch.cuda.synchronize()
        return encoded, perf_counter() - t0

    variants = ["linear_bf16", "linear_fp32", "conv2d", "channels_last_3d"]
    samples = {}
    for count, paths in ((1, frames[:1]),):
        x = pixels(paths)
        ref, baseline = measure("original", x)
        results = {}
        for name in variants:
            try:
                candidate, elapsed = measure(name, x)
                result = {
                    "time_s": elapsed, "bitwise_equal": torch.equal(ref, candidate),
                    "different_elements": (ref != candidate).sum().item(),
                    "max_abs_diff": (ref.float() - candidate.float()).abs().max().item(),
                }
            except RuntimeError as error:
                result = {"error": str(error).split("\n")[0]}
            results[name] = result
            print(count, name, result, flush=True)
        samples[count] = {"original_s": baseline, "variants": results}
    tests = samples[1]["variants"]
    viable = [k for k, v in tests.items() if v.get("time_s", float("inf")) < samples[1]["original_s"] / 2]
    if not viable:
        raise SystemExit("None of the tested implementations accelerated the operator.")
    candidate = min(viable, key=lambda mode: (
        not tests[mode]["bitwise_equal"], tests[mode]["different_elements"], tests[mode]["time_s"],
    ))
    print("Paired verification candidate:", candidate, flush=True)
    Path("runs/setup/patch-equivalence-probe.json").write_text(json.dumps({
        "samples": samples, "candidate": candidate,
        "operator_bitwise_in_probe": tests[candidate]["bitwise_equal"],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
