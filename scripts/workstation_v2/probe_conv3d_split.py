import json
from pathlib import Path
from time import perf_counter

from safetensors import safe_open
import torch
from transformers import AutoProcessor

from patch_equivalence_probe import calculate

torch.set_num_threads(4)
model = Path("models/workstation-qwen3-vl-8b")
weights = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
name = next(key for key in weights if key.endswith("visual.patch_embed.proj.weight"))
bias_name = name.removesuffix("weight") + "bias"
with safe_open(model / weights[name], framework="pt", device="cpu") as f:
    weight = f.get_tensor(name).to(device="cuda", dtype=torch.bfloat16)
with safe_open(model / weights[bias_name], framework="pt", device="cpu") as f:
    bias = f.get_tensor(bias_name).to(device="cuda", dtype=torch.bfloat16)

folder = Path("runs/v2-pilot-rank-20261204/2d0b6748-bc9d-405a-ad38-6d6711162211/B3_semantic_map/frames")
other = Path("runs/v2-pilot-rank-20261204/d2f68af9-ef54-48cd-8dc2-f2cfff48489b/B2_guided/frames")
frames = [folder / "step-00.png", folder / "step-03.png", other / "step-01.png", other / "step-03.png"]
processor = AutoProcessor.from_pretrained(str(model), local_files_only=True, max_pixels=640 * 360)
content = [{"type": "image", "image": str(frame.resolve())} for frame in frames]
content.append({"type": "text", "text": "Check the images."})
inputs = processor.apply_chat_template(
    [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
)
sizes = inputs["image_grid_thw"].prod(-1).tolist()
pixels = inputs["pixel_values"].to(device="cuda", dtype=torch.bfloat16)

def run(values):
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        result = calculate("original", values, weight, bias)
    torch.cuda.synchronize()
    return result, perf_counter() - start

reference, baseline = run(pixels)
print(f"Four images with original conv: {baseline:.3f}s", flush=True)
rows = []
for i, (in_part, ref_part) in enumerate(zip(pixels.split(sizes), reference.split(sizes))):
    result, elapsed = run(in_part)
    row = {
        "image": str(frames[i]), "exact": torch.equal(result, ref_part),
        "seconds": elapsed, "different_elements": int((result != ref_part).sum().item()),
    }
    rows.append(row)
    print(row, flush=True)

# Two misses at once are also a size encountered by the real memoization evaluator.
result2, two_s = run(torch.cat((pixels.split(sizes)[2], pixels.split(sizes)[0])))
reference2 = torch.cat((reference.split(sizes)[2], reference.split(sizes)[0]))
two_exact = torch.equal(result2, reference2)
report = {"four_image_s": baseline, "single_results": rows, "reordered_two_exact": two_exact, "reordered_two_s": two_s}
Path("runs/setup/exact-patch-split.json").write_text(json.dumps(report, indent=2) + "\n")
print(report, flush=True)
