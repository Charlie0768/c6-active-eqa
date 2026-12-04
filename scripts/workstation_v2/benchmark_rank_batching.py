from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from active_eqa.agent.cati import fallback_target_spec
from active_eqa.agent.evidence import EvidenceBuffer
from active_eqa.parsing import extract_json_object
from active_eqa.prompts import build_batch_relevance_prompt, build_verification_prompt
from active_eqa.schemas import Pose, StepObservation


def main():
    parser = ArgumentParser()
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model_dir = Path("models/workstation-qwen3-vl-8b")
    trace_path = Path("runs/v2-formal-20261204/dev-5cond/91a12c51-1ca0-4651-902a-c5aaeb62534f/B1_random/result.json")
    episode = json.loads(trace_path.read_text())
    buffer = EvidenceBuffer()
    for view in episode["trace"]:
        buffer.add(StepObservation(
            step=view["step"], image_path=view["image"], sha256=view["sha256"],
            pose=Pose.from_dict(view), action_taken=view.get("action"),
            collided=bool(view.get("collided")), metadata=view.get("metadata", {}),
        ))
    frames = buffer.distinct_frames()[:8]
    assert len(frames) == 8
    question = episode["question"]
    prompt = build_batch_relevance_prompt(question, fallback_target_spec(question), 4)
    chats = []
    for offset in (0, 4):
        content = [
            {"type": "image", "image": str(Path(frame.image_path).resolve())}
            for frame in frames[offset:offset + 4]
        ]
        content.append({"type": "text", "text": prompt})
        chats.append([{"role": "user", "content": content}])
    proc = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True, max_pixels=640 * 360)
    proc.tokenizer.padding_side = "left"
    options = dict(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    singles = [proc.apply_chat_template(chat, **options) for chat in chats]
    batched = proc.apply_chat_template(chats, padding=True, **options)
    verify_prompt = build_verification_prompt(question, fallback_target_spec(question), 4)
    verify_chat = [{"role": "user", "content": chats[0][0]["content"][:-1] + [{"type": "text", "text": verify_prompt}]}]
    verification = proc.apply_chat_template(verify_chat, **options)
    parallel_pixels_equal = all(
        torch.equal(verification[key], singles[0][key]) for key in ("pixel_values", "image_grid_thw")
    )
    assert parallel_pixels_equal

    for i, single in enumerate(singles):
        assert torch.equal(batched["input_ids"][i][batched["attention_mask"][i].bool()], single["input_ids"][0])
    for key in ("pixel_values", "image_grid_thw"):
        assert torch.equal(batched[key], torch.cat([single[key] for single in singles]))
    print("Same unpadded token IDs, pixels, image order and grids.", flush=True)
    if args.inputs_only:
        return

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, device_map={"": "cuda:0"},
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval()

    visual_spans = []
    patch_spans = []
    patch_probe = None
    patch_layer = model.model.visual.patch_embed
    original_patch = patch_layer.forward
    encode_images = model.model.get_image_features

    def measured_patch(hidden_states):
        nonlocal patch_probe
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record()
        result = original_patch(hidden_states)
        after.record()
        patch_spans.append((before, after))
        if patch_probe is None:
            patch_probe = (hidden_states, result)
        return result

    patch_layer.forward = measured_patch
    mode = "off"
    saved = None
    hits = 0

    def measured_vision(pixel_values, image_grid_thw=None):
        nonlocal saved, hits
        if mode == "reuse" and saved is not None:
            previous_pixels, previous_grid, features = saved
            if torch.equal(pixel_values, previous_pixels) and torch.equal(image_grid_thw, previous_grid):
                hits += 1
                return features
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record()
        features = encode_images(pixel_values, image_grid_thw)
        after.record()
        visual_spans.append((before, after))
        if mode == "fill":
            saved = (pixel_values, image_grid_thw, features)
        return features

    model.model.get_image_features = measured_vision

    def generate(group, tokens):
        visual_spans.clear()
        patch_spans.clear()
        group = group.to("cuda:0")
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            ids = model.generate(**group, max_new_tokens=tokens, do_sample=False)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        vision_s = sum(before.elapsed_time(after) for before, after in visual_spans) / 1000
        patch_s = sum(before.elapsed_time(after) for before, after in patch_spans) / 1000
        tokens = ids[:, group.input_ids.shape[1]:].tolist()
        return proc.batch_decode(tokens, skip_special_tokens=True), elapsed, vision_s, tokens, patch_s

    mode = "fill"
    generate(singles[0], 2)
    saved_pixels, saved_grid, saved_features = saved
    one_grid = saved_grid[:1]
    one_size = int(one_grid.prod().item())
    torch.cuda.synchronize()
    single_started = perf_counter()
    with torch.inference_mode():
        one_features = encode_images(saved_pixels[:one_size], one_grid)
    torch.cuda.synchronize()
    single_s = perf_counter() - single_started
    one_image_bitwise_equal = (
        torch.equal(saved_features[0][0], one_features[0][0])
        and all(torch.equal(batch[:len(single)], single)
                for batch, single in zip(saved_features[1], one_features[1]))
    )
    del saved_pixels, saved_grid, saved_features, one_features
    pixels, original_embedding = patch_probe
    weight = patch_layer.proj.weight
    bias = patch_layer.proj.bias
    torch.cuda.synchronize()
    t_linear = perf_counter()
    with torch.inference_mode():
        linear_embedding = torch.nn.functional.linear(
            pixels.reshape(-1, weight[0].numel()).to(dtype=weight.dtype), weight.flatten(1), bias
        )
    torch.cuda.synchronize()
    linear_s = perf_counter() - t_linear
    patch_exact = torch.equal(original_embedding, linear_embedding)
    patch_max_diff = (original_embedding.float() - linear_embedding.float()).abs().max().item()
    del pixels, original_embedding, linear_embedding
    mode = "off"
    verify_original = generate(verification, 220)
    mode = "reuse"
    verify_cached = generate(verification, 220)
    verify_stats = {
        "vision_cache_output_tokens_exact": verify_original[3] == verify_cached[3],
        "vision_cache_hits": hits,
        "vision_uncached_s": verify_original[1],
        "vision_uncached_encoder_s": verify_original[2],
        "vision_reused_s": verify_cached[1],
        "vision_cache_speedup": verify_original[1] / verify_cached[1],
        "original_conv3d_patch_s": verify_original[4],
        "equivalent_patch_linear_probe_s": linear_s,
        "patch_linear_exact": patch_exact,
        "separate_one_image_encoder_s": single_s,
        "separate_one_image_features_bitwise_equal": one_image_bitwise_equal,
        "patch_linear_max_abs_diff": patch_max_diff,
    }
    Path("runs/setup/vision-cache-benchmark.json").write_text(
        json.dumps(verify_stats, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(verify_stats, ensure_ascii=False, indent=2), flush=True)

    mode = "off"
    del saved
    saved = None
    sequential = [generate(single, 96) for single in singles]
    together, batched_s, batched_vision_s, _, _ = generate(batched, 96)
    original = [row[0][0].strip() for row in sequential]
    alternative = [row.strip() for row in together]
    stats = {
        "sequential_s": sum(row[1] for row in sequential), "batch2_s": batched_s,
        "speedup": sum(row[1] for row in sequential) / batched_s,
        "sequential_vision_s": sum(row[2] for row in sequential), "batched_vision_s": batched_vision_s,
        "raw_text_equal": original == alternative,
        "json_equal": [extract_json_object(a) for a in original] == [extract_json_object(a) for a in alternative]
            and all(extract_json_object(a) is not None for a in original + alternative),
        "original": original, "batched": alternative,
    }
    Path("runs/setup/rank-batch-benchmark.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
