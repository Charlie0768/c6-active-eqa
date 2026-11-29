"""Render a human-directed HM3D route and test one full couch view with the B2 reader."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from habitat_paired_pilot import BUDGET, RECOVERY_CONTROLS, normalize_prediction
from run_b0 import sha256_file
from run_b1_random import select_frame_steps
from run_b2_habitat import infer, make_answer_prompt

SCENE = "GLAQ4DNUx5U.basis.glb"
QUESTION_ID = "91a12c51-1ca0-4651-902a-c5aaeb62534f"
CONTROLS = {
    **RECOVERY_CONTROLS,
    "AimRight": ("turn_right", 25),
    "AimLeft": ("turn_left", 10),
    "LookDown": ("look_down", 18),
    "LookDownMore": ("look_down", 8),
}
ROUTE = (
    ("RotateRight",) * 2 + ("MoveAhead",) * 12 + ("RotateLeft",) * 2
    + ("AimRight", "LookDown", "AimLeft", "LookDownMore")
)


def render(args):
    import habitat_sim as hs

    from habitat_smoke import CAMERA_SHAPE, camera_config

    scene = args.scene.resolve(strict=True)
    if scene.name != SCENE:
        raise ValueError("This fixed route is for the registered HM3D house")
    if len(ROUTE) > BUDGET:
        raise ValueError("The reference route exceeds the action budget")
    navmesh = scene.with_suffix(".navmesh").resolve(strict=True)
    args.run.mkdir(parents=True, exist_ok=False)
    action_space = {action: hs.agent.ActionSpec(name, hs.agent.ActuationSpec(amount))
                    for action, (name, amount) in CONTROLS.items()}
    frames = []
    with hs.Simulator(camera_config(scene, action_space)) as sim:
        if not sim.pathfinder.load_nav_mesh(str(navmesh)):
            raise RuntimeError("Cannot load navigation mesh")
        sim.pathfinder.seed(17)
        start = hs.AgentState()
        start.position = sim.pathfinder.get_random_navigable_point()
        agent = sim.get_agent(0)
        agent.set_state(start)
        for step, action in enumerate((None, *ROUTE)):
            obs = sim.get_sensor_observations() if step == 0 else sim.step(action)
            rgb = obs["rgb"][:, :, :3]
            if rgb.shape != (*CAMERA_SHAPE, 3):
                raise RuntimeError(f"Unexpected RGB dimensions at step {step}")
            image = args.run / f"step-{step:02d}.png"
            Image.fromarray(rgb).save(image)
            state = agent.get_state()
            frames.append({
                "step": step, "image": image.name, "sha256": sha256_file(image), "action": action,
                "collided": None if step == 0 else bool(obs["collided"]),
                "position": state.position.tolist(), "rotation_wxyz": state.rotation.components.tolist(),
                "camera_rotation_wxyz": state.sensor_states["rgb"].rotation.components.tolist(),
            })
    trace = {"scene": scene.name, "start_seed": 17, "controller": "human_scripted",
             "controls": CONTROLS, "actions_used": len(ROUTE), "frames": frames}
    (args.run / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")


def answer_prompts(question):
    numbered_intro = (
        "Use only these four photographs. Count them in input order: first=1, second=2, third=3, fourth=4. "
        "Answer briefly in English. "
    )
    numbered_rule = (
        "For a supported answer, report the number 1, 2, 3, or 4 of the single photograph that shows the evidence. "
        'If evidence is insufficient, answer "unknown" and use frame 0. '
        'Return JSON with the keys "answer" (string) and "frame" (integer). Question: '
    )
    outline_rule = (
        "For the shape, first find a photograph showing both ends of the couch. "
        "Trace the visible seating outline from one end through the middle to the other end. "
        "Use the overall outline to name the shape. "
    )
    return {
        "original": make_answer_prompt(question),
        "numbered": numbered_intro + numbered_rule + question,
        "outline": numbered_intro + outline_rule + numbered_rule + question,
    }


def answer(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    baseline_result = json.loads((args.baseline / "result.json").read_text())
    baseline_trace_path = args.baseline / "trace.json"
    manual_trace_path = args.manual / "trace.json"
    manual_trace = json.loads(manual_trace_path.read_text())
    weights_hash = sha256_file(args.model / "model.safetensors")
    mlx_version = version("mlx-vlm")
    if (baseline_result["question_id"] != QUESTION_ID or baseline_result["scene"] != SCENE
            or manual_trace["scene"] != SCENE or sha256_file(baseline_trace_path) != baseline_result["trace_sha256"]
            or weights_hash != baseline_result["model_weights_sha256"]
            or mlx_version != baseline_result["mlx_vlm_version"]):
        raise ValueError("Question, traces or model configuration do not match the registered B2 run")
    baseline = json.loads(baseline_trace_path.read_text())["frames"]
    manual = manual_trace["frames"]
    if baseline[0]["sha256"] != manual[0]["sha256"]:
        raise ValueError("The two routes must use the same start image")
    steps = select_frame_steps(BUDGET)
    if baseline_result["selected_steps"] != steps:
        raise ValueError("Baseline must be the original B2 four-frame selection")
    if not 1 <= args.full_step < len(manual):
        raise ValueError("--full-step must identify a recorded manual-route observation")
    original = [(args.baseline, baseline[step]) for step in steps]
    full_view = (args.manual, manual[args.full_step])
    distractors = [original[index] for index in (0, 1, 3)]
    conditions = {
        "original_partial": original,
        "full_slot_3": [*distractors[:2], full_view, distractors[2]],
        "full_slot_2": [distractors[0], full_view, *distractors[1:]],
    }
    for run, frame in [*original, full_view]:
        path = run / frame["image"]
        if sha256_file(path) != frame["sha256"]:
            raise ValueError(f"RGB differs from recorded hash in {path}")
        with Image.open(path) as image:
            if image.size != (960, 540):
                raise ValueError(f"RGB does not match the baseline resolution in {path}")

    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    model, processor = load(str(args.model.resolve()))
    config = load_config(str(args.model.resolve()))
    question = baseline_result["question"]
    prompts = answer_prompts(question) if args.compare_prompts else {"original": make_answer_prompt(question)}
    rows = []
    for variant, prompt in prompts.items():
        for name, inputs in conditions.items():
            paths = [run / frame["image"] for run, frame in inputs]
            raw, _ = infer(model, processor, config, prompt, paths)
            prediction, frame, valid = normalize_prediction(raw, len(paths))
            row = {
                "condition": name, "image_paths": [str(path) for path in paths],
                "image_hashes": [item["sha256"] for _, item in inputs],
                "raw": raw, "answer": prediction, "valid_json": valid,
                "cited_frame": frame, "cited_path": str(paths[frame - 1]) if valid and frame else None,
            }
            if args.compare_prompts:
                row["prompt_variant"] = variant
            rows.append(row)
    report = {"question_id": QUESTION_ID, "prompt": prompts["original"], "model_weights_sha256": weights_hash,
              "mlx_vlm_version": mlx_version, "manual_trace_sha256": sha256_file(manual_trace_path),
              "baseline_trace_sha256": baseline_result["trace_sha256"], "conditions": rows}
    if args.compare_prompts:
        report["prompt_variants"] = prompts
    with args.output.open("x") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    render_mode = modes.add_parser("render", help="Record the fixed route in Habitat")
    render_mode.add_argument("--scene", required=True, type=Path)
    render_mode.add_argument("--run", required=True, type=Path)
    render_mode.set_defaults(run_mode=render)
    answer_mode = modes.add_parser("answer", help="Compare the verified full view and the original four images")
    answer_mode.add_argument("--baseline", required=True, type=Path)
    answer_mode.add_argument("--manual", required=True, type=Path)
    answer_mode.add_argument("--full-step", required=True, type=int)
    answer_mode.add_argument("--output", required=True, type=Path)
    answer_mode.add_argument("--model", type=Path, default=Path("models/qwen3-vl-2b-instruct-4bit"))
    answer_mode.add_argument("--compare-prompts", action="store_true",
                             help="Run the original, explicitly numbered, and outline prompts on the same images")
    answer_mode.set_defaults(run_mode=answer)
    args = parser.parse_args()
    args.run_mode(args)


if __name__ == "__main__":
    main()
