"""Run one 20-action question-guided OpenEQA episode with local MLX and Habitat."""
import argparse
import json
import re
import subprocess
import time
import uuid
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from habitat_paired_pilot import BUDGET, RECOVERY_CONTROLS, normalize_prediction
from hm3d_memory import MAX_CHARS
from run_b0 import sha256_file
from run_b1_random import select_frame_steps

PREFIX = "C6_STEP "
OPPOSITE_TURNS = {"RotateLeft": "RotateRight", "RotateRight": "RotateLeft"}


def read_step(worker):
    while True:
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f"Habitat worker stopped with exit code {worker.poll()}")
        if line.startswith(PREFIX):
            return json.loads(line[len(PREFIX):])


def infer(model, processor, config, prompt, images):
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    formatted = apply_chat_template(processor, config, prompt, num_images=len(images))
    response = generate(model, processor, formatted, image=[str(p) for p in images],
                        temperature=0, seed=0, max_tokens=96, verbose=False)
    return response.text.strip(), round(response.peak_memory, 3)


def parse_action(raw):
    """Accept one explicit whitelisted action, including common JSON wrappers."""
    candidate = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate,
                         flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()

    def canonical(value):
        if not isinstance(value, str):
            return None
        normalized = re.sub(r"[\s_-]", "", value).casefold()
        return next((name for name in RECOVERY_CONTROLS if name.casefold() == normalized), None)

    try:
        decoded = json.loads(candidate)
    except json.JSONDecodeError:
        decoded = None
    if isinstance(decoded, dict):
        return canonical(decoded.get("action")), "json"
    if isinstance(decoded, str):
        return canonical(decoded), "json_string"

    objects = re.findall(r"\{[^{}]*\}", candidate)
    if len(objects) == 1:
        try:
            decoded = json.loads(objects[0])
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            return canonical(decoded.get("action")), "embedded_json"
    if len(objects) > 1:
        return None, "ambiguous"

    explicit = re.fullmatch(r"(?:action\s*[:=]\s*)?['\"`]?\s*"
                            r"(MoveAhead|RotateLeft|RotateRight|Move Ahead|Rotate Left|Rotate Right)"
                            r"\s*['\"`]?\s*\.?", candidate, flags=re.IGNORECASE)
    if explicit:
        return canonical(explicit.group(1)), "action_text"
    return None, "missing_action"


def choose_action(proposed, previous_collision, turn_streak, *, recovery_turn=None):
    """Apply collision recovery and limit consecutive turns while allowing model steering."""
    if previous_collision:
        if proposed in ("RotateLeft", "RotateRight"):
            return proposed, "model_after_collision"
        return "RotateRight", "collision_recovery"
    if turn_streak >= 2:
        return "MoveAhead", "turn_limit"
    if proposed in OPPOSITE_TURNS and proposed == OPPOSITE_TURNS.get(recovery_turn):
        return "MoveAhead", "avoid_collision_reversal"
    if proposed is not None:
        return proposed, "model"
    return "MoveAhead", "missing_action_fallback"


def make_answer_prompt(question):
    return ("Use only these four photographs in order. Answer briefly in English. "
            "If evidence is insufficient, answer unknown and give frame 0. "
            'Return JSON only: {"answer":"...","frame":0}. Question: ' + question)


def make_numbered_answer_prompt(question, visual_instruction=""):
    return (
        "Use only these four photographs. Count them in input order: first=1, second=2, third=3, fourth=4. "
        "Answer briefly in English. " + visual_instruction +
        "For a supported answer, report the number 1, 2, 3, or 4 of the single photograph that shows the evidence. "
        'If evidence is insufficient, answer "unknown" and use frame 0. '
        'Return JSON with the keys "answer" (string) and "frame" (integer). Question: ' + question
    )


@contextmanager
def habitat_worker(scene, run, *, start_pose=None, initial_rgb=None, budget=BUDGET):
    habitat_python = Path("runs/habitat-env/bin/python").resolve(strict=True)
    command = [str(habitat_python), "-u", "scripts/habitat_step_worker.py",
               "--scene", str(scene), "--run", str(run)]
    if start_pose is not None:
        command.extend(("--start-pose", str(start_pose)))
    if initial_rgb is not None:
        command.extend(("--initial-rgb", str(initial_rgb)))
    if budget != BUDGET:
        command.extend(("--budget", str(budget)))
    with (run.parent / (run.name + "-worker.log")).open("x") as log:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=log, text=True, bufsize=1) as worker:
            try:
                yield worker
                worker.stdin.close()
                if worker.wait(timeout=30):
                    raise RuntimeError("Worker failed after the final step")
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()


def send_action(worker, action, step):
    worker.stdin.write(json.dumps({"action": action}) + "\n")
    worker.stdin.flush()
    observation = read_step(worker)
    if observation["step"] != step:
        raise RuntimeError("Worker step mismatch")
    return observation


def explore(worker, run, question, predict, *, avoid_collision_reversal=False, memory=None):
    decisions = []
    current = read_step(worker)
    if current["step"] != 0:
        raise RuntimeError("Worker did not start at step zero")
    for step in range(1, BUDGET + 1):
        image = Path(current["image"])
        if sha256_file(image) != current["sha256"]:
            raise RuntimeError("Observation differs from worker manifest")
        previous_collision = current["collided"] is True
        turn_streak = 0
        for previous in reversed(decisions):
            if previous["action"] not in ("RotateLeft", "RotateRight"):
                break
            turn_streak += 1
        feedback = "The last move collided. " if previous_collision else ""
        prompt = ("Explore this home to find visual evidence for the question. "
                  "Decide the next action using this camera image. "
                  f"{feedback}Action {step} of 20. "
                  "Available actions are MoveAhead (0.25 m), RotateLeft (90 degrees), "
                  "and RotateRight (90 degrees). Search for a likely room or opening. "
                  "Choose an action even when the target is not visible. "
                  "Do not answer the question yet. ")
        memory_fields = {}
        if memory is None:
            prompt += 'Output only one JSON object such as {"action":"MoveAhead"}. '
            prompt += f"Question: {question}"
        else:
            memory_fields["memory_before"] = memory.notes.copy()
            notes = "\n".join(f"- Step {note['step']}: {note['note']}" for note in memory.notes)
            prompt += (
                f"Question: {question}\nPast notes (for navigation):\n{notes or '(none yet)'}\n"
                'Return one JSON object with "action" and "observation". '
                'For "action", use exactly "MoveAhead", "RotateLeft", or "RotateRight". Use the name alone. '
                'For "observation", name one new visible object or detail from the current photo in 3 to 8 words, '
                f'up to {MAX_CHARS} characters. If there is no new visible detail, use "".'
            )
        raw, peak = predict(prompt, [image])
        if memory is not None:
            memory_fields["memory_added"] = memory.observe(raw, current["step"], current["sha256"])
        proposed, parse_source = parse_action(raw)
        recovery_turn = None
        if avoid_collision_reversal and decisions and decisions[-1]["previous_collision"]:
            recovery_turn = decisions[-1]["action"]
        action, decision_reason = choose_action(
            proposed, previous_collision, turn_streak, recovery_turn=recovery_turn
        )
        next_observation = send_action(worker, action, step)
        decisions.append(dict(step=step, observed_image=image.name,
                              observed_sha256=current["sha256"], prompt=prompt,
                              raw=raw, proposed_action=proposed, parse_source=parse_source,
                              action=action, decision_reason=decision_reason,
                              previous_collision=previous_collision, peak_gb=peak,
                              result_collision=next_observation["collided"], **memory_fields))
        (run / "decisions.json").write_text(json.dumps(decisions, indent=2) + "\n")
        current = next_observation
    return decisions


def main():
    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--question-id", type=uuid.UUID, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw/route-a/open-eqa-v0.json"))
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-2b-instruct-4bit"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--avoid-collision-reversal", action="store_true",
                        help="After turning away from a collision, try the new heading before reversing.")
    args = parser.parse_args()
    scene = args.scene.resolve(strict=True)
    rows = json.loads(args.data.read_text())
    questions = [r["question"] for r in rows if r["question_id"] == str(args.question_id)
                 and r["episode_history"].startswith("hm3d-v0/")
                 and r["episode_history"].rsplit("-", 1)[-1] == scene.name.split(".")[0]]
    if len(questions) != 1:
        parser.error("Question must match one HM3D scene")
    if args.run.exists():
        parser.error("Choose a new run directory")
    model, processor = load(str(args.model.resolve()))
    config = load_config(str(args.model.resolve()))
    started = time.perf_counter()

    def predict(prompt, images):
        return infer(model, processor, config, prompt, images)

    with habitat_worker(scene, args.run) as worker:
        decisions = explore(worker, args.run, questions[0], predict,
                            avoid_collision_reversal=args.avoid_collision_reversal)
    trace = json.loads((args.run / "trace.json").read_text())
    steps = select_frame_steps(BUDGET)
    selected = [args.run / trace["frames"][i]["image"] for i in steps]
    raw, peak = infer(model, processor, config, make_answer_prompt(questions[0]), selected)
    answer, frame, valid = normalize_prediction(raw, len(selected))
    result = dict(question_id=str(args.question_id), question=questions[0], scene=scene.name,
                  model=str(args.model), model_weights_sha256=sha256_file(args.model / "model.safetensors"),
                  mlx_vlm_version=version("mlx-vlm"), budget=BUDGET, actions_used=len(decisions),
                  navigation_policy="avoid_collision_reversal" if args.avoid_collision_reversal else "v2",
                  selected_steps=steps, answer=answer, raw=raw, valid_answer_json=valid,
                  cited_step=steps[frame - 1] if valid and frame else None,
                  parsed_model_action_count=sum(d["proposed_action"] is not None for d in decisions),
                  executed_model_action_count=sum(d["decision_reason"].startswith("model") for d in decisions),
                  final_peak_gb=peak, elapsed_s=round(time.perf_counter() - started, 3),
                  trace_sha256=sha256_file(args.run / "trace.json"))
    (args.run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
