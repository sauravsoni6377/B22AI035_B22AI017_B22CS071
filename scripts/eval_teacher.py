"""Evaluate the frozen teacher on the LibriSpeech-derived trial list (sanity check)."""
import json
from pathlib import Path

from svr.evaluate import evaluate_on_trials
from svr.models.teacher import TeacherECAPA
from svr.utils import get_device


def main():
    device = get_device()
    teacher = TeacherECAPA(device=device)
    trials = "data/manifests/trials.txt"
    eer, mindcf = evaluate_on_trials(teacher, None, trials, device, is_teacher=True)
    print(f"teacher EER    : {eer*100:.2f}%")
    print(f"teacher minDCF : {mindcf:.3f}")
    Path("results").mkdir(exist_ok=True)
    with open("results/teacher_trial_eval.json", "w") as f:
        json.dump({"eer": eer, "mindcf": mindcf}, f, indent=2)


if __name__ == "__main__":
    main()
