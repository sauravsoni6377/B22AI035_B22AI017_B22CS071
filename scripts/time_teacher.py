"""Quick CPU timing test for teacher throughput at various batch sizes."""
import time
import torch
from svr.models.teacher import TeacherECAPA


def main():
    teacher = TeacherECAPA(device="cpu")
    for bs in [8, 12, 16, 20, 24]:
        wav = torch.randn(bs, 48000)
        # warmup
        teacher.embed(wav)
        t0 = time.perf_counter()
        for _ in range(3):
            teacher.embed(wav)
        dt = (time.perf_counter() - t0) / 3
        print(f"bs={bs:3d}: {dt:.2f} s/batch, {bs/dt:.1f} utts/s")


if __name__ == "__main__":
    main()
