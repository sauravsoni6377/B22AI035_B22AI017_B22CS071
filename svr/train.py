"""Training loop for MicroTDNN with ECAPA KD + AAM-Softmax."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from svr.dataset import SpeakerDataset
from svr.evaluate import evaluate_on_trials
from svr.features import LogMel, SpecAugment
from svr.losses import AAMSoftmax, kd_cosine_loss
from svr.models.student import MicroTDNN
from svr.models.teacher import TeacherECAPA
from svr.utils import count_parameters, get_device, load_checkpoint, save_checkpoint, set_seed, setup_logger


def load_config(path: str) -> SimpleNamespace:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)


def subset_by_speakers(dataset: SpeakerDataset, n_speakers: int) -> Subset:
    """Restrict dataset to a speaker subset — used by the sanity-check run."""
    keep = set(list(dataset.speaker_to_idx.keys())[:n_speakers])
    mask = dataset.df["speaker_id"].astype(str).isin(keep)
    indices = mask[mask].index.tolist()
    dataset.df = dataset.df.loc[indices].reset_index(drop=True)
    dataset.speaker_to_idx = {s: i for i, s in enumerate(sorted(keep))}
    dataset.n_speakers = len(dataset.speaker_to_idx)
    return dataset


def train(cfg_path: str, epochs: Optional[int] = None, max_speakers: Optional[int] = None,
          resume: Optional[str] = None, run_name: str = "run"):
    cfg = load_config(cfg_path)
    if epochs is not None:
        cfg.epochs = epochs

    set_seed(cfg.seed)
    device = get_device()
    log = setup_logger("train", f"logs/{run_name}.log")
    log.info(f"device: {device}")
    log.info(f"config: {vars(cfg)}")

    train_ds = SpeakerDataset(cfg.train_manifest, chunk_sec=cfg.chunk_sec,
                              sample_rate=cfg.sample_rate, training=True)
    if max_speakers:
        subset_by_speakers(train_ds, max_speakers)
    log.info(f"train set: {len(train_ds)} utts, {train_ds.n_speakers} speakers")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              shuffle=True, num_workers=2, pin_memory=False,
                              drop_last=True)

    logmel = LogMel(sample_rate=cfg.sample_rate, n_fft=512,
                    win_length=cfg.win_length, hop_length=cfg.hop_length,
                    n_mels=cfg.n_mels).to(device)
    specaug = SpecAugment().to(device)
    student = MicroTDNN(n_mels=cfg.n_mels, channels=cfg.student_channels,
                        emb_dim=cfg.emb_dim).to(device)
    head = AAMSoftmax(cfg.emb_dim, train_ds.n_speakers,
                      margin=cfg.aam_margin, scale=cfg.aam_scale).to(device)
    proj = nn.Linear(cfg.emb_dim, 192).to(device)
    teacher = TeacherECAPA(device=device)  # runs on CPU when device is mps

    log.info(f"student params: {count_parameters(student):,}")

    params = list(student.parameters()) + list(head.parameters()) + list(proj.parameters())
    optim = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg.epochs)

    start_epoch = 0
    best_eer = float("inf")
    if resume and Path(resume).exists():
        log.info(f"resuming from {resume}")
        ckpt = load_checkpoint(resume, student, optim, map_location=str(device))
        start_epoch = int(ckpt["epoch"]) + 1
        best_eer = float(ckpt.get("extra", {}).get("best_eer", float("inf")))
        for _ in range(start_epoch):
            sched.step()

    for epoch in range(start_epoch, cfg.epochs):
        student.train(); specaug.train(); head.train()
        epoch_loss = 0.0
        n = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for wav, labels in pbar:
            wav = wav.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            feats = specaug(logmel(wav))

            with torch.no_grad():
                t_emb = teacher.embed(wav)

            s_emb = student(feats)
            ce, _ = head(s_emb, labels)
            kd = kd_cosine_loss(s_emb, t_emb, proj)
            loss = cfg.alpha * ce + cfg.beta * kd

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            optim.step()

            epoch_loss += loss.item() * wav.size(0)
            n += wav.size(0)
            pbar.set_postfix(ce=f"{ce.item():.3f}", kd=f"{kd.item():.3f}")

        sched.step()
        avg = epoch_loss / max(n, 1)
        log.info(f"epoch {epoch}: avg loss = {avg:.4f}")
        save_checkpoint(student, optim, epoch, f"checkpoints/epoch_{epoch}.pt",
                        extra={"best_eer": best_eer})

        if Path(cfg.trials_file).exists() and (epoch + 1) % cfg.eval_every == 0:
            student.eval()
            eer, mindcf = evaluate_on_trials(student, lambda w: logmel(w),
                                             cfg.trials_file, device, is_teacher=False)
            log.info(f"epoch {epoch}: EER = {eer*100:.2f}% minDCF = {mindcf:.3f}")
            if eer < best_eer:
                best_eer = eer
                save_checkpoint(student, optim, epoch, "checkpoints/best.pt",
                                extra={"best_eer": best_eer, "mindcf": mindcf})
                log.info(f"new best EER: {best_eer*100:.2f}%")

    log.info(f"training done. best EER = {best_eer*100:.2f}%")
    summary = {"best_eer": best_eer, "epochs": cfg.epochs, "n_speakers": train_ds.n_speakers}
    Path("results").mkdir(exist_ok=True)
    with open(f"results/train_summary_{run_name}.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-speakers", type=int, default=None,
                    help="subsample training speakers (sanity check)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-name", default="run")
    args = ap.parse_args()
    train(args.config, epochs=args.epochs, max_speakers=args.max_speakers,
          resume=args.resume, run_name=args.run_name)
