import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from omnilearn_lightning.diffusion import build_gamma_schedule, forward_step
from omnilearn_lightning.qspace import fluff_in_q_space


def main():
    parser = argparse.ArgumentParser(description="Precompute forward diffusion checkpoints")
    parser.add_argument("--data-file", type=str, required=True,
                        help="Path to p-space .pt file")
    parser.add_argument("--output-dir", type=str, default="../datasets",
                        help="Base output directory")
    # Diffusion schedule (must match training config)
    parser.add_argument("--t-steps", type=int, default=5000)
    parser.add_argument("--gamma-min", type=float, default=0.001)
    parser.add_argument("--gamma-max", type=float, default=0.005)
    parser.add_argument("--t-gaus", type=int, default=100)
    parser.add_argument("--gamma-gaus", type=float, default=0.0001)
    parser.add_argument("--schedule-type", type=str, default="linear",
                        choices=["linear", "geometric", "cosine"])
    # Data augmentation
    parser.add_argument("--fluff-mult", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    # Checkpoint config
    parser.add_argument("--n-checkpoints", type=int, default=100,
                        help="Number of evenly-spaced checkpoints to save")
    parser.add_argument("--chunk-size", type=int, default=10000,
                        help="Events per chunk during precomputation (controls memory)")
    args = parser.parse_args()
-
    data_stem = os.path.splitext(os.path.basename(args.data_file))[0]
    out_name = f"{data_stem}_T{args.t_steps}_tgaus{args.t_gaus}_fluff{args.fluff_mult}"
    out_dir = os.path.join(args.output_dir, out_name)
    os.makedirs(out_dir, exist_ok=True)

    metadata_path = os.path.join(out_dir, "metadata.pt")
    if os.path.exists(metadata_path):
        print(f"Precomputed data already exists at {out_dir}")
        print("Delete the directory to recompute.")
        return

    print(f"Loading p-space data from {args.data_file}")
    pspace = torch.load(args.data_file, map_location="cpu", weights_only=True).float()
    print(f"  p-space shape: {pspace.shape}")

    print(f"Converting to q-space (fluff_mult={args.fluff_mult}, seed={args.seed})")
    Q0 = fluff_in_q_space(args.fluff_mult, pspace, seed=args.seed)
    N = Q0.shape[0]
    n_particles = Q0.shape[1]
    print(f"  Q0 shape: {Q0.shape}")

    gammas = build_gamma_schedule(
        t_steps=args.t_steps,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max,
        schedule_type=args.schedule_type,
        t_gaus=args.t_gaus,
        gamma_gaus=args.gamma_gaus,
    )
    T = len(gammas)

    stride = T // args.n_checkpoints
    # Steps: [0, stride, 2*stride, ..., T]
    checkpoint_steps = list(range(0, T, stride))
    if checkpoint_steps[-1] != T:
        checkpoint_steps.append(T)
    n_ckpts = len(checkpoint_steps)
    print(f"  {n_ckpts} checkpoints at stride={stride}: {checkpoint_steps[:5]}...{checkpoint_steps[-3:]}")

    ckpt_path = os.path.join(out_dir, "Q_checkpoints.npy")
    shape = (n_ckpts, N, n_particles, 3)
    total_bytes = np.prod(shape) * 4
    print(f"  Creating memmap: shape={shape}, size={total_bytes / 1e9:.1f} GB")
    Q_mm = np.memmap(ckpt_path, dtype="float32", mode="w+", shape=shape)

    Q_mm[0] = Q0.numpy()
    Q_mm.flush()

    chunk_size = args.chunk_size
    n_chunks = (N + chunk_size - 1) // chunk_size
    print(f"  Processing {N} events in {n_chunks} chunks of {chunk_size}")

    for c in range(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, N)
        Q_chunk = Q0[start:end].clone()

        ckpt_write_idx = 1  # next checkpoint to write (0 already written)
        for s in tqdm(range(T), desc=f"Chunk {c+1}/{n_chunks}", leave=False):
            noscore = s < args.t_gaus
            Q_chunk, _ = forward_step(Q_chunk, gammas[s], noscore=noscore)

            if ckpt_write_idx < n_ckpts and (s + 1) == checkpoint_steps[ckpt_write_idx]:
                Q_mm[ckpt_write_idx, start:end] = Q_chunk.numpy()
                ckpt_write_idx += 1

        Q_mm.flush()

    metadata = {
        "gammas": gammas,
        "t_gaus": args.t_gaus,
        "checkpoint_steps": checkpoint_steps,
        "N": N,
        "n_particles": n_particles,
        "T": T,
        "data_file": os.path.abspath(args.data_file),
        "fluff_mult": args.fluff_mult,
        "seed": args.seed,
        "n_checkpoints": args.n_checkpoints,
    }
    torch.save(metadata, metadata_path)

    print(f"\nPrecomputation complete!")
    print(f"  Output: {out_dir}")
    print(f"  Checkpoints: {ckpt_path} ({total_bytes / 1e9:.1f} GB)")
    print(f"  Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
