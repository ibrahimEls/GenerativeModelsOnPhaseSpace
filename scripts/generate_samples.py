import argparse
import os

import torch

from omnilearn_lightning.model import PETLightning


def main():
    parser = argparse.ArgumentParser(description="Generate samples from trained diffusion model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--save-path", type=str, required=True, help="Path to save generated .pt file")
    parser.add_argument("--n-samples", type=int, required=True, help="Total number of samples to generate")
    parser.add_argument("--batch-size", type=int, default=5000, help="Batch size for generation (adjust to GPU memory)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model
    model = PETLightning.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model = model.to(device).eval()

    diffusion_mode = getattr(model, "diffusion_mode",
                             model.hparams.get("diffusion_mode", "qspace"))

    print(f"Model hparams:")
    for k, v in sorted(model.hparams.items()):
        print(f"  {k}: {v}")
    print(f"\nDiffusion mode: {diffusion_mode}")
    print(f"Generating {args.n_samples} samples in batches of {args.batch_size}...")

    n_batches = (args.n_samples + args.batch_size - 1) // args.batch_size
    all_P = []

    for b in range(n_batches):
        start = b * args.batch_size
        end = min(start + args.batch_size, args.n_samples)
        batch_n = end - start
        print(f"\nBatch {b+1}/{n_batches}: {batch_n} events")

        P_batch = model.generate(
            n_samples=batch_n,
            device=device,
            seed=args.seed + b,
            verbose=True,
        )
        all_P.append(P_batch.cpu())

    P_gen = torch.cat(all_P, dim=0)

    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    torch.save(P_gen, args.save_path)
    print(f"\nSaved {P_gen.shape} to {args.save_path}")
    print(f"Total energy (mean): {torch.linalg.norm(P_gen, dim=-1).sum(dim=1).mean():.4f}")


if __name__ == "__main__":
    main()
