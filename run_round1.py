"""Launch paired VisA -> MVTec experiments using the current Python environment."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parent
VARIANTS = ("baseline", "dual_v1", "single_lora")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnose", "smoke", "train"))
    parser.add_argument("--data", required=True, type=Path, help="Parent of VisA and MVTec")
    parser.add_argument("--clip", required=True, type=Path, help="Local ViT-L-14-336px.pt")
    parser.add_argument("--v1", type=Path, help="Historical dual V1 moe_epoch_20.pth for diagnose")
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--variant", choices=VARIANTS, help="Default: run A, C, B in sequence")
    parser.add_argument("--output", type=Path, default=PROJECT / "ckpt" / "round1")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without starting jobs")
    args = parser.parse_args()
    if args.stage == "diagnose" and (args.v1 is None or args.variant is not None):
        parser.error("diagnose requires --v1 and always uses dual_v1")
    env = dict(os.environ, MOECLIP_DATA_ROOT=str(args.data.resolve()),
               MOECLIP_CLIP_WEIGHT=str(args.clip.resolve()), PYTHONHASHSEED=str(args.seed))
    if not args.dry_run:
        required = [args.data / "MVTec", args.clip]
        required.append(args.v1 if args.stage == "diagnose" else args.data / "VisA")
        for path in required:
            if not path.exists():
                parser.error(f"Missing input: {path}")

    def run(script, *options):
        command = [sys.executable, str(PROJECT / script), *map(str, options)]
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=PROJECT, env=env, check=True)

    output = args.output.resolve() / args.stage / f"seed_{args.seed}"
    if args.stage == "diagnose":
        for weight in ("0.1", "0"):
            run("test.py", "--dataset", "MVTec", "--seed", args.seed, "--text_variant", "dual_v1",
                "--text_adapt_weight", weight, "--checkpoint", args.v1.resolve(),
                "--expect_epoch", 20, "--save_path", output / f"weight_{weight}")
        return

    smoke = args.stage == "smoke"
    epochs = 1 if smoke else 20
    flags = ["--smoke"] if smoke else []
    for variant in ([args.variant] if args.variant else VARIANTS):
        directory = output / variant
        common = ["--text_variant", variant, "--seed", args.seed]
        if not args.dry_run and directory.exists() and any(directory.iterdir()):
            parser.error(f"Run directory already contains files: {directory}. Choose a fresh --output, or select an unrun --variant.")
        run("train.py", *common, "--dataset", "VisA", "--lr", "0.00005", "--epoch", epochs,
            "--image_batch_size", 2, "--save_path", directory, *flags)
        run("test.py", *common, "--dataset", "MVTec", "--checkpoint", directory / f"moe_epoch_{epochs}.pth",
            "--expect_epoch", epochs, "--save_path", directory / "MVTec", *flags)


if __name__ == "__main__":
    main()
