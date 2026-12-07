from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cflaua.cache import build_arbitration_cache
from cflaua.data import load_processed_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Build aligned OOF/final expert cache for UAER.")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--text_oof_root")
    parser.add_argument("--av_oof_root")
    parser.add_argument("--text_final_root", required=True)
    parser.add_argument("--av_final_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--train_cache_mode", choices=["oof", "in_sample"], default="oof")
    args = parser.parse_args()
    if args.train_cache_mode == "oof" and (not args.text_oof_root or not args.av_oof_root):
        parser.error("OOF cache mode requires --text_oof_root and --av_oof_root")
    build_arbitration_cache(
        load_processed_data(args.data_path), args.text_oof_root, args.av_oof_root,
        args.text_final_root, args.av_final_root, args.output_dir, args.num_folds,
        args.batch_size, args.num_workers, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        args.train_cache_mode,
    )


if __name__ == "__main__":
    main()
