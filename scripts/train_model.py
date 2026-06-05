"""Train the landscape image classifier and save to data/models/."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.image_classifier import train_and_save


def main() -> None:
    parser = argparse.ArgumentParser(description="Train landscape classifier")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    args = parser.parse_args()

    print(f"Training for {args.epochs} epochs (batch_size={args.batch_size})...")
    path = train_and_save(epochs=args.epochs, batch_size=args.batch_size)
    print(f"Model saved to {path}")


if __name__ == "__main__":
    main()
