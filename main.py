import argparse
from uw_recon.pipeline import ReconstructionPipeline
from uw_recon.config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Underwater Stereo + SPAD LiDAR Real-Time Reconstruction")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    pipeline = ReconstructionPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()