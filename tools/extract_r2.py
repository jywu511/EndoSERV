from pathlib import Path
import argparse
import torch

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--trusted",
        action="store_true",
        required=True,
        help="Only for trusted pickle files containing NumPy training metadata",
    )
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    branch = {k.split("backbone.", 1)[1]: v for k, v in state.items() if "backbone." in k}
    assert branch["pos_embed"].shape == (1, 1202, 384)
    with args.output.open("xb") as f:
        torch.save(branch, f)
