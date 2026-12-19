from pathlib import Path
from io import BytesIO
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
import torch
from endoserv.data import rgb
from endoserv.models import read_weights
from endoserv.vendor.model_unet import PTModel
from endoserv.vendor.cyclegan import ResnetGenerator, get_norm_layer


@torch.no_grad()
def main():
    name = "1111_0_16_44_to_0_18_25_crop_new_0_400"
    base = Path("../C3VD_pose_estimation")
    model_dir = base / "tmp" / name / "models/weights_79"
    data = Path("../pytorch-CycleGAN-and-pix2pix/results/cyclegan_animal_trial_all2") / (name + "_all")
    unet = PTModel()
    unet.load_state_dict(read_weights(model_dir / "unet_recon.pth"))
    unet.cuda().eval()
    ids = (base / (name[5:] + "-for-recon.txt")).read_text().splitlines()
    for i in [0, 100, 200, 391]:
        # Source frame 1 maps to export 0.
        q = int(ids[i].split()[1])
        x = rgb(data / "real_A_2" / f"{q:04}.png", (256, 320))
        pred = unet(x[None].cuda())[0].flip(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        expected = np.asarray(Image.open(model_dir / "save_pred" / f"{i:04}.png").convert("RGB"))
        fig = Figure(frameon=False, figsize=(1.6, 1.28))
        ax = fig.subplots()
        ax.imshow(pred)
        ax.axis("off")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        tmp = BytesIO()
        fig.savefig(tmp, format="png", dpi=300, pad_inches=0, facecolor="black", edgecolor="none")
        actual = np.asarray(Image.open(tmp).convert("RGB"))
        diff = abs(actual.astype(float) - expected)
        print("input", q, "export", i, "mean_abs_8bit", diff.mean(), "max", diff.max())
        assert diff.mean() < 1
    cycle = ResnetGenerator(3, 3, norm_layer=get_norm_layer(), n_blocks=9)
    cycle.load_state_dict(
        read_weights(
            "../pytorch-CycleGAN-and-pix2pix/checkpoints/cyclegan_animal_trial_all2/latest_net_G_B.pth"
        )
    )
    cycle.cuda().eval()
    for i in [0, 100, 200, 391]:
        x = rgb(data / "real_B_2" / f"{i:04}.png")
        expected = rgb(data / "fake_A_2" / f"{i:04}.png")
        pred = cycle(x[None].cuda() * 2 - 1)[0].cpu() * 0.5 + 0.5
        print("G_B current versus saved fake_A", i, float((pred - expected).abs().mean()))


if __name__ == "__main__":
    main()
