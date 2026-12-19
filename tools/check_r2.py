import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from endoserv.retrieval import GlobalBranch
from endoserv.models import read_weights
from endoserv.data import rgb


def main():
    sys.path.insert(0, str(Path("../R2Former").resolve()))
    from model.Deit import deit_small_distilled_patch16_224

    original = deit_small_distilled_patch16_224(pretrained=False, img_size=(480, 640), num_classes=256)
    original.load_state_dict(read_weights("r2_backbone.pt"))
    original.eval()
    recovered = GlobalBranch("r2_backbone.pt").eval()
    files = sorted(Path("scratch/c3vd/test/rgb").glob("*.png"))
    assert files
    with torch.no_grad():
        x = torch.stack([rgb(f, (480, 640)) for f in files])
        y = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        ours = recovered(x)
        reference = original(y)
        print(
            "descriptor shape",
            ours.shape,
            "max diff",
            (ours - reference).abs().max().item(),
            "min cosine",
            F.cosine_similarity(ours, reference).min().item(),
        )
        torch.testing.assert_close(ours, reference, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    main()
