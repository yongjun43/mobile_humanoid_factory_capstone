from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path.home() / "mobile_humanoid_factory_capstone"
RGB_DIR = PROJECT_ROOT / "outputs" / "rgb"
EDGE_DIR = PROJECT_ROOT / "outputs" / "edge"
EDGE_DIR.mkdir(parents=True, exist_ok=True)


def simple_edge(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.float32)

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)

    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]

    mag = np.sqrt(gx * gx + gy * gy)
    mag = mag / (mag.max() + 1e-6) * 255.0
    return mag.astype(np.uint8)


def main():
    files = sorted(RGB_DIR.glob("open_asset_frame_*.png"))

    if not files:
        raise FileNotFoundError(f"No open_asset_frame_*.png found in {RGB_DIR}")

    for i, path in enumerate(files):
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img)

        gray = (
            0.299 * arr[:, :, 0]
            + 0.587 * arr[:, :, 1]
            + 0.114 * arr[:, :, 2]
        ).astype(np.uint8)

        edge = simple_edge(gray)
        out = EDGE_DIR / path.name.replace("open_asset_frame", "edge_frame")
        Image.fromarray(edge).save(out)

        if i % 20 == 0:
            print(f"[EDGE] {out}")

    print(f"[DONE] Edge frames saved: {EDGE_DIR}")
    print(f"[DONE] Count: {len(files)}")


if __name__ == "__main__":
    main()
