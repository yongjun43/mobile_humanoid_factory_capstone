from pathlib import Path
import argparse
import subprocess
import json
from PIL import Image, ImageFilter, ImageOps

ROOT = Path.home() / "mobile_humanoid_factory_capstone"


def make_edge(img):
    gray = ImageOps.grayscale(img)
    edge = gray.filter(ImageFilter.FIND_EDGES)
    edge = ImageOps.autocontrast(edge)
    return edge.convert("RGB")


def run(cmd):
    print("[CMD]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/viewport_safety_real")
    parser.add_argument("--out", default="cosmos/input/safety_real_transfer25")
    parser.add_argument("--fps", type=int, default=3)
    args = parser.parse_args()

    input_dir = ROOT / args.input
    out_dir = ROOT / args.out
    rgb_dir = out_dir / "rgb"
    edge_dir = out_dir / "edge"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    edge_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(input_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No png images found: {input_dir}")

    for i, img_path in enumerate(images):
        img = Image.open(img_path).convert("RGB")
        rgb_out = rgb_dir / f"frame_{i:04d}.png"
        edge_out = edge_dir / f"edge_{i:04d}.png"
        img.save(rgb_out)
        make_edge(img).save(edge_out)
        print("[SAVE]", rgb_out, edge_out)

    video_path = out_dir / "safety_input.mp4"
    edge_video_path = out_dir / "safety_edge.mp4"

    run([
        "ffmpeg", "-y", "-framerate", str(args.fps),
        "-pattern_type", "glob", "-i", str(rgb_dir / "*.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(video_path)
    ])

    run([
        "ffmpeg", "-y", "-framerate", str(args.fps),
        "-pattern_type", "glob", "-i", str(edge_dir / "*.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(edge_video_path)
    ])

    prompt = (
        "A photorealistic high-tech industrial factory safety scene. "
        "A mobile humanoid robot monitors a process line. "
        "A visible fire or spark hazard appears near industrial equipment. "
        "A realistic fire extinguisher, safety equipment, conveyor, tote box, and industrial robot cell are visible. "
        "Clean factory floor, realistic PBR materials, cinematic industrial lighting, no extra people, no text overlay."
    )

    prompt_path = ROOT / "assets" / "factory" / "cosmos" / "prompts" / "factory_safety_real_prompt.txt"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(prompt)

    spec = {
        "name": "factory_safety_real_edge",
        "prompt_path": str(prompt_path),
        "video_path": str(video_path),
        "guidance": 3,
        "num_steps": 4,
        "edge": {
            "control_path": str(edge_video_path),
            "control_weight": 1.0
        }
    }

    spec_path = out_dir / "safety_real_edge_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2))

    print("[DONE] video:", video_path)
    print("[DONE] edge_video:", edge_video_path)
    print("[DONE] prompt:", prompt_path)
    print("[DONE] spec:", spec_path)


if __name__ == "__main__":
    main()
