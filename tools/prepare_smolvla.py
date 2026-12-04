"""Prepare a local SmolVLA checkpoint with RM65 input and output metadata."""

import argparse
import json
from pathlib import Path
from shutil import copy2
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_profiles import camera_profile_for_image


def prepare(source: Path, dataset: Path, output: Path) -> None:
    features = json.loads((dataset / "meta/info.json").read_text())["features"]
    for key in ("observation.state", "action"):
        if features[key]["shape"] != [14]:
            raise ValueError(f"Expected a 14-dimensional RM65 feature: {key}")
    image_key = "observation.images.rig" if "observation.images.rig" in features else "observation.images.overhead"
    image_shape = tuple(features[image_key]["shape"])
    if image_key.endswith(".rig"):
        if image_shape != (384, 384, 3):
            raise ValueError("Expected the 384-square cooperative camera mosaic")
    else:
        camera_profile_for_image(image_shape)
    height, width, channels = image_shape

    config = json.loads((source / "config.json").read_text())
    if config["type"] != "smolvla" or min(config["max_state_dim"], config["max_action_dim"]) < 14:
        raise ValueError("Expected a pretrained SmolVLA checkpoint that supports 14-dimensional actions")
    weights = (source / "model.safetensors").resolve(strict=True)
    config.update(
        input_features={
            "observation.state": {"type": "STATE", "shape": [14]},
            image_key: {"type": "VISUAL", "shape": [channels, height, width]},
        },
        output_features={"action": {"type": "ACTION", "shape": [14]}},
        empty_cameras=0,
        # Instantiate the backbone architecture, then load the complete SmolVLA weights.
        load_vlm_weights=False,
        push_to_hub=False,
    )

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        prepared = Path(temp) / "pretrained_model"
        prepared.mkdir()
        for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
            pipeline = json.loads((source / name).read_text())
            copy2(source / name, prepared / name)
            for step in pipeline["steps"]:
                if "state_file" in step:
                    filename = Path(step["state_file"]).name
                    copy2(source / filename, prepared / filename)
        (prepared / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (prepared / "model.safetensors").symlink_to(weights)
        prepared.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.dataset, args.output)
