import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from losses.vgg_loss import VGGFromMAT
from helper import (
    save_baseline,
    train_baseline,
    train_disc,
    instantiate_discriminator,
    instantiate_color_shift_discriminator,
    train_color_shift_disc,
    save_color_shift_disc,
    load_baseline_model,
    train_stage2_pseudo_supervised,
    load_optional_color_shift_disc_for_stage2,
    device,
)
from utils import *
from config import config
from utils import save_images


VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def run_stage1():
    """
    Stage 1: original unpaired training + color-shift discriminator.
    Inference network structure is unchanged.
    """
    from load_dataset import get_dataloader

    set_seed(0)

    model = load_baseline_model()
    optimizer = torch.optim.Adam(list(model.parameters()), lr=config.gen_lr, betas=config.gen_betas)

    discriminators_list = instantiate_discriminator()
    color_shift_disc = instantiate_color_shift_discriminator()

    vgg = VGGFromMAT(config.vgg_path).to(device)

    for chunk_idx in range(config.start_point, config.chunks_count):
        dataloader = get_dataloader()

        for batch_idx, (input_raw, custom_rgb, target_dslr) in enumerate(dataloader):
            input_raw = input_raw.to(device)
            custom_rgb = custom_rgb.to(device)
            target_dslr = target_dslr.to(device)

            generated = model(input_raw)

            save_images(batch_idx, [generated, custom_rgb, target_dslr], ["gen", "custom", "target"])

            train_baseline(
                config.color_loss_type,
                config.texture_loss_type,
                vgg,
                discriminators_list,
                optimizer,
                generated,
                custom_rgb,
                target_dslr,
                config.content_loss_type,
                batch_idx,
                model,
                chunk_idx,
                color_shift_disc=color_shift_disc,
            )

            for i, disc in enumerate(discriminators_list):
                train_disc(
                    discriminators_list[i],
                    generated,
                    target_dslr,
                    batch_idx,
                    discriminators_list[i]["channels"],
                    chunk_idx,
                )

            train_color_shift_disc(
                color_shift_disc=color_shift_disc,
                target_dslr=target_dslr,
                batch_idx=batch_idx,
                chunk_idx=chunk_idx,
            )

            save_baseline(model, batch_idx, chunk_idx, generated)
            save_color_shift_disc(color_shift_disc, batch_idx, chunk_idx)


def _tensor_to_uint8_image(x):
    x = torch.clamp(x.detach().cpu(), 0.0, 1.0)
    if x.ndim == 4:
        x = x[0]
    x = x.permute(1, 2, 0).numpy()
    x = (x * 255.0 + 0.5).astype(np.uint8)
    return x


def run_generate_pseudo():
    """
    Generate pseudo RGB labels using the selected first-stage teacher checkpoint.

    Set in config.py:
        config.training_mode = "generate_pseudo"
        config.pretrained_path = "output/baseline_model_xxx.pth"  # selected teacher
        config.path_input = ".../train_raw"
        config.pseudo_gt_output = ".../pseudo_rgb_stage2"
    """
    from load_dataset import raw_transform

    set_seed(0)

    input_dir = Path(config.path_input)
    output_dir = Path(config.pseudo_gt_output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        raise FileNotFoundError(f"config.path_input does not exist: {input_dir}")

    model = load_baseline_model()
    model.eval()

    files = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS])
    if not files:
        raise RuntimeError(f"No valid RAW image files found in {input_dir}")

    print(f"Generating pseudo GT with teacher: {config.pretrained_path}")
    print(f"Input RAW folder: {input_dir}")
    print(f"Pseudo GT output folder: {output_dir}")
    print(f"Total files: {len(files)}")

    with torch.no_grad():
        for idx, raw_path in enumerate(files):
            out_name = raw_path.stem + getattr(config, "pseudo_gt_ext", ".png")
            out_path = output_dir / out_name

            if out_path.exists() and not getattr(config, "pseudo_gt_overwrite", True):
                continue

            raw_img = Image.open(raw_path)
            raw_tensor = raw_transform(raw_img).unsqueeze(0).to(device)
            pred = model(raw_tensor)
            pred_img = _tensor_to_uint8_image(pred)
            Image.fromarray(pred_img).save(out_path)

            if idx % 100 == 0:
                print(f"[{idx}/{len(files)}] saved {out_path.name}")

    print("Pseudo GT generation finished.")


def run_stage2():
    """
    Stage 2: pseudo-paired supervised fine-tuning.

    Set in config.py:
        config.training_mode = "stage2"
        config.pretrained_path = "output/baseline_model_xxx.pth"  # selected teacher or resume
        config.path_input = ".../train_raw"
        config.path_output = ".../pseudo_rgb_stage2"
        config.shuffled = False

    This keeps BaselineModel unchanged. No discriminator is used by default.
    """
    # Stage 2 requires RAW and pseudo RGB to be paired by sorted filename order.
    config.shuffled = getattr(config, "stage2_shuffle_pairs", False)

    from load_dataset import get_dataloader

    set_seed(0)

    model = load_baseline_model()
    optimizer = torch.optim.Adam(
        list(model.parameters()),
        lr=getattr(config, "stage2_gen_lr", config.gen_lr),
        betas=getattr(config, "stage2_gen_betas", config.gen_betas),
    )

    vgg = VGGFromMAT(config.vgg_path).to(device)
    color_shift_disc = load_optional_color_shift_disc_for_stage2()

    print("Stage 2 pseudo-paired supervised fine-tuning starts.")
    print(f"RAW folder: {config.path_input}")
    print(f"Pseudo RGB folder: {config.path_output}")
    print(f"Student init checkpoint: {config.pretrained_path}")

    for chunk_idx in range(config.start_point, config.chunks_count):
        dataloader = get_dataloader()

        for batch_idx, (input_raw, custom_rgb, pseudo_rgb) in enumerate(dataloader):
            input_raw = input_raw.to(device)
            custom_rgb = custom_rgb.to(device)
            pseudo_rgb = pseudo_rgb.to(device)

            generated = model(input_raw)

            save_images(batch_idx, [generated, custom_rgb, pseudo_rgb], ["stage2_gen", "custom", "pseudo"])

            train_stage2_pseudo_supervised(
                vgg=vgg,
                optimizer=optimizer,
                generated=generated,
                pseudo_rgb=pseudo_rgb,
                batch_idx=batch_idx,
                model=model,
                chunk_idx=chunk_idx,
                color_shift_disc=color_shift_disc,
            )

            save_baseline(model, batch_idx, chunk_idx, generated)


def main():
    mode = str(getattr(config, "training_mode", "stage1")).lower().strip()

    if mode == "stage1":
        run_stage1()
    elif mode == "generate_pseudo":
        run_generate_pseudo()
    elif mode == "stage2":
        run_stage2()
    else:
        raise ValueError(
            f"Unsupported config.training_mode={config.training_mode}. "
            "Use 'stage1', 'generate_pseudo', or 'stage2'."
        )


if __name__ == "__main__":
    main()