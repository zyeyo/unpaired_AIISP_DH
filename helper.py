import os
import torch
import torch.nn.functional as F

from losses.vgg_loss import compute_content_loss
from losses.tv_loss import compute_tv_loss
from losses.gan_loss import compute_generator_loss, compute_discriminator_loss
from losses.color_mse import compute_generator_loss_mse  # kept for compatibility with original repo
from losses.dists import compute_dists_loss  # kept for compatibility with original repo
from losses.lpips_plus import compute_lpips_plus_loss  # kept for compatibility with original repo
from utils import writer
from config import config
import models
from models import BaselineModel


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_global_step(chunk_idx, batch_idx):
    return chunk_idx * getattr(config, "num_batches", 100) + batch_idx


def save_baseline(model, batch_idx, chunk_idx, generated):
    if batch_idx % 10 == 0:
        os.makedirs("output", exist_ok=True)
        save_path = f"output/baseline_model_{get_global_step(chunk_idx, batch_idx)}.pth"
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")


def load_baseline_model():
    model = BaselineModel().to(device)
    if os.path.exists(config.pretrained_path):
        model.load_state_dict(torch.load(config.pretrained_path, map_location=device))
        print(f"Pretrained model loaded from {config.pretrained_path}")
    else:
        print("Pretrained model not found. Starting training from scratch.")
    return model


def normalize_loss(model, optimizer, loss):
    optimizer.zero_grad()
    loss.backward(retain_graph=True)
    grad_norms = [p.grad.norm(2) ** 2 for p in model.parameters() if p.grad is not None]
    if len(grad_norms) == 0:
        optimizer.zero_grad()
        return torch.tensor(1.0, device=device)
    total_norm = torch.sqrt(torch.sum(torch.stack(grad_norms)))
    ret = 1.0 / (total_norm.to(device) + 1e-8)
    optimizer.zero_grad()
    return ret


def set_requires_grad(model, requires_grad):
    for p in model.parameters():
        p.requires_grad_(requires_grad)


def instantiate_discriminator():
    if not hasattr(config, "discriminators") or not config.discriminators:
        config.discriminators = {}
        return []

    discriminators_list = []
    for key in config.discriminators:
        disc = config.discriminators[key]
        model_cls = getattr(models, disc["name"], None)
        if model_cls is None:
            print(f"{disc['name']} not found in models.py")
            continue

        model_instance = model_cls().to(device)
        optimizer = torch.optim.Adam(
            model_instance.parameters(),
            lr=disc["learning_rate"],
            betas=disc["betas"],
        )
        disc_info = {
            "name": disc["name"],
            "model": model_instance,
            "optimizer": optimizer,
            "info": disc["info"],
            "layer_id": disc["layer_id"],
            "w_loss": disc["w_loss"],
            "channels": disc["channels"],
        }
        discriminators_list.append(disc_info)

    return discriminators_list


def instantiate_color_shift_discriminator():
    """
    Instantiate the color-shift discriminator.

    It is deliberately kept separate from the original discriminator list because
    it does not solve real-vs-generated discrimination. It solves:
        normal target RGB vs color-perturbed target RGB.
    """
    if not getattr(config, "use_color_shift_disc", False):
        return None

    model_instance = models.ColorShiftDiscriminator().to(device)
    optimizer = torch.optim.Adam(
        model_instance.parameters(),
        lr=config.color_shift_disc_lr,
        betas=config.color_shift_disc_betas,
    )

    return {
        "name": "ColorShiftDiscriminator",
        "model": model_instance,
        "optimizer": optimizer,
    }


def preprocess_for_color_shift(x):
    """
    Keep D_shift focused on low-frequency color distribution.

    The original repo generally uses tensors in [0, 1]. We clamp here to make the
    discriminator robust to small out-of-range generator outputs.
    """
    x = torch.clamp(x, 0.0, 1.0)

    size = getattr(config, "color_shift_input_size", 128)
    if size is not None and (x.shape[-2] != size or x.shape[-1] != size):
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)

    return x


def color_perturb(rgb):
    """
    Automatically create color-shifted negatives from real target RGB images.

    The structure is preserved; only color/tone is changed:
      1. RGB channel gain / white-balance shift
      2. gamma perturbation
      3. saturation perturbation
      4. brightness / contrast perturbation
    """
    x = torch.clamp(rgb.detach(), 0.0, 1.0)
    b = x.shape[0]

    # RGB channel gain / white-balance perturbation.
    gains = torch.empty(b, 3, 1, 1, device=x.device).uniform_(0.75, 1.30)
    x = torch.clamp(x * gains, 0.0, 1.0)

    # Gamma perturbation.
    gamma = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.75, 1.45)
    x = torch.clamp(x, 1e-6, 1.0) ** gamma

    # Saturation perturbation.
    gray = 0.299 * x[:, 0:1, :, :] + 0.587 * x[:, 1:2, :, :] + 0.114 * x[:, 2:3, :, :]
    sat = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.60, 1.60)
    x = torch.clamp(gray + sat * (x - gray), 0.0, 1.0)

    # Brightness / contrast perturbation.
    contrast = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.85, 1.20)
    brightness = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-0.06, 0.06)
    x = torch.clamp((x - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)

    return x


def compute_color_shift_generator_loss(color_shift_disc, generated):
    """
    Generator-side anti-color-shift loss.

    Generated RGB should be classified as normal color by D_shift.
    """
    if color_shift_disc is None:
        return None

    disc_model = color_shift_disc["model"]
    set_requires_grad(disc_model, False)

    fake_rgb = preprocess_for_color_shift(generated)
    fake_logits = disc_model(fake_rgb)

    real_label = getattr(config, "color_shift_real_label", 0.9)
    target = torch.full_like(fake_logits, real_label)
    loss = F.binary_cross_entropy_with_logits(fake_logits, target)

    set_requires_grad(disc_model, True)
    return loss


def train_color_shift_disc(color_shift_disc, target_dslr, batch_idx, chunk_idx):
    """
    Train D_shift:
        real target RGB -> normal color
        color-perturbed target RGB -> shifted / abnormal color

    Generated images are intentionally NOT used as negative samples here. That
    keeps D_shift different from the existing real/fake discriminators.
    """
    if color_shift_disc is None:
        return

    global_step = get_global_step(chunk_idx, batch_idx)
    if global_step % getattr(config, "color_shift_disc_ratio", 1) != 0:
        return

    disc_model = color_shift_disc["model"]
    disc_optimizer = color_shift_disc["optimizer"]

    disc_optimizer.zero_grad()

    real_rgb = preprocess_for_color_shift(target_dslr.detach())
    shifted_rgb = preprocess_for_color_shift(color_perturb(target_dslr))

    real_logits = disc_model(real_rgb)
    shifted_logits = disc_model(shifted_rgb)

    real_label = getattr(config, "color_shift_real_label", 0.9)
    fake_label = getattr(config, "color_shift_fake_label", 0.0)

    real_targets = torch.full_like(real_logits, real_label)
    shifted_targets = torch.full_like(shifted_logits, fake_label)

    loss_real = F.binary_cross_entropy_with_logits(real_logits, real_targets)
    loss_shifted = F.binary_cross_entropy_with_logits(shifted_logits, shifted_targets)
    d_loss = 0.5 * (loss_real + loss_shifted)

    d_loss.backward()
    torch.nn.utils.clip_grad_norm_(disc_model.parameters(), max_norm=config.disc_grad_clip)
    disc_optimizer.step()

    writer.add_scalar("ColorShiftDisc/Loss", d_loss.item(), global_step)
    writer.add_scalar("ColorShiftDisc/Loss_real", loss_real.item(), global_step)
    writer.add_scalar("ColorShiftDisc/Loss_shifted", loss_shifted.item(), global_step)

    with torch.no_grad():
        real_prob = torch.sigmoid(real_logits).mean()
        shifted_prob = torch.sigmoid(shifted_logits).mean()

    writer.add_scalar("ColorShiftDisc/Prob_real", real_prob.item(), global_step)
    writer.add_scalar("ColorShiftDisc/Prob_shifted", shifted_prob.item(), global_step)

    if batch_idx % 10 == 0:
        print(
            f"Batch {batch_idx} ColorShiftDiscriminator - "
            f"D Loss: {d_loss.item():.4f}, "
            f"P(real): {real_prob.item():.3f}, "
            f"P(shifted): {shifted_prob.item():.3f}"
        )


def save_color_shift_disc(color_shift_disc, batch_idx, chunk_idx):
    if color_shift_disc is None:
        return
    if not getattr(config, "save_color_shift_disc", True):
        return
    if batch_idx % 10 == 0:
        os.makedirs("output", exist_ok=True)
        save_path = f"output/color_shift_disc_{get_global_step(chunk_idx, batch_idx)}.pth"
        torch.save(color_shift_disc["model"].state_dict(), save_path)
        print(f"Color shift discriminator saved to {save_path}")


def train_baseline(
    color_loss_type,
    texture_loss_type,
    vgg,
    discriminators_list,
    optimizer,
    generated,
    custom_rgb,
    target_dslr,
    content_loss_type,
    batch_idx,
    model,
    chunk_idx,
    color_shift_disc=None,
):
    if content_loss_type == 1:
        content_loss = compute_content_loss(vgg, generated, target_dslr)
    elif content_loss_type == 2:
        content_loss = compute_content_loss(vgg, generated, custom_rgb)
    else:
        raise ValueError(f"Unsupported content_loss_type: {content_loss_type}")

    tv_loss = compute_tv_loss(generated)

    gan_losses = []
    gan_w_losses = []
    for disc in discriminators_list:
        loss = compute_generator_loss(disc, target_dslr, generated, disc["channels"])
        gan_losses.append(loss)
        gan_w_losses.append(normalize_loss(model, optimizer, loss))

    w_content = normalize_loss(model, optimizer, content_loss) * config.w_content
    w_tv = normalize_loss(model, optimizer, tv_loss) * config.w_tv

    total_loss = w_content * content_loss + w_tv * tv_loss

    for i, disc in enumerate(discriminators_list):
        total_loss += disc["w_loss"] * gan_w_losses[i] * gan_losses[i]

    global_step = get_global_step(chunk_idx, batch_idx)

    # --------------------------------------------------------
    # Generator-side anti-color-shift loss
    # --------------------------------------------------------
    color_shift_loss = None
    color_shift_weighted_loss = None

    if (
        color_shift_disc is not None
        and getattr(config, "use_color_shift_disc", False)
        and global_step >= getattr(config, "color_shift_gen_start_step", 0)
    ):
        color_shift_loss = compute_color_shift_generator_loss(
            color_shift_disc=color_shift_disc,
            generated=generated,
        )
        if color_shift_loss is not None:
            color_shift_w = normalize_loss(model, optimizer, color_shift_loss) * config.w_color_shift
            color_shift_weighted_loss = color_shift_w * color_shift_loss
            total_loss += color_shift_weighted_loss
            writer.add_scalar(
                "Generator_Losses/Color_Shift_Loss",
                color_shift_weighted_loss.item(),
                global_step,
            )

    optimizer.zero_grad()

    writer.add_scalar("Generator_Losses/Content_Loss", (w_content * content_loss).item(), global_step)
    writer.add_scalar("Generator_Losses/TV_Loss", (w_tv * tv_loss).item(), global_step)
    writer.add_scalar("Generator_Losses/Total_Loss", total_loss.item(), global_step)

    for i, disc in enumerate(discriminators_list):
        writer.add_scalar(
            f"Generator_Losses/GAN_loss_{i}",
            (disc["w_loss"] * gan_w_losses[i] * gan_losses[i]).item(),
            global_step,
        )

    loss_components = {
        "Content Loss": w_content * content_loss,
        "TV Loss": w_tv * tv_loss,
    }

    for i, disc in enumerate(discriminators_list):
        loss_components[f"GAN Loss {i}"] = disc["w_loss"] * gan_w_losses[i] * gan_losses[i]

    if color_shift_weighted_loss is not None:
        loss_components["Color Shift Loss"] = color_shift_weighted_loss

    gradient_norms = {}
    for loss_name, loss_value in loss_components.items():
        optimizer.zero_grad()
        loss_value.backward(retain_graph=True)
        total_grad_norm = 0.0
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm(2).item()
                total_grad_norm += grad_norm ** 2
        gradient_norms[loss_name] = total_grad_norm ** 0.5
        writer.add_scalar(f"Gradients_GEN/{loss_name}_Norm", gradient_norms[loss_name], global_step)

    optimizer.zero_grad()
    total_loss.backward()
    writer.add_scalar("Gradients_GEN/Total_Loss_Norm", sum(gradient_norms.values()), global_step)
    optimizer.step()


def train_disc(disc_dict, generated, target_dslr, batch_idx, channels, chunk_idx):
    global_step = get_global_step(chunk_idx, batch_idx)
    if (
        (channels == 3 and global_step % config.gen_per_disc_ratio_color == 0)
        or (channels == 1 and global_step % config.gen_per_disc_ratio_texture == 0)
    ):
        disc_dict["optimizer"].zero_grad()
        d_loss = compute_discriminator_loss(
            disc_dict,
            target_dslr,
            generated,
            channels,
            batch_idx,
            chunk_idx,
        )
        print(f"Batch {batch_idx} {disc_dict['name']}_{disc_dict['layer_id']} - D Loss: {d_loss:.4f}")
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(disc_dict["model"].parameters(), max_norm=config.disc_grad_clip)

        total_grad_norm = 0.0
        for name, param in disc_dict["model"].named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm(2).item()
                total_grad_norm += grad_norm ** 2
                writer.add_scalar(
                    f"Gradients_DISC_{disc_dict['name']}_{disc_dict['layer_id']}//{name}",
                    grad_norm,
                    global_step,
                )

        total_grad_norm = total_grad_norm ** 0.5
        writer.add_scalar(
            f"Gradients_DISC_{disc_dict['name']}_{disc_dict['layer_id']}//Total_Norm",
            total_grad_norm,
            global_step,
        )
        disc_dict["optimizer"].step()
        writer.add_scalar(f"Discriminator{disc_dict['name']}_{disc_dict['layer_id']}/Loss", d_loss.item(), global_step)


def load_optional_color_shift_disc_for_stage2():
    """
    Optionally load D_shift for weak output-level anti-color-shift regularization
    in stage 2. This is disabled by default because pseudo-paired supervision is
    usually more stable without adversarial losses.
    """
    if not getattr(config, "stage2_use_color_shift_loss", False):
        return None

    color_shift_disc = instantiate_color_shift_discriminator()
    disc_path = getattr(config, "stage2_color_shift_disc_path", "")
    if disc_path and os.path.exists(disc_path):
        color_shift_disc["model"].load_state_dict(torch.load(disc_path, map_location=device))
        print(f"Stage-2 color shift discriminator loaded from {disc_path}")
    else:
        print("Stage-2 color shift discriminator path not found. Using randomly initialized D_shift.")

    color_shift_disc["model"].eval()
    for p in color_shift_disc["model"].parameters():
        p.requires_grad_(False)
    return color_shift_disc


def train_stage2_pseudo_supervised(
    vgg,
    optimizer,
    generated,
    pseudo_rgb,
    batch_idx,
    model,
    chunk_idx,
    color_shift_disc=None,
):
    """
    Stage-2 pseudo-paired supervised fine-tuning.

    The inference network is unchanged. We simply train the same BaselineModel on:
        RAW -> pseudo RGB

    By default this function does NOT use GAN losses. It uses stable supervised
    losses to reinforce the sample-level mapping learned from the selected
    first-stage teacher.
    """
    global_step = get_global_step(chunk_idx, batch_idx)

    pseudo_rgb = torch.clamp(pseudo_rgb, 0.0, 1.0)
    generated = torch.clamp(generated, 0.0, 1.0)

    # ------------------------------------------------------------
    # Stage-2 paired / pseudo-paired supervised losses
    # ------------------------------------------------------------
    # 1) L1: pixel-level anchor. Keeps the student close to the selected
    #    teacher-generated pseudo GT and prevents GAN-like drifting.
    l1_loss = F.l1_loss(generated, pseudo_rgb)

    # 2) ColorMSE: existing low-frequency color consistency loss from the
    #    original repository. This is especially useful for stage 2 because
    #    the goal is to lock the learned target color style into a stable
    #    sample-level RAW -> pseudo RGB mapping.
    color_mse_loss = compute_generator_loss_mse(generated, pseudo_rgb)

    # 3) VGG content loss: existing L-channel perceptual/content loss. It
    #    mainly keeps luminance structure and semantic content consistent.
    content_loss = compute_content_loss(vgg, generated, pseudo_rgb)

    # 4) TV: weak smoothness regularizer to suppress color blocks / small
    #    artifacts without changing the inference network.
    tv_loss = compute_tv_loss(generated)

    total_loss = (
        getattr(config, "stage2_w_l1", 1.0) * l1_loss
        + getattr(config, "stage2_w_color_mse", 0.2) * color_mse_loss
        + getattr(config, "stage2_w_content", 0.05) * content_loss
        + getattr(config, "stage2_w_tv", 0.0001) * tv_loss
    )

    # Optional perceptual metrics already present in the original repo.
    # Keep them disabled by default because pseudo GT is not a perfect GT;
    # they are useful for later ablation once the stable base version works.
    dists_loss = None
    if getattr(config, "stage2_use_dists", False):
        dists_loss = compute_dists_loss(generated, pseudo_rgb)
        total_loss = total_loss + getattr(config, "stage2_w_dists", 0.02) * dists_loss

    lpips_plus_loss = None
    if getattr(config, "stage2_use_lpips_plus", False):
        lpips_plus_loss = compute_lpips_plus_loss(generated, pseudo_rgb)
        total_loss = total_loss + getattr(config, "stage2_w_lpips_plus", 0.02) * lpips_plus_loss

    color_shift_weighted_loss = None
    if (
        color_shift_disc is not None
        and getattr(config, "stage2_use_color_shift_loss", False)
        and global_step >= getattr(config, "stage2_color_shift_start_step", 0)
    ):
        color_shift_loss = compute_color_shift_generator_loss(
            color_shift_disc=color_shift_disc,
            generated=generated,
        )
        if color_shift_loss is not None:
            color_shift_weighted_loss = getattr(config, "stage2_w_color_shift", 0.02) * color_shift_loss
            total_loss = total_loss + color_shift_weighted_loss
            writer.add_scalar("Stage2/Color_Shift_Loss", color_shift_weighted_loss.item(), global_step)

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    writer.add_scalar("Stage2/L1_Loss", l1_loss.item(), global_step)
    writer.add_scalar("Stage2/ColorMSE_Loss", color_mse_loss.item(), global_step)
    writer.add_scalar("Stage2/Content_Loss", content_loss.item(), global_step)
    writer.add_scalar("Stage2/TV_Loss", tv_loss.item(), global_step)
    if dists_loss is not None:
        writer.add_scalar("Stage2/DISTS_Loss", dists_loss.item(), global_step)
    if lpips_plus_loss is not None:
        writer.add_scalar("Stage2/LPIPSPlus_Loss", lpips_plus_loss.item(), global_step)
    writer.add_scalar("Stage2/Total_Loss", total_loss.item(), global_step)

    if batch_idx % 10 == 0:
        msg = (
            f"Batch {batch_idx} Stage2 - "
            f"L1: {l1_loss.item():.4f}, "
            f"ColorMSE: {color_mse_loss.item():.4f}, "
            f"Content: {content_loss.item():.4f}, "
            f"TV: {tv_loss.item():.4f}, "
            f"Total: {total_loss.item():.4f}"
        )
        if dists_loss is not None:
            msg += f", DISTS: {dists_loss.item():.4f}"
        if lpips_plus_loss is not None:
            msg += f", LPIPS+: {lpips_plus_loss.item():.4f}"
        if color_shift_weighted_loss is not None:
            msg += f", Dshift: {color_shift_weighted_loss.item():.4f}"
        print(msg)