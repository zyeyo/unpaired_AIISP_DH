from easydict import EasyDict

config = EasyDict()

# ============================================================
# Basic paths
# ============================================================
config.path_input = "../raw_images/train/mediatek_raw"
config.path_output = "../raw_images/train/fujifilm"
config.vgg_path = "../../vgg_pretrained/imagenet-vgg-verydeep-19.mat"
config.pretrained_path = "checkpoint/pretrained_20000.pth"

# ============================================================
# Training mode switch
# ============================================================
# One script, three modes:
#   "stage1"          : original unpaired training + color-shift discriminator
#   "generate_pseudo" : use the selected teacher checkpoint to generate pseudo RGB labels
#   "stage2"          : pseudo-paired supervised fine-tuning using RAW-pseudo RGB pairs
#
# You only need to change this value plus paths/checkpoints below.
config.training_mode = "stage1"

# ============================================================
# Original first-stage losses and adversarial training config
# ============================================================
config.color_loss_type = "mse"
config.content_loss_type = 2
config.texture_loss_type = "relativistic"
config.shuffled = True

config.lambda_gp = 10

config.w_tv = 1.0
config.w_texture_factor = 1.0
config.w_color_factor = 1.0
config.w_content = 1.0
config.w_color = 1.0
config.w_texture = 1.0
config.w_dists = 1.0
config.w_lpips_plus = 1.0

config.chunks_count = 5000
config.batch_size = 32
config.num_batches = 100
config.chunks_size = 3200

config.gen_lr = 5e-4
config.gen_betas = [0.5, 0.9]
config.start_point = 1

config.gen_per_disc_ratio_color = 10
config.gen_per_disc_ratio_texture = 10
config.disc_grad_clip = 1

config.grayscale_channels = 1
config.rgb_channels = 3

config.discriminators = {
    "0": {
        "name": "Discriminator_LPIPS_64",
        "info": "LPIPS",
        "layer_id": 0,
        "learning_rate": 1e-5,
        "betas": (0.5, 0.9),
        "w_loss": 1.0 * config.w_texture_factor,
        "channels": 1,
    },
    "3": {
        "name": "Discriminator_LPIPS_256",
        "info": "LPIPS",
        "layer_id": 3,
        "learning_rate": 1e-5,
        "betas": (0.5, 0.9),
        "w_loss": 1.0 * config.w_texture_factor,
        "channels": 1,
    },
    "5": {
        "name": "ViTDiscriminator",
        "info": "ViT",
        "layer_id": -1,
        "learning_rate": 1e-5,
        "betas": (0.5, 0.9),
        "w_loss": 1 * config.w_color_factor,
        "channels": 3,
    },
}

# ============================================================
# First-stage color-shift discriminator
# ============================================================
# Used only during training. It does NOT change the inference network.
config.use_color_shift_disc = True
config.color_shift_disc_lr = 1e-5
config.color_shift_disc_betas = (0.5, 0.9)

# Generator-side anti-color-shift weight.
# Conservative default. Increase to 0.1 if color drift remains; reduce to 0.02~0.03
# if results become gray or overly conservative.
config.w_color_shift = 0.05

# Warm-up before D_shift starts constraining the generator.
config.color_shift_gen_start_step = 500
config.color_shift_disc_ratio = 1
config.color_shift_input_size = 128
config.color_shift_real_label = 0.9
config.color_shift_fake_label = 0.0
config.save_color_shift_disc = True

# ============================================================
# Pseudo-GT generation mode
# ============================================================
# In "generate_pseudo" mode, config.pretrained_path should point to the selected
# first-stage teacher checkpoint. Generated pseudo labels are saved here.
config.pseudo_gt_output = "../raw_images/train/pseudo_rgb_stage2"

# Keep original filenames when possible. The output extension is always PNG.
config.pseudo_gt_ext = ".png"

# If True, overwrite pseudo labels with the same filename.
config.pseudo_gt_overwrite = True

# Optional: save a quick preview every N samples. 0 disables this.
config.pseudo_gt_preview_interval = 0

# ============================================================
# Stage-2 pseudo-paired supervised fine-tuning
# ============================================================
# For "stage2" mode, set:
#   config.path_input  = RAW training folder
#   config.path_output = pseudo RGB folder generated above
#   config.shuffled    = False
#   config.pretrained_path = selected first-stage teacher checkpoint, or a stage-2 resume checkpoint
#
# Stage 2 keeps the same BaselineModel inference structure.
config.stage2_shuffle_pairs = False
config.stage2_use_adversarial = False  # recommended False for the first version
config.stage2_use_color_shift_loss = False  # optional later experiment; default disabled
config.stage2_color_shift_disc_path = ""  # optional D_shift checkpoint if stage2_use_color_shift_loss=True

# Supervised pseudo-pair loss weights.
# Recommended stable base loss:
#   L_stage2 = L1 + ColorMSE + VGGContent + TV
# where ColorMSE is the original repository's low-frequency color loss.
config.stage2_w_l1 = 1.0
config.stage2_w_color_mse = 0.2
config.stage2_w_content = 0.05
config.stage2_w_tv = 0.0001

# Optional existing perceptual metrics from the repository.
# Disabled by default; enable only for ablation after the base stage-2 training is stable.
config.stage2_use_dists = False
config.stage2_w_dists = 0.02
config.stage2_use_lpips_plus = False
config.stage2_w_lpips_plus = 0.02

# Optional weak D_shift regularization in stage 2. Keep small if enabled.
config.stage2_w_color_shift = 0.02
config.stage2_color_shift_start_step = 500

# Stage-2 optimizer. Smaller LR than stage 1 is usually more stable.
config.stage2_gen_lr = 1e-4
config.stage2_gen_betas = [0.5, 0.9]