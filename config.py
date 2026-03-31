# Configuration for Exp12 (EucanMariam)

class Config:
    # Data
    data_root = "./data"  # Change to your data path
    image_size = (1024, 768)
    batch_size = 8
    num_workers = 4
    binary_tn = True

    # Model
    top_k_patches = 6
    crop_shape = (256, 256)
    saliency_weight = 1.0
    label_smooth = 0.05
    focal_alpha = None
    num_classes = 2

    # Training
    epochs = 200
    lr = 1e-4
    weight_decay = 1e-4
    use_amp = True
    monitor_metric = "val_macro_f1"
    early_stopping = 20
    device = "cuda"

    # Checkpoint
    output_dir = "./outputs"
