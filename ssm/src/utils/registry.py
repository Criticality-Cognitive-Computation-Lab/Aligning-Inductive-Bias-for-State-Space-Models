"""Components used by the paper's S4 experiments."""

optimizer = {
    "adamw": "torch.optim.AdamW",
}

scheduler = {
    "plateau": "torch.optim.lr_scheduler.ReduceLROnPlateau",
    "cosine": "torch.optim.lr_scheduler.CosineAnnealingLR",
}

callbacks = {
    "timer": "src.callbacks.timer.Timer",
    "params": "src.callbacks.params.ParamsLog",
    "learning_rate_monitor": "pytorch_lightning.callbacks.LearningRateMonitor",
    "model_checkpoint": "pytorch_lightning.callbacks.ModelCheckpoint",
    "rich_model_summary": "pytorch_lightning.callbacks.RichModelSummary",
    "rich_progress_bar": "pytorch_lightning.callbacks.RichProgressBar",
    "first_layer_spectrum": "src.callbacks.spectrum.FirstLayerSpectrumLogger",
}

model = {
    "model": "src.models.sequence.backbones.model.SequenceModel",
}

layer = {
    "id": "src.models.sequence.base.SequenceIdentity",
    "ffn": "src.models.sequence.modules.ffn.FFN",
    "s4": "src.models.sequence.modules.s4block.S4Block",
    "fftconv": "src.models.sequence.kernels.fftconv.FFTConv",
}

layer_decay = {}
model_state_hook = {}
