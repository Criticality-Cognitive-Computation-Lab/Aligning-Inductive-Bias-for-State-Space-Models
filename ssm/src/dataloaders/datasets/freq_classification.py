import torch


def _balanced_labels(samples, n_classes, generator):
    labels = torch.arange(samples, dtype=torch.long) % int(n_classes)
    perm = torch.randperm(samples, generator=generator)
    return labels[perm]


def generate_frequency_classification_data(
    samples,
    l_seq=1024,
    n_classes=10,
    freq_min=4.0,
    freq_max=64.0,
    dt=0.001,
    noise_std=0.15,
    amplitude_min=0.8,
    amplitude_max=1.2,
    harmonic_scale=0.3,
    modulation_depth=0.15,
    modulation_min_freq=0.25,
    modulation_max_freq=2.0,
    drift_scale=0.1,
    normalize=True,
    seed=0,
):
    if samples <= 0:
        raise ValueError("samples must be positive")
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    if freq_max <= freq_min:
        raise ValueError("freq_max must be larger than freq_min")

    generator = torch.Generator().manual_seed(int(seed))
    labels = _balanced_labels(samples, n_classes, generator)

    t = torch.arange(int(l_seq), dtype=torch.float32).unsqueeze(0) * float(dt)
    band_edges = torch.linspace(float(freq_min), float(freq_max), steps=int(n_classes) + 1)
    band_starts = band_edges[:-1]
    band_widths = (band_edges[1:] - band_edges[:-1]).clamp_min(1e-4)

    freqs = (
        band_starts[labels].unsqueeze(-1)
        + band_widths[labels].unsqueeze(-1) * torch.rand(samples, 1, generator=generator)
    )
    amplitudes = float(amplitude_min) + (
        float(amplitude_max) - float(amplitude_min)
    ) * torch.rand(samples, 1, generator=generator)

    phase_primary = 2 * torch.pi * torch.rand(samples, 1, generator=generator)
    phase_harmonic = 2 * torch.pi * torch.rand(samples, 1, generator=generator)
    phase_envelope = 2 * torch.pi * torch.rand(samples, 1, generator=generator)
    phase_drift = 2 * torch.pi * torch.rand(samples, 1, generator=generator)

    modulation_freqs = float(modulation_min_freq) + (
        float(modulation_max_freq) - float(modulation_min_freq)
    ) * torch.rand(samples, 1, generator=generator)
    envelope = 1.0 + float(modulation_depth) * torch.sin(
        2 * torch.pi * modulation_freqs * t + phase_envelope
    )

    signals = envelope * amplitudes * torch.sin(2 * torch.pi * freqs * t + phase_primary)

    if harmonic_scale > 0.0:
        harmonic_amplitudes = float(harmonic_scale) * amplitudes * (
            0.5 + 0.5 * torch.rand(samples, 1, generator=generator)
        )
        signals = signals + harmonic_amplitudes * torch.sin(
            2 * torch.pi * (2.0 * freqs) * t + phase_harmonic
        )

    if drift_scale > 0.0:
        signals = signals + float(drift_scale) * amplitudes * torch.sin(
            2 * torch.pi * 0.5 * t + phase_drift
        )

    if noise_std > 0.0:
        signals = signals + float(noise_std) * torch.randn(samples, int(l_seq), generator=generator)

    if normalize:
        signals = signals - signals.mean(dim=1, keepdim=True)
        signals = signals / signals.std(dim=1, keepdim=True).clamp_min(1e-4)

    return signals.unsqueeze(-1).float(), labels.long()
