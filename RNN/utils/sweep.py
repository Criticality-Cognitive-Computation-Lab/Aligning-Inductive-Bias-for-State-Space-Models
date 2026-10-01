from configs.schema import Config


def slugify(text: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in text)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


def build_method_spec(method_name: str) -> dict:
    method_specs = {
        'standard_rnn': {
            'label': 'Standard RNN',
            'family': 'standard_rnn',
            'override': {
                'model': {
                    'name': 'starndard RNN',
                    'tdi': False,
                    'spectral_bias': {
                        'enabled': False,
                    },
                },
            },
        },
        'baseline': {
            'label': 'Baseline',
            'family': 'baseline',
            'override': {
                'model': {
                    'tdi': False,
                    'train_W': True,
                    'train_W_in': True,
                    'spectral_bias': {
                        'enabled': False,
                    },
                },
            },
        },
        'baseline_frozen': {
            'label': 'Baseline (Frozen Reservoir)',
            'family': 'baseline',
            'override': {
                'model': {
                    'tdi': False,
                    'train_W': False,
                    'train_W_in': False,
                    'spectral_bias': {
                        'enabled': False,
                    },
                },
            },
        },
        'baseline_trainable': {
            'label': 'Baseline (Trainable Reservoir)',
            'family': 'baseline',
            'override': {
                'model': {
                    'tdi': False,
                    'train_W': True,
                    'train_W_in': True,
                    'spectral_bias': {
                        'enabled': False,
                    },
                },
            },
        },
        'tdi': {
            'label': 'TDI',
            'family': 'tdi',
            'override': {
                'model': {
                    'tdi': True,
                    'train_W': True,
                    'train_W_in': True,
                    'spectral_bias': {
                        'enabled': False,
                    },
                },
            },
        },
        'tdi_frozen': {
            'label': 'TDI (Frozen Reservoir)',
            'family': 'tdi',
            'override': {
                'model': {
                    'tdi': True,
                    'train_W': False,
                    'train_W_in': False,
                    'spectral_bias': {
                        'enabled': False,
                    },
                },
            },
        },
        'tdi_trainable': {
            'label': 'TDI (Trainable Reservoir)',
            'family': 'tdi',
            'override': {
                'model': {
                    'tdi': True,
                    'train_W': True,
                    'train_W_in': True,
                    'spectral_bias': {
                        'enabled': False,
                    },
                },
            },
        },
        'spectral_bias_hard': {
            'label': 'Spectral Bias (Hard)',
            'family': 'spectral_bias',
            'override': {
                'model': {
                    'tdi': False,
                    'train_W': False,
                    'train_W_in': False,
                    'spectral_bias': {
                        'enabled': True,
                        'mode': 'hard',
                        'dynamic_dt': {
                            'enabled': False,
                        },
                    },
                },
            },
        },
        'spectral_bias_hard_gated': {
            'label': 'Spectral Bias (Hard + Scalar Gate)',
            'family': 'spectral_bias',
            'override': {
                'model': {
                    'tdi': False,
                    'train_W': False,
                    'train_W_in': False,
                    'spectral_bias': {
                        'enabled': True,
                        'mode': 'hard',
                        'dynamic_dt': {
                            'enabled': True,
                        },
                    },
                },
            },
        },
        'spectral_bias_soft': {
            'label': 'Spectral Bias (Soft)',
            'family': 'spectral_bias',
            'override': {
                'model': {
                    'tdi': False,
                    'train_W': False,
                    'train_W_in': False,
                    'spectral_bias': {
                        'enabled': True,
                        'mode': 'soft',
                        'dynamic_dt': {
                            'enabled': False,
                        },
                    },
                },
            },
        },
        'spectral_bias_soft_gated': {
            'label': 'Spectral Bias (Soft + Scalar Gate)',
            'family': 'spectral_bias',
            'override': {
                'model': {
                    'tdi': False,
                    'train_W': False,
                    'train_W_in': False,
                    'spectral_bias': {
                        'enabled': True,
                        'mode': 'soft',
                        'dynamic_dt': {
                            'enabled': True,
                        },
                    },
                },
            },
        },
    }
    if method_name not in method_specs:
        valid_methods = ", ".join(sorted(method_specs))
        raise ValueError(f"Unknown sweep method '{method_name}'. Valid options: {valid_methods}")
    return method_specs[method_name]


def infer_single_run_metadata(cfg: Config) -> dict:
    model_name = str(cfg.model.name).lower().strip()
    if model_name in {'standardrnn', 'standard rnn', 'starndard rnn'}:
        return {'method': 'standard_rnn', 'label': 'Standard RNN', 'family': 'standard_rnn'}

    spectral_bias_enabled = bool(cfg.model.spectral_bias.enabled) if 'spectral_bias' in cfg.model else False
    if spectral_bias_enabled:
        mode = cfg.model.spectral_bias.mode
        dynamic_dt_enabled = bool(cfg.model.spectral_bias.dynamic_dt.enabled) if 'dynamic_dt' in cfg.model.spectral_bias else False
        if dynamic_dt_enabled:
            return {
                'method': f'spectral_bias_{mode}_gated',
                'label': f'Spectral Bias ({str(mode).title()} + Scalar Gate)',
                'family': 'spectral_bias',
            }
        return {
            'method': f'spectral_bias_{mode}',
            'label': f'Spectral Bias ({str(mode).title()})',
            'family': 'spectral_bias',
        }
    if cfg.model.tdi:
        if cfg.model.train_W:
            return {'method': 'tdi', 'label': 'TDI', 'family': 'tdi'}
        return {'method': 'tdi_frozen', 'label': 'TDI (Frozen Reservoir)', 'family': 'tdi'}
    if cfg.model.train_W:
        return {'method': 'baseline', 'label': 'Baseline', 'family': 'baseline'}
    return {'method': 'baseline_frozen', 'label': 'Baseline (Frozen Reservoir)', 'family': 'baseline'}


def build_experiment_plan(cfg: Config) -> list[dict]:
    if not cfg.sweep.enabled:
        metadata = infer_single_run_metadata(cfg)
        return [{
            **metadata,
            'ratio': cfg.dataloader.train_subset_ratio,
            'override': {},
        }]

    experiment_plan = []
    for method_name in cfg.sweep.methods:
        spec = build_method_spec(method_name)
        for ratio in cfg.sweep.ratios:
            experiment_plan.append({
                'method': method_name,
                'label': spec['label'],
                'family': spec['family'],
                'ratio': ratio,
                'override': {
                    **spec['override'],
                    'dataloader': {
                        'train_subset_ratio': ratio,
                    },
                },
            })
    return experiment_plan
