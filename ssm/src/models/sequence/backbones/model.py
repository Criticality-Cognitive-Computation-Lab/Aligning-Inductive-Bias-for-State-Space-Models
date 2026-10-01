"""Isotropic deep sequence model backbone, in the style of ResNets / Transformers.

The SequenceModel class implements a generic (batch, length, d_input) -> (batch, length, d_output) transformation.
"""

from copy import deepcopy
from functools import partial
from typing import Mapping, Optional

import torch
import torch.nn as nn
from einops import rearrange

from src.utils.config import to_list, to_dict
from src.models.sequence.backbones.block import SequenceResidualBlock
from src.models.sequence.base import SequenceModule
from src.models.nn import Normalization, DropoutNd


def _supports_task_conditioning(layer_cfg):
    if isinstance(layer_cfg, str):
        return layer_cfg in {"s4", "fftconv", "standalone"}
    return layer_cfg.get("_name_") in {"s4", "fftconv", "standalone"}


def _uses_autocorr_init(layer_cfg):
    if isinstance(layer_cfg, str):
        return False
    autocorr_cfg = layer_cfg.get("autocorr_init", None)
    if autocorr_cfg is None:
        return False
    return bool(autocorr_cfg.get("enabled", False))


def _n_ssm_from_block(block):
    """Return the S4 kernel's number of independent SSMs, if present."""
    s4_block = getattr(block, "layer", None)
    fftconv = getattr(s4_block, "layer", None)
    kernel = getattr(fftconv, "kernel", None)
    n_ssm = getattr(kernel, "n_ssm", None)
    return None if n_ssm is None else int(n_ssm)


class SequenceModel(SequenceModule):
    """Flexible isotropic deep neural network backbone.

    Options:
      - d_model: Model dimension. Inputs generally have shape (batch, length, d_model).
      - n_layers: Number of repeating blocks.
      - transposed: Transpose inputs so each layer receives (batch, d_model, length).
      - dropout: Dropout parameter applied on every residual and every layer.
      - tie_dropout: Tie dropout mask across sequence like nn.Dropout1d/nn.Dropout2d.
      - prenorm: Pre-norm vs. post-norm placement of the norm layer.
      - bidirectional: Concatenate two copies of each layer like a bi-LSTM.
      - n_repeat: Each layer is repeated n times per stage before applying (optional) pooling.
      - Layer config, must be specified.
      - residual: Residual config, or None for no residual.
      - norm: Normalization config (e.g. layer vs batch), or None for no norm.
      - pool: Config for pooling layer per stage, or None for no pooling.
      - track_norms: Log norms of each layer output.
      - dropinp: Input dropout.
    """
    def __init__(
        self,
        d_model: int,
        n_layers: int = 1,
        transposed: bool = False,
        dropout: int = 0.0,
        tie_dropout: bool = False,
        prenorm: bool = True,
        bidirectional: bool = False,
        n_repeat: int = 1,
        layer: Optional[Mapping] = None,
        residual: Optional[Mapping] = None,
        norm: Optional[Mapping] = None,
        pool: Optional[Mapping] = None,
        track_norms: bool = True,
        dropinp: int = 0.0,
        tdi: bool = False,
        tdi_scope: str = "first_layer",
        task_spectrum_method: str = "fisher_log_power",
        task_spectrum: Optional[Mapping] = None,
        tdi_optimizer: Optional[Mapping] = None,
        spectral_bias: Optional[Mapping] = None,
        selective_delta: Optional[Mapping] = None,
        first_layer_n_ssm: Optional[object] = None,
        trainloader=None,
    ):
        super().__init__()
        # Save arguments needed for forward pass
        self.d_model = d_model
        self.transposed = transposed
        self.track_norms = track_norms
        self.tdi_scope = str(tdi_scope).lower()
        if self.tdi_scope not in {"first_layer", "all_layers"}:
            raise ValueError("model.tdi_scope must be 'first_layer' or 'all_layers'.")

        # Input dropout (not really used)
        dropout_fn = partial(DropoutNd, transposed=self.transposed) if tie_dropout else nn.Dropout
        self.drop = dropout_fn(dropinp) if dropinp > 0.0 else nn.Identity()

        layer = to_list(layer, recursive=False)

        # Some special arguments are passed into each layer
        for _layer in layer:
            # If layers don't specify dropout, add it
            if _layer.get('dropout', None) is None:
                _layer['dropout'] = dropout
            # Ensure all layers are shaped the same way
            _layer['transposed'] = transposed

        # Duplicate layers
        layers = layer * n_layers * n_repeat

        task_conditioning_config = {
            "tdi": tdi,
            "tdi_scope": self.tdi_scope,
            "task_spectrum_method": task_spectrum_method,
            "task_spectrum": to_dict(task_spectrum, recursive=True) if task_spectrum is not None else {},
            "tdi_optimizer": to_dict(tdi_optimizer, recursive=True) if tdi_optimizer is not None else {},
            "spectral_bias": to_dict(spectral_bias, recursive=True) if spectral_bias is not None else {},
            "first_layer_n_ssm": first_layer_n_ssm,
        }
        selective_delta_config = to_dict(selective_delta, recursive=True) if selective_delta is not None else {}

        # Instantiate layers. TDI-All uses the same task-spectrum configuration
        # and trainloader for every S4 block. The estimator caches this spectrum,
        # so it is computed once and copied to each layer.
        _layers = []
        conditioned_layer_indices = []
        d = d_model
        for l, layer_cfg in enumerate(layers):
            # Pool at the end of every n_repeat blocks
            pool_cfg = pool if (l+1) % n_repeat == 0 else None
            block_layer_cfg = deepcopy(layer_cfg)
            supports_task_conditioning = _supports_task_conditioning(block_layer_cfg)
            condition_this_layer = supports_task_conditioning and (
                l == 0 or (bool(tdi) and self.tdi_scope == "all_layers")
            )
            if condition_this_layer:
                if isinstance(block_layer_cfg, str):
                    block_layer_cfg = {"_name_": block_layer_cfg}
                block_layer_cfg["task_spectrum_config"] = task_conditioning_config
                if bool(tdi):
                    conditioned_layer_indices.append(l)
            # Selective dynamics are a controlled first-layer-only extension.
            # Passing nothing to later blocks keeps their construction byte-for-byte
            # identical to the original deep S4D backbone.
            if l == 0 and bool(selective_delta_config.get("enabled", False)):
                if isinstance(block_layer_cfg, str):
                    block_layer_cfg = {"_name_": block_layer_cfg}
                block_layer_cfg["selective_delta"] = deepcopy(selective_delta_config)
            block_trainloader = trainloader if (condition_this_layer or _uses_autocorr_init(block_layer_cfg)) else None
            if block_trainloader is not None:
                block = SequenceResidualBlock(
                    d,
                    l+1,
                    prenorm=prenorm,
                    bidirectional=bidirectional,
                    dropout=dropout,
                    tie_dropout=tie_dropout,
                    transposed=transposed,
                    layer=block_layer_cfg,
                    residual=residual,
                    norm=norm,
                    pool=pool_cfg,
                    trainloader=block_trainloader,
                )
            else:
                block = SequenceResidualBlock(
                    d,
                    l+1,
                    prenorm=prenorm,
                    bidirectional=bidirectional,
                    dropout=dropout,
                    tie_dropout=tie_dropout,
                    transposed=transposed,
                    layer=block_layer_cfg,
                    residual=residual,
                    norm=norm,
                    pool=pool_cfg,
                )
            _layers.append(block)
            d = block.d_output

        self.d_output = d
        self.layers = nn.ModuleList(_layers)
        self.tdi_metadata = {
            "scope": self.tdi_scope,
            "conditioned_layer_indices": conditioned_layer_indices,
            "num_layers": len(_layers),
            "n_ssm_by_layer": [_n_ssm_from_block(block) for block in _layers],
            "task_spectrum_config": task_conditioning_config,
            "selective_delta": selective_delta_config,
        }
        if prenorm:
            if norm is None:
                self.norm = None
            elif isinstance(norm, str):
                self.norm = Normalization(self.d_output, transposed=self.transposed, _name_=norm)
            else:
                self.norm = Normalization(self.d_output, transposed=self.transposed, **norm)
        else:
            self.norm = nn.Identity()

    def forward(self, inputs, *args, state=None, **kwargs):
        """ Inputs assumed to be (batch, sequence, dim) """
        if self.transposed: inputs = rearrange(inputs, 'b ... d -> b d ...')
        inputs = self.drop(inputs)

        # Track norms
        if self.track_norms: output_norms = [torch.mean(inputs.detach() ** 2)]

        # Apply layers
        outputs = inputs
        prev_states = [None] * len(self.layers) if state is None else state
        next_states = []
        for layer, prev_state in zip(self.layers, prev_states):
            outputs, state = layer(outputs, *args, state=prev_state, **kwargs)
            next_states.append(state)
            if self.track_norms: output_norms.append(torch.mean(outputs.detach() ** 2))
        if self.norm is not None: outputs = self.norm(outputs)

        if self.transposed: outputs = rearrange(outputs, 'b d ... -> b ... d')

        if self.track_norms:
            metrics = to_dict(output_norms, recursive=False)
            self.metrics = {f'norm/{i}': v for i, v in metrics.items()}

        return outputs, next_states

    @property
    def d_state(self):
        d_states = [layer.d_state for layer in self.layers]
        return sum([d for d in d_states if d is not None])

    @property
    def state_to_tensor(self):
        # Slightly hacky way to implement this in a curried manner (so that the function can be extracted from an instance)
        # Somewhat more sound may be to turn this into a @staticmethod and grab subclasses using hydra.utils.get_class
        def fn(state):
            x = [_layer.state_to_tensor(_state) for (_layer, _state) in zip(self.layers, state)]
            x = [_x for _x in x if _x is not None]
            return torch.cat( x, dim=-1)
        return fn

    def default_state(self, *batch_shape, device=None):
        return [layer.default_state(*batch_shape, device=device) for layer in self.layers]

    def step(self, x, state, **kwargs):
        # Apply layers
        prev_states = [None] * len(self.layers) if state is None else state
        next_states = []
        for layer, prev_state in zip(self.layers, prev_states):
            x, state = layer.step(x, state=prev_state, **kwargs)
            next_states.append(state)

        x = self.norm(x)

        return x, next_states
