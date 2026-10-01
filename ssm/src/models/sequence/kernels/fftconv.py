"""Module for FFT convolution that accepts a flexible kernel parameterization."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange, repeat

from src.models.sequence import SequenceModule
from src.models.sequence.kernels import registry as kernel_registry
from src.models.nn import Activation, DropoutNd

contract = torch.einsum

class FFTConv(SequenceModule):
    """Implements an FFT Convolution around a convolution kernel.

    d_model (H): Model dimension (in CNN terminology, this would be "channels").
    l_max (L): The maximum kernel length. Set l_max=None to always use a global kernel.
    channels: Can be interpreted as a number of "heads"; the SSM is a map from a 1-dim to C-dim sequence. It's not recommended to change this; instead, increase d_model for larger models.
    bidirectional: If True, convolution kernel will be two-sided.
    activation: Activation after the full convolution.
    transposed, dropout, tie_dropout: More general model options, see SequenceModule.
    mode: Which kernel algorithm to use. 'nplr' is the full S4 model; 'diag' is the simpler S4D. Other options can be found in the kernel registry.

    kernel_args: See the class .kernel.SSMKernel for the kernel constructor which accepts kernel_args. Relevant options that are worth considering and tuning include "mode", "init", "dt_min", "dt_max", "lr"
    """

    def __init__(
        self,
        d_model,
        l_max=None,
        channels=1,
        swap_channels=False,
        bidirectional=False,
        activation=None, # Activation after layer
        transposed=True,
        dropout=0.0,
        tie_dropout=False,
        drop_kernel=0.0,
        mode='dplr',
        kernel=None,
        trainloader=None,
        frequency_tuning=None,
        autocorr_init=None,
        selective_delta=None,
        **kernel_args,  # Arguments passed into inner convolution kernel
    ):
        super().__init__()
        self.d_model = d_model
        self.L = self.l_max = l_max
        self.bidirectional = bidirectional
        self.channels = channels
        self.transposed = transposed
        self.swap_channels = swap_channels
        self.frequency_tuning = frequency_tuning or {}
        self.autocorr_init = autocorr_init or {}
        self.selective_delta_cfg = selective_delta or {}
        self.selective_delta_enabled = bool(self.selective_delta_cfg.get("enabled", False))
        self.selective_delta_epsilon = float(self.selective_delta_cfg.get("epsilon", 0.0))
        self.selective_delta_checkpoint_chunk_size = int(
            self.selective_delta_cfg.get("checkpoint_chunk_size", 64)
        )
        beta = float(self.frequency_tuning.get("beta", 0.0))
        beta_trainable = bool(self.frequency_tuning.get("beta_trainable", False))
        self.frequency_beta_trainable = beta_trainable
        self.frequency_filter_enabled = bool(self.frequency_tuning.get("enabled", False)) and (
            beta_trainable or beta != 0.0
        )
        if beta_trainable:
            self.frequency_beta = nn.Parameter(torch.tensor(beta, dtype=torch.float))
        else:
            self.register_buffer("frequency_beta", torch.tensor(beta, dtype=torch.float), persistent=False)


        if activation is not None and activation.startswith('glu'):
            channels *= 2
        self.activation = Activation(activation, dim=1 if self.transposed else -1)

        self.D = nn.Parameter(torch.randn(channels, self.d_model))

        if self.bidirectional:
            channels *= 2

        # Inner convolution kernel
        if mode is not None:
            assert kernel is None, "Pass either mode or kernel but not both"
            # log.info(
            #     "Argument 'mode' is deprecated and renamed to 'kernel',"
            #     "and will be removed in a future version."
            # )
            kernel, mode = mode, kernel
        kernel_cls = kernel_registry[kernel]
        if kernel == 'diag' or kernel == 's4d':
            self.kernel = kernel_cls(
                d_model=self.d_model,
                l_max=self.l_max,
                channels=channels,
                trainloader=trainloader,
                frequency_tuning=self.frequency_tuning,
                autocorr_init=self.autocorr_init,
                **kernel_args,
            )
        else:
            self.kernel = kernel_cls(
                d_model=self.d_model,
                l_max=self.l_max,
                channels=channels,
                **kernel_args,
            )

        # This is intentionally attached to FFTConv (rather than the kernel): it
        # sees precisely the first S4 layer input z_t. SequenceModel only passes
        # the configuration to layer 0, so later S4 layers remain untouched.
        self.delta_selector = None
        if self.selective_delta_enabled:
            if kernel not in {'diag', 's4d'}:
                raise ValueError("selective_delta is only supported by the diagonal S4D kernel.")
            self.delta_selector = nn.Linear(self.d_model, self.d_model)
            selector_seed = int(self.selective_delta_cfg.get("selector_seed", 0))
            generator = torch.Generator(device='cpu').manual_seed(selector_seed)
            with torch.no_grad():
                self.delta_selector.weight.normal_(
                    mean=0.0, std=self.d_model ** -0.5, generator=generator
                )
                self.delta_selector.bias.zero_()
        self._selective_delta_stats = None

        dropout_fn = DropoutNd if tie_dropout else nn.Dropout
        self.drop = dropout_fn(dropout) if dropout > 0.0 else nn.Identity()
        self.drop_kernel = nn.Dropout(drop_kernel) if drop_kernel > 0.0 else nn.Identity()

    def _apply_frequency_filter(self, x):
        beta = self.frequency_beta.to(device=x.device, dtype=x.dtype)
        if not self.frequency_filter_enabled:
            return x
        if not self.frequency_beta_trainable and torch.allclose(beta.detach(), beta.detach().new_zeros(())):
            return x
        L = x.size(-1)
        freqs = torch.fft.rfftfreq(L, d=1.0, device=x.device).to(dtype=x.dtype)
        weights = (1.0 + 2.0 * torch.pi * freqs).pow(beta)
        x_f = torch.fft.rfft(x, n=L)
        return torch.fft.irfft(x_f * weights, n=L)

    def _record_selective_delta_stats(self, ratio):
        detached = ratio.detach()
        self._selective_delta_stats = {
            "sum": detached.sum(),
            "count": detached.new_tensor(detached.numel()),
            "min": detached.min(),
            "max": detached.max(),
        }
        # Model metrics are useful for immediate W&B inspection. The callback
        # aggregates these batch summaries into epoch/test statistics.
        self.metrics = {
            "selective_delta/ratio_mean": self._selective_delta_stats["sum"] / self._selective_delta_stats["count"],
            "selective_delta/ratio_min": self._selective_delta_stats["min"],
            "selective_delta/ratio_max": self._selective_delta_stats["max"],
        }

    def _selective_scan(self, x, ratio, C, rate=1.0, checkpoint_scan=None):
        """ZOH diagonal SSM scan for one causal direction.

        x and ratio are (B, H, L); C is (C, H, N). A/B/dt are obtained from
        the ordinary S4D kernel, hence remain shared across time.
        """
        if getattr(self.kernel, "disc", None) != "zoh":
            raise ValueError("selective_delta currently requires S4D disc='zoh'.")
        dt, A, B, _ = self.kernel._get_params(rate=rate)
        if B.size(0) != 1:
            raise RuntimeError("Selective S4D expects one shared input B matrix.")
        batch, hidden, length = x.shape
        state = torch.zeros(batch, hidden, A.size(-1), dtype=A.dtype, device=x.device)
        B = B[0]

        def scan_chunk(initial_state, x_chunk, ratio_chunk):
            chunk_outputs = []
            chunk_state = initial_state
            for t in range(x_chunk.size(-1)):
                dt_t = dt.unsqueeze(0) * ratio_chunk[..., t].unsqueeze(-1)
                dtA = dt_t * A.unsqueeze(0)
                dA = torch.exp(dtA)
                # torch.expm1 lacks a ComplexFloat CUDA kernel in the older
                # cccl1 PyTorch runtime. This is algebraically identical and
                # matches the existing S4D kernel implementation.
                dB = B.unsqueeze(0) * (torch.exp(dtA) - 1.0) / A.unsqueeze(0)
                chunk_state = dA * chunk_state + dB * x_chunk[..., t].unsqueeze(-1)
                chunk_outputs.append(2.0 * contract('chn,bhn->bch', C, chunk_state).real)
            return torch.stack(chunk_outputs, dim=-1), chunk_state

        # A 1024-step selective scan otherwise retains every complex state for
        # backward (notably 128x256 CIFAR batches). Checkpointing 64-step
        # blocks preserves the exact objective and optimizer batch while
        # recomputing local dynamics during backward to bound activation memory.
        chunk_size = self.selective_delta_checkpoint_chunk_size
        use_checkpoint = (
            self.training and torch.is_grad_enabled() and chunk_size > 0 and length > chunk_size
        )
        if checkpoint_scan is not None:
            use_checkpoint = bool(checkpoint_scan) and use_checkpoint
        outputs = []
        for start in range(0, length, chunk_size if chunk_size > 0 else length):
            end = min(start + (chunk_size if chunk_size > 0 else length), length)
            x_chunk, ratio_chunk = x[..., start:end], ratio[..., start:end]
            if use_checkpoint:
                y_chunk, state = checkpoint(
                    scan_chunk, state, x_chunk, ratio_chunk, use_reentrant=False,
                )
            else:
                y_chunk, state = scan_chunk(state, x_chunk, ratio_chunk)
            outputs.append(y_chunk)
        return torch.cat(outputs, dim=-1)

    def _selective_convolution(
        self, x, epsilon, force_recurrent=False, rate=1.0, record_stats=True, checkpoint_scan=None,
    ):
        """Return the SSM + D output, before FFTConv dropout/activation."""
        if not force_recurrent and not torch.is_tensor(epsilon) and float(epsilon) == 0.0:
            return None
        if not force_recurrent and torch.is_tensor(epsilon) and epsilon.detach().numel() == 1 and float(epsilon.detach()) == 0.0:
            return None
        z = x.transpose(-1, -2)
        log_ratio = torch.tanh(self.delta_selector(z))
        ratio = torch.exp(torch.as_tensor(epsilon, dtype=x.dtype, device=x.device) * log_ratio)
        ratio = ratio.transpose(-1, -2)
        # torch.func.jvp wraps tensors in a Functorch dispatch key which cannot
        # be materialized by Tensor.new_tensor(). Diagnostics do not contribute
        # to the reported training/test Delta statistics, so bypass collection.
        if record_stats:
            self._record_selective_delta_stats(ratio)
        _, _, _, C = self.kernel._get_params(rate=rate)
        if self.bidirectional:
            # The second S4D channel is the anti-causal branch in FFTConv.
            y_f = self._selective_scan(x, ratio, C[:1], rate=rate, checkpoint_scan=checkpoint_scan)
            y_b = self._selective_scan(
                x.flip(-1), ratio.flip(-1), C[1:2], rate=rate, checkpoint_scan=checkpoint_scan,
            ).flip(-1)
            y = y_f + y_b
        else:
            y = self._selective_scan(x, ratio, C, rate=rate, checkpoint_scan=checkpoint_scan)
        return y + contract('bhl,ch->bchl', x, self.D)

    def _forward_impl(
        self, x, state=None, rate=1.0, epsilon=None, force_recurrent=False,
        record_stats=True, checkpoint_scan=None,
    ):
        """
        x: (B D L) if self.transposed else (B L D)
        """

        # Always work with (B D L) dimension in this module
        if not self.transposed: x = x.transpose(-1, -2)
        x = self._apply_frequency_filter(x)
        L = x.size(-1)

        if epsilon is None:
            epsilon = self.selective_delta_epsilon
        y = None
        if self.selective_delta_enabled:
            if state is not None and (force_recurrent or float(torch.as_tensor(epsilon).detach()) != 0.0):
                raise NotImplementedError("State forwarding is not implemented for selective S4D.")
            y = self._selective_convolution(
                x, epsilon, force_recurrent=force_recurrent, rate=rate,
                record_stats=record_stats, checkpoint_scan=checkpoint_scan,
            )

        if y is None:
            # Compute SS Kernel
            l_kernel = L if self.L is None else min(L, round(self.L / rate))
            k, k_state =  self.kernel(L=l_kernel, rate=rate, state=state) # (C H L) (B C H L)

            # Convolution
            if self.bidirectional:
                k0, k1 = rearrange(k, '(s c) h l -> s c h l', s=2)
                k = F.pad(k0, (0, L)) \
                        + F.pad(k1.flip(-1), (L, 0))
            # The above has an off-by-one in the reverse direction
            # This is a deliberate choice since the off-by-one should not affect any applications
            # This can be amended which may be very slightly slower
            # k = F.pad(k0, (0, L)) \
            #         + F.pad(k1[..., 1:].flip(-1), (L+1, 0)) \
            #         + F.pad(k1[..., :1], (0, l_kernel+L-1))

            # Kernel dropout
            k = self.drop_kernel(k)

        # In principle, we could pad to l_kernel+L-1 instead of l_kernel+L, but we choose the latter for
        # equational simplicity. Additionally, we have not experimented to compare the efficiency of the two.
            k_f = torch.fft.rfft(k, n=l_kernel+L) # (C H L)
            x_f = torch.fft.rfft(x, n=l_kernel+L) # (B H L)
            y_f = contract('bhl,chl->bchl', x_f, k_f)
            y = torch.fft.irfft(y_f, n=l_kernel+L)[..., :L] # (B C H L)


        # Compute D term in state space equation - essentially a skip connection
            y = y + contract('bhl,ch->bchl', x, self.D)

        # Compute state update
            if state is not None:
                assert not self.bidirectional, "Bidirectional not supported with state forwarding"
                y = y + k_state #
                next_state = self.kernel.forward_state(x, state)
            else:
                next_state = None
        else:
            next_state = None


        # Reshape to flatten channels
        if self.swap_channels:
            y = rearrange(y, 'b c h l -> b (h c) l')
        else:
            y = rearrange(y, 'b c h l -> b (c h) l')

        y = self.drop(y)  # DropoutNd better with transposed=True

        if not self.transposed: y = y.transpose(-1, -2)
        y = self.activation(y)

        return y, next_state

    def forward(self, x, state=None, rate=1.0, **kwargs): # absorbs return_output and transformer src mask
        return self._forward_impl(x, state=state, rate=rate)

    def forward_with_selective_epsilon(
        self, x, epsilon, force_recurrent=False, record_stats=False, checkpoint_scan=None,
    ):
        """Diagnostic-only first-layer output with an explicit epsilon value."""
        return self._forward_impl(
            x, epsilon=epsilon, force_recurrent=force_recurrent,
            record_stats=record_stats, checkpoint_scan=checkpoint_scan,
        )[0]


    def setup_step(self, **kwargs):
        self.kernel._setup_step(**kwargs)

    def step(self, x, state):
        """Step one time step as a recurrent model. Intended to be used during validation.

        x: (B H)
        state: (B H N)
        Returns: output (B H), state (B H N)
        """

        y, next_state = self.kernel.step(x, state) # (B C H)
        y = y + x.unsqueeze(-2) * self.D
        y = rearrange(y, 'b c h -> b (c h)')
        y = self.activation(y)
        return y, next_state

    def default_state(self, *batch_shape, device=None):
        # kernel is not a SequenceModule so it doesn't need to adhere to same interface
        # the kernel will know the device of its own parameters
        return self.kernel.default_state(*batch_shape)

    @property
    def d_state(self):
        return self.kernel.d_state

    @property
    def d_output(self):
        return self.d_model * self.channels

    @property
    def state_to_tensor(self):
        return self.kernel.state_to_tensor
