import torch
import torch.nn as nn
from .hippo import transition
from .task_conditioned_reservoir import (
    assemble_task_conditioned_state_space,
    build_task_conditioned_template,
    extract_resonant_block_parameters,
)
import matplotlib.pyplot as plt
import os

class Reservoir(nn.Module):
    def __init__(self,
                 input_size,
                 hidden_size,
                 spectral_radius=0.9,
                 train_W_in=False,
                 train_W=False,
                 nonlinearity='linear',
                 bias=False,
                 **kwargs):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.spectral_radius = spectral_radius
        self.nonlinearity = nonlinearity
        self.spectral_dynamic_dt_enabled = False
        self.spectral_dynamic_dt_scale = 0.0
        self.spectral_dynamic_dt_ratio_min = 1.0
        self.spectral_dynamic_dt_ratio_max = 1.0
        self.spectral_dynamic_dt_gate = None
        self.spectral_closed_form_enabled = False
        init, dt = kwargs.get('ssm', ('fout', 0.01))
        tdi = kwargs.get('tdi', False)
        spectral_bias_cfg = kwargs.get('spectral_bias', None) or {}
        self.spectral_bias_enabled = bool(spectral_bias_cfg.get('enabled', False))
        self.spectral_bias_mode = spectral_bias_cfg.get('mode', 'hard')
        find_ssm_method = kwargs.get('find_ssm_method', 'backprop')
        device = kwargs.get('device', torch.device('cpu'))
        if tdi:
            from utils.find_ssm import get_find_ssm_method

            find_ssm = get_find_ssm_method(find_ssm_method)
            trainloader = kwargs.get('trainloader', None)
            num_classes = kwargs.get('num_classes', 10)
            tdi_lr = kwargs.get('tdi_lr', 0.001)
            task_spectrum_method = kwargs.get('task_spectrum_method', 'fisher_log_power')
            artifact_dir = kwargs.get('artifact_dir', None)
            if trainloader is None:
                raise ValueError("trainloader must be provided for TDI initialization.")
        if self.spectral_bias_enabled:
            if tdi:
                raise ValueError("TDI and spectral_bias cannot be enabled at the same time.")
            if input_size != 1:
                raise ValueError("spectral_bias currently only supports input_size=1.")
            if hidden_size % 2 != 0:
                raise ValueError("spectral_bias requires an even hidden_size.")
            if train_W or train_W_in:
                raise ValueError("When spectral_bias is enabled, keep train_W/train_W_in disabled and use spectral_bias.mode='soft'.")
            if self.spectral_bias_mode not in {'hard', 'soft'}:
                raise ValueError("spectral_bias.mode must be 'hard' or 'soft'.")
            trainloader = kwargs.get('trainloader', None)
            num_classes = kwargs.get('num_classes', 10)
            if trainloader is None:
                raise ValueError("trainloader must be provided when spectral_bias is enabled.")
            dynamic_dt_cfg = spectral_bias_cfg.get('dynamic_dt', None) or {}
            self.spectral_dynamic_dt_enabled = bool(dynamic_dt_cfg.get('enabled', False))
            self.spectral_dynamic_dt_scale = float(dynamic_dt_cfg.get('scale', 0.2))
            self.spectral_dynamic_dt_ratio_min = float(dynamic_dt_cfg.get('ratio_min', 0.5))
            self.spectral_dynamic_dt_ratio_max = float(dynamic_dt_cfg.get('ratio_max', 2.0))
            if self.spectral_dynamic_dt_ratio_min <= 0:
                raise ValueError("spectral_bias.dynamic_dt.ratio_min must be positive.")
            if self.spectral_dynamic_dt_ratio_max < self.spectral_dynamic_dt_ratio_min:
                raise ValueError("spectral_bias.dynamic_dt.ratio_max must be >= ratio_min.")
            if self.spectral_dynamic_dt_enabled:
                self.spectral_dynamic_dt_gate = nn.Linear(input_size, 1)
                nn.init.zeros_(self.spectral_dynamic_dt_gate.weight)
                nn.init.zeros_(self.spectral_dynamic_dt_gate.bias)

        # Hippo initialization
        A, B = transition(init, hidden_size)
        A, B, dt = torch.tensor(A, dtype=torch.float32), torch.tensor(B, dtype=torch.float32), torch.tensor(dt, dtype=torch.float32)
        if self.spectral_bias_enabled:
            template = build_task_conditioned_template(
                trainloader=trainloader,
                num_classes=num_classes,
                hidden_size=hidden_size,
                base_dt=float(dt.item()),
                device=device,
                task_spectrum_method=spectral_bias_cfg.get('task_spectrum_method', 'fisher_log_power'),
                base_family=spectral_bias_cfg.get('base_family', 'foud'),
                base_mode_ratio=float(spectral_bias_cfg.get('base_mode_ratio', 0.25)),
                alpha_min=float(spectral_bias_cfg.get('alpha_min', 0.05)),
                alpha_max=float(spectral_bias_cfg.get('alpha_max', 1.0)),
                gain_min=float(spectral_bias_cfg.get('gain_min', 0.1)),
                gain_scale=float(spectral_bias_cfg.get('gain_scale', 1.0)),
                zoom_strength=float(spectral_bias_cfg.get('zoom_strength', 1.0)),
                zoom_min=float(spectral_bias_cfg.get('zoom_min', 0.5)),
                zoom_max=float(spectral_bias_cfg.get('zoom_max', 2.0)),
            )
            self.spectral_residual_scale = float(spectral_bias_cfg.get('residual_scale', 0.2))
            self.spectral_delta_a_rank = int(spectral_bias_cfg.get('delta_a_rank', 4))
            self.spectral_delta_a_scale = float(spectral_bias_cfg.get('delta_a_scale', 0.05))
            self.spectral_delta_b_scale = float(spectral_bias_cfg.get('delta_b_scale', 0.05))
            if self.spectral_dynamic_dt_enabled:
                self.spectral_delta_a_rank = 0
                self.spectral_delta_a_scale = 0.0
                self.spectral_closed_form_enabled = True
            if self.spectral_delta_a_rank < 0:
                raise ValueError("spectral_bias.delta_a_rank must be non-negative.")
            self.register_buffer('spectral_task_omega_template', template['task_omega'].detach())
            self.register_buffer('spectral_task_alpha_template', template['task_alpha'].detach())
            self.register_buffer('spectral_task_gain_template', template['task_gain'].detach())
            self.register_buffer('spectral_base_A', template['base_A'].detach())
            self.register_buffer('spectral_base_B', template['base_B'].detach())
            self.register_buffer('spectral_dt_template', template['dt'].detach())
            self.register_buffer('spectral_task_spectrum', template['task_spectrum'].detach())
            base_alpha_template, base_omega_template = extract_resonant_block_parameters(template['base_A'])
            self.register_buffer('spectral_base_alpha_template', base_alpha_template.detach())
            self.register_buffer('spectral_base_omega_template', base_omega_template.detach())
            zero_omega = torch.zeros_like(self.spectral_task_omega_template)
            zero_alpha = torch.zeros_like(self.spectral_task_alpha_template)
            zero_gain = torch.zeros_like(self.spectral_task_gain_template)
            zero_dt = torch.zeros((), dtype=self.spectral_dt_template.dtype, device=self.spectral_dt_template.device)
            zero_delta_b = torch.zeros(hidden_size, dtype=self.spectral_dt_template.dtype, device=self.spectral_dt_template.device)
            zero_delta_a_left = torch.zeros(
                hidden_size,
                self.spectral_delta_a_rank,
                dtype=self.spectral_dt_template.dtype,
                device=self.spectral_dt_template.device,
            )
            zero_delta_a_right = torch.zeros_like(zero_delta_a_left)
            if self.spectral_bias_mode == 'soft':
                self.spectral_delta_omega = nn.Parameter(zero_omega)
                self.spectral_delta_alpha = nn.Parameter(zero_alpha)
                self.spectral_delta_gain = nn.Parameter(zero_gain)
                self.spectral_delta_dt = nn.Parameter(zero_dt)
                self.spectral_delta_a_left = nn.Parameter(zero_delta_a_left)
                self.spectral_delta_a_right = nn.Parameter(zero_delta_a_right)
                self.spectral_delta_b = nn.Parameter(zero_delta_b)
            else:
                self.register_buffer('spectral_delta_omega', zero_omega)
                self.register_buffer('spectral_delta_alpha', zero_alpha)
                self.register_buffer('spectral_delta_gain', zero_gain)
                self.register_buffer('spectral_delta_dt', zero_dt)
                self.register_buffer('spectral_delta_a_left', zero_delta_a_left)
                self.register_buffer('spectral_delta_a_right', zero_delta_a_right)
                self.register_buffer('spectral_delta_b', zero_delta_b)
            A, B, dt = assemble_task_conditioned_state_space(
                task_omega_template=self.spectral_task_omega_template,
                task_alpha_template=self.spectral_task_alpha_template,
                task_gain_template=self.spectral_task_gain_template,
                base_A=self.spectral_base_A,
                base_B=self.spectral_base_B,
                dt_template=self.spectral_dt_template,
                residual_scale=self.spectral_residual_scale,
                delta_a_left=self.spectral_delta_a_left,
                delta_a_right=self.spectral_delta_a_right,
                delta_a_scale=self.spectral_delta_a_scale,
                delta_b=self.spectral_delta_b,
                delta_b_scale=self.spectral_delta_b_scale,
                delta_omega=self.spectral_delta_omega,
                delta_alpha=self.spectral_delta_alpha,
                delta_gain=self.spectral_delta_gain,
                delta_dt=self.spectral_delta_dt,
            )
        elif tdi:
            result, fft_to_plot, _ = find_ssm(
                trainloader=trainloader,
                num_classes=num_classes,
                lr=tdi_lr,
                num_iterations=[500,1000],
                verbose=True,
                init_ssm_params={'A': A, 'B': B, 'dt':dt},
                device=device,
                task_spectrum_method=task_spectrum_method,
            )
            A, B, dt = result[-1]['A'], result[-1]['B'], result[-1]['dt']
            task_fft = fft_to_plot[0]
            model_fft = fft_to_plot[1:]
            # plot
            plt.figure(figsize=(8,6))
            plt.plot(task_fft, label='Task FFT', color='black')
            for i, fft in enumerate(model_fft):
                if i == 0:
                    plt.plot(fft, label=f'Initial Model FFT', linestyle=':', color='red')
                else:
                    plt.plot(fft, label=f'Model FFT {i+1}', linestyle='--', alpha=0.7)
            plt.xlabel('Frequency')
            plt.ylabel('Magnitude')
            plt.title('FFT Comparison')
            plt.legend()
            plt.grid()
            if artifact_dir is not None:
                os.makedirs(artifact_dir, exist_ok=True)
                save_dir = artifact_dir
            else:
                os.makedirs('figs', exist_ok=True)
                save_dir = 'figs'
            plt.savefig(os.path.join(save_dir, 'tdi_fft_comparison.png'))
            plt.close()
        from utils.find_ssm import zoh_discretize

        Ad, Bd = zoh_discretize(A, B, dt)
        if self.spectral_bias_enabled:
            self.register_buffer('W_in', Bd.unsqueeze(-1))
            self.register_buffer('W', Ad)
        else:
            self.W_in = nn.Parameter(Bd.unsqueeze(-1))
            self.W = nn.Parameter(Ad)
            self.W_in.requires_grad = train_W_in
            self.W.requires_grad = train_W
        #eigenvalues = torch.linalg.eigvals(W).abs()
        #W *= spectral_radius / eigenvalues.max()
        #self.W = nn.Parameter(W)
        
        # Initialize bias
        if bias:
            self.b = nn.Parameter(torch.zeros(hidden_size))
        else:
            self.b = None

    def _get_state_space_params(self, device):
        if not self.spectral_bias_enabled:
            return None, None, None
        A, B, dt = assemble_task_conditioned_state_space(
            task_omega_template=self.spectral_task_omega_template,
            task_alpha_template=self.spectral_task_alpha_template,
            task_gain_template=self.spectral_task_gain_template,
            base_A=self.spectral_base_A,
            base_B=self.spectral_base_B,
            dt_template=self.spectral_dt_template,
            residual_scale=self.spectral_residual_scale,
            delta_a_left=self.spectral_delta_a_left,
            delta_a_right=self.spectral_delta_a_right,
            delta_a_scale=self.spectral_delta_a_scale,
            delta_b=self.spectral_delta_b,
            delta_b_scale=self.spectral_delta_b_scale,
            delta_omega=self.spectral_delta_omega,
            delta_alpha=self.spectral_delta_alpha,
            delta_gain=self.spectral_delta_gain,
            delta_dt=self.spectral_delta_dt,
        )
        return A.to(device), B.to(device), dt.to(device)

    def _get_recurrent_matrices(self, device):
        if not self.spectral_bias_enabled:
            return self.W_in, self.W
        from utils.find_ssm import zoh_discretize

        A, B, dt = self._get_state_space_params(device)
        Ad, Bd = zoh_discretize(A, B, dt)
        return Bd.unsqueeze(-1), Ad

    def _compute_dynamic_dt(self, u_t, dt_template):
        gate_logits = self.spectral_dynamic_dt_gate(u_t).squeeze(-1)
        log_ratio = self.spectral_dynamic_dt_scale * torch.tanh(gate_logits)
        ratio = torch.exp(log_ratio)
        ratio = torch.clamp(
            ratio,
            min=self.spectral_dynamic_dt_ratio_min,
            max=self.spectral_dynamic_dt_ratio_max,
        )
        return dt_template * ratio

    def _get_closed_form_parameters(self, device):
        residual_scale = self.spectral_residual_scale

        task_omega = self.spectral_task_omega_template
        task_alpha = self.spectral_task_alpha_template
        task_gain = self.spectral_task_gain_template
        dt = self.spectral_dt_template

        if self.spectral_delta_omega is not None:
            task_omega = task_omega * torch.exp(residual_scale * torch.tanh(self.spectral_delta_omega))
        if self.spectral_delta_alpha is not None:
            task_alpha = task_alpha * torch.exp(residual_scale * torch.tanh(self.spectral_delta_alpha))
        if self.spectral_delta_gain is not None:
            task_gain = task_gain * torch.exp(residual_scale * torch.tanh(self.spectral_delta_gain))
        if self.spectral_delta_dt is not None:
            dt = dt * torch.exp(residual_scale * torch.tanh(self.spectral_delta_dt))

        task_alpha = task_alpha.clamp_min(1e-4)
        task_gain = task_gain.clamp_min(1e-4)
        dt = dt.clamp_min(1e-5)

        task_modes = task_omega.numel()
        task_B = torch.zeros(
            2 * task_modes,
            dtype=task_gain.dtype,
            device=task_gain.device,
        )
        task_B[0::2] = task_gain

        if self.spectral_base_B.numel() > 0:
            B_full = torch.cat([task_B, self.spectral_base_B], dim=0)
        else:
            B_full = task_B
        if self.spectral_delta_b is not None and self.spectral_delta_b.numel() > 0 and self.spectral_delta_b_scale > 0:
            B_full = B_full + self.spectral_delta_b_scale * torch.tanh(self.spectral_delta_b).to(
                device=B_full.device,
                dtype=B_full.dtype,
            )

        if self.spectral_base_alpha_template.numel() > 0:
            alpha = torch.cat([task_alpha, self.spectral_base_alpha_template], dim=0)
            omega = torch.cat([task_omega, self.spectral_base_omega_template], dim=0)
        else:
            alpha = task_alpha
            omega = task_omega

        return (
            alpha.to(device),
            omega.to(device),
            B_full.to(device),
            dt.to(device),
        )

    def _closed_form_recurrent_step(self, h, u_t, alpha, omega, B_vector, dt_t):
        batch_size = h.shape[0]
        mode_count = alpha.numel()
        h_pairs = h.view(batch_size, mode_count, 2)
        z_prev = torch.complex(h_pairs[..., 0], h_pairs[..., 1])

        b_pairs = B_vector.view(mode_count, 2)
        coupling = torch.complex(b_pairs[:, 0], b_pairs[:, 1]).unsqueeze(0)
        poles = torch.complex(-alpha, omega).unsqueeze(0)
        dt_expanded = dt_t.unsqueeze(-1)

        transition = torch.exp(poles * dt_expanded)
        input_response = coupling * (transition - 1.0) / poles
        u_scalar = u_t.squeeze(-1).unsqueeze(-1).to(input_response.real.dtype)
        z_next = transition * z_prev + input_response * u_scalar
        return torch.stack([z_next.real, z_next.imag], dim=-1).reshape(batch_size, -1)
            
    def activate(self, x):
        if self.nonlinearity == 'tanh':
            return torch.tanh(x)
        elif self.nonlinearity == 'relu':
            return torch.relu(x)
        elif self.nonlinearity == 'linear':
            return x
        else:
            raise ValueError(f"Unsupported nonlinearity: {self.nonlinearity}")
        
    def forward(self, x):
        B, T, D = x.shape
        dynamic_dt_active = self.spectral_bias_enabled and self.spectral_dynamic_dt_enabled
        if dynamic_dt_active:
            alpha_cf, omega_cf, B_cf, dt_template = self._get_closed_form_parameters(x.device)
            W_in, W = None, None
        else:
            W_in, W = self._get_recurrent_matrices(x.device)
            alpha_cf, omega_cf, B_cf, dt_template = None, None, None, None
        
        # Direct convolution implementation if activation is purely linear and no bias
        if self.nonlinearity == 'linear' and self.b is None and not dynamic_dt_active:
            x_ = x.transpose(1, 2) # (B, D, T)
            # Convolution kernel
            K = [] # （T, H, D)
            W_power = torch.eye(self.hidden_size, device=x.device)
            for t in range(T):
                K.append(W_power @ W_in)
                W_power = W_power @ W
            
            K = torch.stack(K, dim=0) # (T, H, D)
            K_ = K.flip(0).permute(1, 2, 0) # (H, D, T)
            
            y = torch.nn.functional.conv1d(x_, K_, padding=T-1)[:, :, :T] # (B, H, T)
            y = y.transpose(1, 2) # (B, T, H)
        
        else:
            h = torch.zeros(B, self.hidden_size, device=x.device)
            outputs = []
            for t in range(T):
                u_t = x[:, t]
                if dynamic_dt_active:
                    dt_t = self._compute_dynamic_dt(u_t, dt_template)
                    pre_activation = self._closed_form_recurrent_step(
                        h,
                        u_t,
                        alpha_cf,
                        omega_cf,
                        B_cf,
                        dt_t,
                    )
                else:
                    pre_activation = u_t @ W_in.T + h @ W.T
                if self.b is not None:
                    pre_activation += self.b
                h = self.activate(pre_activation)
                outputs.append(h)
            y = torch.stack(outputs, dim=1)
                
        return y
    
class ESN(nn.Module):
    def __init__(self,
                 input_size,
                 hidden_size,
                 spectral_radius=0.9,
                 train_W_in=False,
                 train_W=False,
                 nonlinearity='tanh',
                 bias=False,
                 **kwargs):
        super().__init__()
        ssm = kwargs.pop('ssm', {'init': 'fout', 'dt': 0.01})
        init = ssm.get('init', 'fout')
        dt = ssm.get('dt', 0.01)
        num_classes = kwargs.get('num_classes', 10)
        self.reservoir = Reservoir(
            input_size=input_size,
            hidden_size=hidden_size,
            spectral_radius=spectral_radius,
            train_W_in=train_W_in,
            train_W=train_W,
            nonlinearity=nonlinearity,
            bias=bias,
            ssm=(init, dt),
            **kwargs
        )
        #self.readout = nn.Linear(hidden_size, num_classes)
        self.readout = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_classes)
        )

    def forward(self, x):
        y = self.reservoir(x)
        out = self.readout(y[:, -1])
        return out
