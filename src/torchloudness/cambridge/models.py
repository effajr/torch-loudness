import math
from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.fft import rfft, rfftfreq
import torch.nn.functional as F
from torch.signal.windows import hann

from torchloudness.cambridge.core import CamLoudnessModel


class Moore1997(CamLoudnessModel):
    def __init__(self, fs: int, **kwargs):
        super().__init__(fs=fs, **kwargs)

    def compute_psd(self, sig: Tensor) -> Tuple[Tensor, Tensor]:
        spect = rfft(sig, dim=-1)
        comp_fq = rfftfreq(sig.shape[-1], d=1.0/self.fs).to(sig.device, dtype=self.dtype)
        fft_len = spect.shape[-1]
        comp_int = spect.abs().pow(2) / (fft_len**2)
        # Check if we need to update the cached filter curve
        if self.outer_middle_tf is None or self.outer_middle_tf.shape[0] != comp_fq.shape[0]:
            self.outer_middle_tf = self._get_outer_middle_gain(comp_fq)
        # Apply filter: P_filtered(f) = P_input(f) * |H(f)|^2
        comp_int = comp_int * self.outer_middle_tf
        # Reshape to add a temporal dimension
        comp_int = comp_int.unsqueeze(1)
        return comp_fq, comp_int


class Glasberg2002(CamLoudnessModel):
    def __init__(self, fs: int, time_step: float=1e-3, **kwargs):
        self.time_step = time_step
        self.fft_len = kwargs.pop('fft_len', 2048)
        self.v_limiting_indices = kwargs.pop('v_limiting_indices', [4050, 2540, 1250, 500, 80])
        self.hann_len_ms = kwargs.pop('hann_len_ms', [2, 4, 8, 16, 32, 64])
        super().__init__(fs=fs, **kwargs)
        self._setup_multiscale_parameters()
    
    def _setup_multiscale_parameters(self):
        self.update_rate = int(round(self.time_step*self.fs))
        self.register_buffer("hann_len_smp", (torch.round(torch.tensor(self.hann_len_ms) / 1000 * self.fs).long()))

    @staticmethod
    def frame_signal(in_sig: Tensor, frame_len: int, hop: int, n_frames: int) -> Tensor:
        batch_size = in_sig.shape[0]
        return in_sig.as_strided(size=(batch_size, n_frames, frame_len), stride=(in_sig.stride(0), hop, 1))

    def acg_integration(self, in_sig: Tensor, alpha_a: Optional[float] = None, alpha_r: Optional[float] = None, mode: Optional[str] = None) -> Tensor:
        # Definition of integration parameters
        if not alpha_a or not alpha_r:
            if mode:
                if mode == "short": alpha_a, alpha_r = 0.045, 0.02
                elif mode == "long": alpha_a, alpha_r = 0.01, 0.0005
                else: raise ValueError(f"Invalid mode. Must be 'short' or 'long', got {mode} instead.")
            else:
                raise ValueError("Input variables alpha_a and alpha_r cannot be None when mode is None.") 
        alpha_a *= self.time_step / 1e-3
        alpha_r *= self.time_step / 1e-3
        # Initialization
        len_sig = in_sig.shape[1]
        out_sig = torch.zeros_like(in_sig)
        out_sig[:, 0] = in_sig[:, 0]
        # Recursive ACG integration
        for n in range(1, len_sig):
            s_n = in_sig[:, n]
            s_prev = out_sig[:, n-1]
            attack = s_n > s_prev
            out_sig[:, n] = torch.where(attack,
                                        alpha_a * s_n + (1.0 - alpha_a) * s_prev,
                                        alpha_r * s_n + (1.0 - alpha_r) * s_prev,)  # Eq. (1)+(3)
        return out_sig
    
    def compute_psd(self, sig: Tensor) -> Tuple[Tensor, Tensor]:
        batch_size, x_len = sig.shape
        device = self._device_ref.device
        # Computation of spectrum using multiple resolutions
        hann_wins = [hann(h, sym=False).to(device=device, dtype=self.dtype) for h in self.hann_len_smp]
        hann_norm = [torch.sum(w ** 2) for w in hann_wins]
        num_blocks = int(math.ceil(x_len / self.update_rate))
        max_hann = int(self.hann_len_smp.max().item())
        total_len = (num_blocks - 1) * self.update_rate + max_hann
        pad_len = max(0, total_len - x_len)
        x_pad = F.pad(sig, (0, pad_len))      # (batch_size, x_len)
        spects = []
        for j, hann_len in enumerate(self.hann_len_smp):
            hl = hann_len.item()
            frames = self.frame_signal(x_pad, hl, self.update_rate, num_blocks)
            frames = frames * hann_wins[j]
            s = torch.fft.rfft(frames, n=self.fft_len, dim=-1)
            spects.append(s)
        # Stitching of the multi-resolution spectrum
        half = self.fft_len // 2 + 1
        spect = torch.zeros((batch_size, frames.shape[1], half), device=device, dtype=self.dtype)
        comp_fq = torch.linspace(0, self.fs/2, half, device=device, dtype=self.dtype)
        one_hz = (self.fft_len + 2) / self.fs
        v = self.v_limiting_indices
        bins = [int(round(vk * one_hz)) for vk in v]
        spect[..., bins[0]+1:] = torch.abs(spects[0][..., bins[0]+1:])**2 / hann_norm[0]
        spect[..., bins[1]+1:bins[0]+1] = torch.abs(spects[1][..., bins[1]+1:bins[0]+1])**2 / hann_norm[1]
        spect[..., bins[2]+1:bins[1]+1] = torch.abs(spects[2][..., bins[2]+1:bins[1]+1])**2 / hann_norm[2]
        spect[..., bins[3]+1:bins[2]+1] = torch.abs(spects[3][..., bins[3]+1:bins[2]+1])**2 / hann_norm[3]
        spect[..., bins[4]+1:bins[3]+1] = torch.abs(spects[4][..., bins[4]+1:bins[3]+1])**2 / hann_norm[4]
        spect[..., :bins[4]] = torch.abs(spects[5][..., :bins[4]])**2 / hann_norm[5]
        # Application of the outer/midle ear filter (in the frequency domain)
        if not hasattr(self, 'outer_middle_tf') or self.outer_middle_tf is None:
             self.outer_middle_tf = self._get_outer_middle_gain(comp_fq)        
        spect = spect * self.outer_middle_tf    # (batch, time, freq)
        # Final intensity calculation
        comp_int = 2 * spect / one_hz / self.fs
        return comp_fq, comp_int   
