from abc import abstractmethod
from typing import Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
import torch
from torch import nn, Tensor

from torchloudness.cambridge.erb_scale import f2erb, f2erbrate, erbrate2f
from torchloudness.cambridge.config import GLASBERG_DATA_PATH


class CamLoudnessModel(nn.Module):
    def __init__(self, fs: int=32000, **kwargs):
        super().__init__()
        self.dtype = torch.float32  
        self.fs = fs
        self.register_buffer('_device_ref', torch.empty(0))    
        defaults = {'f_low': 20,
                    'erb_step': 0.25,
                    'erb_fc_min': 50,
                    'erb_fc_max': 15000,
                    'field_type': 'diffuse'}
        defaults.update(kwargs)
        for (k, v) in defaults.items():
            setattr(self, k, v)
        if self.field_type not in ['free', 'diffuse']:
            raise ValueError(f"Field type must be 'free' or 'diffuse', got {self.field_type} instead")
        self.f_high = self.fs // 2
        self._load_data()
        self._setup_outer_middle_gains()
        self._setup_erb_centers()
        self._setup_loudness_coefficients()

    def _load_data(self):
        self.data_raw = np.load(GLASBERG_DATA_PATH, allow_pickle=True).item()
        if self.dtype == torch.float32:
            self.data_raw = {k: np.asarray(v, dtype=np.float32) if isinstance(v, np.ndarray)
                             else v for k, v in self.data_raw.items()}
            
    def _setup_outer_middle_gains(self):
        data = self.data_raw
        self.interp_outer = PchipInterpolator(data['f_outer'], data[f'tf_outer_{self.field_type}'])
        self.interp_middle = PchipInterpolator(data['f_middle'], data['tf_middle'])
        self.outer_middle_tf = None
    
    def _setup_erb_centers(self):
        self.erb_n_min = f2erbrate(self.erb_fc_min)
        self.erb_n_max = f2erbrate(self.erb_fc_max)
        self.erb_n = np.arange(self.erb_n_min, self.erb_n_max, self.erb_step)  # Number of ERB bands
        self.register_buffer("erb_fc", torch.from_numpy(erbrate2f(self.erb_n)).to(self.dtype))  # Center frequency of ERB bands
        self.register_buffer("erb_lo_freq", torch.from_numpy(erbrate2f(self.erb_n - 0.5)).to(self.dtype))  # Lower limit of each ERB filter
        self.register_buffer("erb_hi_freq", torch.from_numpy(erbrate2f(self.erb_n + 0.5)).to(self.dtype))  # Upper limit of each ERB filter

    def _setup_loudness_coefficients(self):
        data = self.data_raw
        tq_db = PchipInterpolator(data['f_ref'], data['tq_db_vals'])(self.erb_fc.numpy())
        self.register_buffer("tq", torch.from_numpy(10 ** (tq_db / 10)).to(self.dtype))
        tq_db_500 = data['tq_db_vals'][10]
        # Low-level gain of the cochlear amplifier, G
        g_val = 10**((tq_db_500 - tq_db) / 10)
        self.register_buffer("g", torch.from_numpy(g_val).to(self.dtype))
        # Linearization parameter a
        g_db = 10 * np.log10(g_val)
        a_val = PchipInterpolator(data['g_a_vals'], data['a_vals'])(g_db)
        self.register_buffer("a", torch.from_numpy(a_val).to(self.dtype))
        # Compressive exponent alpha
        alpha_val = PchipInterpolator(data['g_alpha_vals'], data['alpha_vals'])(g_db)
        self.register_buffer("alpha", torch.from_numpy(alpha_val).to(self.dtype))
        # Constant to get loudness scale to sone
        self.c = data['c']
        # SNR at the output of the auditory filter required for threshold at high masker levels
        k_db = PchipInterpolator(data['f_k'], data['k_db'])(self.erb_fc.numpy())
        self.register_buffer("k", torch.from_numpy(10 ** (k_db / 10)).to(self.dtype))

    def _preprocess_signal(self, sig: Tensor) -> Tensor:
        if not torch.is_tensor(sig):
            sig = torch.tensor(sig)  # Ensure tensor
        sig = sig.to(device=self._device_ref.device, dtype=self.dtype)
        if sig.ndim == 1: sig = sig.unsqueeze(0)  # Add batch dimension (1, T)
        elif sig.ndim > 2:
            raise ValueError("Input tensor must be 1D (T,) or 2D (batch, T)")
        return sig
        
    def _get_outer_middle_gain(self, freq_tensor: Tensor) -> Tensor:
        """Computes the outer/middle ear gain (linear power scale) for specific FFT frequencies.
        Returns tensor on same device as input.
        """
        # Move to CPU for scipy interpolation (fast enough as it's 1D vector), then back
        f_np = freq_tensor.cpu().numpy()
        # Extrapolate/Interpolate
        tf_outer = self.interp_outer(f_np)
        tf_middle = self.interp_middle(f_np)
        tf_total_db = tf_outer + tf_middle
        gain_linear = 10 ** (tf_total_db / 10.0)
        return torch.from_numpy(gain_linear).to(freq_tensor.device, dtype=self.dtype)
    
    @abstractmethod
    def compute_psd(self, sig: Tensor)-> Tuple[Tensor, Tensor]:
        pass
    
    @staticmethod
    def _apply_filters(comp_int: Tensor, w: Tensor) -> Tensor:
        """Linear excitation of PSD comp_int through the fixed filters w."""
        # Equivalent to (w * comp_int.unsqueeze(-1)).sum(dim=-2) without the extra 4D buffer
        intensity = torch.matmul(comp_int.unsqueeze(-2), w).squeeze(-2)  # (batch, time, n_erb)
        return intensity / (20e-6)**2

    def _filter_weights(self, comp_fq: Tensor, comp_int: Tensor) -> Tensor:
        """Level-dependent roex weights derived from the PSD of the sound that sets
        the filter shapes. Returns w of shape (batch, time, n_fft, n_erb)."""
        # ERB-band intensity level (for level-dependent p)
        freq_idx = comp_fq.unsqueeze(1)  # (n_fft, 1)
        lo = self.erb_lo_freq.unsqueeze(0)  # (1, n_erb)
        hi = self.erb_hi_freq.unsqueeze(0)
        mask = ((freq_idx >= lo) & (freq_idx <= hi)).to(self.dtype)
        erb_int = torch.matmul(comp_int, mask)   # (batch, time, erb)
        erb_db = 10 * torch.log10(erb_int / (20e-6)**2 + 1e-8)
        # Interpolation of ERB levels back to FFT frequencies
        dist = (freq_idx - self.erb_fc.unsqueeze(0)).abs()  # (n_fft, n_erb)
        min_indices = torch.argmin(dist, dim=1)     # (n_fft,)
        erb_db_2f = erb_db[..., min_indices]
        # Level-dependent filter slopes
        g = (comp_fq.unsqueeze(1) - self.erb_fc.unsqueeze(0)) / self.erb_fc.unsqueeze(0)
        g_abs = g.abs()
        g_neg = g < 0   # (n_fft, n_erb)
        p511 = 4*1000/f2erb(1000)
        p51 = 4 * self.erb_fc / f2erb(self.erb_fc)  # (n_erb,)
        term = 0.35 * (p51 / p511) * (erb_db_2f.unsqueeze(-1) - 51.0)   # (batch, time, n_fft, n_erb)
        term = term.to(self._device_ref)
        p = p51.view(1, 1, 1, -1) - torch.where(g_neg.unsqueeze(0).unsqueeze(0), term, torch.zeros_like(term))
        pg = p * g_abs.unsqueeze(0).unsqueeze(0)
        return (1.0 + pg) * torch.exp(-pg)
    
    def compute_excitation(self, sig: Tensor, db_scale: bool=True) -> Tensor:
        sig = self._preprocess_signal(sig)
        comp_fq, comp_int = self.compute_psd(sig)
        w = self._filter_weights(comp_fq, comp_int)  # Filters set by the sound itself
        excitation = self._apply_filters(comp_int, w)
        if db_scale:
            return 10*torch.log10(excitation + 1e-8)
        return excitation
    
    def _sig_noise_excitations(self, sig: Tensor, noise: Tensor) -> Tuple[Tensor, Tensor]:
        sig = self._preprocess_signal(sig)
        noise = self._preprocess_signal(noise)
        batch_size = sig.shape[0]
        # PSDs of total sound, signal alone and noise alone, in a single call
        comp_fq, comp_int = self.compute_psd(torch.cat([sig + noise, sig, noise], dim=0))
        int_mix, int_sig, int_noise = comp_int.split(batch_size, dim=0)
        # Filter parameters are set by the total sound, then reused for both components
        w = self._filter_weights(comp_fq, int_mix)
        return self._apply_filters(int_sig, w), self._apply_filters(int_noise, w)
    
    def inst_loudness(self, sig: Tensor) -> Tuple[Tensor, Tensor]:
        # First, compute excitation level
        excitation = self.compute_excitation(sig, db_scale=False)
        device = excitation.device
        # Specific loudness: components
        spec_loud1 = self.c * (2.0*excitation / (excitation+self.tq)).pow(1.5) * \
                        ((self.g*excitation + self.a).pow(self.alpha) - self.a.pow(self.alpha))  # Eq. 8
        spec_loud2 = self.c * ((self.g*excitation + self.a).pow(self.alpha) - self.a.pow(self.alpha))  # Eq. 6
        spec_loud3 = self.c * (excitation / 1.04e6).pow(0.5)  # Eq. 9
        # Specific loudness: masks
        mask1 = (excitation < self.tq).to(dtype=self.dtype, device=device)
        mask2 = ((excitation <= 1e10).to(int) & (excitation >= self.tq).to(int)).to(dtype=self.dtype, device=device)
        mask3 = (excitation > 1e10).to(dtype=self.dtype, device=device)  # End of Sec. 1.6 in the paper
        # Specific loudness
        spec_loud = spec_loud1*mask1 + spec_loud2*mask2 + spec_loud3*mask3
        # Monaural loudness
        monaural_loud = spec_loud.sum(dim=-1) * self.erb_step
        return spec_loud, monaural_loud
    
    def partial_loudness(self, sig:Tensor, noise:Tensor, eps: float=1e-12) -> Tuple[Tensor, Tensor]:
        # First, compute excitation levels
        e_sig, e_noise = self._sig_noise_excitations(sig, noise)
        device = e_sig.device
        # Compute excitation at masked threshold
        tn = self.k * e_noise + self.tq
        # C2 parameter
        c2 = self.c / (1.04*1e6)**0.5
        # Specific loudness: component
        spec_loud1 = self.c * (((e_sig+e_noise)*self.g + self.a).pow(self.alpha) - self.a.pow(self.alpha))\
                     - self.c * (((e_noise*(1+self.k) + self.tq)*self.g + self.a).pow(self.alpha) - (self.tq*self.g + self.a).pow(self.alpha))\
                              * (tn / (e_sig + eps)).pow(0.3)      # Eq. 17
        spec_loud2 = self.c * (2*e_sig / (e_sig + tn)).pow(1.5)\
                            * (((self.tq*self.g + self.a).pow(self.alpha) - self.a.pow(self.alpha)) / (((e_noise*(1+self.k) + self.tq)*self.g + self.a).pow(self.alpha) - (e_noise*self.g + self.a).pow(self.alpha)))\
                            * (((e_sig+e_noise)*self.g + self.a).pow(self.alpha) - (e_noise*self.g + self.a).pow(self.alpha))    # Eq. 18
        spec_loud3 = c2 * (e_sig+e_noise).pow(0.5) - c2 * (((1+self.k)*e_noise + self.tq).pow(0.5) - (self.tq*self.g + self.a).pow(self.alpha) + self.a.pow(self.alpha))\
                                                        * (tn / (e_sig + eps)).pow(0.3)      # Eq. 19
        spec_loud4 = self.c * (2*e_sig / (e_sig + tn)).pow(1.5)\
                            * (((self.tq*self.g + self.a).pow(self.alpha) - self.a.pow(self.alpha)) / ((e_noise*(1+self.k) + self.tq).pow(0.5) - e_noise.pow(0.5)))\
                            * ((e_sig+e_noise).pow(0.5) - e_noise.pow(0.5))     # Eq. 20
        # Specific loudness: masks
        mask1 = ((e_sig >= tn).to(int) & ((e_sig+e_noise) <= 1e10).to(int)).to(dtype=self.dtype, device=device)
        mask2 = ((e_sig < tn).to(int) & ((e_sig+e_noise) <= 1e10).to(int)).to(dtype=self.dtype, device=device)
        mask3 = ((e_sig >= tn).to(int) & ((e_sig+e_noise) > 1e10).to(int)).to(dtype=self.dtype, device=device)
        mask4 = ((e_sig < tn).to(int) & ((e_sig+e_noise) > 1e10).to(int)).to(dtype=self.dtype, device=device)
        # Specific loudness
        spec_loud = spec_loud1*mask1 + spec_loud2*mask2 + spec_loud3*mask3 + spec_loud4*mask4
        # Monaural loudness
        monaural_loud = spec_loud.sum(dim=-1) * self.erb_step
        return spec_loud, monaural_loud
