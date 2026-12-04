A PyTorch implementation of Loudness models
===

This project is currently under development.
The currently implemented models are derived from the MATLAB implementations provided in the [AMT (Auditory Modeling Toolbox)](https://amtoolbox.org/), and have been adapted and optimized for execution in PyTorch.

## Setup
To install the package in editable mode (clone from [Github](https://github.com/effajr/torch-loudness))
```bash
cd <path-to-your-projects-folder>
git clone git@github.com:effajr/torch-loudness.git
cd torchloudness
pip install -e .
``` 

## Details
Two models are currently supported:
* `Moore1997`: Where loudness in computed in the frequency domain for the whole signal
* `Glasberg2002`: Where loudness in computed in the time-frequency domain


### Moore 1997
```python
import torch
from torchloudness.cambridge import Moore1997

x = torch.rand((1, 2*16000)).cuda()  # Don't use `.cuda()` when working on CPU
y = torch.rand((1, 2*16000)).cuda()
model = Moore1997(fs=16000).to("cuda")  # Don't use `to.("cuda")` when working on CPU

# Loudness
spec_loud, mono_loud = model.inst_loudness(sig=x)
# Partial loudness
spec_part_loud, mono_part_loud = model.partial_loudness(sig=x, noise=y)
``` 
**Reference:** Brian C. J. Moore, Brian R. Glasberg, and Thomas Baer. “A Model for the Prediction of Thresholds, Loudness, and Partial Loudness,” *J. Audio Eng. Soc.*, 45(4):224-240, 1997. Available: https://aes.org/publications/elibrary-page/?id=10272

### Glasberg 2002
```python
import torch
from torchloudness.cambridge import Glasberg2002

x = torch.rand((1, 2*16000)).cuda()  # Don't use `.cuda()` when working on CPU
y = torch.rand((1, 2*16000)).cuda()
model = Glasberg2002(time_step=1e-3, fs=16000).to("cuda")  # Don't use `to.("cuda")` when working on CPU

# Instantaneous loudness
spec_loud, mono_loud = model.inst_loudness(sig=x)
# Short-term loudness
mono_stloud = moodel.acg_integration(in_sig=mono_loud, mode="short")
# Long-term loudness
mono_ltloud = moodel.acg_integration(in_sig=mono_stloud, mode="long")
# Partial loudness
spec_part_loud, mono_part_loud = model.partial_loudness(sig=x, noise=y)
``` 
**Reference:** Brian R. Glasberg and Brian C. J. Moore.  “A Model of Loudness Applicable to Time-Varying Sounds,” *J. Audio Eng. Soc.*, 50(5):331-342, 2002. https://aes.org/publications/elibrary-page/?id=11081
