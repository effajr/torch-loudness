from typing import overload, Optional, Union

import numpy as np
import numpy.typing as npt


Array =  npt.NDArray[np.floating]
ScalarOrArray = Union[float, Array]


@overload
def f2erbrate(f: float, model: str=...) -> float: ...
@overload
def f2erbrate(f: Array, model: str=...) -> Array: ...

def f2erbrate(f: ScalarOrArray, model: str="glasberg1990") -> ScalarOrArray:
    f = f / 1000
    if model == "moore1993":
        erb_rate = 11.17 * np.log((f+0.312) / (f+14.675)) + 43
    elif model == "glasberg1990":
        erb_rate = 21.366 * np.log10(4.368*f + 1)
    else:
        raise ValueError("Unknown model for the conversion.")
    return erb_rate


@overload
def f2erb(cf: float, erb_f: float=..., erb_q: float=...) -> float: ...
@overload
def f2erb(cf: Array, erb_f: float=..., erb_q: float=...) -> Array: ...

def f2erb(cf: ScalarOrArray, erb_f: Optional[float]=None, erb_q: Optional[float]=None) -> ScalarOrArray:
    if erb_f is None and erb_q is None:
        erb = 24.673*(0.004368*cf + 1)  # As originally given in glasberg1990 and moore1997
    else:
        if erb_q is None:
            erb_q = 1000 / (24.7*4.37)  # 9.2645
        if erb_f is None:
            erb_f = 1000 / 4.37  # 228.833
        erb = (erb_f + cf) / erb_q
    return erb


@overload
def erbrate2f(erb_rate: float, model: str=...) -> float: ...
@overload
def erbrate2f(erb_rate: Array, model: str=...) -> Array: ...

def erbrate2f(erb_rate: ScalarOrArray, model: str="glasberg1990") -> ScalarOrArray:
    if model == "moore1993":
        f = (0.312 - (np.exp((erb_rate - 43)/11.17)) * 14.675) / (np.exp((erb_rate - 43)/11.17) - 1)
        f *= 1000
    elif model == "glasberg1990":
        f = (10 ** (erb_rate/21.366) - 1) / 4.368
        f *= 1000
    else:
        raise ValueError("Unknown model for the conversion.")
    return f
