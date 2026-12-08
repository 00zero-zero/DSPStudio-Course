"""Single-frame normalization, noise injection, denoising and sampling."""
import numpy as np

from .amplitude import normalize
from .noise import add_noise
from .denoise import denoise
from .sampling import decimate


def spatial_stages(raw,index,config,neural=None):
    clean=normalize(raw)
    noisy=(clean if config.noise=="None" or config.strength==0 else
           add_noise(clean,config,np.random.default_rng(np.random.SeedSequence([config.seed,index]))))
    filtered=denoise(noisy,config,neural)
    samples=decimate(filtered,(config.spatial_factor,)*2,(0,1),config.spatial_filter)
    return clean,noisy,filtered,samples
