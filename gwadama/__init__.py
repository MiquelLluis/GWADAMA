"""GWADAMA

Gravitational Wave Dataset Management.

Collection of ad-hoc classes and functions intended to automate
gravitational-wave data-related operations:

- Wave generation.
- Data input.
- Train/Test splitting (smart index tracking for Cross-Validation tasks).
- Injections.
- Pre-processing (normalization, resampling, whitening, filtering, ...)
- Export to several formats.

"""
from . import fat, synthetic, tat
from .datasets import *
from .ioo import CoReManager

__version__ = "0.4.2.dev0"
__all__ = ['CoReManager', 'fat', 'synthetic', 'tat']
