"""Compare reference and alternate predictions for an oriented single sequence."""

import numpy as np
import torch


@torch.inference_mode()
def substitution_profiles(model, codes, position, ref, alt):
    """Return the REF and ALT 256-base profiles from a single frozen model.

    Position is zero-based in the full input. Specify alleles on the same
    strand as the supplied sequence. Both profiles are in log-IP units.
    """
    if model.training:
        raise ValueError("Call model.eval() before comparing alleles.")
    bases = "ACGT"
    ref = ref.upper().replace("U", "T")
    alt = alt.upper().replace("U", "T")
    if ref not in list(bases) or alt not in list(bases) or ref == alt:
        raise ValueError("Choose two different single-base alleles (A, C, G or T/U).")
    codes = np.asarray(codes)
    if codes.shape not in ((256,), (512,)) or codes.dtype.kind not in "iu":
        raise ValueError("Expected one strand-oriented sequence of 256 or 512 integer codes.")
    if np.any(codes < 0) or np.any(codes > 4):
        raise ValueError("Expected A/C/G/T/N encoded as 0/1/2/3/4.")
    if not 0 <= position < len(codes):
        raise ValueError("Variant position lies outside the input sequence.")
    if codes[position] != bases.index(ref):
        raise ValueError("Reference allele does not match the oriented input sequence.")
    alternate = codes.copy()
    alternate[position] = bases.index(alt)
    device = next(model.parameters()).device
    pair = torch.as_tensor(np.stack([codes, alternate]), device=device)
    profiles = model(pair).float().cpu().numpy()
    return profiles[0], profiles[1]
