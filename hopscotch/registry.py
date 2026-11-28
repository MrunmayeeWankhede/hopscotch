"""Model registry used by the analysis scripts: name -> (class, values to try for K / d / rank).

To add a model:
  1. Put its code in this package, e.g. hopscotch/hmm.py or hopscotch/rrvar.py.
  2. Make sure the class takes its size parameter (K, d or rank) as its first argument and
     implements fit(train_counts) and infer(counts, neuron_mask) (see hopscotch/models.py).
  3. Import it below and add an entry to MODELS. The name used here is what the scripts take
     with --model / --models.
"""
from hopscotch.models import PCAModel

MODELS = {
    "pca": (PCAModel, [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]),
}

# Poisson hidden Markov model (discrete states). Uncomment once hopscotch/hmm.py is in place.
# from hopscotch.hmm import PoissonHMM
# MODELS["hmm"] = (PoissonHMM, [2, 3, 4, 6, 8, 10])

# Reduced-rank vector autoregression (continuous dynamics). Uncomment once hopscotch/rrvar.py
# is in place.
# from hopscotch.rrvar import RRVAR
# MODELS["rrvar"] = (RRVAR, [1, 2, 4, 8, 12, 16, 24])


def get(name):
    if name not in MODELS:
        raise SystemExit(f"unknown model '{name}'. Known: {list(MODELS)}. "
                         f"Add it in hopscotch/registry.py")
    return MODELS[name]
