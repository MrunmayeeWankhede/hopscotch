"""The models the analysis scripts know about: name -> (class, values to try for K / d / rank).

When B and C send their code:
  1. put their files in this hopscotch/ folder (e.g. hopscotch/hmm.py, hopscotch/rrvar.py)
  2. uncomment the matching lines below and fix the class names to match their code
  3. check their class takes K / rank as its first argument, has fit(train_counts) and
     infer(counts, neuron_mask) (HMM: infer returns state probabilities, trials x bins x K)
"""
from hopscotch.models import PCAModel

MODELS = {
    "pca": (PCAModel, [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]),
}

# from hopscotch.hmm import PoissonHMM
# MODELS["hmm"] = (PoissonHMM, [2, 3, 4, 6, 8, 10])

# from hopscotch.rrvar import RRVAR
# MODELS["rrvar"] = (RRVAR, [1, 2, 4, 8, 12, 16, 24])


def get(name):
    if name not in MODELS:
        raise SystemExit(f"unknown model '{name}'. Known: {list(MODELS)}. "
                         f"Add it in hopscotch/registry.py")
    return MODELS[name]
