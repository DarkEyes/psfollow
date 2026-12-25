"""Baseline: Moirai (Woo et al., 2024, ICML), a pretrained forecasting model, used in the Granger way.
Moirai forecasts. It does not say who follows whom. The recipe below is ours, and it is not part of the Moirai paper.

Recipe for a pair (U, W) with the maximum delay delta
  1. Take n_origin forecast origins, evenly spaced over the pair.
  2. At each origin, forecast the next delta steps of W from the last 10 * delta steps of W alone.
     The patch size is "auto", the default of the package: the package picks it from the delta steps before the context.
  3. Forecast again, with the last 10 * delta steps of U as a past covariate.
  4. gain(U -> W) = error of step 2 minus error of step 3, per origin. The error is the mean absolute error of the median forecast.
  5. Do the same with the two series swapped, to get gain(W -> U).
  6. A gain is significant if a one-sided Wilcoxon signed-rank test over the origins gives p <= 0.05.
  7. W follows U if gain(U -> W) is significant and gain(W -> U) is not. U follows W in the reverse case.
     If both are significant, then the direction with the larger relative gain. If none is significant, then no relation.
The output is one direction per pair. The recipe gives no delay.
Model files: a local folder ../models/<name> with config.json and model.safetensors. If the folder is missing, the
model is downloaded from Hugging Face (Salesforce/<name>), for example on Colab.
Device: the GPU if one is there, else the CPU."""
import os
import numpy as np
import torch
from scipy import stats
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

HERE = os.path.dirname(os.path.abspath(__file__))


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(name="moirai-1.0-R-small", folder=None):
    folder = os.path.abspath(folder or os.path.join(HERE, "..", "models", name))
    if os.path.exists(os.path.join(folder, "model.safetensors")):
        module = MoiraiModule.from_pretrained(folder, local_files_only=True)
    else:
        module = MoiraiModule.from_pretrained(f"Salesforce/{name}")
    return module.eval().to(DEVICE)


def _errors(module, target, cov, truth, patch_size, num_samples, batch):
    """Mean absolute error of the median forecast per origin. target: (n, C, D). cov: (n, C, D) or None. truth: (n, H, D)."""
    n, L, D = target.shape
    H = truth.shape[1]
    C = L - H if patch_size == "auto" else L       # with "auto", the package needs delta more steps to choose the patch size
    model = MoiraiForecast(module=module, prediction_length=H, context_length=C, target_dim=D, feat_dynamic_real_dim=0,
                           past_feat_dynamic_real_dim=0 if cov is None else cov.shape[2], patch_size=patch_size, num_samples=num_samples).to(DEVICE)
    out = []
    with torch.no_grad():
        for a in range(0, n, batch):
            y = torch.as_tensor(target[a:a + batch], dtype=torch.float32, device=DEVICE)
            kw = dict(past_target=y, past_observed_target=torch.ones_like(y, dtype=torch.bool),
                      past_is_pad=torch.zeros(y.shape[:2], dtype=torch.bool, device=DEVICE))
            if cov is not None:
                c = torch.as_tensor(cov[a:a + batch], dtype=torch.float32, device=DEVICE)
                kw.update(past_feat_dynamic_real=c, past_observed_feat_dynamic_real=torch.ones_like(c, dtype=torch.bool))
            s = model(**kw).cpu().numpy()                                  # (batch, sample, H) or (batch, sample, H, D)
            med = np.median(s, axis=1).reshape(len(y), H, D)
            out.append(np.abs(med - truth[a:a + batch]).mean(axis=(1, 2)))
    return np.concatenate(out)


def analyze(U, W, delta, module, n_origin=20, patch_size="auto", num_samples=100, batch=20, seed=0):
    """direction: +1 if W follows U, -1 if U follows W, 0 if none."""
    torch.manual_seed(seed)
    U = np.asarray(U, float); W = np.asarray(W, float)
    U = U[:, None] if U.ndim == 1 else U
    W = W[:, None] if W.ndim == 1 else W
    T, C, H = len(U), 10 * int(delta), int(delta)
    C = min(C, (T - H) // 2)
    L = C + H if patch_size == "auto" else C
    origins = np.unique(np.linspace(L, T - H, n_origin).astype(int))
    past = lambda A: np.stack([A[o - L:o] for o in origins])
    fut = lambda A: np.stack([A[o:o + H] for o in origins])
    res = {}
    for name, (lead, foll) in {"fwd": (U, W), "rev": (W, U)}.items():
        e0 = _errors(module, past(foll), None, fut(foll), patch_size, num_samples, batch)
        e1 = _errors(module, past(foll), past(lead), fut(foll), patch_size, num_samples, batch)
        g = e0 - e1
        p = stats.wilcoxon(g, alternative="greater").pvalue if np.any(g != 0) else 1.0
        res[name] = dict(p=float(p), rel_gain=float(1.0 - e1.mean() / e0.mean()), err_alone=float(e0.mean()), err_with=float(e1.mean()))
    f, r = res["fwd"], res["rev"]
    sf, sr = f["p"] <= 0.05, r["p"] <= 0.05
    direction = 0 if not (sf or sr) else (1 if (sf and not sr) or (sf and sr and f["rel_gain"] >= r["rel_gain"]) else -1)
    return dict(direction=direction, fwd=f, rev=r, n_origin=len(origins))
