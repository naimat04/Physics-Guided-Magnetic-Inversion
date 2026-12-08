# =====================================================================================
# EXPORT FOR THE PAPER FIGURES
# Add this as the LAST cell of notebook 3 (field results) and run the whole notebook.
# Attach, as in the normal notebook-3 run: pro<n>.csv, the dl_<PROFILE>_* networks,
# simpeg_tuned_<PROFILE>.json and <PROFILE>_synthetic_results.mat (from notebook 2).
# Output: /kaggle/working/<PROFILE>_paper_figures.mat  (one file per profile)
# Extra run time: about 10-15 min (8 synthetic models are inverted with every method).
# =====================================================================================
import io, contextlib, time
import numpy as np, torch
from scipy.io import savemat, loadmat

t_exp = time.time()
NAMES = {"l2": "smooth", "sparse": "sparse", "unet": "baseline_unet", "cn": "pg_unet", "dl": "parametric"}
XC2 = np.broadcast_to(np.asarray(pr["xc"], float)[None], (NZ, NXC))


def _np(a):
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


def _clean(v):
    """Make a nested dict safe for savemat (no None, numbers as float64, lists of dicts as cell arrays)."""
    if isinstance(v, dict):
        return {str(k): _clean(w) for k, w in v.items() if w is not None and _clean(w) is not None}
    if torch.is_tensor(v):
        v = v.detach().cpu().numpy()
    if isinstance(v, (list, tuple)):
        if len(v) and isinstance(v[0], dict):
            c = np.empty(len(v), dtype=object); c[:] = [_clean(w) for w in v]; return c
        try:
            return np.asarray(v, float)
        except Exception:
            c = np.empty(len(v), dtype=object); c[:] = [str(w) for w in v]; return c
    if isinstance(v, np.ndarray):
        return v.astype(float) if v.dtype.kind in "fiub" else v
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, str):
        return v
    return None


def pack_bodies(bodies):
    if not bodies:
        return dict(n=0.0)
    M = np.stack([np.asarray(b["mask"], bool).reshape(NZ, NXC) for b in bodies])
    x = np.array([(XC2 * m).sum() / max(m.sum(), 1) for m in M])
    o = np.argsort(x)
    return dict(n=float(len(bodies)), x=x[o], chi=np.array([b["chi"] for b in bodies], float)[o],
                chi_area=np.array([b["chi_area"] for b in bodies], float)[o], masks=M[o].astype(np.uint8))


def pack_methods(res, d_net, d_simpeg, true_masks=None):
    out = {}
    for k, nm in NAMES.items():
        if k not in res:
            continue
        r2, pred = gal_r2(d_simpeg if k in ("l2", "sparse") else d_net, res[k]["section"])
        o = dict(section=np.asarray(res[k]["section"], float).reshape(NZ, NXC), d_pred=np.asarray(pred, float),
                 r2=float(r2), bodies=pack_bodies(res[k]["bodies"]))
        if true_masks is not None:
            iou = np.array([b["iou"] for b in blind_match(res[k]["bodies"], true_masks)], float)
            o["iou_per_true_source"] = iou
            o["iou_median"] = float(np.median(iou))
        out[nm] = o
    return out


def parametric_params(d_in_1, seed):
    """Parametric inversion of one synthetic model, with the same light settings as the notebook-2 test set."""
    global UNC_JITTER, UNC_REFINE_STEPS
    keep = (UNC_JITTER, UNC_REFINE_STEPS)
    UNC_JITTER, UNC_REFINE_STEPS = TEST_JITTER, TEST_STEPS
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = run_pipeline(d_in_1, guided=False, seed=seed, ensemble=False)
            sm = summarize(out["res"], out["b"], out["eq"], d_in_1, "export")
    finally:
        UNC_JITTER, UNC_REFINE_STEPS = keep
    return np.asarray(sm["params"])


def simpeg_pair(d):
    with contextlib.redirect_stdout(io.StringIO()):
        return {kind: run_simpeg(kind, d) for kind in ("l2", "sparse")}


EXP = dict(profile=PROFILE_NAME, x_obs=np.asarray(p["x_obs"], float), xc=np.asarray(pr["xc"], float),
           zc=np.asarray(pr["zc"], float), cell_area=_np(CELL_AREA).reshape(NZ, NXC), k_max=float(K_MAX),
           method_names=np.array(["smooth", "sparse", "baseline_unet", "pg_unet", "parametric"], dtype=object))

# ---- 1. Field profile: every method, data fits, uncertainty of the parametric-guided U-Net, source table
d_f = np.asarray(p["d_obs"], float)
res_field = gal_methods(d_f, MAIN["params"], {k: REF.get(k) for k in ("l2", "sparse") if REF.get(k) is not None})
FIELD = dict(d_obs=d_f, sigma=np.asarray(p["std"], float), methods=pack_methods(res_field, d_f, d_f))
cu = globals().get("COND_FIELD_UQ")
if cu is not None:
    FIELD["pg_unet_uq"] = dict(p_inside=_np(cu["p_inside"]), chi_p50=_np(cu["chi_med"]), chi_p05=_np(cu["chi_lo"]),
                               chi_p95=_np(cu["chi_hi"]), n_runs=float(cu["n"]))
if "FIELD_BODY_TABLE" in globals():
    tb = {}
    for c in FIELD_BODY_TABLE.columns:
        col = FIELD_BODY_TABLE[c]
        tb[c] = col.to_numpy(float) if col.dtype.kind in "fiub" else np.array([str(v) for v in col], dtype=object)
    FIELD["source_table"] = tb
EXP["field"] = FIELD
print(f"field done ({time.time() - t_exp:.0f}s)")

# ---- 2. Examples of the training models (parametric family and field-like family)
torch.manual_seed(SEED + 1)
_P, _e, m_tr, d_tr, din_tr = make_batch(16)                       # 16 of each family; the figure shows the 4 strongest
m_fl4, ms_fl4, ch_fl4, d_fl4, din_fl4 = fieldlike_batch(16, np.random.default_rng(SEED + 1))
torch.manual_seed(SEED)
EXP["training_examples"] = dict(parametric=dict(models=_np(m_tr), d=_np(d_tr)),
                                fieldlike=dict(models=_np(m_fl4), d=_np(d_fl4)))

# ---- 3. Synthetic test models (the same models as the notebook-2 comparison, picked by a fixed rule)
torch.manual_seed(TEST_SEED)
Pt0, et0, _m0, dn0, dt0 = make_batch(min(256, N_TEST))          # first block of the notebook-2 test set
torch.manual_seed(SEED + 1)
n_h = min(N_H2H, len(Pt0))
nb_ = [int((et0[i] > 0).sum()) for i in range(n_h)]
lowdip_ = [bool((np.abs(_np(Pt0[i][et0[i] > 0][:, 3]) - 90) >= 30).any()) for i in range(n_h)]
picks, rules = [], []
for rule, ok in [("2 sources", lambda i: nb_[i] == 2), ("3 sources", lambda i: nb_[i] == 3),
                 ("4 sources", lambda i: nb_[i] == 4), ("low-dip source", lambda i: lowdip_[i])]:
    c = [i for i in range(n_h) if ok(i) and i not in picks]
    if c:
        picks.append(c[0]); rules.append(rule)
TESTS = []
for i in picks:
    dn_i, dt_i = _np(dn0[i]), _np(dt0[i])
    Pt_i = _np(Pt0[i][et0[i] > 0])
    masks = [single_support(q) > 0.5 for q in Pt_i]
    res_i = gal_methods(dt_i, parametric_params(dt0[i:i + 1], 500 + i), simpeg_pair(dn_i))
    with torch.no_grad():
        true_img = _np(render(Pt0[i], et0[i])).reshape(NZ, NXC)
    TESTS.append(dict(index=float(i), rule=rules[picks.index(i)], d=dt_i, d_simpeg=dn_i, true_model=true_img,
                      true_masks=np.stack(masks).astype(np.uint8), true_chi=Pt_i[:, ICHI].astype(float),
                      methods=pack_methods(res_i, dt_i, dn_i, masks)))
    print(f"   test model {i} ({rules[picks.index(i)]}) done ({time.time() - t_exp:.0f}s)")
EXP["test_models"] = TESTS

# ---- 4. Field-like test models (the first 4 of the notebook-2 field-like test set)
rng_fl = np.random.default_rng(SEED + 5555); torch.manual_seed(SEED + 5555)
m_flt, ms_flt, ch_flt, d_flt, din_flt = fieldlike_batch(N_FIELDLIKE, rng_fl)
torch.manual_seed(SEED)
FLT = []
for i in range(4):
    dn_i, ds_i = _np(din_flt[i]), _np(d_flt[i])
    res_i = gal_methods(dn_i, parametric_params(din_flt[i:i + 1], 900 + i), simpeg_pair(ds_i))
    FLT.append(dict(index=float(i), d=dn_i, d_simpeg=ds_i, true_model=_np(m_flt[i]).reshape(NZ, NXC),
                    true_masks=np.stack(ms_flt[i]).astype(np.uint8), true_chi=np.asarray(ch_flt[i], float),
                    methods=pack_methods(res_i, dn_i, ds_i, ms_flt[i])))
    print(f"   field-like model {i} done ({time.time() - t_exp:.0f}s)")
EXP["fieldlike_models"] = FLT

# ---- 5. Scores from notebook 2 (tables and calibration figure)
for f_ in find_files(f"{PROFILE_NAME}_synthetic_results.mat"):
    try:
        S = loadmat(f_, simplify_cells=True)
        h = S["head_to_head"]
        EXP["scores_test"] = {NAMES[m]: dict(count=h[f"{m}_count"], found=h[f"{m}_found"], chi=h[f"{m}_chi"],
                                             chi_area=h[f"{m}_chi_area"], iou=h[f"{m}_iou"]) for m in NAMES}
        EXP["scores_test"]["n_models"] = h["n_models"]; EXP["scores_test"]["n_sources"] = h["n_bodies"]
        fs = S["fieldlike"]["scores"]
        EXP["scores_fieldlike"] = {NAMES[m]: fs[m] for m in NAMES if m in fs}
        u = S["uq_calibration"]
        EXP["calibration"] = dict(reliability=np.asarray(u["reliability"], float), ece=u["ece"], ece_given=u["ece_given"],
                                  coverage=u["coverage"])
        print("scores read from", f_)
        break
    except Exception as e_:
        print("   could not read", f_, e_)

fn_ = os.path.join(OUT_DIR, f"{PROFILE_NAME}_paper_figures.mat")
savemat(fn_, _clean(EXP), do_compression=True, long_field_names=True)
print(f"Saved {fn_} ({os.path.getsize(fn_) / 1e6:.1f} MB, {time.time() - t_exp:.0f}s)")
