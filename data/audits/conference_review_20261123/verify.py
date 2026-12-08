"""Independent checks for the paper review. Run from the repository root with the project venv."""
from pathlib import Path
import hashlib
import io
import tarfile

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RESULTS = Path("data/results")
PROCESSED = Path("data/processed")
LABELS = Path("data/raw/asd_feat_metadata/labels")
STAT = RESULTS / "statistical_uncertainty_ablations_18m_v1"
MULTI = RESULTS / "multimodal_baselines_18m_v1"
QUALITY = RESULTS / "quality_conditioned_fusion_18m_v1"
BEHAVIOR = RESULTS / "behavior_gate_18m_v1"
VISUAL = [f"gaze{k}_{stat}" for stat in ("median", "iqr") for k in range(3)]
AUDIO = [f"audio_mel_group{k}_{stat}" for stat in ("median", "iqr") for k in range(1, 5)]
TRACK = ["visual_valid_frame_ratio", "visual_c_success_rate_valid", "visual_c_confidence_mean_valid"]
SPREAD = "audio_nonzero_iqr_group_fraction_heuristic_proxy"


def keyed(path, key="sub_id"):
    table = pd.read_csv(path).set_index(key, verify_integrity=True)
    return table.sort_index()


def verify_manifests():
    count = 0
    for manifest in Path("data").rglob("ARTIFACT_SHA256SUMS.txt"):
        for line in manifest.read_text().splitlines():
            digest, filename = line.split(maxsplit=1)
            path = manifest.parent / filename
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
            count += 1
    print(f"Verified {count} checksums in the historical artifact manifests.", flush=True)


def audit_cohort():
    subjects = pd.read_csv(LABELS / "subject_labels.csv")
    sessions = pd.read_csv(LABELS / "session_labels.csv").query("visit == 18").copy()
    sessions["stem"] = sessions.filename.map(lambda name: Path(name).stem)
    assert sessions.stem.is_unique
    assert (sessions.stem.str.split("_").str[0] == sessions.sub_id).all()
    assert (sessions.stem.str.split("_").str[1] == "18").all()
    outcomes = subjects.groupby("sub_id").asd_36
    ids = sorted(set(subjects.query("visit == 18").sub_id) & set(sessions.sub_id))
    assert outcomes.nunique().loc[ids].eq(1).all()
    folds = keyed(RESULTS / "visual_baseline_18m_v2/fold_assignments.csv")
    assert folds.index.tolist() == ids and (len(ids), len(sessions)) == (106, 270)
    target = outcomes.first().loc[ids].map({"ASD": 1, "Not ASD": 0})
    assert target.equals(folds.asd_36)
    assert folds.groupby("fold").asd_36.sum().tolist() == [4] * 5
    for name in ("quality_indicators_18m_v1/recording_quality_indicators.csv",
                 "behavior_gate_18m_v1/recording_encoded_behavior_targets.csv",
                 "audio_baseline_18m_v1/recording_features.csv"):
        rec = keyed(PROCESSED / name, "full_session_stem")
        assert rec.sub_id.equals(sessions.set_index("stem").sub_id.sort_index())
        if "fold" in rec:
            np.testing.assert_array_equal(rec.fold, folds.loc[rec.sub_id, "fold"])
    return folds


def verify_audio():
    expected = keyed(PROCESSED / "audio_baseline_18m_v1/recording_features.csv", "full_session_stem")
    rows = {}
    cells = 0
    for archive in sorted(Path("data/raw/audio_features").glob("*.tar.gz")):
        with tarfile.open(archive, "r|gz") as source:
            for member in source:
                stem = Path(member.name).stem
                if not member.isfile() or stem not in expected.index:
                    continue
                assert stem not in rows and member.size < 64 * 1024**2
                array = np.load(io.BytesIO(source.extractfile(member).read()), allow_pickle=False)
                assert array.dtype == np.dtype("<f4") and array.shape[0] == 112
                assert np.isfinite(array).all()
                cells += array.size
                series = array.reshape(4, 28, -1).mean(axis=1, dtype=np.float64)
                q1, med, q3 = np.quantile(series, [0.25, 0.50, 0.75], axis=1)
                rows[stem] = np.r_[med, q3 - q1]
    rec = pd.DataFrame.from_dict(rows, orient="index", columns=AUDIO).sort_index()
    assert expected.index.equals(rec.index) and cells == 1_076_226_816
    np.testing.assert_allclose(rec, expected[AUDIO], rtol=0, atol=1e-12)
    child = rec.groupby(expected.sub_id).mean()
    saved = keyed(PROCESSED / "audio_baseline_18m_v1/child_features.csv")
    assert child.index.equals(saved.index)
    np.testing.assert_allclose(child, saved[AUDIO], rtol=0, atol=1e-12)
    print(f"Independent NumPy extraction matched 270 recording rows and 106 child rows ({cells:,} finite cells).")


def fit_score(x, target, train, test, rate=False):
    estimator = Ridge(alpha=1) if rate else LogisticRegression(C=1, max_iter=1000, solver="lbfgs")
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
    response = target[train]
    if rate:
        response = logit(np.clip(response, 1e-4, 1 - 1e-4))
    model.fit(x[train], response)
    return expit(model.predict(x[test])) if rate else model.predict_proba(x[test])[:, 1]


def verify_models(folds):
    def aligned(path):
        table = keyed(path)
        assert table.index.equals(folds.index), path
        if "fold" in table:
            np.testing.assert_array_equal(table.fold, folds.fold)
        return table

    v = aligned(PROCESSED / "visual_baseline_18m.csv")[VISUAL].to_numpy()
    a = aligned(PROCESSED / "audio_baseline_18m_v1/child_features.csv")[AUDIO].to_numpy()
    q = aligned(PROCESSED / "quality_indicators_18m_v1/child_quality_indicators.csv")
    r = aligned(PROCESSED / "behavior_gate_18m_v1/child_encoded_behavior_targets.csv")
    y = folds.asd_36.to_numpy()
    group = folds.fold.to_numpy()
    early = np.column_stack([v, a])
    assert np.isfinite(early).all()
    quality_cols = ["visual_available", "audio_available", *TRACK, "visual_c_confidence_iqr_valid",
                    SPREAD, "audio_mean_group_iqr_heuristic_proxy"]
    xq = np.column_stack([early, q[quality_cols]])
    assert np.isfinite(xq).all()
    rv = q[TRACK].mean(axis=1).clip(.05, 1).to_numpy()
    ra = q[SPREAD].clip(.05, 1).to_numpy()
    lf = r.look_face_encoded_rate_valid.to_numpy()
    vo = r.vocal_encoded_rate_valid.to_numpy()
    s12, s15 = aligned(MULTI / "oof_predictions.csv"), aligned(QUALITY / "oof_predictions.csv")
    s14 = aligned(BEHAVIOR / "oof_behavior_predictions.csv")
    for table in (s12, s14, s15):
        np.testing.assert_array_equal(table.asd_36, y)
    inner12 = pd.read_csv(MULTI / "late_fusion_inner_oof_predictions.csv")
    inner14 = pd.read_csv(BEHAVIOR / "inner_oof_behavior_predictions.csv")
    largest = 0.
    corrected = {}

    def compare(actual, expected):
        nonlocal largest
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        largest = max(largest, float(np.abs(np.asarray(actual) - np.asarray(expected)).max()))

    def base(train, test):
        pv = fit_score(v, y, train, test)
        pa = fit_score(a, y, train, test)
        look = fit_score(v, lf, train, test, rate=True)
        vocal = fit_score(a, vo, train, test, rate=True)
        weighted = (rv[test] * pv + ra[test] * pa) / (rv[test] + ra[test])
        meta = np.column_stack([pv, pa, weighted, rv[test] * look, ra[test] * vocal])
        return meta, look, vocal

    for k in range(1, 6):
        test = group == k
        train = ~test
        nested = np.full((len(y), 5), np.nan)
        inner_early = np.full(len(y), np.nan)
        for table in (inner12, inner14):
            block = table.query("outer_fold == @k").set_index("sub_id", verify_integrity=True).sort_index()
            assert block.index.equals(folds.index[train])
            np.testing.assert_array_equal(block.inner_fold, group[train])
        for j in sorted(set(group[train])):
            valid = group == j
            fit = train & ~valid
            nested[valid], look, vocal = base(fit, valid)
            inner_early[valid] = fit_score(early, y, fit, valid)
            b12 = inner12.query("outer_fold == @k and inner_fold == @j").sort_values("sub_id")
            b14 = inner14.query("outer_fold == @k and inner_fold == @j").sort_values("sub_id")
            compare(nested[valid, :2], b12[["inner_visual_probability", "inner_audio_probability"]])
            compare(look, b14.inner_oof_pred_look_face_encoded_rate)
            compare(vocal, b14.inner_oof_pred_vocal_encoded_rate)
        outer, look, vocal = base(train, test)
        compare(look, s14.oof_pred_look_face_encoded_rate[test])
        compare(vocal, s14.oof_pred_vocal_encoded_rate[test])
        compare(outer[:, :2], s12.loc[test, ["visual_only_probability", "audio_only_probability"]])
        compare(y[train].mean(), s12.train_prevalence_probability[test])
        pv, pa = outer[:, 0], outer[:, 1]
        p_early = fit_score(early, y, train, test)
        # All 16 mask indicators equal one in this complete-case experiment.
        masked = np.column_stack([early, np.ones((len(y), 16))])
        compare(fit_score(masked, y, train, test), s12.early_fusion_masked_lr_probability[test])
        compare(p_early, s12.early_fusion_lr_probability[test])
        compare((pv + pa) / 2, s12.late_fusion_equal_mean_probability[test])
        compare(outer[:, 2], s15.quality_weighted_late_fusion_probability[test])
        vq = (rv[test] * pv + pa) / (rv[test] + 1)
        compare(vq, s15.visual_quality_only_weighted_late_fusion_probability[test])
        compare(fit_score(xq, y, train, test), s15.quality_augmented_early_fusion_lr_probability[test])
        nested[test] = outer
        compare(fit_score(nested[:, :2], y, train, test), s12.late_fusion_stacked_lr_probability[test])
        compare(fit_score(nested, y, train, test), s15.behavior_proxy_augmented_fusion_lr_probability[test])
        nested_v, nested_a = nested[train, 0], nested[train, 1]
        rules = {
            "visual_only_step08_v2": (nested_v, pv), "audio_only_step11_v1": (nested_a, pa),
            "early_fusion_lr_step12_v1": (inner_early[train], p_early),
            "late_fusion_equal_mean_step12_v1": ((nested_v + nested_a) / 2, (pv + pa) / 2),
            "quality_weighted_late_fusion": (nested[train, 2], outer[:, 2]),
            "visual_quality_only_weighted_late_fusion": ((rv[train]*nested_v + nested_a)/(rv[train]+1), vq),
        }
        for name, (inner_scores, scores) in rules.items():
            cut = np.quantile(inner_scores, 1 - y[train].mean())
            corrected.setdefault(name, np.zeros(len(y), dtype=int))[test] = scores >= cut

    ci = keyed(STAT / "clean_model_bootstrap_cis.csv", "model")
    thresholds = pd.read_csv(STAT / "nested_threshold_sensitivity.csv").set_index(["model", "threshold_rule"])
    reference_cols = {"oof_train_prevalence_reference": "train_prevalence_probability",
                      "visual_only_step08_v2": "visual_only_probability",
                      "audio_only_step11_v1": "audio_only_probability"}
    for name in ci.index:
        col = reference_cols.get(name, name.removesuffix("_step12_v1") + "_probability")
        prob = (s12 if col in s12 else s15)[col]
        compare([average_precision_score(y, prob), roc_auc_score(y, prob), brier_score_loss(y, prob)],
                ci.loc[name, ["ap_point", "auroc_point", "brier_point"]])
        if name in corrected:
            for rule, cut in (("fixed_pilot_0.5", .5),
                              ("nested_train_prevalence_cutoff", s12.train_prevalence_probability)):
                counts = confusion_matrix(y, prob >= cut).ravel()
                np.testing.assert_array_equal(counts, thresholds.loc[(name, rule), ["tn", "fp", "fn", "tp"]])
    print(f"All clean models, inner predictions and 11 metric triples matched (max absolute error {largest:.3g}).")
    print("Correctly nested score-quantile operating points, in TN FP FN TP order:")
    for name, pred in corrected.items():
        print(name, *confusion_matrix(y, pred).ravel())


if __name__ == "__main__":
    verify_manifests()
    verify_models(audit_cohort())
    verify_audio()
