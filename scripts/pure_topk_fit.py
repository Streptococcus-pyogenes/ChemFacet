"""Per-task linear fitting for the final Random Top-K feature matrices."""
import math
import numpy as np
from scipy import linalg, optimize, sparse, special
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

LOGISTIC_GRID = (10., 1., .1, .01, .001, .0001, .00001, .000001)
RIDGE_GRID = (1000., 100., 10., 1., .1, .01, .001, .0001)


def grouped_ranking(y, scores):
    """Return descending distinct-score endpoints; equal scores stay together."""
    y = np.asarray(y, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    assert len(y) == len(scores) and np.isfinite(scores).all()
    if not len(y):
        return y, scores, np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    ends = np.r_[np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]), len(y) - 1]
    counts = ends + 1
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    return y, ordered_scores[ends], counts, tp


def ranking_metrics(y, scores):
    y, thresholds, counts, tp = grouped_ranking(y, scores)
    n, positive = len(y), int(y.sum())
    unknown = n - positive
    prevalence = positive / n if n else None
    ap = None
    auc = None
    if positive:
        # Exact non-interpolated AP, including tied scores as a single step.
        ap = float(np.sum(np.diff(np.r_[0, tp]) / positive * tp / counts))
    if positive and unknown:
        tpr = np.r_[0.0, tp / positive]
        fpr = np.r_[0.0, (counts - tp) / unknown]
        auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2))
    return {
        "n": n,
        "observed_positive_n": positive,
        "unannotated_n": unknown,
        "observed_prevalence": prevalence,
        "observed_annotation_auroc": auc,
        "observed_annotation_average_precision": ap,
        "average_precision_over_prevalence": ap / prevalence if prevalence else None,
    }


def counts_at_mask(y, selected):
    y = np.asarray(y, dtype=bool)
    selected = np.asarray(selected, dtype=bool)
    assert y.shape == selected.shape
    positive, matched = int(y.sum()), int(selected.sum())
    tp = int(np.count_nonzero(y & selected))
    precision = tp / matched if matched else 0.0
    recall = tp / positive if positive else 0.0
    f1 = 2 * tp / (positive + matched) if positive + matched else 0.0
    return {
        "observed_positive_n": positive,
        "selected_n": matched,
        "tp": tp,
        "unannotated_selected_n": matched - tp,
        "observed_positive_not_selected_n": positive - tp,
        "annotation_precision": precision,
        "recall": recall,
        "f1": f1,
    }


def calibration_f1_threshold(y, scores):
    y, thresholds, counts, tp = grouped_ranking(y, scores)
    positive = int(y.sum())
    if not positive:
        return {
            "threshold": None,
            "selection_status": "no_calibration_positives_predict_none",
            **counts_at_mask(y, np.zeros(len(y), dtype=bool)),
        }
    f1 = 2 * tp / (positive + counts)
    # np.argmax chooses the highest threshold when multiple steps tie.
    ix = int(np.argmax(f1))
    threshold = float(thresholds[ix])
    return {
        "threshold": threshold,
        "selection_status": "maximum_calibration_f1_highest_threshold_on_ties",
        **counts_at_mask(y, np.asarray(scores) >= threshold),
    }


def mean_rank(values):
    order=np.argsort(values,kind='stable');sorted_values=np.asarray(values)[order]
    edges=np.r_[0,np.flatnonzero(np.diff(sorted_values))+1,len(values)]
    ranks=np.empty(len(values),np.float64)
    for start,stop in zip(edges[:-1],edges[1:]):ranks[order[start:stop]]=(start+stop-1)/2+1
    return ranks


def metrics(y,prediction,discovery_mean,discovery_scale):
    y=np.asarray(y,np.float64);prediction=np.asarray(prediction,np.float64)
    assert y.shape==prediction.shape and np.isfinite(y).all() and np.isfinite(prediction).all()
    if not len(y):return dict(observations=0,rmse=None,mae=None,r2=None,pearson=None,spearman=None,normalized_rmse=None,baseline_rmse=None,rmse_skill_vs_discovery_mean=None)
    error=prediction-y;mse=float(np.mean(error*error));baseline=float(np.mean((y-discovery_mean)**2))
    centered=y-y.mean();sst=float(centered@centered)
    pearson=None
    if len(y)>=2 and np.ptp(y)>0 and np.ptp(prediction)>0:pearson=float(np.corrcoef(y,prediction)[0,1])
    ry,rp=mean_rank(y),mean_rank(prediction)
    spearman=float(np.corrcoef(ry,rp)[0,1]) if len(y)>=2 and np.std(ry)>0 and np.std(rp)>0 else None
    return dict(observations=len(y),rmse=float(np.sqrt(mse)),mae=float(np.mean(abs(error))),
        r2=1-float(error@error)/sst if len(y)>=2 and np.ptp(y)>0 and sst>0 else None,pearson=pearson,spearman=spearman,
        normalized_rmse=float(np.sqrt(mse)/discovery_scale),baseline_rmse=float(np.sqrt(baseline)),
        rmse_skill_vs_discovery_mean=1-float(np.sqrt(mse/baseline)) if baseline>0 else None)


def sparse_standardize(blocks):
    """Center analytically so standardized data remain sparse on CPU."""
    n, width = blocks[0].shape
    sums = np.zeros(width, dtype=np.float64)
    squares = np.zeros_like(sums)
    x = blocks[0]
    for start in range(0, x.nnz, 1_000_000):
        end = start + 1_000_000
        cols, values = x.indices[start:end], x.data[start:end]
        sums += np.bincount(cols, weights=values, minlength=width)
        squares += np.bincount(cols, weights=values**2, minlength=width)
    mean = sums / n
    scale = np.sqrt(np.maximum(squares / n - mean**2, 0.0))
    scale[scale <= 1e-12] = 1.0
    for block in blocks:
        for start in range(0, block.nnz, 1_000_000):
            part = slice(start, start + 1_000_000)
            block.data[part] /= scale[block.indices[part]]
    return mean / scale, scale


def smiles_logistic(blocks, labels, progress=None, normalization=None):
    from scipy.optimize import brentq, minimize
    from scipy.special import expit

    x, xcal, xtest = blocks
    y, ycal, ytest = labels
    mean, scale = sparse_standardize(blocks) if normalization is None else normalization
    n = len(y)
    p = y.mean()
    logit = math.log(p / (1.0 - p))
    entropy = -p * math.log(p) - (1 - p) * math.log1p(-p)
    theta = np.r_[np.zeros(x.shape[1]), logit]
    best, grid = None, []
    for lam in LOGISTIC_GRID:
        if progress:
            progress.begin(lam, len(grid), len(LOGISTIC_GRID))

        def objective(pars):
            w, b = pars[:-1], pars[-1]
            pred = x @ w + (b - mean @ w)
            residual = expit(pred) - y
            loss = np.mean(np.logaddexp(0.0, pred) - y * pred) + 0.5 * lam * (w @ w)
            intercept_gradient = residual.mean()
            slope_gradient = (x.T @ residual) / n - mean * intercept_gradient + lam * w
            return float(loss), np.r_[slope_gradient, intercept_gradient]

        iterations = 0
        for attempt in range(3):
            fit = minimize(objective, theta, method="L-BFGS-B", jac=True,
                           callback=progress.iteration if progress else None, options={
                "maxiter": 1500, "maxcor": 32, "maxls": 40, "gtol": 2e-8 * 0.1**attempt,
                "ftol": 1e-13 * 0.1**attempt,
            })
            iterations += fit.nit
            w = fit.x[:-1]
            centered = x @ w - mean @ w
            low = logit - centered.max() - 1.0
            high = logit - centered.min() + 1.0
            b = brentq(lambda offset: float(expit(centered + offset).mean() - p),
                       low, high, xtol=1e-13)
            theta = np.r_[w, b]
            _, gradient = objective(theta)
            gap = float((gradient[:-1] @ gradient[:-1]) / (2.0 * lam * entropy))
            if gap <= 2e-5 and abs(gradient[-1]) < 1e-10:
                break
        if gap > 1e-4 or abs(gradient[-1]) >= 1e-10:
            raise RuntimeError(f"SMILES logistic candidate did not certify at λ={lam:g}: gap={gap:g}")
        intercept = float(b - mean @ w)
        cal_pred = xcal @ w + intercept
        ap = ranking_metrics(ycal, cal_pred)["observed_annotation_average_precision"]
        grid.append({"lambda": lam, "calibration_ap": ap, "iterations": iterations,
                     "relative_entropy_gap": gap})
        if progress:
            progress.finish()
        if best is None or (ap is not None and (best[0] is None or ap > best[0])):
            best = (ap, lam, w.copy(), intercept, cal_pred)
    ap, chosen, w, intercept, calibration = best
    threshold = calibration_f1_threshold(ycal, calibration)["threshold"]
    prediction = xtest @ w + intercept
    rank = ranking_metrics(ytest, prediction)
    selected = prediction >= threshold if threshold is not None else np.zeros(len(ytest), dtype=bool)
    counts = counts_at_mask(ytest, selected)
    report = {"algorithm": "l2_logistic", "lambda": chosen, "grid": grid,
              "calibration": {"ap": ap, "threshold_score": threshold},
              "test": {"ap": rank["observed_annotation_average_precision"],
                       "auroc": rank["observed_annotation_auroc"],
                       "f1": counts["f1"], "precision": counts["annotation_precision"],
                       "recall": counts["recall"]}}
    model = {"weights": w / scale, "intercept": np.float64(intercept),
             "threshold_score": np.float64(np.nan if threshold is None else threshold)}
    return report, model


def smiles_ridge(blocks, labels, progress=None, normalization=None):
    from scipy.sparse.linalg import LinearOperator, cg

    x, xcal, xtest = blocks
    y, ycal, ytest = labels
    mean, scale = sparse_standardize(blocks) if normalization is None else normalization
    n, width = x.shape
    center = float(y.mean())
    target_scale = float(y.std())
    if target_scale <= 1e-12:
        target_scale = 1.0
    target = (y - center) / target_scale
    rhs = x.T @ target / n - mean * target.mean()

    def covariance(w):
        predicted = x @ w
        # Eliminating the intercept centers the covariance without densifying X.
        return x.T @ (predicted - predicted.mean()) / n

    w = np.zeros(width, dtype=np.float64)
    best, grid = None, []
    lambdas = RIDGE_GRID if len(ycal) else (1.0,)
    for lam in lambdas:
        if progress:
            progress.begin(lam, len(grid), len(lambdas))
        normal = LinearOperator((width, width), matvec=lambda w: covariance(w) + lam * w,
                                dtype=np.float64)
        w, flag = cg(normal, rhs, x0=w, maxiter=5000, rtol=1e-9,
                     callback=progress.iteration if progress else None)
        residual = float(np.linalg.norm(normal @ w - rhs) / max(np.linalg.norm(rhs), 1e-30))
        if flag != 0 or residual > 1e-7:
            raise RuntimeError(f"SMILES ridge candidate did not certify at λ={lam:g}: residual={residual:g}")
        intercept = float(center - target_scale * (mean @ w))
        pred = target_scale * (xcal @ w) + intercept
        cal = metrics(ycal, pred, center, target_scale)
        rmse = cal["rmse"]
        grid.append({"lambda": lam, "normal_equation_relative_residual": residual, "calibration_rmse": rmse})
        if progress:
            progress.finish()
        if best is None or rmse < best[0]:
            best = (rmse, lam, w.copy(), intercept, cal)
    _, chosen, w, intercept, cal = best
    prediction = target_scale * (xtest @ w) + intercept
    report = {"algorithm": "ridge", "lambda": chosen, "grid": grid, "calibration": cal,
              "test": metrics(ytest, prediction, center, target_scale)}
    return report, {"weights": target_scale * w / scale, "intercept": np.float64(intercept)}


class Insufficient(Exception):
    pass


class SolverDidNotConverge(Exception):
    def __init__(self, algorithm, grid):
        super().__init__(f"{algorithm} had no converged regularization candidate after retry")
        self.algorithm = algorithm
        self.grid = grid


def clean_number(num):
    num = float(num)
    return num if math.isfinite(num) else None


def feature_stats(x):
    n = x.shape[0]
    if sparse.issparse(x):
        # Process CSR nonzeros in bounded blocks to avoid a second sparse matrix.
        mean = np.zeros(x.shape[1], dtype=np.float64)
        square = np.zeros(x.shape[1], dtype=np.float64)
        for lo in range(0, x.nnz, 2_000_000):
            hi = min(x.nnz, lo+2_000_000)
            col = x.indices[lo:hi]
            val = x.data[lo:hi]
            mean += np.bincount(col, val, minlength=x.shape[1])
            square += np.bincount(col, np.square(val, dtype=np.float64), minlength=x.shape[1])
        mean /= n
        square /= n
    else:
        mean = x.mean(axis=0, dtype=np.float64)
        square = np.einsum("ij,ij->j", x, x, dtype=np.float64) / n
    sd = np.sqrt(np.maximum(square-mean*mean,0))
    scale = np.where(sd > 1e-7, sd, 1.).astype(np.float32)
    return mean, scale


def standardize(x, scale):
    if sparse.issparse(x):
        for lo in range(0, x.nnz, 2_000_000):
            hi = min(x.nnz, lo+2_000_000)
            x.data[lo:hi] /= scale[x.indices[lo:hi]]
    else:
        x /= scale
    return x


def estimate_dot(x, w):
    return np.asarray(x @ w.astype(np.float32, copy=False)).ravel()


def transpose_dot(x, delta):
    return np.asarray(x.T @ delta.astype(np.float32, copy=False)).ravel().astype(np.float64)


def fit_logistic(x, y, lam, initial, max_iter, *, mean=None, prior=None, weights=None):
    n, d = x.shape
    y = y.astype(np.float64, copy=False)
    if weights is None:
        weights = np.full(n, 1./n)
    if prior is not None:
        annotation_frequency, prevalence = prior
        positive = y == 1
        unknown = ~positive
        p_count, u_count = int(positive.sum()), int(unknown.sum())
        if not p_count or not u_count:
            raise Insufficient("PU optimization requires labeled positives and unlabeled examples")
    def compute(theta):
        w, b = theta[:-1], theta[-1]
        shift = float(mean @ w) if mean is not None else 0.
        z = estimate_dot(x,w).astype(np.float64) + (b-shift)
        negative_loss = np.logaddexp(0,z)
        score = special.expit(z)
        if prior is None:
            objective = float((negative_loss-y*z) @ weights)
            delta = (score-y)*weights
        else:
            # The unknown sample excludes annotated positives. Recover the cohort
            # negative risk as p(U)*E_U[loss0] - p(positive & U)*E_P[loss0].
            risk_negative = ((1-annotation_frequency)*negative_loss[unknown].mean()
                             - (prevalence-annotation_frequency)*negative_loss[positive].mean())
            risk_positive = prevalence*(negative_loss[positive]-z[positive]).mean()
            objective = float(risk_positive + max(0., risk_negative))
            delta = np.zeros(n, dtype=np.float64)
            delta[positive] = prevalence*(score[positive]-1)/p_count
            if risk_negative > 0:
                delta[positive] -= (prevalence-annotation_frequency)*score[positive]/p_count
                delta[unknown] = (1-annotation_frequency)*score[unknown]/u_count
        grad = np.empty(d+1, dtype=np.float64)
        grad[:-1] = transpose_dot(x,delta)+lam*w
        grad[-1] = delta.sum()
        if mean is not None:
            grad[:-1] -= grad[-1]*mean
        return objective + .5*lam*float(w@w), grad
    theta = np.zeros(d+1, dtype=np.float64) if initial is None else initial
    opt = optimize.minimize(compute, theta, jac=True, method="L-BFGS-B",
                            options={"maxiter": max_iter, "ftol": 2e-7, "gtol": 2e-6, "maxls": 25})
    if not np.isfinite(opt.x).all() or not np.isfinite(opt.fun):
        raise FloatingPointError("Nonfinite logistic fit")
    return opt.x, bool(opt.success), int(opt.nit)


def logistic_models(blocks, labels, mode, prior, max_iter):
    train, calibration, test = blocks
    yt, yc, ye = labels
    mean, scale = feature_stats(train)
    for x in blocks:
        standardize(x,scale)
    mean /= scale
    best = None
    w = None
    details = []
    for alpha in LOGISTIC_GRID:
        w, ok, steps = fit_logistic(train,yt,alpha,w,max_iter,mean=mean,prior=prior)
        intercept = w[-1]-float(mean @ w[:-1])
        z = estimate_dot(calibration,w[:-1])+intercept
        ap = float(average_precision_score(yc,z))
        details.append({"lambda": alpha, "calibration_ap": ap, "converged": ok, "iterations": steps})
        if ok and (best is None or ap > best[0]):
            best = ap, alpha, w.copy(), z.copy()
    if best is None:
        alpha = LOGISTIC_GRID[0]
        w, ok, steps = fit_logistic(train,yt,alpha,None,4*max_iter,mean=mean,prior=prior)
        intercept = w[-1]-float(mean @ w[:-1])
        z = estimate_dot(calibration,w[:-1])+intercept
        ap = float(average_precision_score(yc,z))
        details.append({"lambda":alpha,"calibration_ap":ap,"converged":ok,
                        "iterations":steps,"retry":True})
        if not ok:
            raise SolverDidNotConverge("linear_nnpu_l2" if prior is not None else "l2_logistic",details)
        best = ap, alpha, w, z
    ap, chosen, w, z_cal = best
    intercept = w[-1]-float(mean @ w[:-1])
    z_test = estimate_dot(test,w[:-1])+intercept
    report = {"algorithm": ("linear_nnpu_l2" if prior is not None else
                            "unweighted_l2_logistic" if mode == "explicit_pn" else
                            "annotation_retrieval_logistic"),
              "lambda": chosen, "converged": True, "grid": details,
              "calibration": {"annotation_ap" if mode != "explicit_pn" else "ap": ap},
              "test": {"annotation_ap" if mode != "explicit_pn" else "ap":
                       float(average_precision_score(ye,z_test))}}
    threshold = None
    if mode == "explicit_pn":
        precision, recall, thresholds = precision_recall_curve(yc,z_cal)
        f1 = np.divide(2*precision[:-1]*recall[:-1], precision[:-1]+recall[:-1],
                       out=np.zeros(len(thresholds)), where=precision[:-1]+recall[:-1] > 0)
        best_i = np.flatnonzero(f1 == f1.max())[-1]
        threshold = float(thresholds[best_i])
        predicted = z_test >= threshold
        tp, fp, fn = (int(np.sum(m)) for m in (
            predicted & (ye==1), predicted & (ye==0), (ye==1) & ~predicted,
        ))
        report["calibration"].update(f1=float(f1[best_i]), threshold_score=threshold,
                                     threshold_probability=float(special.expit(threshold)))
        report["test"].update(auroc=float(roc_auc_score(ye,z_test)), f1=2*tp/max(1,2*tp+fp+fn),
                              precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn))
    return report, {"weights": (w[:-1]/scale).astype(np.float32), "intercept": np.float64(intercept),
                    "threshold_score": np.float64(threshold if threshold is not None else np.nan)}


def error_stats(actual,pred):
    delta = np.asarray(actual, dtype=np.float64)-pred
    mse = float(np.mean(delta**2))
    var = float(np.var(actual))
    return {"rmse": math.sqrt(mse), "mae": float(np.mean(abs(delta))),
            "r2": 1-mse/var if var>0 else None}


def ridge_models(blocks, labels, max_iter):
    x, xcal, xtest = blocks
    y, ycal, ytest = labels
    mean, scale = feature_stats(x)
    for frame in blocks:
        standardize(frame,scale)
    mean = mean/scale
    ym = float(np.mean(y))
    ys = float(np.std(y)) or 1.
    yt = (y-ym)/ys
    n, d = x.shape
    rhs = transpose_dot(x,yt-yt.mean())/n
    if not sparse.issparse(x):
        x -= mean.astype(np.float32)
        gram = (x.T @ x).astype(np.float64)/n
        eig, basis = linalg.eigh(gram, check_finite=False)
        coords = basis.T @ rhs
    else:
        def covariance(w):
            z = estimate_dot(x,w).astype(np.float64)
            return transpose_dot(x,z-z.mean())/n
    w = np.zeros(d,dtype=np.float64)
    grid, best = [], None
    for alpha in RIDGE_GRID:
        if not sparse.issparse(x):
            w = basis @ (coords/(np.maximum(eig,0)+alpha))
            ok = True
        else:
            matrix = LinearOperator((d,d), matvec=lambda v: covariance(v)+alpha*v,
                                    dtype=np.float64)
            w, info = cg(matrix,rhs,x0=w,maxiter=max_iter,rtol=1e-4)
            ok = info == 0
        bias = ym-ys*float(mean@w)
        pred = estimate_dot(xcal,w)*ys+bias
        metrics = error_stats(ycal,pred)
        grid.append({"lambda":alpha,"converged":ok,**metrics})
        if ok and (best is None or metrics["rmse"] < best[0]):
            best = metrics["rmse"], alpha, w.copy(), bias, metrics
    if best is None:
        alpha = RIDGE_GRID[0]
        matrix = LinearOperator((d,d), matvec=lambda v: covariance(v)+alpha*v,dtype=np.float64)
        w, info = cg(matrix,rhs,maxiter=4*max_iter,rtol=1e-4)
        bias = ym-ys*float(mean@w)
        metrics = error_stats(ycal,estimate_dot(xcal,w)*ys+bias)
        grid.append({"lambda":alpha,"converged":info==0,"retry":True,**metrics})
        if info != 0:
            raise SolverDidNotConverge("ridge",grid)
        best = metrics["rmse"], alpha, w, bias, metrics
    _, chosen, vector, bias, cal = best
    report = {"algorithm":"ridge", "lambda":chosen, "converged":True, "grid":grid, "calibration":cal,
              "test":error_stats(ytest,estimate_dot(xtest,vector)*ys+bias)}
    return report, {"weights":(ys*vector/scale).astype(np.float32), "intercept":np.float64(bias)}



def fit(domain, kind, features, labels, *, mode="explicit_pn", prior=None):
    """Fit one prediction head. Supply train, calibration and test splits in order."""
    if domain not in ("smiles", "protein") or kind not in ("classification", "regression"):
        raise ValueError("Choose smiles or protein, then classification or regression.")
    dtype = np.float64 if domain == "smiles" else np.float32
    blocks = [sparse.csr_matrix(x, dtype=dtype, copy=True) for x in features]
    labels = [np.asarray(y, dtype=np.float64) for y in labels]
    if len(blocks) != 3 or len(labels) != 3 or any(y.shape != (x.shape[0],) for x, y in zip(blocks, labels)):
        raise ValueError("Provide one target per feature row in train, calibration and test.")
    if domain == "protein":
        if kind == "classification":
            return logistic_models(blocks, labels, mode, prior, 160)
        return ridge_models(blocks, labels, 160)
    return (smiles_logistic if kind == "classification" else smiles_ridge)(blocks, labels)


def paired_features(a, b):
    """Combine corresponding protein rows for a paired task."""
    return sparse.hstack([abs(a-b), a.multiply(b)], format="csr", dtype=np.float32)
