"""Per-window results, the population values and their errors.

The population value of a quantity is the maximum-likelihood mean over the windows (the package's mabsf.shape.ml_log),
allowing for intrinsic scatter: value_n ~ N(mu, s_n^2 + sigma^2), with s_n the window's jackknife error and sigma
the scatter, fitted together. Neighboring windows are correlated, so the error of the mean is a jackknife over
BLOCK x BLOCK blocks of windows (each block left out in turn), its variance averaged over the BLOCK^2 placements of
the block grid.

The two axis ratios are also fitted jointly (joint_shape): (log10 a2/a1, log10 a3/a2)_n ~ N(mu, S_n + Sigma), with S_n
the window's 2 x 2 jackknife covariance (its errors are anticorrelated: a2 is in both ratios) and Sigma the intrinsic
covariance (scatters sigma_1, sigma_2 and correlation rho).

    table = results_table(records, s)
    mu, err, lo, hi = block_jackknife(values, errors, rows, cols)
    shape = joint_shape(log_ratios, covariances, rows, cols)
"""
import numpy as np
import scipy.optimize

import mabfft.config
import mabsf.fitting
import mabsf.shape

BLOCK = 2                     # jackknife blocks of BLOCK x BLOCK windows
FIELDS = [('row', int), ('col', int), ('alpha', float), ('a2a1', float), ('a3a2', float), ('incl', float),
          ('chi2_per_point', float), ('converged', bool), ('jk_converged', int), ('se_alpha', float),
          ('se_log_a2a1', float), ('se_log_a3a2', float), ('se_incl', float), ('collapsed', bool)]


def results_table(records, s):
    """One row per window (a numpy structured array with FIELDS): central values, jackknife errors over every
    jackknife fit (the package's jk_se; log10 for the axis ratios), convergence, and whether the fit collapsed (either
    axis ratio below the package's degen = 0.02: the ellipsoid degenerated into a sheet or a line).

    records : mabfft.fitting.fit_window outputs;  s : settings dict
    """
    degen = mabfft.config.package_config(s).degen
    t = np.zeros(len(records), dtype=FIELDS)
    for n, r in enumerate(records):
        c, x = r['central'], r['samples']
        t[n] = (r['row'], r['col'], c['alpha'], c['a2a1'], c['a3a2'], c['incl'], c['chi2'] / c['n'], c['success'],
                sum(q['success'] for q in x), mabsf.fitting.jk_se([q['alpha'] for q in x]),
                mabsf.fitting.jk_se(np.log10([q['a2a1'] for q in x])), mabsf.fitting.jk_se(np.log10([q['a3a2'] for q in x])),
                mabsf.fitting.jk_se([q['incl'] for q in x]), min(c['a2a1'], c['a3a2']) < degen)
    return t


def block_groups(rows, cols, shift_row, shift_col, block=BLOCK):
    """Index of the block x block group of each window, for a block grid shifted by whole windows.

    rows, cols : the windows' corners [px];  shift_row, shift_col : shift of the block grid [windows];
    block : block size [windows]
    """
    tile = mabfft.config.TILE
    block_row = (rows - rows.min() + shift_row * tile) // (block * tile)
    block_col = (cols - cols.min() + shift_col * tile) // (block * tile)
    return np.unique(np.column_stack([block_row, block_col]), axis=0, return_inverse=True)[1].ravel()


def block_jackknife(values, errors, rows, cols, block=BLOCK):
    """The ML mean (mabsf.shape.ml_log), its delete-one-block jackknife error with the variance averaged over the
    block^2 placements of the block grid, and the smallest and largest error of the single placements.
    Returns (mean, error, smallest, largest).

    values, errors : per-window values and jackknife errors;  rows, cols : the windows' corners [px];
    block : block size [windows]
    """
    variances = []
    for shift_row in range(block):
        for shift_col in range(block):
            groups = block_groups(rows, cols, shift_row, shift_col, block)
            # the ML mean without each block in turn
            means = np.array([mabsf.shape.ml_log(values[groups != g], errors[groups != g])[0] for g in np.unique(groups)])
            n = len(means)
            variances.append((n - 1) / n * np.sum((means - means.mean()) ** 2))   # the delete-one jackknife variance
    errors_single = np.sqrt(variances)
    return mabsf.shape.ml_log(values, errors)[0], np.sqrt(np.mean(variances)), errors_single.min(), errors_single.max()


# ---------------------------------------------------------------------------------- the two axis ratios, jointly
ZERO_SCATTER = 1e-4           # dex: the scatter of the zero-scatter test (as mabsf.shape.profile_ci's grid start)


def jackknife_covariance(samples):
    """The 2 x 2 jackknife covariance of (log10 a2/a1, log10 a3/a2) of one window (the normalization of
    mabsf.fitting.jk_se, so the diagonal is the square of results_table's errors).

    samples : the window's jackknife fits (a fit record's 'samples')
    """
    z = np.array([[np.log10(q['a2a1']), np.log10(q['a3a2'])] for q in samples])
    d = z - z.mean(axis=0)
    return (len(z) - 1) / len(z) * d.T @ d


def joint_nll(p, x, S):
    """Negative log likelihood of the joint model (up to a constant).

    p : (mu_1, mu_2, ln sigma_1, ln sigma_2, atanh rho);  x : (n, 2) log ratios;  S : (n, 2, 2) their covariances
    """
    s1, s2, r = np.exp(p[2]), np.exp(p[3]), np.tanh(p[4])
    V = S + np.array([[s1 ** 2, r * s1 * s2], [r * s1 * s2, s2 ** 2]])
    d = x - p[:2]
    return 0.5 * np.sum(np.einsum('ni,nij,nj->n', d, np.linalg.inv(V), d) + np.log(np.linalg.det(V)))


def joint_nll_fixed(q, x, S, index, value):
    """joint_nll with parameter `index` held at `value`.

    q : the other four parameters (in joint_nll's order);  x, S : as joint_nll;  index : 0-4;  value : its value
    """
    return joint_nll(np.insert(q, index, value), x, S)


def joint_fit(x, S, index=None, value=None):
    """ML fit of the joint model, from the separate fits (mabsf.shape.ml_log) and rho = 0. Returns (the parameters
    (mu_1, mu_2, sigma_1, sigma_2, rho), the minimum negative log likelihood).

    x : (n, 2) log ratios;  S : (n, 2, 2) their covariances;
    index, value : hold joint_nll's parameter `index` at `value` (None: all free)
    """
    sep = [mabsf.shape.ml_log(x[:, i], np.sqrt(S[:, i, i])) for i in range(2)]
    start = np.array([sep[0][0], sep[1][0], np.log(max(sep[0][1], 0.01)), np.log(max(sep[1][1], 0.01)), 0.0])
    options = dict(xatol=1e-8, fatol=1e-10, maxiter=40000, maxfev=40000)
    if index is None:
        r = scipy.optimize.minimize(joint_nll, start, args=(x, S), method='Nelder-Mead', options=options)
        p = r.x
    else:
        r = scipy.optimize.minimize(joint_nll_fixed, np.delete(start, index), args=(x, S, index, value),
                                    method='Nelder-Mead', options=options)
        p = np.insert(r.x, index, value)
    return np.array([p[0], p[1], np.exp(p[2]), np.exp(p[3]), np.tanh(p[4])]), r.fun


def joint_shape(x, S, rows, cols, block=BLOCK):
    """The joint ML shape, its block-jackknife errors (as block_jackknife: variance averaged over the block^2
    placements) and the likelihood-ratio tests of zero scatter in each ratio and of rho = 0.
    Returns a dict: a2a1, a3a2 (10^mu), log_a2a1, log_a3a2, log_a3a1 (mu_1 + mu_2), sigma_a2a1, sigma_a3a2, rho; err_
    of each of these logs, scatters and rho; dchi2_ of sigma_a2a1 = 0, sigma_a3a2 = 0 (ZERO_SCATTER) and rho = 0.

    x : (n, 2) log10 (a2/a1, a3/a2);  S : (n, 2, 2) their jackknife covariances (jackknife_covariance);
    rows, cols : the windows' corners [px];  block : block size [windows]
    """
    p, f = joint_fit(x, S)
    names = ('log_a2a1', 'log_a3a2', 'sigma_a2a1', 'sigma_a3a2', 'rho')
    out = dict(zip(names, (float(v) for v in p)), a2a1=float(10 ** p[0]), a3a2=float(10 ** p[1]),
               log_a3a1=float(p[0] + p[1]))
    variances = []
    for shift_row in range(block):
        for shift_col in range(block):
            groups = block_groups(rows, cols, shift_row, shift_col, block)
            q = np.array([joint_fit(x[groups != g], S[groups != g])[0] for g in np.unique(groups)])
            q = np.column_stack([q, q[:, 0] + q[:, 1]])                 # with log a3/a1
            variances.append((len(q) - 1) / len(q) * np.sum((q - q.mean(axis=0)) ** 2, axis=0))
    err = np.sqrt(np.mean(variances, axis=0))
    out.update({'err_' + k: float(e) for k, e in zip(names + ('log_a3a1',), err)})
    for key, index, value in (('dchi2_sigma_a2a1', 2, np.log(ZERO_SCATTER)), ('dchi2_sigma_a3a2', 3, np.log(ZERO_SCATTER)),
                              ('dchi2_rho', 4, 0.0)):
        out[key] = float(2 * (joint_fit(x, S, index, value)[1] - f))
    return out
