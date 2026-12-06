from functools import partial

import numpy as np

from . import xrdtypes as dtypes
from .xrutils import is_scalar, isnull, notnull


def _prepare_for_flox(group_idx, array):
    """
    Sort the input array once to save time.
    """
    assert array.shape[-1] == group_idx.shape[0]

    issorted = (group_idx[:-1] <= group_idx[1:]).all()
    if issorted:
        ordered_array = array
        perm = slice(None)
    else:
        perm = group_idx.argsort(kind="stable")
        group_idx = group_idx[..., perm]
        ordered_array = array[..., perm]
    return group_idx, ordered_array, perm


def _lerp(a, b, *, t, dtype, out=None):
    """
    COPIED from numpy.

    Compute the linear interpolation weighted by gamma on each point of
    two same shape array.

    a : array_like
        Left bound.
    b : array_like
        Right bound.
    t : array_like
        The interpolation weight.
    """
    if out is None:
        out = np.empty_like(a, dtype=dtype)
    with np.errstate(invalid="ignore"):
        diff_b_a = np.subtract(b, a)
    # asanyarray is a stop-gap until gh-13105
    np.add(a, diff_b_a * t, out=out)
    np.subtract(b, diff_b_a * (1 - t), out=out, where=t >= 0.5)
    return out


def _compute_virtual_index(n, quantiles, alpha: float, beta: float):
    """Hyndman & Fan (1996) virtual index formula matching numpy.quantile."""
    return n * quantiles + (alpha + quantiles * (1 - alpha - beta)) - 1


def _get_gamma_mask(shape, default_value, conditioned_value, where):
    out = np.full(shape, default_value, dtype=np.float64)
    np.copyto(out, conditioned_value, where=where, casting="unsafe")
    return out


def _discrete_interpolation_to_boundaries(index, gamma_condition_fun):
    previous = np.floor(index)
    next_idx = previous + 1
    gamma = index - previous
    res = _get_gamma_mask(
        shape=index.shape,
        default_value=next_idx,
        conditioned_value=previous,
        where=gamma_condition_fun(gamma, index),
    ).astype(np.int64)
    res[res < 0] = 0
    return res


def _inverted_cdf(n, quantiles):
    return _discrete_interpolation_to_boundaries(
        (n * quantiles) - 1,
        lambda gamma, _: gamma == 0,
    )


def _closest_observation(n, quantiles):
    return _discrete_interpolation_to_boundaries(
        (n * quantiles) - 1 - 0.5,
        lambda gamma, index: (gamma == 0) & (np.floor(index) % 2 == 1),
    )


QUANTILE_METHODS = {
    "inverted_cdf": {
        "get_virtual_index": _inverted_cdf,
        "fix_gamma": None,
    },
    "averaged_inverted_cdf": {
        "get_virtual_index": lambda n, q: (n * q) - 1,
        "fix_gamma": lambda gamma, _: _get_gamma_mask(
            shape=gamma.shape,
            default_value=1.0,
            conditioned_value=0.5,
            where=gamma == 0,
        ),
    },
    "closest_observation": {
        "get_virtual_index": _closest_observation,
        "fix_gamma": None,
    },
    "interpolated_inverted_cdf": {
        "get_virtual_index": lambda n, q: _compute_virtual_index(n, q, 0.0, 1.0),
        "fix_gamma": lambda gamma, _: gamma,
    },
    "hazen": {
        "get_virtual_index": lambda n, q: _compute_virtual_index(n, q, 0.5, 0.5),
        "fix_gamma": lambda gamma, _: gamma,
    },
    "weibull": {
        "get_virtual_index": lambda n, q: _compute_virtual_index(n, q, 0.0, 0.0),
        "fix_gamma": lambda gamma, _: gamma,
    },
    "linear": {
        "get_virtual_index": lambda n, q: (n - 1) * q,
        "fix_gamma": lambda gamma, _: gamma,
    },
    "median_unbiased": {
        "get_virtual_index": lambda n, q: _compute_virtual_index(n, q, 1 / 3.0, 1 / 3.0),
        "fix_gamma": lambda gamma, _: gamma,
    },
    "normal_unbiased": {
        "get_virtual_index": lambda n, q: _compute_virtual_index(n, q, 3 / 8.0, 3 / 8.0),
        "fix_gamma": lambda gamma, _: gamma,
    },
    "lower": {
        "get_virtual_index": lambda n, q: np.floor((n - 1) * q).astype(np.int64),
        "fix_gamma": None,
    },
    "higher": {
        "get_virtual_index": lambda n, q: np.ceil((n - 1) * q).astype(np.int64),
        "fix_gamma": None,
    },
    "midpoint": {
        "get_virtual_index": lambda n, q: 0.5 * (np.floor((n - 1) * q) + np.ceil((n - 1) * q)),
        "fix_gamma": lambda gamma, index: _get_gamma_mask(
            shape=gamma.shape,
            default_value=0.5,
            conditioned_value=0.0,
            where=index % 1 == 0,
        ),
    },
    "nearest": {
        "get_virtual_index": lambda n, q: np.around((n - 1) * q).astype(np.int64),
        "fix_gamma": None,
    },
}


def quantile_(array, inv_idx, *, q, axis, skipna, group_idx, method="linear", dtype=None, out=None):
    if method not in QUANTILE_METHODS:
        raise ValueError(f"{method!r} is not a valid quantile method. Use one of: {tuple(QUANTILE_METHODS)}")
    method_props = QUANTILE_METHODS[method]

    inv_idx = np.concatenate((inv_idx, [array.shape[-1]]))

    array_validmask = notnull(array)
    actual_sizes = np.add.reduceat(array_validmask, inv_idx[:-1], axis=axis)
    newshape = (1,) * (array.ndim - 1) + (inv_idx.size - 1,)
    full_sizes = np.reshape(np.diff(inv_idx), newshape)
    nanmask = full_sizes != actual_sizes

    # The approach here is to use (complex_array.partition) because
    # 1. The full np.lexsort((array, labels), axis=-1) is slow and unnecessary
    # 2. Using record_array.partition(..., order=["labels", "array"]) is incredibly slow.
    # 3. For complex arrays, partition will first sort by real part, then by imaginary part, so it is a two element
    #     lex-partition.
    # Therefore we use approach (3) and set
    #     complex_array = group_idx + 1j * array
    # group_idx is an integer (guaranteed), but array can have NaNs.
    # Now the sort order of np.nan is bigger than np.inf
    #     >>> c = (np.array([0, 1, 2, np.nan]) + np.array([np.nan, 2, 3, 4]) * 1j)
    #     >>> c.partition(2)
    #     >>> c
    #     array([ 1. +2.j,  2. +3.j, nan +4.j, nan+nanj])
    # So we determine which indices we need using the fact that NaNs get sorted to the end.
    # This *was* partly inspired by https://krstn.eu/np.nanpercentile()-there-has-to-be-a-faster-way/
    # but not any more now that I use partition and avoid replacing NaNs
    qin = q
    q = np.atleast_1d(qin)
    q = np.reshape(q, (len(q),) + (1,) * array.ndim)

    offset = actual_sizes.cumsum(axis=-1)
    group_starts = np.zeros_like(offset)
    group_starts[..., 1:] = offset[..., :-1]

    safe_sizes = np.maximum(actual_sizes, 1)
    max_valid = safe_sizes - 1

    virtual_index = np.asanyarray(method_props["get_virtual_index"](safe_sizes, q))

    is_scalar_q = is_scalar(qin)
    if is_scalar_q:
        virtual_index = virtual_index.squeeze(axis=0)
        idxshape = array.shape[:-1] + (actual_sizes.shape[-1],)
    else:
        idxshape = (q.shape[0],) + array.shape[:-1] + (actual_sizes.shape[-1],)

    fix_gamma = method_props["fix_gamma"]
    if fix_gamma is None:
        lo_rel = np.clip(virtual_index, 0, max_valid).astype(np.int64)
        hi_rel = lo_rel
        gamma = None
    else:
        lo_raw = np.floor(virtual_index)
        lo_rel = np.clip(lo_raw, 0, max_valid).astype(np.int64)
        hi_rel = np.clip(lo_raw + 1, 0, max_valid).astype(np.int64)
        below = virtual_index < 0
        above = virtual_index >= max_valid
        lo_rel = np.where(below, 0, np.where(above, max_valid, lo_rel))
        hi_rel = np.where(below, 0, np.where(above, max_valid, hi_rel))
        gamma = np.asanyarray(virtual_index - lo_raw, dtype=np.float64)
        gamma = fix_gamma(gamma, virtual_index)

    max_global = array.shape[-1] - 1 if array.shape[-1] > 0 else 0
    lo_ = np.clip(lo_rel + group_starts, 0, max_global)
    hi_ = np.clip(hi_rel + group_starts, 0, max_global)
    kth = np.unique(np.concatenate([lo_.reshape(-1), hi_.reshape(-1)]))

    # partition the complex array in-place
    labels_broadcast = np.broadcast_to(group_idx, array.shape)
    with np.errstate(invalid="ignore"):
        cmplx = 1j * (array.view(int) if array.dtype.kind in "Mm" else array)
        # This is a very intentional way of handling `array` with -inf/+inf values :/
        # a simple (labels + 1j * array) will yield `nan+inf * 1j` instead of `0 + inf * j`
        cmplx.real = labels_broadcast
    cmplx.partition(kth=kth, axis=-1)
    if is_scalar_q:
        a_ = cmplx.imag
    else:
        a_ = np.broadcast_to(cmplx.imag, (q.shape[0],) + array.shape)

    # get bounds, Broadcast to (num quantiles, ..., num labels)
    loval = np.take_along_axis(a_, np.broadcast_to(lo_, idxshape), axis=axis)
    if gamma is None:
        if out is None:
            result = loval.astype(dtype, copy=True) if dtype is not None else loval.copy()
        else:
            np.copyto(out, loval, casting="unsafe")
            result = out
    else:
        hival = np.take_along_axis(a_, np.broadcast_to(hi_, idxshape), axis=axis)
        gamma = np.broadcast_to(gamma, idxshape)
        result = _lerp(loval, hival, t=gamma, out=out, dtype=dtype)
    tomask = actual_sizes == 0
    if not skipna and np.any(nanmask):
        tomask |= nanmask
    result[..., tomask] = np.nan
    return result


def _np_grouped_op(
    group_idx,
    array,
    op,
    axis=-1,
    size=None,
    fill_value=None,
    dtype=None,
    out=None,
    **kwargs,
):
    """
    most of this code is from shoyer's gist
    https://gist.github.com/shoyer/f538ac78ae904c936844
    """
    # assumes input is sorted, which I do in core._prepare_for_flox
    aux = group_idx

    # Handle empty group_idx case
    if aux.size == 0:
        if size is None:
            size = 0
        if dtype is None:
            dtype = array.dtype
        q = kwargs.get("q", None)
        if q is None:
            return np.full(array.shape[:-1] + (size,), fill_value=fill_value, dtype=dtype)
        else:
            nq = len(np.atleast_1d(q))
            return np.full((nq,) + array.shape[:-1] + (size,), fill_value=fill_value, dtype=dtype)

    flag = np.concatenate((np.asarray([True], like=aux), aux[1:] != aux[:-1]))
    uniques = aux[flag]
    (inv_idx,) = flag.nonzero()

    if size is None:
        # This is sorted, so the last value is the largest label
        size = uniques[-1] + 1
    if dtype is None:
        dtype = array.dtype

    if out is None:
        q = kwargs.get("q", None)
        if q is None:
            out = np.full(array.shape[:-1] + (size,), fill_value=fill_value, dtype=dtype)
        else:
            nq = len(np.atleast_1d(q))
            out = np.full((nq,) + array.shape[:-1] + (size,), fill_value=fill_value, dtype=dtype)
            kwargs["group_idx"] = group_idx

    if (len(uniques) == size) and (uniques == np.arange(size, like=aux)).all():
        # The previous version of this if condition
        #     ((uniques[1:] - uniques[:-1]) == 1).all():
        # does not work when group_idx is [1, 2] for e.g.
        # This happens during binning
        op(array, inv_idx, axis=axis, dtype=dtype, out=out, **kwargs)
    else:
        out[..., uniques] = op(array, inv_idx, axis=axis, dtype=dtype, **kwargs)

    return out


def _nan_grouped_op(group_idx, array, func, fillna, *args, **kwargs):
    if fillna in [dtypes.INF, dtypes.NINF]:
        fillna = dtypes._get_fill_value(kwargs.get("dtype", None) or array.dtype, fillna)
    result = func(group_idx, np.where(isnull(array), fillna, array), *args, **kwargs)
    # np.nanmax([np.nan, np.nan]) = np.nan
    # To recover this behaviour, we need to search for the fillna value
    # (either np.inf or -np.inf), and replace with NaN
    # Our choice of fillna does the right thing for sum, prod
    if fillna in (np.inf, -np.inf):
        allnangroups = result == fillna
        if allnangroups.any():
            result[allnangroups] = kwargs["fill_value"]
    return result


sum = partial(_np_grouped_op, op=np.add.reduceat)
nansum = partial(_nan_grouped_op, func=sum, fillna=0)
prod = partial(_np_grouped_op, op=np.multiply.reduceat)
nanprod = partial(_nan_grouped_op, func=prod, fillna=1)
max = partial(_np_grouped_op, op=np.maximum.reduceat)
nanmax = partial(_nan_grouped_op, func=max, fillna=dtypes.NINF)
min = partial(_np_grouped_op, op=np.minimum.reduceat)
nanmin = partial(_nan_grouped_op, func=min, fillna=dtypes.INF)
quantile = partial(_np_grouped_op, op=partial(quantile_, skipna=False))
nanquantile = partial(_np_grouped_op, op=partial(quantile_, skipna=True))
median = partial(partial(_np_grouped_op, q=0.5), op=partial(quantile_, skipna=False))
nanmedian = partial(partial(_np_grouped_op, q=0.5), op=partial(quantile_, skipna=True))
# TODO: all, any


def sum_of_squares(group_idx, array, *, axis=-1, size=None, fill_value=None, dtype=None):
    return sum(
        group_idx,
        array**2,
        axis=axis,
        size=size,
        fill_value=fill_value,
        dtype=dtype,
    )


def nansum_of_squares(group_idx, array, *, axis=-1, size=None, fill_value=None, dtype=None):
    return sum_of_squares(
        group_idx,
        np.where(isnull(array), 0, array),
        size=size,
        fill_value=fill_value,
        axis=axis,
        dtype=dtype,
    )


def nanlen(group_idx, array, *args, **kwargs):
    return sum(group_idx, (notnull(array)).astype(int), *args, **kwargs)


def mean(group_idx, array, *, axis=-1, size=None, fill_value=None, dtype=None):
    if fill_value is None:
        fill_value = 0
    out = sum(group_idx, array, axis=axis, size=size, dtype=dtype, fill_value=fill_value)
    with np.errstate(invalid="ignore", divide="ignore"):
        out /= nanlen(group_idx, array, size=size, axis=axis, fill_value=0)
    return out


def nanmean(group_idx, array, *, axis=-1, size=None, fill_value=None, dtype=None):
    if fill_value is None:
        fill_value = 0
    out = nansum(group_idx, array, size=size, axis=axis, dtype=dtype, fill_value=fill_value)
    with np.errstate(invalid="ignore", divide="ignore"):
        out /= nanlen(group_idx, array, size=size, axis=axis, fill_value=0)
    return out


def ffill(group_idx, array, *, axis, **kwargs):
    group_idx, array, perm = _prepare_for_flox(group_idx, array)
    shape = array.shape
    ndim = array.ndim
    assert axis == (ndim - 1), (axis, ndim - 1)

    flag = np.concatenate((np.asarray([True], like=group_idx), group_idx[1:] != group_idx[:-1]))
    (group_starts,) = flag.nonzero()

    # https://stackoverflow.com/questions/41190852/most-efficient-way-to-forward-fill-nan-values-in-numpy-array
    mask = isnull(array).copy()
    # copy needed since we might have a broadcast-trick array
    # modified from the SO answer, just reset the index at the start of every group!
    mask[..., np.asarray(group_starts)] = False

    idx = np.where(mask, 0, np.arange(shape[axis]))
    np.maximum.accumulate(idx, axis=axis, out=idx)
    slc = [
        np.arange(k)[tuple([slice(None) if dim == i else np.newaxis for dim in range(ndim)])]
        for i, k in enumerate(shape)
    ]
    slc[axis] = idx

    invert_perm = slice(None) if isinstance(perm, slice) else np.argsort(perm, kind="stable")
    return array[tuple(slc)][..., invert_perm]


def _np_grouped_scan(group_idx, array, *, axis: int, skipna: bool, **kwargs):
    handle_nans = not skipna and array.dtype.kind in "cfO"

    group_idx, array, perm = _prepare_for_flox(group_idx, array)
    ndim = array.ndim
    assert axis == (ndim - 1), (axis, ndim - 1)

    flag = np.concatenate((np.asarray([True], like=group_idx), group_idx[1:] != group_idx[:-1]))
    (inv_idx,) = flag.nonzero()
    segment_lengths = np.add.reduceat(np.ones(group_idx.shape), inv_idx, dtype=np.int64)

    # TODO: set dtype to float properly for handle_nans?
    accum = np.nancumsum(array, axis=axis)

    if len(inv_idx) > 1:
        first_group_idx = inv_idx[1]
        # extract cumulative sum _before_ start of group
        prev_group_cumsum = accum[..., inv_idx[1:] - 1]
        accum[..., first_group_idx:] -= np.repeat(prev_group_cumsum, segment_lengths[1:], axis=axis)

    if handle_nans:
        mask = isnull(array)
        accummask = np.cumsum(mask, axis=-1, dtype=np.uint64)
        if len(inv_idx) > 1:
            prev_group_cumsum = accummask[..., inv_idx[1:] - 1]
            accummask[..., first_group_idx:] -= np.repeat(prev_group_cumsum, segment_lengths[1:], axis=axis)
        accum[accummask > 0] = np.nan

    invert_perm = slice(None) if isinstance(perm, slice) else np.argsort(perm, kind="stable")
    return accum[..., invert_perm]


cumsum = partial(_np_grouped_scan, skipna=False)
nancumsum = partial(_np_grouped_scan, skipna=True)
