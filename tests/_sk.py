"""Translate mwf kernels into scikit-learn kernels for the reference comparisons."""
from __future__ import annotations

from sklearn.gaussian_process import kernels as sk

from mwf import kernels as K


def to_sklearn(k: K.Kernel):
    d = k.to_dict()
    return _conv(d)


def _b(d, name):
    b = d[name + "_bounds"]
    return "fixed" if b == "fixed" else tuple(b)


def _conv(d):
    t = d["type"]
    if t == "Sum":
        return sk.Sum(_conv(d["k1"]), _conv(d["k2"]))
    if t == "Product":
        return sk.Product(_conv(d["k1"]), _conv(d["k2"]))
    if t == "ConstantKernel":
        return sk.ConstantKernel(d["constant_value"], _b(d, "constant_value"))
    if t == "WhiteKernel":
        return sk.WhiteKernel(d["noise_level"], _b(d, "noise_level"))
    if t == "RBF":
        return sk.RBF(d["length_scale"], _b(d, "length_scale"))
    if t == "Matern":
        return sk.Matern(d["length_scale"], _b(d, "length_scale"), nu=d["nu"])
    if t == "RationalQuadratic":
        return sk.RationalQuadratic(d["length_scale"], d["alpha"], _b(d, "length_scale"), _b(d, "alpha"))
    if t == "ExpSineSquared":
        return sk.ExpSineSquared(d["length_scale"], d["periodicity"], _b(d, "length_scale"), _b(d, "periodicity"))
    if t == "DotProduct":
        return sk.DotProduct(d["sigma_0"], _b(d, "sigma_0"))
    raise ValueError(t)
