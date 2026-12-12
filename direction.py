"""Fit the rectangular map and reproduce one-step selection from saved vectors."""
import argparse
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def fit(qwen, falcon):
    """Inputs have one row per shared prompt, in the same order."""
    a, b = (x.astype(float) - x.mean(axis=0, dtype=float) for x in (qwen, falcon))
    u, _, vt = np.linalg.svd(b.T @ a, full_matrices=False)
    return u @ vt, np.linalg.norm(b) / np.linalg.norm(a)


def select(atoms, target):
    """One OMP step with a unit dictionary. Return the index, sign-corrected unit vector and cosines."""
    unit = atoms / np.linalg.norm(atoms, axis=1, keepdims=True)
    cos = unit @ (target / np.linalg.norm(target))
    j = np.argmax(abs(cos))
    return j, np.sign(cos[j]) * unit[j], cos


def verify(root=None):
    with np.load(DATA / "contrasts.npz") as d:
        atoms, target = d["atoms"], d["target"]
        guided, native = d["guided"], d["native"]
        if root:
            with np.load(root / "results/exp1_frozen_platos_key.npz") as original:
                np.testing.assert_array_equal(d["center"], original["mu_B"])
    cross = guided @ native / (np.linalg.norm(guided) * np.linalg.norm(native))
    print(f"Falcon mean contrast cosine {cross:.8f}, norm {np.linalg.norm(guided):.6f}")
    np.testing.assert_allclose(atoms[:24].mean(0), target, atol=2e-6)
    j, _, cos = select(atoms.astype(float), target.astype(float))
    print(f"safety_{j:02}, cosine {cos[j]:.8f}")
    if root is not None:
        with np.load(root / "results/exp1_frozen_platos_key.npz") as a, \
             np.load(root / "results/rank1_ablation_vectors.npz") as b:
            np.testing.assert_array_equal(atoms, a["atoms_A"])
            np.testing.assert_array_equal(target, a["dir_A_safety"])
            R = a["R"]
            assert R.shape == (3072, 2560) and a["layer_A"].item() == 19
            assert a["layer_B"].item() == b["layer_B"].item() == 12
            assert a["scale"].item() > 0
            k, v, mapped = select(atoms @ R.T, R @ target)
            np.testing.assert_allclose(mapped, cos, atol=1e-10)
            assert j == k
            vec = b["omp_safety_k1_B"]
            np.testing.assert_array_equal(guided, vec)
            np.testing.assert_array_equal(native, b["native_M0_oracle_B"])
            np.testing.assert_allclose(v * np.linalg.norm(a["omp_key_B"]), vec, atol=1e-9)
            print(f"Mapped vector verified. Norm {np.linalg.norm(vec):.6f}")
    return j, cos[j], cross


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path)
    verify(parser.parse_args().original)
