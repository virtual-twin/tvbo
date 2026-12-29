"""The curated records the fitting workflows share, each checked against the library it stands for.

``FCMatrix`` against TVB-Optim's ``compute_fc``, ``PeakFrequency`` against the indexing a recipe wrote for it, ``Spectrogram`` against ``scipy.signal.spectrogram`` and ``RandomDelayGraph`` against TVB-Optim's ``DenseDelayGraph.random``, whose draws a network built from the record must be.
"""

import warnings

import numpy as np
import pytest
import scipy.signal

from tvbo import Function
from tvbo.specify.datamodel import Network

jax = pytest.importorskip("jax")
pytest.importorskip("tvboptim")
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy

FORMATS = ["jax", "numpy"]
RNG = np.random.default_rng(11)


def _curated(name, fmt):
    return Function.from_string(f"iri: tvbo:functions/{name}").to_callable(format=fmt)


@pytest.mark.parametrize("fmt", FORMATS)
def test_fc_matrix_is_compute_fc(fmt):
    """Bit for bit compiled on jax, as a fit runs it; numpy correlates in its own summation order. A series of several variables is read as its first variable's, as ``compute_fc`` reads it with its default ``s_var=0``."""
    from tvboptim.observations.observation import compute_fc

    bold = RNG.standard_normal((300, 2, 84))
    want = np.asarray(jax.jit(lambda b: compute_fc(b, skip_t=20))(bold))
    fn = _curated("FCMatrix", fmt)
    if fmt == "jax":
        np.testing.assert_array_equal(np.asarray(jax.jit(lambda b: fn(b, 20))(bold)), want)
    else:
        np.testing.assert_allclose(fn(bold, 20), want, rtol=1e-12, atol=1e-15)
    assert np.all(np.diag(np.asarray(fn(bold, 20))) == 0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_fc_matrix_reads_a_monitor_series_of_one_variable_as_compute_fc_does(fmt):
    from tvboptim.observations.observation import compute_fc

    bold = RNG.standard_normal((300, 1, 84))
    want = np.asarray(jax.jit(lambda b: compute_fc(b, skip_t=25))(bold))
    fn = _curated("FCMatrix", fmt)
    got = np.asarray(jax.jit(lambda b: fn(b, 25))(bold)) if fmt == "jax" else fn(bold, 25)
    np.testing.assert_allclose(got, want, rtol=0 if fmt == "jax" else 1e-12, atol=0 if fmt == "jax" else 1e-15)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("left", [1, 0])
def test_fc_matrix_over_fewer_than_two_samples_is_nan_off_the_diagonal(fmt, left):
    """A correlation is undefined over fewer than two samples, so every pair is NaN and the diagonal 0, the matrix a sliding window's guard returns."""
    bold = RNG.standard_normal((25 + left, 1, 6))
    fn = _curated("FCMatrix", fmt)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        got = np.asarray(jax.jit(lambda b: fn(b, 25))(bold)) if fmt == "jax" else np.asarray(fn(bold, 25))
    assert got.shape == (6, 6)
    assert np.all(np.diag(got) == 0)
    assert np.all(np.isnan(got[~np.eye(6, dtype=bool)]))


@pytest.mark.parametrize("samples", [3000, 5120, 8000])
def test_hopf_welch_shortens_its_segments_to_a_shorter_series_as_jax_welch_does(samples):
    """Hopf's spectrum is jax's Welch density of every tenth sample with segments of 512 samples, or of the whole subsampled series where it is shorter; a fixed 512-sample window over a shorter series has no segment and gives NaN."""
    from tvbo import SimulationExperiment

    data = RNG.standard_normal((samples, 2, 5))
    fn = SimulationExperiment.from_db("Hopf_Pareto_ParallelOpt").functions["welch_psd"].to_callable(format="jax")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        want = jax.scipy.signal.welch(jnp.asarray(data[::10, 0, :].T), fs=100.0, nperseg=512, nfft=2048)[1]
    got = np.asarray(jax.jit(fn)(data))
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, np.asarray(want), rtol=1e-12, atol=0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_peak_frequency_is_the_frequency_of_the_largest_bin_after_skip(fmt):
    freqs = np.fft.rfftfreq(2048, 1 / 100.0)
    peaks = RNG.uniform(7, 11, 68)
    psd = 1.0 / (1.0 + (freqs[:, None] - peaks[None, :]) ** 2) + 0.05 * RNG.random((freqs.size, 68))
    psd[:3] += 10.0
    got = np.asarray(_curated("PeakFrequency", fmt)(psd, freqs, 3))
    np.testing.assert_array_equal(got, freqs[3:][np.argmax(psd[3:], axis=0)])
    assert np.all(np.abs(got - peaks) < 0.25), "the leading bins the skip leaves out would otherwise win"


@pytest.mark.parametrize("fmt", FORMATS)
def test_spectrogram_is_scipys_for_the_taper_it_is_handed(fmt):
    x = RNG.standard_normal((5000, 3))
    window = scipy.signal.windows.tukey(128, 0.25, sym=False)
    got = np.asarray(_curated("Spectrogram", fmt)(x, window, 100.0, 16))
    _, _, want = scipy.signal.spectrogram(x, fs=100.0, window=window, noverlap=16, axis=0)
    np.testing.assert_allclose(got, np.moveaxis(want, -1, 1), rtol=1e-10, atol=1e-15)


def _delay_network(n_nodes, seed, **values):
    return Network(
        number_of_nodes=n_nodes,
        graph_generator={
            "name": "random_delay",
            "type": "RandomDelayGraph",
            "seed": seed,
            "parameters": {k: {"name": k, "value": v} for k, v in values.items()},
        },
    )


@pytest.mark.parametrize(("n_nodes", "seed", "max_delay"), [(10, 0, 50.0), (40, 1, 50.0), (25, 7, 20.0)])
def test_a_random_delay_graph_is_the_librarys_draw(n_nodes, seed, max_delay):
    from tvboptim.experimental.network_dynamics.graph import DenseDelayGraph

    with jax.enable_x64(False):
        graph = DenseDelayGraph.random(n_nodes, max_delay=max_delay, key=jax.random.key(seed))
    net = _delay_network(n_nodes, seed, max_delay=max_delay)
    np.testing.assert_array_equal(np.asarray(net.matrix("weight", format="dense")), np.asarray(graph.weights, dtype=float))
    np.testing.assert_array_equal(np.asarray(net.matrix("length", format="dense")), np.asarray(graph.delays, dtype=float))


def test_a_random_delay_graph_takes_its_size_from_the_network():
    from tvbo.specify.methods.network.generators import random_delay_graph

    net = _delay_network(12, 3)
    assert np.asarray(net.matrix("weight", format="dense")).shape == (12, 12)
    np.testing.assert_array_equal(np.asarray(net.matrix("weight", format="dense")), random_delay_graph(12, seed=3)["weights"])


def test_a_random_delay_graph_is_drawn_in_single_precision_whatever_the_process_runs_in():
    from tvbo.specify.methods.network.generators import random_delay_graph

    with jax.enable_x64(True):
        double = random_delay_graph(16, seed=2)
    with jax.enable_x64(False):
        single = random_delay_graph(16, seed=2)
    for key in ("weights", "lengths"):
        np.testing.assert_array_equal(double[key], single[key])
