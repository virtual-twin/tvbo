"""A command given a web address works on the file it names, saved in the current directory."""

from __future__ import annotations

import shutil
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

from tvbo.cli import _common, app
from tvbo.cli import run as run_cli

runner = CliRunner()

STUDY = "tvbo_class: tvbo:SimulationStudy\nname: OneNode\n"

DECAY = """
tvbo_class: tvbo:SimulationExperiment
id: 1
dynamics:
  name: Decay
  state_variables: {x: {name: x, initial_value: 1.0, equation: {rhs: "-x"}}}
integration: {method: Euler, step_size: 0.1, duration: 0.5}
"""


class Handler(SimpleHTTPRequestHandler):
    """Serves files, and under ``/files/content`` one that only its header names, as an archive does."""

    def do_GET(self):
        if self.path != "/files/content":
            return super().do_GET()
        self.send_response(200)
        self.send_header("Content-Disposition", 'attachment; filename="Named.yaml"')
        self.end_headers()
        self.wfile.write(STUDY.encode())


@pytest.fixture
def served(tmp_path, monkeypatch):
    """The address of a local server that holds ``One Node.yaml``; the current directory is an empty one beside it."""
    site, here = tmp_path / "site", tmp_path / "here"
    site.mkdir()
    here.mkdir()
    (site / "One Node.yaml").write_text(STUDY)
    (site / "page.html").write_text("<html></html>")
    (site / "bare").write_text(STUDY)
    monkeypatch.chdir(here)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=site))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", here
    server.shutdown()
    server.server_close()


def test_a_web_address_is_saved_and_read(served):
    address, here = served
    res = runner.invoke(app, ["info", f"{address}/One%20Node.yaml?download=1"])
    assert res.exit_code == 0, res.output
    assert "OneNode" in res.output
    assert (here / "One Node.yaml").read_text() == STUDY


def test_an_identical_file_is_not_written_again(served):
    address, here = served
    (here / "One Node.yaml").write_text(STUDY)
    (here / "One Node.yaml").chmod(0o444)
    before = (here / "One Node.yaml").stat().st_mtime_ns
    assert runner.invoke(app, ["info", f"{address}/One%20Node.yaml"]).exit_code == 0
    assert (here / "One Node.yaml").stat().st_mtime_ns == before


def test_a_file_with_other_content_is_kept(served):
    address, here = served
    (here / "One Node.yaml").write_text("mine")
    res = runner.invoke(app, ["info", f"{address}/One%20Node.yaml"])
    assert res.exit_code == 2
    assert (here / "One Node.yaml").read_text() == "mine"


def test_the_name_the_server_gives_is_the_name_of_the_file(served):
    address, here = served
    assert runner.invoke(app, ["info", f"{address}/files/content"]).exit_code == 0
    assert [path.name for path in here.iterdir()] == ["Named.yaml"]


def test_a_directory_in_the_way_is_a_usage_error(served):
    address, here = served
    (here / "One Node.yaml").mkdir()
    assert runner.invoke(app, ["info", f"{address}/One%20Node.yaml"]).exit_code == 2


def test_a_link_keeps_its_name_and_is_never_replaced(served):
    address, here = served
    link, ctx = here / "One Node.yaml", SimpleNamespace(resilient_parsing=False)
    link.symlink_to("stored.yaml")
    with pytest.raises(typer.BadParameter):
        _common.fetched(ctx, f"{address}/One%20Node.yaml")
    assert link.is_symlink() and not link.exists()
    (here / "stored.yaml").write_text(STUDY)
    assert _common.fetched(ctx, f"{address}/One%20Node.yaml") == str(link)


def test_shell_completion_fetches_nothing(served):
    address, here = served
    spec = f"{address}/One%20Node.yaml"
    assert _common.fetched(SimpleNamespace(resilient_parsing=True), spec) == spec
    assert not list(here.iterdir())


@pytest.mark.parametrize(
    "flags", [["--datalad"], ["--container", "an-image"], ["--datalad", "--container", "https://host/image.sif"]]
)
def test_a_command_run_anew_reads_the_fetched_file(served, monkeypatch, flags):
    address, here = served
    seen = []
    monkeypatch.setattr(run_cli, "_reexec_in_datalad", lambda spec, out_dir, argv, address: seen.append(argv))
    monkeypatch.setattr(run_cli, "_reexec_in_container", lambda image, argv: seen.append(argv))
    monkeypatch.delenv("TVBO_IN_CONTAINER", raising=False)
    command = ["run", f"{address}/One%20Node.yaml", *flags]
    monkeypatch.setattr("sys.argv", ["tvbo", *command])
    assert runner.invoke(app, command).exit_code == 0
    assert seen == [["run", str((here / "One Node.yaml").resolve()), *flags]]


@pytest.mark.parametrize("path", ["absent.yaml", "", "page.html", "bare"])
def test_an_address_without_a_file_is_a_usage_error(served, path):
    address, here = served
    assert runner.invoke(app, ["info", f"{address}/{path}"]).exit_code == 2
    assert not list(here.iterdir())


@pytest.mark.parametrize("path", ["absent.yaml", "page.html", "bare", "One%20Node.yaml"])
def test_no_message_shows_the_token_of_an_address(served, path):
    """Messages end up in the log of a kit or a cluster job."""
    address, here = served
    (here / "One Node.yaml").write_text("mine")
    with pytest.raises(typer.BadParameter) as refused:
        _common.fetched(SimpleNamespace(resilient_parsing=False), f"{address.replace('//', '//me:pw@')}/{path}?token=SECRET")
    assert "SECRET" not in str(refused.value) and "pw" not in str(refused.value)


@pytest.mark.skipif(shutil.which("datalad") is None, reason="needs datalad")
def test_a_dataset_records_the_fetched_study_and_then_its_run(served, tmp_path, monkeypatch):
    """The study is saved by itself, without the token of its address, so the run starts in a clean dataset; the dataset is reached through a link, under which a second run overwrites the results of the first."""
    address, here = served
    (tmp_path / "site" / "Decay.yaml").write_text(DECAY)
    subprocess.run(["datalad", "create", "--force", str(here)], check=True, capture_output=True)
    (tmp_path / "link").symlink_to(here)
    monkeypatch.chdir(tmp_path / "link")
    monkeypatch.setenv("PWD", str(tmp_path / "link"))
    command = ["run", f"{address}/Decay.yaml?token=SECRET", "--datalad"]
    monkeypatch.setattr("sys.argv", ["tvbo", *command])
    for _ in range(2):
        assert runner.invoke(app, command).exit_code == 0
    log = subprocess.run(["git", "log", "--format=%s"], cwd=here, check=True, capture_output=True, text=True).stdout
    assert log.splitlines()[-2] == f"Fetch Decay.yaml from {address}/Decay.yaml"
    assert "[DATALAD RUNCMD] tvbo run Decay.yaml" in log
    assert not subprocess.run(["git", "status", "--porcelain"], cwd=here, check=True, capture_output=True).stdout
