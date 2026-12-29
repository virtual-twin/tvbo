"""A figure or an analysis in a read-only image downloads the templates the image lacks into a copy of its template folder."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tvbo.cli import app
from tvbo.common.template_home import use_writable_template_home

HELD = "tpl-fsaverage/tpl-fsaverage_hemi-L_den-164k_pial.surf.gii"
LISTED = "tpl-fsaverage/tpl-fsaverage_hemi-L_den-41k_pial.surf.gii"


@pytest.fixture
def image_home(tmp_path, monkeypatch):
    """An image's read-only template folder, one template downloaded and one only listed, as ``TEMPLATEFLOW_HOME``."""
    home = tmp_path / "image"
    folder = home / "tpl-fsaverage"
    folder.mkdir(parents=True)
    (home / HELD).write_text("surface")
    (home / LISTED).touch()
    for path in (folder, home):
        path.chmod(0o555)
    monkeypatch.setenv("TEMPLATEFLOW_HOME", str(home))
    yield home
    for path in (home, folder):
        path.chmod(0o755)


def _seals(home):
    """Skip where file permissions do not bind this user, as for root."""
    if os.access(home, os.W_OK):
        pytest.skip("file permissions do not bind this user")


def test_a_read_only_folder_is_replaced_by_a_copy_that_takes_downloads(image_home):
    _seals(image_home)
    use_writable_template_home()
    copy = Path(os.environ["TEMPLATEFLOW_HOME"])
    assert copy != image_home
    assert (copy / HELD).read_text() == "surface" and (copy / HELD).is_symlink()
    assert (copy / LISTED).stat().st_size == 0
    (copy / LISTED).write_text("downloaded")
    assert (image_home / LISTED).stat().st_size == 0


def test_a_folder_that_can_be_written_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMPLATEFLOW_HOME", str(tmp_path))
    use_writable_template_home()
    assert os.environ["TEMPLATEFLOW_HOME"] == str(tmp_path)


def test_an_unset_folder_stays_unset(monkeypatch):
    monkeypatch.delenv("TEMPLATEFLOW_HOME", raising=False)
    use_writable_template_home()
    assert "TEMPLATEFLOW_HOME" not in os.environ


def test_linked_folders_are_followed_and_dead_links_are_listed_as_empty(image_home, tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "T1w.nii.gz").write_text("volume")
    image_home.chmod(0o755)
    (image_home / "tpl-shared").symlink_to(shared)
    (image_home / "dead.nii.gz").symlink_to(tmp_path / "absent")
    image_home.chmod(0o555)
    _seals(image_home)
    use_writable_template_home()
    copy = Path(os.environ["TEMPLATEFLOW_HOME"])
    assert (copy / "tpl-shared/T1w.nii.gz").read_text() == "volume"
    assert (copy / "dead.nii.gz").stat().st_size == 0


def test_a_copy_that_cannot_be_made_leaves_the_folder(image_home, monkeypatch):
    _seals(image_home)

    def full(**_):
        raise OSError("No space left on device")

    monkeypatch.setattr("tempfile.mkdtemp", full)
    use_writable_template_home()
    assert os.environ["TEMPLATEFLOW_HOME"] == str(image_home)


@pytest.fixture
def launched(monkeypatch):
    """The ``TEMPLATEFLOW_HOME`` each program a command starts is given, none of them run."""
    seen = []

    def record(cmd, env=None, **_):
        seen.append((env or os.environ)["TEMPLATEFLOW_HOME"])
        return subprocess.CompletedProcess(cmd, 0, stdout="1")

    monkeypatch.setattr(subprocess, "run", record)
    return seen


def test_a_container_a_run_starts_gets_the_folder_the_command_was_started_with(image_home, launched, monkeypatch):
    _seals(image_home)
    monkeypatch.setenv("SINGULARITY_BIND", "/data")
    monkeypatch.delenv("TVBO_IN_CONTAINER", raising=False)
    CliRunner().invoke(app, ["run", "study.yaml", "--container", "image.sif"])
    assert launched == [str(image_home)]


@pytest.mark.parametrize("command", [["run", "absent.yaml"], ["figure", "render", "figure.yaml"]], ids=["run", "figure"])
def test_a_command_that_computes_uses_the_copy_and_removes_it_as_it_ends(command, image_home, tmp_path):
    _seals(image_home)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (tmp_path / "figure.yaml").write_text("name: empty\n")
    code = (
        "import atexit, os, sys\n"
        "from tvbo.cli import app\n"
        "early = 'templateflow' in sys.modules\n"
        "atexit.register(lambda: print('HOME', os.environ['TEMPLATEFLOW_HOME'], early))\n"
        f"app({command})\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"TMPDIR": str(scratch)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    home, early = run.stdout.rsplit("HOME ", 1)[1].split()
    assert Path(home).parent == scratch and early == "False"
    assert not any(scratch.glob("tvbo-templateflow-*"))
