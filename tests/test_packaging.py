"""The release packaging step runs only after ~2 h of training, so it is tested here on a fake layout."""
import subprocess
import tarfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "package_artifacts.sh"


def _layout(root: Path):
    for f in ["quickcommerce/model.txt", "quickcommerce/sim/log.parquet", "catalog/faiss_ivf.index",
              "esci/ranking_report.json", "esci/ranking_report.md", "esci/two_tower.pt"]:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("x")


def test_package_from_another_directory(tmp_path):
    art, out = tmp_path / "artifacts", tmp_path / "out" / "a.tar.gz"
    _layout(art)
    out.parent.mkdir()
    # run from an unrelated cwd: the original workflow failed because globs expanded in the caller's cwd
    subprocess.run(["bash", str(SCRIPT), str(art), str(out)], check=True, cwd=tmp_path / "out")
    names = set(tarfile.open(out).getnames())
    assert {"quickcommerce/model.txt", "catalog/faiss_ivf.index",
            "esci/ranking_report.json", "esci/ranking_report.md"} <= names
    assert not any(n.startswith("quickcommerce/sim") for n in names)   # raw simulator logs excluded
    assert "esci/two_tower.pt" not in names                            # only reports from esci/
    assert (art / "quickcommerce/sim/log.parquet").exists()            # source left untouched


def test_package_fails_without_reports(tmp_path):
    art = tmp_path / "artifacts"
    _layout(art)
    for f in (art / "esci").glob("*_report.*"):
        f.unlink()
    r = subprocess.run(["bash", str(SCRIPT), str(art), str(tmp_path / "a.tar.gz")], capture_output=True, text=True)
    assert r.returncode != 0 and "no reports" in r.stderr
