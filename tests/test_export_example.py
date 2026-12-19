# The export example must really produce files fallcheck can load, with outputs that match PyTorch.
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")

from conftest import MODEL, OBS, ROOT
from fallcheck import check
from fallcheck.config import load_config
from fallcheck.policy import check_policy_sizes, load_policy


def test_exported_files_load_match_and_run(tmp_path):
    import sys
    sys.path.insert(0, ROOT + "/examples")
    import export_policy as ex
    torch.manual_seed(0)
    m = ex.Policy()
    onnx_path = str(tmp_path / "policy.onnx")
    ex.export_onnx(m, onnx_path)
    assert ex.check_against_torch(m, onnx_path) == (42, 12)
    check_policy_sizes(load_policy(onnx_path), load_config(OBS))
    res = check(MODEL, onnx_path, OBS, runs=4, out_dir=str(tmp_path / "o"), workers=1, progress=False, render=False)
    assert res.n == 4                                                # and it runs end to end
