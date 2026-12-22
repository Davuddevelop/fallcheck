# Fetches what the Unitree G1 example needs into examples/g1/third_party/ (git-ignored): nothing here is part of fallcheck.
#   * the walking policy of anatolicvs/g1-dex3-walking-policy on Hugging Face (Apache-2.0), checked by SHA-256
#   * its two source files that build the robot model (Apache-2.0), from their repository at one fixed commit
#   * the Unitree G1 with hands from MuJoCo Menagerie (BSD-3-Clause), at one fixed commit
# It runs that model-building code to write an ordinary MuJoCo .xml. This is the only step here that uses the network
# or runs code from elsewhere.
#   python examples/g1/setup.py
import hashlib
import importlib.util
import os
import subprocess
import sys
import types
import urllib.request

POLICY_URL = "https://huggingface.co/anatolicvs/g1-dex3-walking-policy/resolve/e3d30c484575912fe974dca29aaad36ace7087ed/policy.onnx"
POLICY_SHA256 = "8105a92cd00cb9ddf3c519ea039490e62661075bfeb28ea1c942b164973050c1"
CODE = ("https://github.com/anatolicvs/intelligentmachinevision", "415a79dbf3ca92dabd0190a4c568ed6a29583638",
        "real2sim2real/robots/g1_loco")
MENAGERIE = ("https://github.com/google-deepmind/mujoco_menagerie", "a1fdbbd299fac0ac63c22b273f7eda270aed728b", "unitree_g1")
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "third_party")
POLICY = os.path.join(DEST, "policy.onnx")
MODEL = os.path.join(DEST, "menagerie", "unitree_g1", "fallcheck_g1.xml")


def checkout(url: str, commit: str, folder: str, name: str) -> str:
    """One folder of one commit. Git checks the content against the commit's hash."""
    out = os.path.join(DEST, name)
    git = lambda *a: subprocess.run(["git", "-C", out, *a], check=True)
    if not os.path.isdir(os.path.join(out, ".git")):
        os.makedirs(out, exist_ok=True)
        git("init", "-q")
        git("remote", "add", "origin", url)
        git("sparse-checkout", "set", folder)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
    git("checkout", "-q", commit)
    return os.path.join(out, *folder.split("/"))


def build_model(code: str, menagerie: str) -> str:
    """Loads their layout.py and model.py (and no other file of theirs) and saves the model they build."""
    os.environ["R2S_MENAGERIE"] = os.path.dirname(menagerie)
    package = types.ModuleType("g1_loco")
    package.__path__ = [code]
    sys.modules["g1_loco"] = package
    for name in ("layout", "model"):
        spec = importlib.util.spec_from_file_location(f"g1_loco.{name}", os.path.join(code, f"{name}.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    M = sys.modules["g1_loco.model"]
    spec = M.build_spec()
    model = spec.compile()
    qpos, ctrl = M.default_qpos_ctrl(model)
    spec.add_key(name="knees_bent", qpos=qpos.tolist(), ctrl=ctrl.tolist())
    spec.compile()
    with open(MODEL, "w", encoding="utf-8") as f:            # beside the meshes it refers to
        f.write(spec.to_xml())
    return MODEL


def fetch() -> tuple[str, str]:
    os.makedirs(DEST, exist_ok=True)
    if not (os.path.exists(POLICY) and hashlib.sha256(open(POLICY, "rb").read()).hexdigest() == POLICY_SHA256):
        data = urllib.request.urlopen(POLICY_URL, timeout=120).read()
        if hashlib.sha256(data).hexdigest() != POLICY_SHA256:
            sys.exit("checksum mismatch for policy.onnx. Not saved.")
        with open(POLICY, "wb") as f:
            f.write(data)
    model = build_model(checkout(*CODE, "code"), checkout(*MENAGERIE, "menagerie"))
    return model, POLICY


if __name__ == "__main__":
    print("ready: %s\n       %s" % fetch())
