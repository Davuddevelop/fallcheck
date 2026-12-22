# Fetches what the Unitree Go2 example needs into examples/go2/third_party/ (git-ignored): nothing here is part of fallcheck.
#   * two walking policies by diasAiMaster on Hugging Face (BSD-3-Clause), at fixed revisions, checked by SHA-256
#   * the Unitree Go2 from MuJoCo Menagerie (BSD-3-Clause), at one fixed commit
# It then writes two copies of the robot model, one with each policy's motor settings, taken from that policy's own
# params/deploy.yaml and params/env.yaml. No code from either source is run.
#   python examples/go2/setup.py
import hashlib
import os
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET

HF = "https://huggingface.co/diasAiMaster/"
VERSIONS = {   # name: (where the files are, {file: sha256}, stiffness hip/thigh/calf, damping hip/thigh/calf)
    "old": (HF + "unitree-go2-velocity-flat/resolve/9a723b7ab0784cd86abb942836aa1f208ddde891/",
            {"policy.onnx": "fbb8b61b12f2cd44dfc889f33566a8be2438124efee88b60c700b9605a94187a",
             "policy.onnx.data": "40474dd235917877d657085f3f0a2d485d10e947e3599cad5328337e32222a74"}, (20, 20, 40), (1, 1, 2)),
    "new": (HF + "unitree-go2-walk-flat-isaaclab/resolve/895192cb93a987f79a950fb40aa1b53f4c9c4728/exported/",
            {"policy.onnx": "fe5483f5ef25852a2198e39cae1183dbf460909776617a33e4b3b2addbd8df63",
             "policy.onnx.data": "4c1c6550d4b34a920d4016c8c8d2872eb6bf3dbfa00f6a96f73002d15bd6c8be"}, (25, 25, 25), (0.5, 0.5, 0.5)),
}
TORQUE_LIMIT = 23.5   # N*m, the effort limit the old policy was trained with; used for both so only the policy differs
MENAGERIE = ("https://github.com/google-deepmind/mujoco_menagerie", "a1fdbbd299fac0ac63c22b273f7eda270aed728b", "unitree_go2")
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "third_party")


def policy_path(version: str) -> str:
    return os.path.join(DEST, version, "policy.onnx")


def model_path(version: str) -> str:
    return os.path.join(DEST, "menagerie", "unitree_go2", f"fallcheck_{version}.xml")


def download(version: str) -> None:
    base, files, _, _ = VERSIONS[version]
    for name, want in files.items():
        path = os.path.join(DEST, version, name)
        if os.path.exists(path) and hashlib.sha256(open(path, "rb").read()).hexdigest() == want:
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading {version}/{name}")
        data = urllib.request.urlopen(base + name, timeout=120).read()
        if hashlib.sha256(data).hexdigest() != want:
            sys.exit(f"checksum mismatch for {version}/{name}. Not saved.")
        with open(path, "wb") as f:
            f.write(data)


def checkout() -> str:
    url, commit, folder = MENAGERIE
    out = os.path.join(DEST, "menagerie")
    git = lambda *a: subprocess.run(["git", "-C", out, *a], check=True)
    if not os.path.isdir(os.path.join(out, ".git")):
        os.makedirs(out, exist_ok=True)
        git("init", "-q")
        git("remote", "add", "origin", url)
        git("sparse-checkout", "set", folder)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
    git("checkout", "-q", commit)
    return os.path.join(out, folder)


def write_model(folder: str, version: str) -> None:
    """Menagerie's go2.xml with position motors at this policy's gains, the training physics step, and a floor."""
    _, _, kp, kd = VERSIONS[version]
    tree = ET.parse(os.path.join(folder, "go2.xml"))
    root = tree.getroot()
    option = root.find("option")
    option.attrib.update(timestep="0.005", cone="pyramidal", impratio="1")
    for joint in root.iter("joint"):
        if "damping" in joint.attrib:                      # the class default: the motor's damping is in kv instead
            joint.attrib.update(damping="0", frictionloss="0")
    for default in root.iter("default"):
        for motor in default.findall("motor"):
            default.remove(motor)
    actuator = root.find("actuator")
    joints = [m.get("joint") for m in actuator]
    actuator.clear()
    for name in joints:
        i = 2 if "calf" in name else 1 if "thigh" in name else 0
        ET.SubElement(actuator, "position", name=name[:-len("_joint")], joint=name, kp=str(kp[i]), kv=str(kd[i]),
                      forcerange=f"-{TORQUE_LIMIT} {TORQUE_LIMIT}")
    for key in root.iter("key"):
        key.attrib.pop("ctrl", None)                       # they were torques for the old motors
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05", rgba="0.8 0.8 0.8 1")
    ET.SubElement(world, "light", pos="0 0 1.5", dir="0 0 -1", directional="true")
    tree.write(model_path(version))


def fetch() -> None:
    folder = checkout()
    for version in VERSIONS:
        download(version)
        write_model(folder, version)


if __name__ == "__main__":
    fetch()
    print("ready: examples/go2/third_party/")
