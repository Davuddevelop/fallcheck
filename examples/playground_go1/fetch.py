# Downloads a third-party MuJoCo Playground Go1 policy and its scene into examples/playground_go1/third_party/ (git-ignored).
# The files are NOT part of this repository. Source: https://huggingface.co/happynood/quant-control-bench-policies (MIT licence,
# by "happynood"). They are fetched at one fixed revision and each file's SHA-256 is checked, so you get exactly what was tested.
#   python examples/playground_go1/fetch.py
import hashlib
import os
import sys
import urllib.request

REVISION = "1689b42511db4fb94590d354922e43d22c50cfcd"
BASE = f"https://huggingface.co/happynood/quant-control-bench-policies/resolve/{REVISION}/"
SHA256 = {
    "onnx/policy_fp32.onnx": "aa130f16ab72c314b5f93222696f0a77c896cef28a5f9efdd783bad515ed8922",
    "scene/go1_mjx_feetonly.xml": "c2acf67ca26bc72e58252560623f2efac255913c263713097dd480f43a834425",
    "scene/scene_mjx_feetonly_flat_terrain.xml": "f89261e90ff2e92b5fcaaecd94fa6d3850c9574c2fc698cd01bfc05140056ed0",
    "scene/sensor_feet.xml": "75c4e09936f4bbc529f4c538485e493283359df7d1bf6678390a830bef9b5e13",
    "scene/calf.stl": "ad3685e132454fd64e4ca3e5089f0d812fb53958e95c14913a22e3193e9e9ed8",
    "scene/hip.stl": "b6599b9dd2751ebd87449203223f5683a6c235268b76fcc443e00e0d974a06c0",
    "scene/thigh.stl": "bbf7c0a441323088c59276dbec8a32e708a1c61f42d30a6f6775176366ea23f8",
    "scene/thigh_mirror.stl": "1a90b89de47a57cb12a2d703f6b008a6ace8a1890a381c27723296fd0d00b9d8",
    "scene/trunk.stl": "051a57995dc6f892fc9bc53cd94e9a894f3dc209fd646e94d55d764150013970",
}
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "third_party")


def fetch() -> str:
    for rel, want in SHA256.items():
        path = os.path.join(DEST, *rel.split("/"))
        if os.path.exists(path) and hashlib.sha256(open(path, "rb").read()).hexdigest() == want:
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading {rel}")
        data = urllib.request.urlopen(BASE + rel, timeout=120).read()
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            sys.exit(f"checksum mismatch for {rel}: expected {want}, got {got}. Not saved.")
        with open(path, "wb") as f:
            f.write(data)
    return DEST


if __name__ == "__main__":
    print("ready:", fetch())
