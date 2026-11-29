"""Load ECG2Age.keras, print inputs, outputs, layer summary, and any config clues about the input tensormap."""
import os, sys, json, zipfile
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(HERE, "models", "ECG2Age.keras")

with zipfile.ZipFile(PATH) as z:
    print("zip members:", [(i.filename, i.file_size) for i in z.infolist()])
    meta = json.loads(z.read("metadata.json")) if "metadata.json" in z.namelist() else None
    print("metadata.json:", meta)
    cfg = json.loads(z.read("config.json"))
json.dump(cfg, open(os.path.join(HERE, "ref", "ECG2Age_config.json"), "w"), indent=1)

import tensorflow as tf, keras
tf.config.threading.set_intra_op_parallelism_threads(4); tf.config.threading.set_inter_op_parallelism_threads(2)
m = keras.models.load_model(PATH, compile=False)
print("class:", type(m).__name__, "name:", m.name)
print("inputs:", [(t.name, tuple(t.shape)) for t in m.inputs])
print("outputs:", [(t.name, tuple(t.shape)) for t in m.outputs])
print("output_names:", getattr(m, "output_names", None))
print("n layers:", len(m.layers), "params:", m.count_params())
for l in m.layers:
    extra = ""
    if hasattr(l, "layers"):
        extra = f" (nested, {len(l.layers)} layers, in {[tuple(t.shape) for t in l.inputs]}, out {[tuple(t.shape) for t in l.outputs]})"
    print(f"  {l.name:50s} {type(l).__name__}{extra}")
