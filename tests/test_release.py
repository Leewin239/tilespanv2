"""CPU-only checks for the published configurations."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tilescale_threeops.adapter import Geometry
from tilescale_threeops.execution import POLICIES
from tilescale_threeops.lifecycle import Lifecycle
from tilescale_threeops.select_policy import lookup


def config(name):
    return json.loads((ROOT / "configs" / (name + ".json")).read_text())


class ReleaseTest(unittest.TestCase):
    def test_anchor(self):
        a = config("anchor")
        self.assertEqual(Lifecycle.parse(a), Lifecycle())
        self.assertTrue(a["forward_graph"])
        self.assertEqual(set(a["retained_values"]), {"gathered_input", "gate_up", "activation"})

    def test_profiles(self):
        profiles = config("profiles")
        self.assertEqual(len(profiles), 5)
        for model in ("q06", "qwen17", "q4", "qwen", "llama3"):
            c = config(model)
            h, heads = c["hidden_size"], c["num_attention_heads"]
            dim = c.get("head_dim", h // heads)
            key = dict(tokens=4096, tp=2, hidden=h, ffn=c["intermediate_size"],
                       layers=c["num_hidden_layers"], heads=heads,
                       groups=c["num_key_value_heads"], dim=dim,
                       qk=c.get("qk_layernorm", c["model_type"] == "qwen3"),
                       eps=c["rms_norm_eps"])
            g = Geometry(4096, h, key["ffn"], key["layers"], 2, dim * heads)
            self.assertEqual(g.weights()[2], (h, dim * heads // 2))
            with self.subTest(model=model):
                path = lookup(profiles, key)
                self.assertTrue(POLICIES[path].joined)
                self.assertEqual(path, "join" if model in ("q06", "qwen17") else "joinproj")
                profile, = [p for p in profiles if p["geometry"] == key]
                self.assertEqual(profile["ag_grid"], 116 if model == "q06" else 132)
