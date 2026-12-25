"""Run with python -m unittest discover -s tools/rig_to_nam."""

from argparse import Namespace
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
import torch

from a2 import HISTORY, RATE, Net, render, validate
from distill import chain, error_ratio, evaluate, excitation, export, models, publish, run, teacher, train


FIXTURES = Path(os.environ.get("T3K_FIXTURES", "../tone3000-plugin/test/files"))
AMP = FIXTURES / "a2-amp-test.nam"
CAB = FIXTURES / "cab-ir-test.wav"


def load():
    return models(json.loads(AMP.read_bytes()))


class TestRigToNam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not AMP.exists():
            raise unittest.SkipTest("Set T3K_FIXTURES to the plugin test/files directory. See README.md.")
        torch.set_num_threads(2)

    def test_frozen_scale_survives_float_rounding(self):
        doc = load()[0]
        doc["weights"][-1] = -1e-12
        model = json.loads(export(doc, Net(doc).weights(), "Boundary"))
        self.assertEqual(validate(model), 3)
        self.assertEqual(model["config"]["head_scale"], -1e-12)
        self.assertEqual(model["weights"][-1], -1e-12)

    def test_roundtrip_and_context(self):
        for doc, count in zip(load(), (1871, 12146), strict=True):
            net = Net(doc)
            self.assertEqual(len(net.weights()), count)
            np.testing.assert_array_equal(net.weights(), np.array(doc["weights"], "f"))
            x = torch.linspace(-.2, .2, RATE + 37)
            # Compare the final float32 block with exactly its input window.
            # Different convolution shapes can use different accumulation orders.
            with torch.no_grad():
                actual = render(net, x)
                tail = net(x[-HISTORY - 37:].reshape(1, 1, -1)).flatten()
                torch.testing.assert_close(actual[-37:], tail, atol=0, rtol=0)

                # Check the whole splice against one continuous convolution.
                net = net.double()
                padded = torch.nn.functional.pad(x.double(), (HISTORY, 0))
                whole = net(padded.reshape(1, 1, -1)).flatten()
                torch.testing.assert_close(render(net, x.double()), whole, atol=1e-10, rtol=1e-10)
        self.assertEqual(HISTORY, 6346)

    def test_unsupported_variants(self):
        for version in (None, "0.6.0", "0.7.1", "1.0.0"):
            for where in (None, 0, 1):
                doc = json.loads(AMP.read_bytes())
                item = doc if where is None else doc["config"]["submodels"][where]["model"]
                if version:
                    item["version"] = version
                else:
                    item.pop("version")
                with self.assertRaises(ValueError):
                    models(doc)
        for key, value in (("condition_dsp", {}), ("head", {}), ("in_channels", 2)):
            doc = load()[0]
            doc["config"][key] = value
            with self.assertRaises(ValueError):
                validate(doc)
        for key, value in (("gated", True), ("conv_pre_film", {"active": True}),
                           ("dilations", [1] * 23), ("groups_input_mixin", 3)):
            doc = load()[0]
            doc["config"]["layers"][0][key] = value
            with self.assertRaises(ValueError):
                validate(doc)
        doc = load()[0]
        doc["weights"][0] = float("nan")
        with self.assertRaises(ValueError):
            validate(doc)

    def test_mono_static_only(self):
        for stages in ([AMP, Path(__file__)], [AMP, CAB, AMP], [CAB],
                       [AMP, FIXTURES / "reverb-ir-mono-test.wav"]):
            with self.assertRaises(ValueError):
                chain(stages)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cab.wav"
            for audio in (np.zeros(12), np.ones((100, 2)), np.ones(6400)):
                wavfile.write(path, RATE, audio)
                with self.assertRaises(ValueError):
                    chain([AMP, path])

    def test_mix_keeps_raw_ir_and_order(self):
        def stage(kind, path):
            return dict(type=kind, name=path.name, data=base64.b64encode(path.read_bytes()).decode())

        items = [stage("nam", AMP), stage("nam", FIXTURES / "a2-am-test-2.nam"), stage("ir", CAB)]
        mix = dict(format="t3k-mix", version=1, name="Test", sampleRate=RATE,
                   outputGainDb=-14.0, stages=items)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mix.json"
            path.write_text(json.dumps(mix))
            seed, stages = chain([path])
            self.assertEqual(seed, load()[0])
            self.assertEqual(stages[0], load()[1])
            self.assertEqual(stages[1], models(json.loads((FIXTURES / "a2-am-test-2.nam").read_bytes()))[1])
            self.assertGreater(np.linalg.norm(stages[-1]), 2)
            self.assertAlmostEqual(np.linalg.norm(chain([AMP, CAB])[1][-1]), 1, places=5)
            for key, value in (("bypass", True), ("gain", .3), ("tier", "Lite"), ("tiers", [1])):
                items[1][key] = value
                path.write_text(json.dumps(mix))
                with self.assertRaisesRegex(ValueError, "Unsupported mix fields"):
                    chain([path])
                del items[1][key]
            path.write_text(json.dumps(dict(mix, gainDb=3)))
            with self.assertRaisesRegex(ValueError, "Unsupported mix fields"):
                chain([path])
            items[1]["type"] = "delay"
            path.write_text(json.dumps(mix))
            with self.assertRaises(ValueError):
                chain([path])

    def test_write_failure_or_concurrent_export_does_not_replace_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "sound.nam"
            with patch("distill.os.fsync", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    publish(target, "new")
            self.assertEqual(list(root.iterdir()), [])
            # A different writer finishes after the initial output-path check.
            with patch("distill.os.fsync", side_effect=lambda _: target.write_bytes(b"other")):
                with self.assertRaises(FileExistsError):
                    publish(target, "new")
            self.assertEqual(target.read_bytes(), b"other")
            self.assertEqual(list(root.iterdir()), [target])

    def test_holdout_is_never_seen_by_training(self):
        doc = load()[0]
        x = torch.from_numpy(excitation(7, 2))
        y = render(Net(doc), x) * .5
        weights, scores = train(Net(doc), x, y, 2, 1)
        self.assertLess(scores["validation_head"], .00001)
        encoded = export(doc, weights, "New")
        self.assertNotIn("loudness", json.loads(encoded)["metadata"])
        self.assertTrue(evaluate(encoded, x, y, .01)[1]["passed"])
        y[len(x) * 8 // 10:] *= -1
        self.assertEqual(train(Net(doc), x, y, 2, 1), (weights, scores))
        self.assertFalse(evaluate(encoded, x, y, .01)[1]["passed"])
        with self.assertRaises(ValueError):
            error_ratio(x, x * 0)

    def test_interstage_gain_precedes_second_nonlinearity_and_leaves_cab_alone(self):
        first, second = load()
        x = torch.linspace(-.2, .2, 3007)
        ir = np.array([.5], dtype="f")
        expected = render(Net(second), render(Net(first), x) * .1) * .5
        torch.testing.assert_close(teacher([first, second, ir], x, -20.), expected)

    def test_missing_proof_parent_is_rejected_before_loading_the_rig(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Namespace(output=root / "export.nam", proof=root / "missing" / "proof",
                             stages=[AMP], steps=0, seed=5, max_esr=.01, di=None, teacher=None)
            with patch("distill.chain", side_effect=AssertionError("started loading the rig")):
                with self.assertRaisesRegex(ValueError, "proof directory"):
                    run(args)
            self.assertEqual(list(root.iterdir()), [])

    def test_printed_pair_fails_closed_and_exports_one_wave_net(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = Namespace(output=root / "export.nam", di=root / "di.wav", teacher=root / "print.wav",
                             stages=[AMP], steps=0, seed=5, proof=root / "test", max_esr=.01,
                             device="cpu", cuda_graph=False, between_db=0.)
            x = excitation(12, 4)
            y = render(Net(load()[0]), torch.from_numpy(x)).numpy() * .25
            wavfile.write(args.di, RATE, x)
            wavfile.write(args.teacher, RATE, np.zeros_like(y))
            with self.assertRaisesRegex(ValueError, "must vary"):
                run(args)
            wavfile.write(args.teacher, RATE, y[:-1])
            with self.assertRaisesRegex(ValueError, "same number"):
                run(args)
            bad = y.copy()
            bad[-RATE // 2:] *= -1
            wavfile.write(args.teacher, RATE, bad)
            self.assertEqual(run(args), 2)
            self.assertFalse(args.output.exists())
            self.assertFalse(json.loads((args.proof / "report.json").read_bytes())["passed"])
            self.assertTrue((args.proof / "listen.html").exists())
            args.proof = root / "good"
            wavfile.write(args.teacher, RATE, y)
            self.assertEqual(run(args), 0)
            model = json.loads(args.output.read_bytes())
            self.assertEqual(validate(model), 3)
            self.assertEqual(len(model["weights"]), 1871)
            with self.assertRaisesRegex(ValueError, "new .nam"):
                run(args)


if __name__ == "__main__":
    unittest.main()
