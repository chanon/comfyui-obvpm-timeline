"""The upscale's MKV master, and the workflow a built cut carries.

- H3 Joint VAE Decode and Save's mkv output_format: the MKV decodes to
  exactly the frames the MP4 encoder was given (rounded to 8 bits the
  same way), FFV1 + FLAC or raw BGR + PCM, through ffmpeg and in process;
  its sound is the delivered sound; it carries the workflow tags. A
  failure never reaches the MP4's encode loop: close() reports it and
  leaves no partial file. mp4 opens no sink at all.
- _mux_pieces stamps container tags only when given them, and a built
  cut (preview, Result Preview, export) carries the workflow of its
  newest take that has one.

Run from the pack folder:
  python -m unittest discover -s tests -v
(with the Python that runs ComfyUI -- on the Windows portable build,
python_embeded/python.exe -s)
"""
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.path.abspath(os.path.join(ROOT, "..", ".."))
if COMFY not in sys.path:
    sys.path.insert(0, COMFY)
pack = sys.modules.get("obvpm_tl_test")
if pack is None:
    pack = types.ModuleType("obvpm_tl_test")
    pack.__path__ = [ROOT]
    sys.modules[pack.__name__] = pack
import av  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import folder_paths  # noqa: E402
from obvpm_tl_test import nodes_assemble as na  # noqa: E402
from obvpm_tl_test import nodes_render as nr  # noqa: E402
from obvpm_tl_test import nodes_save as ns  # noqa: E402
from obvpm_tl_test import preview_route as pr  # noqa: E402

W, H, RATE = 96, 64, 44100
META = {"workflow": json.dumps({"nodes": [1, 2], "note": "a;b=c#d\nx"}),
        "prompt": json.dumps({"1": {"class_type": "X"}})}


def _frames(rng, n):
    # off the 8-bit grid on purpose, so the rounding is what is tested
    return torch.from_numpy(rng.random((n, H, W, 3), dtype=np.float32))


def _rgb24(block):
    return (block * 255).round().clamp(0, 255).byte().cpu().numpy()


def _decode_rgb(path):
    with av.open(path) as c:
        return np.stack([f.to_ndarray(format="rgb24")
                         for f in c.decode(video=0)])


def _decode_audio(path):
    """[channels, samples] float64 in -1..1, planar or packed."""
    with av.open(path) as c:
        frames = list(c.decode(audio=0))
    ch = len(frames[0].layout.channels)
    parts = [f.to_ndarray() for f in frames]
    if not frames[0].format.is_planar:
        parts = [p.reshape(-1, ch).T for p in parts]
    a = np.concatenate(parts, axis=-1).astype(np.float64)
    return a / 2.0 ** 31 if frames[0].format.name.startswith("s32") else a


def _tags(path):
    with av.open(path) as c:
        # Matroska keeps tag names upper-case; MP4 as written
        return {k.lower(): v for k, v in (c.metadata or {}).items()}


class _Out(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="obvpm_tl_mkv_")
        self._old_out = folder_paths.get_output_directory()
        folder_paths.set_output_directory(self.root)
        self._ffmpeg = list(ns._FFMPEG)
        self.rng = np.random.default_rng(7)

    def tearDown(self):
        ns._FFMPEG[:] = self._ffmpeg
        folder_paths.set_output_directory(self._old_out)
        shutil.rmtree(self.root, ignore_errors=True)


class MkvMaster(_Out):
    def _write(self, raw, in_process, blocks=(20, 20, 10)):
        if in_process:
            ns._FFMPEG[:] = [None]
        elif not ns._ffmpeg_exe():
            self.skipTest("no ffmpeg binary")
        total = sum(blocks)
        n = int(np.ceil(RATE / 24.0 * total))
        wave = self.rng.uniform(-.5, .5, (1, 2, n + 500)).astype(np.float32)
        sound = {"waveform": torch.from_numpy(wave), "sample_rate": RATE}
        path = os.path.join(self.root, "m.mkv")
        sink = nr.MkvSink(path, W, H, total, sound, metadata=META, raw=raw)
        sent = []
        for k in blocks:
            b = _frames(self.rng, k)
            sent.append(_rgb24(b))
            sink.write(b)
        sink.close()
        self.assertTrue(np.array_equal(_decode_rgb(path),
                                       np.concatenate(sent)))
        with av.open(path) as c:
            self.assertEqual(c.streams.video[0].codec_context.name,
                             "rawvideo" if raw else "ffv1")
            self.assertEqual(c.streams.audio[0].codec_context.name,
                             "pcm_s24le" if raw else "flac")
        got = _decode_audio(path)
        self.assertEqual(got.shape, (2, n))
        self.assertLess(np.abs(got - wave[0, :, :n]).max(), 1e-6)
        tags = _tags(path)
        self.assertEqual(tags.get("workflow"), META["workflow"])
        self.assertEqual(tags.get("prompt"), META["prompt"])
        # ComfyUI's frontend reads only a file's first 2 MB for tags
        with open(path, "rb") as f:
            head = f.read(2 * 1024 * 1024)
        self.assertIn(b"WORKFLOW", head)

    def test_lossless_ffmpeg(self):
        self._write(raw=False, in_process=False)

    def test_lossless_in_process(self):
        self._write(raw=False, in_process=True)

    def test_raw_ffmpeg(self):
        self._write(raw=True, in_process=False)

    def test_raw_in_process(self):
        self._write(raw=True, in_process=True)

    def test_failure_stays_out_of_write_and_leaves_no_file(self):
        if not ns._ffmpeg_exe():
            self.skipTest("no ffmpeg binary")
        path = os.path.join(self.root, "f.mkv")
        sink = nr.MkvSink(path, W, H, 30, None)
        sink.write(_frames(self.rng, 5))
        sink._proc.kill()
        sink._proc.wait()
        sink.write(_frames(self.rng, 25))          # must not raise
        self.assertIsNotNone(sink.failed)
        with self.assertRaises(RuntimeError):
            sink.close()
        self.assertFalse(os.path.exists(path))

    def test_short_cut_refused_and_abort(self):
        path = os.path.join(self.root, "s.mkv")
        sink = nr.MkvSink(path, W, H, 30, None)
        sink.write(_frames(self.rng, 10))
        with self.assertRaisesRegex(RuntimeError, "10 frames .* 30"):
            sink.close()
        self.assertFalse(os.path.exists(path))
        sink = nr.MkvSink(path, W, H, 30, None)
        sink.write(_frames(self.rng, 10))
        sink.abort()
        self.assertFalse(os.path.exists(path))

    def test_sink_choice(self):
        r = nr.H3JointRender()
        ctx = {"cut_path": os.path.join(self.root, "up_00001.mp4"),
               "width": W, "height": H, "frames": 4, "sound": None,
               "metadata": {}, "output_format": nr.FORMAT_MP4}
        self.assertIsNone(r._open_sink(ctx))
        for fmt, raw in ((nr.FORMAT_MKV_LOSSLESS, False),
                         (nr.FORMAT_MKV_RAW, True)):
            sink = r._open_sink(dict(ctx, output_format=fmt))
            try:
                self.assertIsInstance(sink, nr.MkvSink)
                self.assertEqual(sink.raw, raw)
                self.assertEqual(os.path.basename(sink.path), "up_00001.mkv")
            finally:
                sink.abort()
        # optional and last: workflows saved before load unchanged
        types_ = nr.H3JointRender.INPUT_TYPES()
        self.assertNotIn("output_format", types_["required"])
        self.assertIn("output_format", types_["optional"])


class CutWorkflow(_Out):
    def _take(self, name, n, wf, when):
        path = os.path.join(self.root, "proj", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        meta = ({"workflow": json.dumps({"take": wf}),
                 "prompt": json.dumps({"p": wf})} if wf else None)
        ns.H3SaveVideoWithMCtx._encode_mp4(path, _frames(self.rng, n), None,
                                           19, metadata=meta)
        os.utime(path, (when, when))
        return path

    def setUp(self):
        super().setUp()
        now = time.time()
        self.a = self._take("clip_00001.mp4", 30, "first", now - 300)
        self.b = self._take("clip_00002.mp4", 30, "second", now - 100)
        self.c = self._take("clip_00003.mp4", 30, None, now)

    def test_newest_take_with_a_workflow(self):
        got = pr._workflow_tags_of([{"path": self.a}, {"gap": 12},
                                    {"path": self.b}, {"path": self.c}])
        self.assertEqual(json.loads(got["workflow"]), {"take": "second"})
        self.assertIsNone(pr._workflow_tags_of([{"path": self.c}]))

    def test_mux_pieces_tags_only_when_given(self):
        pieces = [{"path": self.a, "from": 0, "to": 30},
                  {"path": self.b, "from": 0, "to": 30}]
        plain = os.path.join(self.root, "plain.mp4")
        na._mux_pieces(pieces, plain, None)
        self.assertNotIn("workflow", _tags(plain))
        tagged = os.path.join(self.root, "tagged.mp4")
        na._mux_pieces(pieces, tagged, None, metadata={
            "workflow": json.dumps({"w": 1}), "prompt": json.dumps({"p": 1})})
        got = ns.read_video_workflow(tagged)
        self.assertEqual(got["workflow"], {"w": 1})
        self.assertEqual(got["prompt"], {"p": 1})
        self.assertEqual(len(_decode_rgb(tagged)), 60)

    def test_built_cut_and_export_carry_it(self):
        seq = "proj/clip_00001.mp4\nproj/clip_00002.mp4"
        opts = {"level_lock": False, "crossfade": False,
                "audio_declick": False}
        name, sub, _, total, _, _ = pr._build_preview(
            seq, 19, base_folder="proj", preview_filename="obvpm_h3_result",
            **opts)
        built = os.path.join(self.root, sub, name)
        self.assertEqual(ns.read_video_workflow(built)["workflow"],
                         {"take": "second"})
        self.assertEqual(len(_decode_rgb(built)), total)
        rel, _ = pr.export_cut(seq, 19, "proj", "obvpm_h3_result", "export",
                               **opts)
        self.assertEqual(ns.read_video_workflow(
            os.path.join(self.root, rel))["workflow"], {"take": "second"})


if __name__ == "__main__":
    unittest.main()
