"""CPU tests for window scheduling, retrieval and map publication."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from vggt_long_plus_plus.chunks.local import LocalReconstructor, window_batches
from vggt_long_plus_plus.chunks.local_chunk import build_local_chunks
from vggt_long_plus_plus.config import load_config
from vggt_long_plus_plus.data import ImageSequence
from vggt_long_plus_plus.geometry.depth_alignment import DepthLayers
from vggt_long_plus_plus.pipeline.frames import FrameReader
from vggt_long_plus_plus.reconstruction.chunk_adapter import ChunkAdapter, NetworkOutput
from vggt_long_plus_plus.reconstruction.frame_encoding_cache import FrameEncodingCache
from vggt_long_plus_plus.reconstruction.inference import (
    PreparedInference,
    input_order,
    patch_grid,
)
from vggt_long_plus_plus.storage.predictions import PredictionStore


class InputTest(unittest.TestCase):
    def test_size_and_order(self):
        self.assertEqual(patch_grid(1241, 376, 504, 14), (504, 154))
        self.assertEqual(patch_grid(1241, 376, 504, 16), (512, 160))
        for patch_size in (14, 16):
            w, h = patch_grid(300, 3000, -1, patch_size)
            self.assertEqual((w % patch_size, h % patch_size), (0, 0))
            self.assertLessEqual(w * h, 255_000)
        ids = (8, 31, 7, 3, 200)
        for mode in ("random_shuffle", "anchor"):
            order, inverse = input_order(ids, 7, mode, 42)
            self.assertEqual((order, inverse), input_order(ids, 7, mode, 42))
            if mode == "anchor":
                self.assertEqual(order[0], 2)
            p = PreparedInference(ids, 7, inverse, torch.zeros(5, 3, 2, 3))
            depth = (
                torch.tensor([ids[i] for i in order])
                .view(1, 5, 1, 1)
                .expand(-1, -1, 2, 3)
            )
            result = NetworkOutput(
                dict(
                    camera_poses=torch.eye(4).repeat(1, 5, 1, 1),
                    intrinsics=torch.eye(3).repeat(1, 5, 1, 1),
                    local_points=depth[..., None].expand(-1, -1, -1, -1, 3),
                    point_confidence=depth,
                ),
                0.0,
            )
            output = ChunkAdapter._build_output(p, result)
            for f in ids:
                np.testing.assert_array_equal(output.depth[f], np.full((2, 3), f))

    def test_decode_once_across_views_and_evict_by_bytes(self):
        pixels = np.random.default_rng(7).integers(
            0, 256, size=(16, 20, 3), dtype=np.uint8
        )
        with TemporaryDirectory() as folder:
            for i in (0, 1):
                Image.fromarray(pixels + i).save(Path(folder) / f"{i}.png")
            seq = ImageSequence.from_directory(folder)
            with (
                FrameReader(seq, max_bytes=4 * 16 * 20) as reader,
                patch.object(Image, "open", wraps=Image.open) as opened,
            ):
                self.assertEqual(reader.size(0), (20, 16))
                for resample in (Image.Resampling.BILINEAR, Image.Resampling.LANCZOS):
                    actual = reader.batch([0], (11, 9), resample)
                    expected = np.asarray(
                        Image.fromarray(pixels).resize((11, 9), resample)
                    )
                    np.testing.assert_array_equal(actual[0], expected)
                self.assertEqual(opened.call_count, 1)
                reader.size(1)
                reader.size(0)
                self.assertEqual(opened.call_count, 3)


class EncodingTest(unittest.TestCase):
    @staticmethod
    def prepare(ids, anchor, *, size=4, **options):
        order, inverse = input_order(ids, anchor, "random_shuffle", 42)
        images = torch.tensor([ids[i] for i in order], dtype=torch.float32)
        images = images[:, None, None, None].expand(-1, 3, size, size)
        return PreparedInference(ids, anchor, inverse, images, **options)

    def setUp(self):
        self.encoded = []

    def encode(self, prepared):
        def encoder(images):
            self.encoded.append(len(images))
            return images[:, 0, 0, 0] * 2

        tokens = prepared.encode(prepared.images, encoder)
        torch.testing.assert_close(tokens, prepared.images[:, 0, 0, 0] * 2)
        return tokens

    def test_shifted_tail_reuses_the_actual_overlap(self):
        windows = build_local_chunks(38, 20, 3, keep_full_size=True)
        adapter = SimpleNamespace(
            prepare_input=self.prepare, forward_prepared=self.encode
        )
        local = LocalReconstructor(adapter, None, load_config(), Lock(), None)
        list(local._outputs(windows))
        self.assertEqual(self.encoded, [20, 17, 1])
        self.assertFalse(local.encoding_cache._tokens)

    def test_independent_streams_and_uncached_loops(self):
        local, keyframes = FrameEncodingCache(), FrameEncodingCache()
        for cache, start, count, overlap in (
            (local, 0, 20, 3),
            (keyframes, 0, 75, 25),
            (None, 0, 20, 0),
            (local, 17, 20, 3),
            (keyframes, 50, 75, 25),
        ):
            ids = tuple(range(start, start + count))
            retain = ids[-overlap:] if overlap else ()
            self.encode(self.prepare(ids, start, cache=cache, retain_ids=retain))
            if cache is not None:
                self.assertEqual(len(cache._tokens), overlap)
                row = next(iter(cache._tokens.values()))
                self.assertEqual(
                    row.untyped_storage().nbytes(), overlap * row.element_size()
                )
        self.assertEqual(self.encoded, [20, 75, 20, 17, 50])

    def test_cache_keys_include_size_and_tokens_are_detached(self):
        cache = FrameEncodingCache()
        ids = (8, 31, 7)
        for size in (4, 4, 8):
            prepared = self.prepare(ids, 7, size=size, cache=cache, retain_ids=ids)
            prepared.images.requires_grad_()
            tokens = self.encode(prepared)
            self.assertFalse(tokens.requires_grad)
        self.assertEqual(self.encoded, [3, 3])


class SchedulingTest(unittest.TestCase):
    def test_disjoint_pairs_and_shifted_tail(self):
        for count, overlap, adapt, expected in [
            (65, 3, True, [2, 2]),
            (88, 3, True, [2, 2, 1]),
            (39, 2, True, [1, 2]),
            (9, 3, True, [1]),
            (37, 3, False, [1, 1]),
        ]:
            windows = build_local_chunks(count, 20, overlap, keep_full_size=True)
            groups = list(window_batches(windows, 20, adapt))
            self.assertEqual([len(w) for w, _ in groups], expected)
            self.assertEqual([w for group, _ in groups for w in group], windows)
            for group, shared in groups:
                if shared:
                    self.assertEqual(
                        shared,
                        sorted(set(group[0].frame_ids) & set(group[1].frame_ids)),
                    )

    def test_lookahead_keeps_publication_snapshot(self):
        windows = build_local_chunks(88, 20, 3, keep_full_size=True)
        updates = []

        def adapt(a, b, shared, *, image_matches):
            updates.append(shared)
            return a, b

        adapter = SimpleNamespace(
            prepare_input=lambda ids, anchor, **kwargs: ids,
            forward_prepared=lambda ids: ids,
        )
        tuner = SimpleNamespace(
            adapt_pair=adapt,
            prepare_image_matches=lambda *_: (),
            snapshot=lambda: len(updates),
        )
        local = LocalReconstructor(adapter, None, load_config(), Lock(), tuner)
        packets = list(local._outputs(windows))
        self.assertEqual([p[3] for p in packets], [1, 1, 2, 2, 2])
        self.assertEqual([p[1] for p in packets], [w.frame_ids for w in windows])
        self.assertEqual([p[2] for p in packets], [True, True, True, True, False])

        config = load_config()
        config["keyframe_chunk"]["use_adapted_weights"] = False
        config["loop_chunk"]["use_adapted_weights"] = False
        tuner.snapshot = Mock()
        local = LocalReconstructor(adapter, None, config, Lock(), tuner)
        self.assertTrue(all(p[3] is None for p in local._outputs(windows)))
        tuner.snapshot.assert_not_called()

    def test_preparation_error_reaches_caller(self):
        adapter = Mock()
        adapter.prepare_input.side_effect = ValueError("invalid input")
        local = LocalReconstructor(adapter, None, load_config(), Lock(), None)
        with self.assertRaisesRegex(ValueError, "invalid input"):
            list(local._outputs(build_local_chunks(37)))
        adapter.forward_prepared.assert_not_called()


class MapTest(unittest.TestCase):
    def test_live_and_archived_samples_and_revised_depth(self):
        with TemporaryDirectory() as root:
            store = PredictionStore(root)
            indices = [17]
            z = {17: np.ones((3, 4), dtype=np.float32)}
            output = SimpleNamespace(
                frame_ids=indices,
                anchor_frame_id=17,
                local_poses={17: np.eye(4)},
                intrinsics={17: np.eye(3)},
                depth=z,
                depth_confidence=z,
                image_size=(3, 4),
            )
            layers = {17: DepthLayers(np.ones((3, 4), dtype=np.int32), np.zeros(2))}
            store.save(0, output, layers)

            def sample(chunk, corrected=False):
                return store.sample_point_map(
                    chunk,
                    indices,
                    confidence_threshold_ratio=0.1,
                    sample_ratio=1.0,
                    apply_depth_alignment=corrected,
                )[17]

            with patch.object(
                store, "load_field", side_effect=AssertionError("unexpected reread")
            ):
                live = sample(0)
            store.save_depth_log_scales(0, {17: np.log([1.0, 2.0])})
            np.testing.assert_allclose(sample(0, True).points, live.points * 2)
            store.save(1, output)
            archived = sample(0)
            for field in ("points", "flat_indices", "layer_ids", "center"):
                np.testing.assert_array_equal(
                    getattr(archived, field), getattr(live, field)
                )
            np.testing.assert_array_equal(sample(1).layer_ids, np.zeros(12))
            np.testing.assert_allclose(sample(0, True).points, live.points * 2)


class PublicationTest(unittest.TestCase):
    """Check that graph updates follow window order during concurrent retrieval."""

    def pipeline(self):
        from vggt_long_plus_plus.pipeline.streaming import StreamingPipeline

        config = load_config()
        config["online_adaptation"]["enabled"] = False
        windows = build_local_chunks(65, keep_full_size=True)
        backend = Mock()
        backend.map_alignment.snapshot.side_effect = [w.chunk_id for w in windows]
        loop = backend.loop_backend
        loop.retrieve.side_effect = lambda ids, lock: tuple(ids)
        pipeline = StreamingPipeline(config, backend, windows, {}, {}, Mock())
        pipeline.owner_frames = {w.chunk_id: [] for w in windows}
        return pipeline, loop

    @staticmethod
    def publish(windows, consume):
        for w in windows:
            consume(w, None, SimpleNamespace(scale=1.0), None, None, None, None)

    def test_each_frame_enters_index_once(self):
        pipeline, loop = self.pipeline()
        loop.observe.return_value = ()
        with patch.object(LocalReconstructor, "run", side_effect=self.publish):
            pipeline.run(Mock())
        ids = [f for call in loop.retrieve.call_args_list for f in call.args[0]]
        self.assertEqual(ids, list(range(65)))
        seen = []
        for call in loop.observe.call_args_list:
            window, candidates, snapshot = call.args
            self.assertEqual(window.chunk_id, snapshot)
            seen.extend(candidates)
            self.assertEqual(seen, list(range(window.end_exclusive)))
        self.assertEqual(seen, ids)
        loop.close_detector.assert_called_once()

    def test_worker_errors_reach_publisher(self):
        for stage in ("retrieve", "infer", "commit"):
            pipeline, loop = self.pipeline()
            loop.observe.return_value = [(object(), object())]
            if stage == "commit":
                from vggt_long_plus_plus.alignment.loop import LoopResult

                loop.infer.return_value = LoopResult(object(), object())
            getattr(loop, stage).side_effect = ValueError(stage)
            with patch.object(LocalReconstructor, "run", side_effect=self.publish):
                with self.assertRaisesRegex(ValueError, stage):
                    pipeline.run(Mock())
            loop.close_detector.assert_called_once()
