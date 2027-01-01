"""Synthetic inputs, expected outputs and calls from the AX #1321 comparison."""

import sys
from pathlib import Path

import numpy as np

source = Path("albumentations/core/bbox_utils.py")
precision = Path("albumentations/core/_bbox_precision.py")
ordinary = ["zero", "one", "dense"]
bound = "pixel-boundary signed-boundary rounded-pass native-pass coco-size pixel-center normalized-center clipped-coco prior-coco crop-coco".split()
diagnostic = "issue fractional-origin rounded-deficit native-deficit overhang".split()

u = 2**-27
v = 2**-29
c = 0.25
d = c - 2**-12


def original_fixture(group, mode):
    shape = (640, 640)
    fmt = "pascal_voc"
    norm = None
    limits = 64, 64, 4096
    first = [0, 0, 64, 64]
    second = [384, 384, 448, 448]
    small = [384, 384, 447, 447]
    big = [384, 384, 449, 449]
    clip = group not in ["signed-boundary", "overhang", "prior-coco", "crop-coco"]
    inp = group in bound[-3:]
    new = None
    if group in ordinary + ["image"]:
        rows = {
            "zero": [],
            "image": [],
            "one": [first],
            "dense": [first, small, big, [384, 384, 447.999, 447.999]] * 256,
        }[group]
        ids = list(range(1, len(rows) + 1, 2 if mode != "default" else 1))
    elif group in bound[:2]:
        z = 448 - 2**-15
        rows = [first, small, big, [384, 384, z, z] if clip else [-z, -z, -384, -384]]
        ids = [1, 3]
    elif group == "rounded-pass":
        rows = [[2, 2, 66, 66]]
        ids = [1]
    elif group == "native-pass":
        fmt = "albumentations"
        rows = [[0.6, 0.6, 0.7, 0.7]]
        ids = [1]
    elif group == "coco-size":
        fmt = "coco"
        shape = (64, 64)
        w, h = 1 + 6 * u, 1 - 5 * u
        limits = w, h, 1
        k = 1 - 2**-12
        rows = [[0, 0, w, h], [4 * u, 2 * u, w, h], [4 * u, 2 * u, k, k]]
        norm = [[0, 0, 1, 1 - 8 * u], [4 * u, 2 * u, 1, 1 - 8 * u], [4 * u, 2 * u, k, k]]
        ids = [1, 2]
    elif group in bound[5:7]:
        yolo = group == "normalized-center"
        fmt = "yolo" if yolo else "cxcywh"
        shape = 64, 80 if yolo else 64
        off = 32 * u if yolo else 0
        t = c + 9 * u
        s = c - 2**-12
        limits = t * shape[1] / 64, t, t * t * shape[1] / 64
        rows = np.array([[0.75 + off, 0.75, l, l] for l in [t, s]]) / (64 if yolo else 1)
        norm = [
            [0.625 + off, 0.625, 0.875 + off, 0.875],
            [0.75 + off - s / 2, 0.75 - s / 2, 0.75 + off + s / 2, 0.75 + s / 2],
        ]
        ids = [1]
    elif group in bound[7:9]:
        fmt = "coco"
        shape = (64, 64)
        t = c + 11 * v
        limits = t, t, t * t
        rows = [[-12 * v, -12 * v, l, l] for l in (c + 23 * v, d + 12 * v)]
        norm = [[0, 0, l, l] for l in (c, d)]
        ids = [1]
    elif group == "crop-coco":
        fmt = "coco"
        shape = (64, 64)
        s = c + 15 * v
        limits = s, 1.5, s * 1.5
        rows = [
            [-8 * v, 0.25, c + 23 * v, 1.5],
            [-8 * v, 2.25, c + 23 * v, 1.5],
            [-8 * v, 0.25, d + 8 * v, 1.5],
        ]
        norm = [[0, -0.75, c, 0.75], [0, 1.25, c, 2.75], [0, -0.75, d, 0.75]]
        ids = [1, 2, 3] if mode == "height" else [1, 2]
    elif group == "issue":
        rows = [first, second, small, big]
        ids = [1, 4]
        new = [1, 2, 4]
    elif group == "fractional-origin":
        s = 64 + 5 * 2**-17
        rows = [
            [s, s, s + (64 if mode == "height" else l), s + (l if mode == "height" else 64)]
            for l in (63.999, 64, 64.001)
        ]
        ids = [3]
        new = [2, 3]
    elif group in diagnostic[2:4]:
        shape = (64, 64)
        native = group == "native-deficit"
        delta = 2 ** (-36 if native else -20)
        rows = [[delta, 0, 64, 64], [0, delta, 64, 64], first]
        if native:
            fmt = "albumentations"
            rows = np.array(rows, dtype=float) / 64
        ids = [1, 2, 3]
        new = dict(width=[2, 3], height=[1, 3], area=[3])[mode]
    else:
        rows = [[-32, 384, -32 + w, 384 + h] for w, h in [(64, 64), (63, 64), (64, 63), (65, 65)]]
        if mode == "width":
            rows = np.array(rows)[:, [1, 0, 3, 2]]
        ids = [4]
        new = [1, 4] if mode == "area" else [1, 2, 4]
    limits = {
        "min_" + key: val if mode in (key, "joint") else 0.0
        for key, val in zip(("width", "height", "area"), limits, strict=True)
    }
    boxes = np.array(rows, dtype=float).reshape(-1, 4)
    if norm is not None:
        direct = np.array(norm, dtype=np.float32) / 64
    elif fmt == "albumentations":
        direct = boxes.copy()
    else:
        direct = (boxes.astype(np.float32).astype(np.float64) / np.array(shape[::-1] * 2)).astype(
            np.float32
        )
    if group == "fractional-origin":
        assert direct[1].tolist() == [13421781 * 2**-27] * 2 + [13421776 * 2**-26] * 2
    if group in bound[:2]:
        assert direct[3, 2 if clip else 0] == (1 if clip else -1) * np.nextafter(
            np.float32(0.7), np.float32(0)
        )
    return boxes, direct, shape, fmt, limits, clip, inp, ids, new or ids


def observe(func, call):
    obs = []

    def profiler(frame, event, result):
        if event != "return" or frame.f_code is not func.__code__ or result is None:
            return
        args = frame.f_locals
        axis = args["self"]
        units, tie = result
        scale = 1 << (1075 if axis.native else 151)
        dtype = "float64" if axis.native else "float32"
        obs.append(
            [
                args["path"],
                axis.size,
                axis.low,
                axis.high,
                dtype,
                bool(axis.clip),
                bool(args["prior_clip"]),
                units / scale,
                bool(tie),
                units > 0,
            ]
        )

    assert sys.getprofile() is None
    try:
        sys.setprofile(profiler)
        out = call()
    finally:
        sys.setprofile(None)
    assert sys.getprofile() is None
    return out, obs


def verify_obs(group, mode, obs, coords, shape, clip):
    if group not in bound + ["fractional-origin"]:
        return
    ix = 3 if group in bound[:2] else 1 if group in ["coco-size", "fractional-origin"] else 0
    for axis in [0, 1] if mode in ("area", "joint") else [int(mode == "height")]:

        def test(path, value, tie, prior=False):
            exp = [
                path,
                shape[1 - axis],
                float(coords[ix, axis]),
                float(coords[ix, axis + 2]),
                str(coords.dtype),
                clip,
                prior,
                value,
                tie,
                True,
            ]
            assert exp in obs, (group, mode, exp, obs)
            return obs.index(exp)

        if group in bound[:2]:
            if axis and mode == "joint":
                continue
            test("P", 64, False)
        elif group == "rounded-pass":
            test("N", 64 + 99 * 2**-26, False)
        elif group == "native-pass":
            test("N", 64 + 2**-44, False)
        elif group == "fractional-origin":
            test("P", 64 + 2**-18, False)
        elif group == "coco-size":
            test("C", 1 - 4 * u if axis else 1 + 8 * u, not axis)
        elif group in bound[5:7]:
            path = "X" if group == "pixel-center" or mode == "height" else "Y"
            test(path, (0.25 + 10 * u) * shape[1 - axis] / 64, True)
        elif group == "crop-coco" and axis:
            assert not any(o[2] == -0.75 / 64 and o[6] for o in obs)
            if mode != "height":
                test("C", 1.5 + 32 * v, True)
        else:
            prior = not clip
            before = test("C", c + 8 * v, True) if prior else -1
            assert test("C", c + 16 * v + 2**-51, False, prior) > before


def native_fixture(group, mode):
    assert mode == "area"
    n = int(group.split("-")[-1])
    x = np.arange(n) % 400 + 1
    side = 8 + (np.arange(n) + 1) % 3 - 1
    rows = np.stack((x, x, x + side, x + side), axis=1).astype(np.float64) / 512
    ids = (np.flatnonzero(side >= 8) + 1).tolist()
    return (
        rows,
        rows.copy(),
        (512, 512),
        "albumentations",
        dict(min_area=64.0, min_width=0.0, min_height=0.0),
        False,
        False,
        ids,
        ids,
    )


def fixture(group, mode):
    if group.startswith("native-unclipped-"):
        return native_fixture(group, mode)
    if not group.startswith("grid-"):
        return original_fixture(group, mode)
    _, size, n, kind = group.split("-")
    size, n = int(size), int(n)
    assert mode == "area"
    i = np.arange(n, dtype=int)
    x, y = 1 + i % (size - 12), 1 + ((i * 103 + i // (size - 12)) % (size - 12))
    side = np.full(n, 8.0 if kind != "far" else 9.0)
    if kind == "same":
        x[:] = 11
        y[:] = 17
    elif kind.startswith("some"):
        side[int(kind[4:]) :] = 9
    elif kind == "mixed":
        side[i % 3 == 1] = 7.999
        side[i % 3 == 2] = 8.001
    elif kind == "repeat":
        x[:] = y[:] = 384
        side[:] = 64.0
    elif kind == "fractional":
        x, y = x + 0.375, y + 0.375
    else:
        assert kind in ("unique", "far")
    boxes = np.stack([x, y, x + side, y + side], axis=1)
    coords = (boxes.astype(np.float32).astype(np.float64) / size).astype(np.float32)
    limits = dict(min_area=4096.0 if kind == "repeat" else 64.0, min_width=0.0, min_height=0.0)
    ids = (i[side >= 8] + 1).tolist()
    return boxes, coords, (size, size), "pascal_voc", limits, True, False, ids, ids


class Installed:
    active = None

    def __init__(self, side, run):
        self.side = side
        self.site = run / side / "site"
        self.modules = {}
        self.activate()
        import albumentations as ax
        from albumentations.core import bbox_utils

        self.ax = ax
        self.bbox = bbox_utils
        self.precision = sys.modules.get("albumentations.core._bbox_precision", self.bbox)
        if (self.site / precision).exists():
            assert Path(self.precision.__file__) == self.site / precision
            for name in ("_hbb_small_mask", "_hbb_minimum_mask"):
                assert getattr(self.bbox, name) is getattr(self.precision, name)
        self.verify()

    def verify(self):
        for name, m in sys.modules.items():
            if name == "albumentations" or name.startswith("albumentations."):
                if getattr(m, "__file__", None):
                    assert Path(m.__file__).resolve().is_relative_to(self.site), m
                else:
                    assert all(Path(x).resolve().is_relative_to(self.site) for x in m.__path__)
        assert sys.modules["albumentations.core.bbox_utils"] is self.bbox
        assert Path(self.bbox.__file__) == self.site / source

    def activate(self):
        last = Installed.active
        if last is self:
            return
        if last:
            last.verify()
            last.modules = {
                k: sys.modules.pop(k)
                for k in list(sys.modules)
                if k == "albumentations" or k.startswith("albumentations.")
            }
            sys.path.remove(str(last.site))
        sys.path.insert(0, str(self.site))
        sys.modules.update(self.modules)
        Installed.active = self


class Case:
    def __init__(self, side, case):
        group, route, mode = case
        boxes, coords, shape, fmt, limits, clip, inp, base_ids, new_ids = fixture(group, mode)
        self.ids = base_ids if side.side == "A" else new_ids
        self.group = group
        self.mode = mode
        self.route = route
        self.side = side
        self.shape = shape
        self.clip = clip
        self.fmt = fmt
        self.ax = side.ax
        self.bbox = side.bbox
        self.coords = coords
        self.boxes = boxes
        self.labels = list(range(1, len(boxes) + 1))
        self.arr = np.column_stack([coords, np.array(self.labels, dtype=coords.dtype)])
        self.image = np.zeros(((128, 64) if group == "crop-coco" else shape) + (3,), np.uint8)
        self.limits = dict(limits, min_visibility=0, max_accept_ratio=None, clip_after_transform=clip)
        self.saved = [x.copy() for x in [self.boxes, self.arr]]
        self.kw = dict(shape=shape, bbox_type="hbb", **self.limits)

        def build(lims):
            transform = (
                self.ax.Crop(x_min=0, y_min=1, x_max=64, y_max=65, p=1)
                if group == "crop-coco"
                else self.ax.NoOp(p=1)
            )
            params = (
                None
                if group == "image"
                else self.ax.BboxParams(
                    coord_format=fmt, label_fields=["ids"], clip_bboxes_on_input=inp, **lims
                )
            )
            return self.ax.Compose([transform], bbox_params=params, seed=137, telemetry=False)

        if route == "direct":
            self.call = lambda: self.bbox.filter_bboxes(self.arr, **self.kw)
        else:
            pipe = build(self.limits)
            self.inputs = dict(image=self.image)
            if group != "image":
                self.inputs.update(bboxes=boxes, ids=self.labels)
            self.call = lambda: pipe(**self.inputs)
            if group != "image":
                self.reference = build(dict(clip_after_transform=clip))(**self.inputs)["bboxes"]
        self.attrs = dict(
            fmt=fmt,
            shape=list(shape),
            source_shape=list(self.image.shape),
            dtype=str(coords.dtype if route == "direct" else boxes.dtype),
            limits=self.limits,
            clip_input=inp,
            seed=137,
            n=len(boxes),
            out=len(self.ids),
            allocation="fresh outputs, prebuilt inputs",
        )

    def check(self, profile_call):
        self.side.activate()
        self.side.verify()
        obs = []
        if profile_call and self.side.side != "A" and self.group != "image":
            out, obs = observe(self.side.precision._HbbAxis._hbb_side_upper_bound, self.call)
            verify_obs(self.group, self.mode, obs, self.coords, self.shape, self.clip)
        else:
            out = self.call()
        if self.route == "compose":
            assert (
                out["image"].shape == self.shape + (3,)
                and out["image"].dtype == np.uint8
                and not out["image"].any()
            )
        if self.group == "image":
            return dict(kept=[], result=[], path=[])
        rows, keep = self.bbox.filter_bboxes_with_mask(self.arr, **self.kw)
        idx = np.array(self.ids, dtype=int) - 1
        expected = np.zeros(len(self.arr), bool)
        expected[idx] = True
        assert keep.dtype == bool and np.array_equal(keep, expected), (
            self.group,
            self.mode,
            keep,
            expected,
        )
        assert np.array_equal(rows, self.arr[idx]) and not np.shares_memory(rows, self.arr)
        if self.route == "direct":
            result = out
            assert (
                np.array_equal(result, rows)
                and result.dtype == rows.dtype
                and not np.shares_memory(result, self.arr)
            )
        else:
            result = out["bboxes"]
            assert list(out["ids"]) == self.ids and result.dtype == self.boxes.dtype, (
                out["ids"],
                self.ids,
                result.dtype,
            )
            assert not np.shares_memory(result, self.boxes)
            np.testing.assert_array_equal(result, self.reference[idx])
            if self.group in bound[7:]:
                original = (self.coords[idx] * 64).astype(float)
                original[:, 2:] -= original[:, :2]
                np.testing.assert_array_equal(result, original)
            else:
                tol = {"albumentations": 0, "pascal_voc": 2**-14, "yolo": 2**-28}.get(self.fmt, 2**-22)
                np.testing.assert_allclose(result, self.boxes[idx], rtol=0, atol=tol)
        assert not self.image.any() and self.labels == list(range(1, len(self.boxes) + 1))
        assert all(np.array_equal(a, b) for a, b in zip(self.saved, [self.boxes, self.arr]))
        return dict(
            kept=self.ids,
            result=result.tolist(),
            path=obs,
            origin=self.bbox.__file__,
            mask=keep.tolist(),
            inputs=self.arr.tolist(),
        )


class FrameCase:
    def __init__(self, side, case):
        group, route, mode = case
        n = int(group.split("-")[1])
        overhang = group.endswith("overhang")
        self.side = side
        self.route = route
        self.overhang = overhang
        self.small = n == 8 and mode == "default" and not overhang
        self.image = np.zeros((64, 96 if overhang else 64, 3), np.uint8)
        coords = np.tile([0.0, 0.0, 32.0, 32.0], (n, 1))
        if overhang:
            coords[1::2, 0] = -32
        self.boxes = coords + [32, 0, 32, 0] if overhang else coords.copy()
        self.labels = list(range(1, n + 1))
        self.arr = np.column_stack((coords / 64, self.labels)).astype(np.float32)
        self.saved = [self.arr.copy(), self.boxes.copy()]
        self.mask = np.ones(n, dtype=bool)
        if overhang and mode == "visibility":
            self.mask[1::2] = False
        self.ids = np.array(self.labels)[self.mask].tolist()
        self.expected = np.tile([0.0, 0.0, 32.0, 32.0], (len(self.ids), 1))
        self.direct = np.column_stack((self.expected / 64, self.ids)).astype(np.float32)
        lim = dict(
            min_area=0.0,
            min_width=0.0,
            min_height=0.0,
            min_visibility=0.75 if mode == "visibility" else 0.0,
            max_accept_ratio=2.0 if mode == "ratio" else None,
            clip_after_transform=True,
        )
        self.kw = dict(shape=(64, 64), bbox_type="hbb", **lim)
        self.attrs = dict(
            fmt="pascal_voc",
            shape=[64, 64],
            source_shape=list(self.image.shape),
            dtype="float32" if route == "direct" else "float64",
            limits=lim,
            clip_input=False,
            seed=137,
            n=n,
            out=len(self.ids),
            allocation="fresh outputs, prebuilt inputs",
        )
        self.bbox = side.bbox
        if route == "direct":
            self.call = lambda: self.bbox.filter_bboxes(self.arr, **self.kw)
        else:
            ax = side.ax
            op = ax.Crop(x_min=32, y_min=0, x_max=96, y_max=64, p=1) if overhang else ax.NoOp(p=1)
            pipe = ax.Compose(
                [op],
                bbox_params=ax.BboxParams(
                    coord_format="pascal_voc", label_fields=["ids"], clip_bboxes_on_input=False, **lim
                ),
                seed=137,
                telemetry=False,
            )
            self.inputs = dict(image=self.image, bboxes=self.boxes, ids=self.labels)
            self.call = lambda: pipe(**self.inputs)

    def check(self, profile):
        self.side.activate()
        self.side.verify()
        path = []
        bu = self.bbox
        if profile:
            import linecache

            def trace(frame, event, arg):
                if frame.f_code is bu._filter_hbb_with_mask.__code__:
                    if event == "call":
                        path.append("hbb")
                    if event == "line" and "np.clip(" in linecache.getline(
                        frame.f_code.co_filename, frame.f_lineno
                    ):
                        path.append("clip")
                    if event == "return":
                        for key, val in frame.f_locals.items():
                            if isinstance(val, np.ndarray):
                                path.append(
                                    [
                                        key,
                                        val.shape,
                                        list(val.strides),
                                        val.nbytes,
                                        np.shares_memory(val, frame.f_locals["bboxes"]),
                                    ]
                                )
                    return trace
                if event == "call" and frame.f_code in (
                    bu.filter_bboxes_with_mask.__code__,
                    bu.BboxProcessor.filter_with_keep_mask.__code__,
                    self.side.precision._hbb_small_mask.__code__,
                    bu._hbb_filter_mask.__code__,
                ):
                    path.append(frame.f_code.co_name)

            assert sys.gettrace() is None
            try:
                sys.settrace(trace)
                out = self.call()
            finally:
                sys.settrace(None)
            assert path.count("hbb") == 1 and path.count("filter_with_keep_mask") == int(
                self.route == "compose"
            ), path
            if self.side.side != "REF":
                assert path.count("filter_bboxes_with_mask") == 1, path
            assert path.count("_hbb_filter_mask") == int(not self.small), path
            if self.overhang:
                assert path.count("clip") == 1, path
            if self.small:
                assert "clip" not in path
        else:
            out = self.call()
        rows, keep = bu.filter_bboxes_with_mask(self.arr, **self.kw)
        assert keep.dtype == bool and np.array_equal(keep, self.mask)
        np.testing.assert_array_equal(rows, self.direct, strict=True)
        assert not np.shares_memory(rows, self.arr)
        if self.route == "compose":
            assert (
                out["image"].shape == (64, 64, 3)
                and out["image"].dtype == np.uint8
                and not out["image"].any()
            )
            assert list(out["ids"]) == self.ids
            result = out["bboxes"]
            np.testing.assert_array_equal(result, self.expected, strict=True)
            assert not np.shares_memory(result, self.boxes)
        else:
            result = out
            np.testing.assert_array_equal(result, self.direct, strict=True)
            assert not np.shares_memory(result, self.arr)
        assert not self.image.any() and self.labels == list(range(1, len(self.boxes) + 1))
        for a, b in zip(self.saved, [self.arr, self.boxes]):
            np.testing.assert_array_equal(a, b, strict=True)
        return dict(
            result=result.tolist(),
            inputs=self.arr.tolist(),
            mask=keep.tolist(),
            kept=self.ids,
            path=path,
            origin=bu.__file__,
        )


def make_case(side, name):
    group, route, mode = name.removeprefix("grid6/").split("/")
    cls = FrameCase if group.startswith("frame-") else Case
    return cls(side, (group, route, mode))


def selector(item, expected):
    """Capture the same contiguous input and partial mask as the full filter."""
    data = item.arr
    rows, mask = item.bbox.filter_bboxes_with_mask(data, **item.kw)
    assert mask.tolist() == expected["mask"]
    assert data.flags.c_contiguous and mask.ndim == 1 and 0 < mask.sum() < len(mask)
    if item.side.side == "B":
        choose = item.bbox._hbb_select

        def select():
            return choose(data, mask, owned=False)
    else:
        choose = item.bbox._hbb_gather

        def select():
            return choose(data, mask)

    def check():
        result, keep = select()
        assert keep is mask and np.array_equal(result, rows) and not np.shares_memory(data, result)

    check()
    return select, check
