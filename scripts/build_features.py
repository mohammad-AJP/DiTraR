"""Convert released CLIP and ResNet/SlowFast features to aligned float16 stores."""
import collections, json, math, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from s2.paths import CACHE, TVR, VIDEO2DUR, CLIP_SECONDS, atomic_write_json
REL = TVR / 'tvr_feature_release'
def log(msg): print(msg, flush=True)
class RawWriter:
    def __init__(self, name: str, dim: int):
        self.path = CACHE / f'{name}.f16'
        self.tmp = CACHE / f'{name}.f16.part'
        self.handle = open(self.tmp, 'wb')
        self.index, self.offset, self.dim, self.name = {}, 0, dim, name

    def add(self, vid: str, arr: np.ndarray) -> None:
        assert arr.ndim == 2 and arr.shape[1] == self.dim, (vid, arr.shape)
        self.handle.write(np.ascontiguousarray(arr, dtype=np.float16).tobytes())
        self.index[vid] = [self.offset, int(arr.shape[0])]
        self.offset += int(arr.shape[0])

    def close(self) -> None:
        self.handle.close()
        os.replace(self.tmp, self.path)
        atomic_write_json(CACHE / f'{self.name}.index.json', {'dim': self.dim, 'rows': self.offset, 'dtype': 'float16', 'index': self.index})


class Stats:
    def __init__(self):
        self.nonfinite = 0
        self.norms = []
        self.abs_max = 0.0
        self.f16_overflow = 0

    def add(self, arr: np.ndarray, slices=None) -> None:
        self.nonfinite += int((~np.isfinite(arr)).sum())
        self.abs_max = max(self.abs_max, float(np.abs(arr).max(initial=0.0)))
        self.f16_overflow += int((np.abs(arr) > 65000).sum())
        parts = [arr] if slices is None else [arr[:, a:b] for a, b in slices]
        self.norms.append([float(np.linalg.norm(p[len(p) // 2])) for p in parts] + [float(np.linalg.norm(p, axis=1).mean()) for p in parts])

    def summary(self) -> dict:
        arr = np.asarray(self.norms)
        half = arr.shape[1] // 2
        return {'nonfinite_values': self.nonfinite, 'abs_max': self.abs_max, 'values_overflowing_float16': self.f16_overflow,
                'row_l2_norm_per_part_mean_over_videos': arr[:, half:].mean(0).tolist(),
                'row_l2_norm_per_part_std_over_videos': arr[:, half:].std(0).tolist()}


def stage_features_clip() -> dict:
    import h5py
    dur_idx = json.load(open(VIDEO2DUR))
    need = {v: d[0] for split in ('train', 'val') for v, d in dur_idx[split].items()}
    path = TVR / 'mssl/FeatureData/new_clip_vit_32_tvr_vid_features.hdf5'
    out = {'path': str(path.relative_to(TVR.parents[1])), 'bytes': path.stat().st_size}
    writer, stats, lengths = RawWriter('clip_video', 512), Stats(), {}
    with h5py.File(path, 'r') as handle:
        keys = list(handle.keys())
        out['keys'] = len(keys)
        out['keys_not_train_or_val'] = [k for k in keys if k not in need][:20]
        out['train_val_videos_missing'] = sorted(set(need) - set(keys))[:20]
        out['n_train_val_videos_missing'] = len(set(need) - set(keys))
        dtypes = collections.Counter()
        for i, key in enumerate(sorted(keys)):
            arr = handle[key][()]
            dtypes[str(arr.dtype)] += 1
            stats.add(arr)
            lengths[key] = int(arr.shape[0])
            if key in need:
                writer.add(key, arr)
            if i % 2000 == 0:
                log(f'clip_video {i}/{len(keys)}')
    writer.close()
    out['dtypes'] = dict(dtypes)
    out['dim'] = 512
    out['stats'] = stats.summary()
    out['lengths'] = lengths
    out['n_minus_ceil_duration_over_1p5'] = dict(sorted(collections.Counter(
        lengths[v] - math.ceil(need[v] / CLIP_SECONDS) for v in need if v in lengths).items()))
    return out


def stage_features_slowfast() -> dict:
    import lmdb
    import msgpack
    import msgpack_numpy
    dur_idx = json.load(open(VIDEO2DUR))
    need = {v: d[0] for split in ('train', 'val') for v, d in dur_idx[split].items()}
    all_known = {v for table in dur_idx.values() for v in table}
    path = REL / 'video_feature/resnet_slowfast_1.5'
    out = {'path': str(path.relative_to(TVR.parents[1])), 'bytes': (path / 'data.mdb').stat().st_size}
    writer, stats, lengths, extra, dtypes = RawWriter('resnet_slowfast', 4352), Stats(), {}, [], collections.Counter()
    env = lmdb.open(str(path), readonly=True, lock=False, readahead=True, subdir=True, max_readers=1)
    out['entries'] = env.stat()['entries']
    with env.begin() as txn:
        for i, (key, value) in enumerate(txn.cursor()):
            vid = key.decode()
            obj = msgpack.loads(value, raw=False, object_hook=msgpack_numpy.decode)
            arr = obj['features']
            dtypes[str(arr.dtype)] += 1
            lengths[vid] = int(arr.shape[0])
            if vid not in all_known:
                extra.append(vid)
            if vid in need:
                stats.add(arr, slices=((0, 2048), (2048, 4352)))
                writer.add(vid, arr)
            if i % 2000 == 0:
                log(f'resnet_slowfast {i}')
    env.close()
    writer.close()
    out.update({'dtypes': dict(dtypes), 'dim': 4352, 'parts': {'resnet': [0, 2048], 'slowfast': [2048, 4352]},
                'stats_train_val': stats.summary(), 'lengths': lengths, 'keys_not_in_video2dur': extra[:40],
                'n_keys_not_in_video2dur': len(extra), 'n_train_val_videos_missing': len(set(need) - set(lengths)),
                'coverage_by_split': {s: sum(v in lengths for v in t) for s, t in dur_idx.items()},
                'n_minus_ceil_duration_over_1p5': dict(sorted(collections.Counter(
                    lengths[v] - math.ceil(need[v] / CLIP_SECONDS) for v in need if v in lengths).items()))})
    return out



if __name__ == '__main__':
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, fn in [('clip_video', stage_features_clip), ('resnet_slowfast', stage_features_slowfast)]:
        if (CACHE / (name + '.f16')).exists() and (CACHE / (name + '.index.json')).exists():
            print(name, 'already cached'); continue
        report = fn()
        atomic_write_json(CACHE / (name + '.audit.json'), report)
