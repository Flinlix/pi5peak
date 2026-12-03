#!/usr/bin/env python3
"""List tensor names, shapes, dtypes and storage locations of a NeMo / torch zip
checkpoint (model_weights.ckpt) without torch and without reading tensor data.

Usage: python3 -I list_ckpt.py path/to/model_weights.ckpt [--json]

Only data.pkl is unpickled, with a restricted Unpickler: torch storage
classes and torch._utils._rebuild_tensor_v2 are replaced by stubs that record
metadata. Persistent ids ('storage', storage_type, key, location, numel) are
resolved to stub objects; the data/N entries are never read (only their
sizes are taken from the zip directory).
"""
import collections
import json
import pickle
import sys
import zipfile

DTYPES = {
    "FloatStorage": ("float32", 4), "HalfStorage": ("float16", 2),
    "BFloat16Storage": ("bfloat16", 2), "DoubleStorage": ("float64", 8),
    "LongStorage": ("int64", 8), "IntStorage": ("int32", 4),
    "ShortStorage": ("int16", 2), "CharStorage": ("int8", 1),
    "ByteStorage": ("uint8", 1), "BoolStorage": ("bool", 1),
}


class StorageType:
    def __init__(self, name):
        self.name = name


class Storage:
    def __init__(self, stype, key, location, numel):
        self.dtype, self.itemsize = DTYPES.get(stype.name, (stype.name, 0))
        self.key, self.location, self.numel = key, location, numel


class Tensor:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset = storage, offset
        self.shape, self.stride = tuple(size), tuple(stride)


def rebuild_tensor_v2(storage, offset, size, stride, *args):
    return Tensor(storage, offset, size, stride)


class Stub:
    def __init__(self, *a, **k):
        self.args = a

    def __setstate__(self, state):
        self.state = state


class U(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return rebuild_tensor_v2
        if module == "torch" and name.endswith("Storage"):
            return StorageType(name)
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, requires_grad, hooks: data
        return type(name, (Stub,), {})

    def persistent_load(self, pid):
        kind, stype, key, location, numel = pid
        assert kind == "storage", pid
        return Storage(stype, key, location, numel)


def main():
    path = sys.argv[1]
    as_json = "--json" in sys.argv
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    pkl = [n for n in names if n.endswith("data.pkl")][0]
    prefix = pkl[: -len("data.pkl")]
    sd = U(zf.open(pkl)).load()
    rows = []
    total = collections.Counter()
    for k, v in sd.items():
        if not isinstance(v, Tensor):
            rows.append({"name": k, "type": type(v).__name__})
            continue
        n = 1
        for s in v.shape:
            n *= s
        info = zf.getinfo(prefix + "data/" + v.storage.key)
        rows.append({"name": k, "shape": list(v.shape), "dtype": v.storage.dtype,
                     "numel": n, "storage": v.storage.key, "offset": v.offset,
                     "stride": list(v.stride), "storage_bytes": info.file_size})
        total[v.storage.dtype] += n
    if as_json:
        json.dump(rows, sys.stdout, indent=1)
        return
    for r in rows:
        if "shape" in r:
            print(f"{r['name']:70s} {str(tuple(r['shape'])):22s} {r['dtype']:8s} "
                  f"storage={r['storage']} off={r['offset']}")
        else:
            print(f"{r['name']:70s} <{r['type']}>")
    print(f"# {len(rows)} entries; numel by dtype: {dict(total)}")


if __name__ == "__main__":
    main()
