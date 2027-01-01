"""Convert Ajax's F16 vision projection to the QJet BF16 layout with gguf-py."""
import argparse
from pathlib import Path

import gguf
import numpy as np


def convert(source, dest):
    if dest.exists():
        raise FileExistsError(dest)
    reader = gguf.GGUFReader(source)
    if reader.fields["clip.vision.projection_dim"].contents() != 4096:
        raise ValueError("Expected the Ajax 9B projector")
    writer = gguf.GGUFWriter(dest, "clip")
    for key, field in reader.fields.items():
        if key.startswith("clip."):
            writer.add_key_value(key, field.contents(), *field.types)
    for tensor in reader.tensors:
        values = tensor.data.astype(np.float32)
        if tensor.tensor_type.name == "F16" and values.ndim == 2:
            dtype = gguf.GGMLQuantizationType.BF16
            writer.add_tensor(tensor.name, gguf.quants.quantize(values, dtype), raw_dtype=dtype)
        else:
            writer.add_tensor(tensor.name, values)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    convert(args.source, args.dest)
