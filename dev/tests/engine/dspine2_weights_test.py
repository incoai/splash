"""Run the native weight reader against sparse files with the official b8 header."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main(binary):
    fixture = Path(__file__).parents[1] / 'fixtures/model-configs/qwen4-35b-a3b/dspine2.header'
    for case, name in [('missing', 'layers.4.qsa_reader.q_proj.weight'),
                       ('shape', 'bridge.cluster_token_ids'),
                       ('dtype', 'bridge.core_ids'), ('valid', 'valid')]:
        tensors = json.loads(fixture.read_bytes()[8:])
        if case == 'missing':
            tensors['unexpected'] = tensors.pop(name)
        elif case == 'shape':
            tensors[name]['shape'].reverse()
        elif case == 'dtype':
            tensors[name]['dtype'] = 'F64'
        header = json.dumps(tensors).encode()
        header += b' ' * (-len(header) % 8)
        with tempfile.TemporaryDirectory() as directory:
            with (Path(directory) / 'model.safetensors').open('wb') as f:
                f.write(len(header).to_bytes(8, 'little') + header)
                start = f.tell()
                f.truncate(start + 1217461496)
                if case == 'valid':
                    f.seek(start + 1034411256)
                    f.write(b'\x80\x3f')
                    f.seek(start + 1217461494)
                    f.write(b'\x01\x00')
            subprocess.run([binary, directory, name], check=True)


if __name__ == '__main__':
    main(sys.argv[1])
