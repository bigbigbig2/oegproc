"""Check DT1 frozen artifacts and reject corrupted paid data in -O mode."""
import json
from pathlib import Path
import struct
import zlib
import receiver as rx

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/tmp_probes/k2_density_transport_20261230'
REC = '0ba730cd78d61e4d12fe71408cd6e3982bf582b2e1b2dc23060e5bf1e85a516a'


def damaged(blob, offset, fix_crc=False):
    data = bytearray(blob)
    data[offset] ^= 1
    if fix_crc:
        struct.pack_into('<I', data, len(data)-4, zlib.crc32(data[:-4]))
    return bytes(data)


def main():
    rx.require(not __debug__, 'run in optimized mode')
    receipt = (OUT / 'final.json').read_bytes()
    rx.require(rx.digest(receipt) == REC, 'unbound run')
    evidence = []
    for row in json.loads(receipt)['rows']:
        mid = row['material']
        for arm in ('direct', 'transport'):
            paid = row[arm]
            blob = (OUT / f'{mid}_{arm}.dt').read_bytes()
            rx.require(len(blob) == paid['total_B'] and rx.digest(blob) == paid['cold']['packet'], 'identity')
            rx.require(rx.unpack(blob)[0] == mid, 'binding')
            checks = {'lengths': blob[:-1], 'CRC': damaged(blob, -5),
                      'decoder': damaged(blob, rx.HEADER.size, True),
                      'mass': damaged(blob, 12, True)}
            for which, altered in checks.items():
                try:
                    rx.unpack(altered)
                except ValueError as error:
                    rx.require(which.lower() in str(error).lower(), str(error))
                    evidence.append([mid, arm, str(error)])
                else:
                    raise ValueError('corruption accepted')
    rx.require(len(evidence) == 16, 'coverage')
    summary = dict(frozen=REC, optimized=True, accepted=4, rejected=evidence)
    with (OUT / 'controls.json').open('x', encoding='utf8') as stream:
        json.dump(summary, stream, indent=2)
    print(len(evidence), 'rejections')


if __name__ == '__main__':
    main()
