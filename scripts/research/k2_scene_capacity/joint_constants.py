"""Paid whole-owner native-F32 constants from previously verified metadata.

Protocol 45504d9. No source/cache arrays are opened. The standalone parse
command needs only this file and constants.bin, with no NumPy or Torch.

Header <8sII> gives magic, owner count, F32 count. Each sorted <IB3xI>
owner row gives id, mask, reserved zero bytes, byte offset in the F32 pool.
Mask bits are R,G,B,AO,roughness,metallic,Aux,normal-pair. Values follow
bits0..6 then signed native Nx/Ny for bit7, little-endian F32 throughout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = '45504d9acace1d11b9670ebd358230d01d9dabc0'
SOURCE_SHA = 'e6a4ce0b60a9922faf9860c6bf78ff411c93ebce14821d0df97050d05312e233'
AUDIT_SHA = '365e4dd320c66e8cc2e5e42f45a25647e007e299bc83acbfc74f50a3f8a4f977'
G_MANIFEST_SHA = '650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689'
MAGIC = b'OEGJCON1'
HEADER = struct.Struct('<8sII')
ROW = struct.Struct('<IB3xI')
SCALAR_CHANNELS = (0, 1, 2, 5, 6, 7, 8)
CHANNELS = ('sRGB_R', 'sRGB_G', 'sRGB_B', 'GL_Nx_signed', 'GL_Ny_signed', 'AO', 'roughness', 'metallic', 'Aux')
SEMANTICS = ('alpha_mode', 'alpha_cutoff', 'double_sided', 'transmission', 'emissive_factor',
             'emissive_source_image', 'extra_extensions', 'binding_sha256', 'group')
MAX_OUTPUT = 32 * 1024 ** 2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def publish(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def value_channels(mask):
    channels = [channel for bit, channel in enumerate(SCALAR_CHANNELS) if mask & (1 << bit)]
    if mask & 128:
        channels.extend((3, 4))
    return channels


def parse_packet(path):
    """Independent bounded reader of the actual binary, without manifests."""
    path = Path(path)
    if not HEADER.size <= path.stat().st_size <= MAX_OUTPUT:
        raise ValueError('Constant packet outside bounded size')
    data = path.read_bytes()
    magic, count, floats = HEADER.unpack_from(data)
    if magic != MAGIC or not 1 <= count <= 65535 or floats > count * 9:
        raise ValueError('Invalid constant packet header')
    pool_start = HEADER.size + count * ROW.size
    if len(data) != pool_start + floats * 4:
        raise ValueError('Constant packet extent mismatch')
    owners = []
    previous = -1
    expected_offset = 0
    for index in range(count):
        position = HEADER.size + index * ROW.size
        owner, mask, offset = ROW.unpack_from(data, position)
        if owner <= previous or data[position + 5:position + 8] != b'\0\0\0':
            raise ValueError('Invalid owner order or reserved bytes')
        if offset != expected_offset:
            raise ValueError('Noncanonical, overlapping or missing F32 pool offset')
        channels = value_channels(mask)
        end = offset + len(channels) * 4
        if end > floats * 4:
            raise ValueError('Owner values exceed declared pool')
        fields = []
        for local, channel in enumerate(channels):
            raw = data[pool_start + offset + local * 4:pool_start + offset + local * 4 + 4]
            value, = struct.unpack('<f', raw)
            lower = -1 if channel in (3, 4) else 0
            if not math.isfinite(value) or not lower <= value <= 1:
                raise ValueError('Constant outside native F32 field domain')
            fields.append({'channel': channel, 'name': CHANNELS[channel], 'value': value, 'F32_LE_hex': raw.hex()})
        owners.append({'owner': owner, 'mask': mask, 'values_offset_B': offset, 'fields': fields})
        previous = owner
        expected_offset = end
    if expected_offset != floats * 4:
        raise ValueError('Unused or missing constant values')
    return {'format': 'OEG_JOINT_CONSTANTS_BINARY_V1', 'packet': reference(path),
            'header_B': HEADER.size, 'directory_B': count * ROW.size, 'F32_pool_B': floats * 4,
            'owners_count': count, 'F32_values_count': floats, 'owners': owners,
            'runtime_inputs': ['constants.bin'], 'torch_loaded': 'torch' in sys.modules,
            'numpy_loaded': 'numpy' in sys.modules}


def read_json(path, expected_sha=None):
    if expected_sha is not None and sha(path) != expected_sha:
        raise ValueError('Frozen metadata SHA mismatch ' + str(path))
    return json.loads(Path(path).read_bytes())


def coarse_header(path, declared_bytes):
    path = Path(path)
    if path.stat().st_size != declared_bytes:
        raise ValueError('Declared coarse packet size changed')
    with path.open('rb') as stream:
        magic, size = struct.unpack('<8sI', stream.read(12))
        if magic != b'OEGGDS01' or not 0 < size <= MAX_OUTPUT:
            raise ValueError('Invalid coarse metadata prefix')
        raw = stream.read(size)
    if len(raw) != size:
        raise ValueError('Truncated coarse metadata')
    header = json.loads(raw)
    if header['format'] != 'generator-coarse9-v1':
        raise ValueError('Unexpected coarse metadata format')
    return header, {'path': str(path.resolve()), 'read_B': 12 + size,
                    'directory_sha256': hashlib.sha256(raw).hexdigest(),
                    'full_packet_SHA_status': 'Reused declared verified SHA. Payload not rescanned.'}


def metadata(base):
    source_path = base / 'source_manifest.json'
    audit_path = base / 'baseline/quantization_source_audit.json'
    g_path = base / 'g_data_full_v1/manifest.json'
    source = read_json(source_path, SOURCE_SHA)
    audit = read_json(audit_path, AUDIT_SHA)
    g = read_json(g_path, G_MANIFEST_SHA)
    if audit['source_manifest_sha256'] != SOURCE_SHA or g['identity']['source_manifest_sha256'] != SOURCE_SHA:
        raise ValueError('Audit/G refer to a different source manifest')
    header, coarse_ref = coarse_header(g['coarse_packet']['path'], g['coarse_packet']['bytes'])
    if header['identity'] != g['identity']:
        raise ValueError('Coarse/G metadata identity differs')
    sources = {row['material']: row for row in source['materials']}
    audits = {row['material']: row for row in audit['materials']}
    coarse = {row['material']: row for row in header['materials']}
    if not (len(sources) == len(audits) == len(coarse) == len(g['materials']) == 60):
        raise ValueError('Requires full60 verified metadata cohort')
    owners = {}
    materials = []
    for row in sorted(g['materials'], key=lambda value: value['material']):
        material = row['material']
        sr, ar, cr = sources[material], audits[material], coarse[material]
        if not sr['sha256'] == ar['source_sha256'] == row['source_sha'] == cr['source_sha']:
            raise ValueError('Source SHA differs for material ' + str(material))
        if not sr['native_shape'] == ar['native_shape'] == row['native_shape'] == cr['native_shape']:
            raise ValueError('Native shape differs for material ' + str(material))
        if any(ar['nonfinite_count']) or len(ar['minimum']) != 9 or len(ar['maximum']) != 9:
            raise ValueError('Invalid verified full-image extrema')
        semantics = {key: sr[key] for key in SEMANTICS}
        if semantics != row['source_semantics'] or semantics != cr['source_semantics'] or row['owner'] != cr['owner']:
            raise ValueError('Binding semantics or owner differs')
        owner = row['owner']
        key = (sr['sha256'], tuple(sr['native_shape']))
        item = owners.setdefault(owner, {'source_sha256': sr['sha256'], 'native_shape': sr['native_shape'],
            'aliases': [], 'audit_material': material, 'minimum': ar['minimum'], 'maximum': ar['maximum']})
        if key != (item['source_sha256'], tuple(item['native_shape'])) or item['minimum'] != ar['minimum'] or item['maximum'] != ar['maximum']:
            raise ValueError('Owner alias is not the same complete source')
        item['aliases'].append(material)
        materials.append({'material': material, 'owner': owner, 'native_shape': sr['native_shape'],
                          'source_sha256': sr['sha256'], 'source_semantics': semantics})
    unique_keys = {(row['source_sha256'], tuple(row['native_shape'])) for row in owners.values()}
    if len(owners) != 58 or len(unique_keys) != 58:
        raise ValueError('Expected58 strict unique owners')
    caches = {row['owner']: row for row in g['cache_owners']}
    if set(caches) != set(owners):
        raise ValueError('Offline cache metadata owner coverage differs')
    for owner, item in owners.items():
        if caches[owner]['source_sha'] != item['source_sha256'] or caches[owner]['native_shape'] != item['native_shape']:
            raise ValueError('Offline cache source declaration differs')
    refs = {'source_manifest': reference(source_path), 'full_source_audit': reference(audit_path),
            'G_manifest': reference(g_path), 'coarse_packet_declared': g['coarse_packet'], 'coarse_directory_read': coarse_ref}
    return owners, materials, refs


def assemble(owners):
    directory = bytearray()
    pool = bytearray()
    expected = {}
    for owner, item in sorted(owners.items()):
        minimum, maximum = item['minimum'], item['maximum']
        mask = sum(1 << bit for bit, channel in enumerate(SCALAR_CHANNELS) if minimum[channel] == maximum[channel])
        if minimum[3] == maximum[3] and minimum[4] == maximum[4]:
            mask |= 128
        offset = len(pool)
        directory.extend(ROW.pack(owner, mask, offset))
        fields = []
        for channel in value_channels(mask):
            raw = struct.pack('<f', minimum[channel])
            if struct.unpack('<f', raw)[0] != minimum[channel]:
                raise ValueError('Audited constant cannot be represented exactly as F32')
            pool.extend(raw)
            fields.append({'channel': channel, 'F32_LE_hex': raw.hex()})
        expected[owner] = {'mask': mask, 'values_offset_B': offset, 'fields': fields}
    payload = HEADER.pack(MAGIC, len(owners), len(pool) // 4) + directory + pool
    return bytes(payload), expected


def build(output):
    started = time.monotonic()
    sys.path.insert(0, str(ROOT / 'src'))
    from oegproc.paths import TMP_GPU_PROBES_DIR
    base = TMP_GPU_PROBES_DIR / 'k2_scene_capacity_20261230'
    output = Path(output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()) or output.exists():
        raise ValueError('Use a fresh authorized tmp_probes output directory')
    if shutil.disk_usage(TMP_GPU_PROBES_DIR).free < 40 * 1024 ** 3:
        raise RuntimeError('Disk reserve below40GiB')
    owners, materials, refs = metadata(base)
    payload, expected = assemble(owners)
    output.mkdir(parents=True)
    bundle = output / 'bundle'
    bundle.mkdir()
    publish(bundle / 'constants.bin', payload)
    publish(bundle / 'joint_constants.py', Path(__file__).read_bytes())
    protocol_blob = subprocess.check_output(['git', 'show', PROTOCOL + ':docs/research/20261230-k2-scene-capacity.md'], cwd=ROOT, timeout=15)
    cohort = {'format': 'OEG_JOINT_CONSTANTS_COHORT_V1', 'protocol_commit': PROTOCOL,
        'protocol_sha256': hashlib.sha256(protocol_blob).hexdigest(), 'owner_count': len(owners),
        'material_count': len(materials), 'channels': CHANNELS,
        'mask_bits': ['R', 'G', 'B', 'AO', 'roughness', 'metallic', 'Aux', 'signed_normal_XY_pair'],
        'value_order': 'bits0..6 in order, then signed native Nx/Ny for bit7; little-endianF32',
        'constant_semantics': 'Native ABI values. sRGB constants override after any variable-path linearRGB conversion.',
        'source_refs': refs, 'owners': [{key: value for key, value in item.items() if key not in ('minimum', 'maximum')} |
                    {'owner': owner, 'mask': expected[owner]['mask'], 'values_offset_B': expected[owner]['values_offset_B']}
                    for owner, item in sorted(owners.items())],
        'materials': materials, 'files': {name: {'bytes': (bundle / name).stat().st_size, 'sha256': sha(bundle / name)}
                    for name in ('constants.bin', 'joint_constants.py')},
        'unique_owner_texels': sum(item['native_shape'][0] * item['native_shape'][1] for item in owners.values()),
        'logical60_texels': sum(row['native_shape'][0] * row['native_shape'][1] for row in materials),
        'manifest_bytes': 0, 'actual_paid_bytes': 0,
        'scope': 'Exact whole-owner scalar state only. No variable material representation, optical quality or compression-gain claim.'}
    for _ in range(12):
        raw = encoded(cohort)
        size = len(raw)
        total = size + sum(item['bytes'] for item in cohort['files'].values())
        if cohort['manifest_bytes'] == size and cohort['actual_paid_bytes'] == total:
            break
        cohort['manifest_bytes'], cohort['actual_paid_bytes'] = size, total
    else:
        raise RuntimeError('Manifest self-byte accounting did not converge')
    publish(bundle / 'cohort.json', encoded(cohort))
    command = [sys.executable, '-B', '-I', str(bundle / 'joint_constants.py'), 'parse', '--packet', str(bundle / 'constants.bin')]
    result = subprocess.run(command, capture_output=True, text=True, timeout=45, check=True)
    parsed = json.loads(result.stdout)
    if parsed['owners_count'] != 58 or parsed['F32_values_count'] != 190 or len(payload) != 1472:
        raise ValueError('Actual packet differs from preregistered58/190/1472 counts')
    for row in parsed['owners']:
        wanted = expected[row['owner']]
        actual_fields = [{'channel': field['channel'], 'F32_LE_hex': field['F32_LE_hex']} for field in row['fields']]
        if row['mask'] != wanted['mask'] or row['values_offset_B'] != wanted['values_offset_B'] or actual_fields != wanted['fields']:
            raise ValueError('Standalone native F32 constants differ from verified source extrema')
    if parsed['torch_loaded'] or parsed['numpy_loaded']:
        raise ValueError('Standalone parser unexpectedly loaded a tensor library')
    paid_files = [reference(path) for path in sorted(bundle.iterdir()) if path.is_file()]
    actual_paid = sum(item['bytes'] for item in paid_files)
    if actual_paid != cohort['actual_paid_bytes'] or (bundle / 'cohort.json').stat().st_size != cohort['manifest_bytes']:
        raise ValueError('Paid bytes do not reconcile')
    publish(output / 'standalone_parse.json', encoded(parsed))
    receipt = {'status': 'WHOLE_OWNER_CONSTANTS_REAL_PACKET_STANDALONE_PARSE_PASS', 'protocol_commit': PROTOCOL,
        'source_files_rehashed': 0, 'native_source_array_bytes_read': 0, 'new_fit_steps': 0, 'gpu_used': False,
        'metadata_refs': refs, 'packet': reference(bundle / 'constants.bin'),
        'packet_layout_B': {'header': HEADER.size, 'owner_directory': 58 * ROW.size, 'F32_values': 190 * 4},
        'paid_files': paid_files, 'actual_paid_bytes': actual_paid,
        'metadata_and_code_overhead_B': actual_paid - len(payload),
        'owner_count': 58, 'material_count': 60, 'F32_constant_fields': 190,
        'aliases': {str(owner): item['aliases'] for owner, item in owners.items() if len(item['aliases']) > 1},
        'source_min_max_numeric_F32_only': 'Prior extrema certify numeric constants. They do not certify mixed signed-zero source bit patterns.',
        'seconds': time.monotonic() - started, 'standalone_command': command,
        'scope': cohort['scope']}
    publish(output / 'verification_receipt.json', encoded(receipt))
    if sum(path.stat().st_size for path in output.rglob('*') if path.is_file()) > MAX_OUTPUT:
        raise RuntimeError('Constant qualification output exceeds32MiB')
    print(json.dumps({'output': str(output), 'status': receipt['status'], 'packet_B': len(payload),
                      'actual_paid_bytes': actual_paid, 'seconds': receipt['seconds']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    build_parser = subparsers.add_parser('build')
    build_parser.add_argument('--output', required=True)
    parse_parser = subparsers.add_parser('parse')
    parse_parser.add_argument('--packet', required=True)
    args = parser.parse_args()
    if args.command == 'parse':
        print(json.dumps(parse_packet(args.packet), allow_nan=False))
    else:
        build(args.output)


if __name__ == '__main__':
    main()
