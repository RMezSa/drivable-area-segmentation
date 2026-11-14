"""Download a pinned BDD100K subset; retain original JPEGs and categorical PNGs."""
import concurrent.futures as cf
import hashlib
import json
import random
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
REV = '92027ff251195fd7a97c298267b2a470829fc883'
REPO = 'dronefreak/BDD100K-Drivable-Area-Segmentation'
API = f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}/'
BASE = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/'

def listing(path):
    url = API + path + '?limit=1000'
    rows = []
    while url:
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        rows.extend(r.json())
        url = r.links.get('next', {}).get('url')
    return rows

def download(path):
    dest = ROOT / 'data' / 'raw' / path
    if not dest.exists():
        for attempt in range(5):
            try:
                r = requests.get(BASE + path, timeout=90)
                r.raise_for_status()
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp = dest.with_suffix(dest.suffix + '.part')
                temp.write_bytes(r.content)
                temp.replace(dest)
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    return hashlib.sha256(dest.read_bytes()).hexdigest()

def enforce_prefix_groups(doc):
    # Conservative proxy only: the mirror provides no recording metadata.
    # Swap selected train/validation examples; never move official val into training.
    from collections import Counter
    rows = doc['samples']
    counts = Counter(r['id'].split('-')[0] for r in rows)
    train_prefixes = {r['id'].split('-')[0] for r in rows if r['split'] == 'train'}
    swaps = doc.setdefault('conservative_prefix_swaps', [])
    for row in rows:
        if row['split'] == 'validation' and row['id'].split('-')[0] in train_prefixes:
            candidate = next(r for r in reversed(rows) if r['split'] == 'train' and counts[r['id'].split('-')[0]] == 1)
            candidate['split'] = 'validation'
            row['split'] = 'train'
            swaps.append({'to_train': row['id'], 'to_validation': candidate['id']})
    doc['grouping_note'] = 'Three deterministic swaps keep filename prefixes within a single split as a conservative proxy; prefixes are not verified recording IDs. Official splits remain respected.'

def main():
    manifest_path = ROOT / 'data' / 'manifest.json'
    if manifest_path.exists():
        doc = json.loads(manifest_path.read_text())
        rows = doc['samples']
    else:
        folders = []
        for split in ['train', 'val']:
            folders.extend((split, x['path']) for x in listing(f'data/images_100k/100k/{split}') if x['type'] == 'directory')
        pools = {'train': [], 'val': []}
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            futures = {ex.submit(listing, path): (split, path) for split, path in folders}
            for future in cf.as_completed(futures):
                split, path = futures[future]
                pools[split].extend(x['path'] for x in future.result() if x['path'].endswith('.jpg'))
        rng = random.Random(42)
        selected = {}
        for split in pools:
            paths = sorted(pools[split])
            print('Available', split, len(paths), flush=True)
            selected[split] = rng.sample(paths, 950 if split == 'train' else 150)
        rows = []
        for split, paths in selected.items():
            for i, image in enumerate(paths):
                stem = Path(image).stem
                shard = Path(image).parent.name
                rows.append({'id': stem, 'official_split': split,
                             'split': ('train' if i < 800 else 'validation') if split == 'train' else 'test',
                             'image': image,
                             'mask': f'data/drivable_maps/labels/{split}/{shard}/{stem}_drivable_id.png'})
        doc = {'repository': REPO, 'revision': REV, 'seed': 42,
               'selection': 'Python random.Random(42), sorted complete image lists, train sampled before val; first 800 of 950 official train used for training.',
               'available_counts': {k: len(v) for k,v in pools.items()}, 'samples': rows}
        manifest_path.write_text(json.dumps(doc, indent=2))
    jobs = []
    for row in rows:
        for field in ['image', 'mask']:
            jobs.append((row, field, row[field]))
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(download, path): (row, field) for row, field, path in jobs}
        for i, future in enumerate(cf.as_completed(futures), 1):
            row, field = futures[future]
            digest = future.result()
            expected = row.get(field + '_sha256')
            if expected is not None and expected != digest:
                raise ValueError(f'Checksum mismatch: {row[field]}')
            row[field + '_sha256'] = digest
            if i % 200 == 0:
                print('Downloaded/verified', i, '/', len(jobs), flush=True)
    enforce_prefix_groups(doc)
    audit = [r for r in rows if r['split'] == 'train'][:12]
    for row in audit:
        path = row['mask'].replace('/labels/', '/color_labels/').replace('_id.png', '_color.png')
        row['audit_color'] = path
        row['audit_color_sha256'] = download(path)
    doc['audit_ids'] = [r['id'] for r in audit]
    manifest_path.write_text(json.dumps(doc, indent=2))
    print('Complete:', manifest_path, flush=True)

if __name__ == '__main__':
    main()
