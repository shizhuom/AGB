"""Join original RefPath queries with all three PCRP extracted descriptions.

The output is a new split root. Existing source and output directories are never
overwritten. No image extraction or text generation is performed.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile


def _key(record):
    image_id, bbox_id = record['image_id'], record['bbox_id']
    if not isinstance(image_id, str) or Path(image_id).name != image_id:
        raise ValueError('image_id must be an image basename')
    if not isinstance(bbox_id, (str, int)) or isinstance(bbox_id, bool):
        raise ValueError('bbox_id must be an integer or string')
    if Path(record['image']).name != image_id:
        raise ValueError(f'Image path and ID disagree: {image_id}')
    return image_id, bbox_id


def _index(records):
    indexed = {}
    for number, record in enumerate(records, 1):
        key = _key(record)
        if key in indexed:
            raise ValueError(f'Duplicate annotation ID: {key}')
        indexed[key] = (number, record)
    return indexed


def _expressions(record, expected):
    values = record['expression']
    if (not isinstance(values, list) or len(values) != expected or
            any(not isinstance(v, str) or not v.strip() for v in values)):
        raise ValueError(f'{_key(record)} requires {expected} nonempty descriptions')
    return list(values)


def merge_split(original, extracted, split):
    """Return loader tuples and provenance, in original annotation order.

    Match by (image_id, bbox_id) within one split; check coordinates, image path,
    and dimensions independently. Duplicate boxes with distinct IDs are retained.
    """
    raw_index, knowledge_index = _index(original), _index(extracted)
    if not original or raw_index.keys() != knowledge_index.keys():
        raise ValueError(f'{split}: annotation IDs differ between the two sources')
    rows, provenance = [], []
    for source_line, source in enumerate(original, 1):
        key = _key(source)
        knowledge_line, knowledge = knowledge_index[key]
        for field in ['bbox', 'width', 'height', 'image']:
            if source[field] != knowledge[field]:
                raise ValueError(f'{split} {key}: {field} differs between sources')
        box = source['bbox']
        dimensions = [source['width'], source['height']]
        if (not isinstance(box, list) or len(box) != 4 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                    not math.isfinite(v) for v in box + dimensions)):
            raise ValueError(f'{split} {key}: invalid coordinates or dimensions')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= dimensions[0] and 0 <= y1 < y2 <= dimensions[1]):
            raise ValueError(f'{split} {key}: box lies outside its image')
        phrase = _expressions(source, 1)[0]
        descriptions = _expressions(knowledge, 3)
        xywh = [x1, y1, x2 - x1, y2 - y1]
        rows.append((source['image'], 'UNKNOWN.pth', xywh, phrase, [], descriptions))
        provenance.append(dict(
            split=split, source_line=source_line, knowledge_line=knowledge_line,
            image_id=source['image_id'], bbox_id=source['bbox_id'],
            bbox_xyxy=box, width=source['width'], height=source['height'],
            expression=phrase, knowledge=descriptions,
        ))
    return rows, provenance


def _read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=root.parent / 'sc/data')
    parser.add_argument('--knowledge-root', type=Path, default=root / 'split/data/pathology2')
    parser.add_argument('--output-root', type=Path, default=root / 'split/combined_data')
    args = parser.parse_args()
    destination = args.output_root.resolve()
    sources = [args.raw_root.resolve(), args.knowledge_root.resolve()]
    if any(destination == src or destination in src.parents or src in destination.parents
           for src in sources):
        parser.error('Output must be separate from source directories')
    if destination.exists():
        parser.error(f'Output already exists; choose a new --output-root: {destination}')

    import torch

    joined = {}
    manifest = dict(
        format_version=1,
        join_key=['split', 'image_id', 'bbox_id'],
        main_query='Original expression, preserved verbatim before loader tokenization',
        auxiliary_knowledge='All three full expressions from *.expanded.jsonl, preserved verbatim',
        evaluation_note='Saved knowledge contains target-coordinate-related location cues. '
                        'The provided config enables it in training only; evaluation is explicit.',
        splits={},
    )
    with zipfile.ZipFile(args.raw_root / 'refpath_image.zip') as archive:
        image_members = set(archive.namelist())
    for split in ['train', 'testA', 'testB']:
        raw_path = args.raw_root / f'{split}.jsonl'
        knowledge_path = args.knowledge_root / f'{split}.expanded.jsonl'
        rows, provenance = merge_split(_read_jsonl(raw_path), _read_jsonl(knowledge_path), split)
        missing = {r[0] for r in rows} - image_members
        if missing:
            raise ValueError(f'{split}: {len(missing)} referenced images absent from archive')
        joined[split] = (rows, provenance)
        manifest['splits'][split] = dict(
            rows=len(rows), unique_images=len({r['image_id'] for r in provenance}),
            original_source=str(raw_path.resolve()), original_sha256=_sha256(raw_path),
            knowledge_source=str(knowledge_path.resolve()), knowledge_sha256=_sha256(knowledge_path),
            missing_archive_images=0,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage every validated split before publishing the new directory.
    with tempfile.TemporaryDirectory(prefix='.knowledge-build-', dir=destination.parent) as staging:
        stage = Path(staging)
        (stage / 'pathology2').mkdir()
        (stage / 'provenance').mkdir()
        for split, (rows, provenance) in joined.items():
            output = stage / 'pathology2' / f'refpath_{split}.pth'
            torch.save(rows, output)
            with (stage / 'provenance' / f'{split}.jsonl').open('w') as stream:
                for row in provenance:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            manifest['splits'][split]['output_sha256'] = _sha256(output)
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        # Destination is required to be new; avoid clobbering an existing run.
        destination.mkdir()
        try:
            for item in stage.iterdir():
                os.rename(item, destination / item.name)
        except Exception:
            # Leave any published artifacts visible for inspection on filesystem errors.
            raise
    print(json.dumps({'output_root': str(destination),
                      'rows': {s: info['rows'] for s, info in manifest['splits'].items()}}, indent=2))


if __name__ == '__main__':
    main()
