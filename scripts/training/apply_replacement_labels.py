import argparse
import json
from pathlib import Path

from handwriting_data import assign_splits, read_jsonl, validate_rows, write_jsonl


def main():
    parser = argparse.ArgumentParser(description='Apply visually reviewed replacement blocks, preserving user labels.')
    parser.add_argument('--dataset', type=Path, default=Path('data/processed/handwriting/annotations.jsonl'))
    parser.add_argument('--audit', type=Path, default=Path('data/processed/handwriting/visual_replacements_complete.json'))
    args = parser.parse_args()
    pages = json.loads(args.audit.read_text(encoding='utf-8'))['pages']
    rows = read_jsonl(args.dataset)
    for row in rows:
        if row.get('kind') != 'block' or row['page_id'] not in pages:
            continue
        entries = pages[row['page_id']]
        slots = set()
        for entry in entries:
            slot = entry['row'], entry['side']
            if slot in slots or slot[0] not in range(3) or slot[1] not in range(2):
                raise ValueError('Invalid or duplicate replacement position: ' + row['id'])
            slots.add(slot)
            if any(entry[key] is not None and not isinstance(entry[key], str) for key in ('number', 'answer')):
                raise ValueError('Replacement labels must be strings or null')
        row.update(replacement_labels=entries, replacement_reviewed=True, replacement_label_source=str(args.audit))
        if row['status'] != 'reviewed':
            ambiguous = any(entry[key] is None for entry in entries for key in ('number', 'answer'))
            text = None if ambiguous else '\n'.join(entry['number'] + '=' + entry['answer'] for entry in entries)
            row.update(status='ambiguous' if ambiguous else 'visual', text=text, label_source=str(args.audit))
    assign_splits(rows)
    validate_rows(rows)
    write_jsonl(args.dataset, rows)
    print(json.dumps(dict(reviewed_blocks=sum(bool(r.get('replacement_reviewed')) for r in rows)), ensure_ascii=False))


if __name__ == '__main__':
    main()
