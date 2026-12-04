from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
from uuid import uuid4
from PySide6.QtCore import QFile

from .grading import validate_key
from .session import Session
from .keys import key_label, load_key


def stamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid4().hex[:8]


def variant_folder(value):
    value = str(value or '').strip()
    if not value:
        return 'Default'
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', value).strip(' .')[:70] or 'Variant'
    if safe.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(10)), *(f'LPT{i}' for i in range(10))}:
        safe = '_' + safe
    return safe + '_' + hashlib.sha256(value.encode()).hexdigest()[:8]


class ArtifactStore:
    categories = {'key': 'Ключи ответов', 'result': 'Результаты'}

    def __init__(self, root):
        self.root = Path(root).resolve()

    def ensure(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for name in self.categories.values():
            directory = self.root / name
            if not directory.resolve().is_relative_to(self.root):
                raise OSError('Папка хранения находится вне корневого каталога')
            directory.mkdir(exist_ok=True)

    def folder(self, variant, kind='result'):
        self.ensure()
        folder = self.root / self.categories[kind] / variant_folder(variant)
        if not folder.resolve().is_relative_to(self.root):
            raise ValueError('Папка варианта находится вне хранилища')
        folder.mkdir(exist_ok=True)
        return folder

    def resolve(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root) or path.suffix.lower() != '.json' or not path.is_file():
            raise ValueError('Файл удалён, недоступен или находится вне хранилища. Обновите список.')
        return path

    def save_key(self, key):
        validate_key(key)
        saved = {}
        token = stamp()
        for variant, tasks in key['variants'].items():
            payload = deepcopy(key)
            payload.update(variants={variant: deepcopy(tasks)}, default_variant=variant)
            payload['base_title'] = str(key.get('base_title') or key.get('title') or 'Ключи ответов').strip() or 'Ключи ответов'
            payload['title'] = key_label(payload, variant)
            clean = lambda value: re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', str(value)).strip(' .') or 'Ключ'
            filename = f"{clean(payload['base_title'])[:45]} — вариант {clean(variant)[:20]}"
            path = self.folder(variant, 'key') / f'key_{filename}_{token}.json'
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(path)
            saved[variant] = str(path)
        return saved

    def delete_key(self, path):
        self.delete_artifact(path, 'key')

    def delete_result(self, path):
        self.delete_artifact(path, 'result')

    def delete_artifact(self, path, kind):
        path = self.resolve(path)
        if kind not in self.categories or not path.name.startswith(kind + '_'):
            raise ValueError('Выберите файл соответствующего типа')
        if not QFile.moveToTrash(str(path)):
            raise OSError('Не удалось переместить файл в корзину. Проверьте доступ к файлу.')

    def save_results(self, session):
        snapshot = session.snapshot()
        groups = {}
        for page in snapshot['pages']:
            variant = page.get('variant') or (session.key or {}).get('default_variant')
            groups.setdefault(variant, []).append(page)
        saved = []
        token = stamp()
        for variant, pages in groups.items():
            folder = self.folder(variant)
            assets = folder / 'assets' / token
            data = deepcopy(snapshot)
            data['pages'] = deepcopy(pages)
            if data.get('accuracy_reference'):
                identifiers = {f['id'] for p in pages for f in p['fields']}
                data['accuracy_reference']['fields'] = [f for f in data['accuracy_reference']['fields'] if f['id'] in identifiers]
            copied = {}
            for page in data['pages']:
                entries = [(page, ('original', 'replacements', 'aligned', 'preview'))]
                entries += [(field, ('original', 'cleaned')) for field in page['fields']]
                for entry, names in entries:
                    for name in names:
                        if not entry.get(name):
                            continue
                        source = (session.root / entry[name]).resolve()
                        if source.is_file():
                            if source not in copied:
                                assets.mkdir(parents=True, exist_ok=True)
                                destination = assets / (hashlib.sha256(str(source).encode()).hexdigest()[:20] + source.suffix)
                                shutil.copy2(source, destination)
                                copied[source] = destination
                            entry[name] = str(copied[source])
                        else:
                            entry[name] = str(source)
            path = folder / f'result_{token}.json'
            Session(data, session.root).save(path)
            saved.append(str(path))
        return saved

    def entries(self):
        self.ensure()
        result = []
        folders = []
        for category in self.categories.values():
            folders.extend((folder, category) for folder in (self.root / category).iterdir())
        folders.extend((folder, 'Ранее сохранённые') for folder in self.root.iterdir() if folder.name not in self.categories.values())
        for folder, category in sorted(folders, key=lambda item: (item[1], item[0].name.casefold())):
            if not folder.is_dir() or folder.is_symlink():
                continue
            files = []
            for path in sorted(folder.glob('*.json'), reverse=True):
                kind = 'key' if path.name.startswith('key_') else 'result' if path.name.startswith('result_') else None
                if kind and not path.is_symlink():
                    name = path.name
                    if kind == 'key':
                        try:
                            name = key_label(load_key(path))
                        except (OSError, ValueError, TypeError, KeyError, AttributeError):
                            pass
                    files.append(dict(name=name, path=str(path), kind=kind))
            if files:
                result.append(dict(name=folder.name, path=str(folder), files=files, category=category))
        return result
