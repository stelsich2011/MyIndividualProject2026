from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from oge_checker.keys import load_key, key_label
from oge_checker.session import Session
from oge_checker.storage import ArtifactStore, variant_folder
from test_grading import all_sevens_key, complete_data


class StorageTests(unittest.TestCase):
    def test_categories_are_created_and_legacy_files_remain_accessible(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old_folder = root / 'old_variant'
            old_folder.mkdir()
            old_key = old_folder / 'key_legacy.json'
            old_key.write_text(json.dumps(all_sevens_key()), encoding='utf-8')
            old_result = old_folder / 'result_legacy.json'
            Session(complete_data(), root).save(old_result)
            original_key, original_result = old_key.read_bytes(), old_result.read_bytes()
            store = ArtifactStore(root)
            store.ensure()
            for name in ('Ключи ответов', 'Результаты'):
                self.assertTrue((root / name).is_dir())
            entries = store.entries()
            self.assertEqual(entries[0]['category'], 'Ранее сохранённые')
            self.assertEqual(len(entries[0]['files']), 2)
            self.assertEqual(load_key(store.resolve(old_key)), all_sevens_key())
            self.assertEqual(Session.open(store.resolve(old_result)).data['source_id'], 'test')
            self.assertEqual(old_key.read_bytes(), original_key)
            self.assertEqual(old_result.read_bytes(), original_result)

    def test_custom_key_names_include_variant_without_duplicate_suffix(self):
        with tempfile.TemporaryDirectory() as temp:
            store = ArtifactStore(temp)
            key = all_sevens_key()
            key.update(title='Пробник: математика / ноябрь', base_title='Пробник: математика / ноябрь')
            key['variants'] = {'2': key['variants']['demo']}
            key['default_variant'] = '2'
            first = Path(store.save_key(key)['2'])
            loaded = load_key(first)
            expected = 'Пробник: математика / ноябрь — вариант 2'
            self.assertEqual(loaded['title'], expected)
            self.assertEqual(key_label(loaded), expected)
            self.assertIn('вариант 2', first.name)
            self.assertNotIn(':', first.name)
            second = store.save_key(loaded)['2']
            self.assertEqual(load_key(second)['title'], expected)
            self.assertEqual(store.entries()[0]['files'][0]['name'], expected)

    def test_keys_are_split_by_variant_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            store = ArtifactStore(temp)
            key = all_sevens_key()
            key['variants']['../CON:*'] = deepcopy(key['variants']['demo'])
            before = deepcopy(key)
            saved = store.save_key(key)
            again = store.save_key(key)
            self.assertEqual(key, before)
            for variant, filename in saved.items():
                path = Path(filename)
                self.assertEqual(path.parent.parent, Path(temp) / 'Ключи ответов')
                self.assertEqual(load_key(path)['default_variant'], variant)
                self.assertEqual(list(load_key(path)['variants']), [variant])
                self.assertNotEqual(filename, again[variant])
            self.assertEqual(len(store.entries()), 2)
            self.assertNotEqual(variant_folder('A/B'), variant_folder('A?B'))
            self.assertNotEqual(variant_folder('A'), variant_folder('a'))
            self.assertEqual(variant_folder(None), 'Default')

    def test_results_copy_assets_filter_reference_and_keep_grades(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'input'
            (source / 'images').mkdir(parents=True)
            for name in ('crop.png', 'cleaned.png', 'scan.png', 'changes.png'):
                (source / 'images' / name).write_bytes(b'original image')
            store = ArtifactStore(root / 'Saved_Data')
            data = complete_data()
            other = deepcopy(data['pages'][0])
            other.update(page=2, variant='2')
            for field in other['fields']:
                field['id'] = field['id'].replace('1:', '2:')
            data['pages'].append(other)
            key = all_sevens_key()
            key['variants']['2'] = deepcopy(key['variants']['demo'])
            session = Session(data, source)
            session.set_key(key)
            session.reference = dict(source_id='test', fields=[dict(id='1:answer_01', corrected_text='7', reviewed=True),
                                                             dict(id='2:answer_01', corrected_text='7', reviewed=True)])
            before = session.snapshot()
            saved = store.save_results(session)
            self.assertEqual(session.snapshot(), before)
            self.assertEqual(len(saved), 2)
            for path in source.rglob('*.png'):
                path.unlink()
            for filename in saved:
                loaded = Session.open(filename)
                self.assertEqual(len(loaded.data['pages']), 1)
                self.assertEqual(loaded.snapshot()['pages'][0]['grading']['total'], 19)
                self.assertEqual(loaded.metrics()['reviewed_fields'], 1)
                field = loaded.data['pages'][0]['fields'][0]
                self.assertEqual((loaded.root / field['original']).read_bytes(), b'original image')
                self.assertTrue((loaded.root / loaded.data['pages'][0]['replacements']).is_file())

    def test_missing_variants_use_default_and_deleted_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            store = ArtifactStore(temp)
            result = Path(store.save_results(Session(complete_data(), Path(temp)))[0])
            self.assertEqual(result.parent.name, 'Default')
            self.assertEqual(result.parent.parent.name, 'Результаты')
            self.assertEqual(store.resolve(result), result)
            result.unlink()
            with self.assertRaises(ValueError):
                store.resolve(result)
            with self.assertRaises(ValueError):
                store.resolve(Path(temp).parent / 'outside.json')

    def test_unwritable_root_reports_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'file'
            root.write_text('occupied')
            with self.assertRaises(OSError):
                ArtifactStore(root).save_key(all_sevens_key())
