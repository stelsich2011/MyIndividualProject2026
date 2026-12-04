import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from pathlib import Path
import tempfile
import time
from threading import Event
import unittest
from unittest.mock import patch

from PySide6.QtCore import QObject, QSettings, Qt, QPointF
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from oge_checker.qt_backend import Backend
from oge_checker.desktop import create_window
from oge_checker.session import Session
from test_grading import complete_data, all_sevens_key

QQuickStyle.setStyle('Basic')
app = QApplication.instance() or QApplication([])


class DesktopTests(unittest.TestCase):
    def test_explicit_transcription_confirmation_and_rejection(self):
        field = self.backend.session.data['pages'][0]['fields'][0]
        field.update(corrected_text=None, candidate='', status='ocr_error', transcription='7', transcription_requires_review=True)
        self.backend.field_id = field['id']
        self.backend.refresh()
        self.backend.confirmTranscription()
        self.assertEqual(field['corrected_text'], '7')
        self.assertTrue(field['reviewed'])
        self.assertEqual(field['status'], 'human_reviewed')
        self.assertTrue(field['correction_history'])
        field.update(transcription='8', transcription_requires_review=True)
        self.backend.rejectTranscription()
        from oge_checker.answers import field_value
        self.assertIsNone(field_value(field))
        self.assertIsNone(self.backend.session.snapshot()['pages'][0]['grading']['total'])

    def wait_worker(self):
        deadline = time.monotonic() + 10
        while self.backend.busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        self.backend.worker.wait(10000)
        app.processEvents()
        self.assertFalse(self.backend.busy)
        self.assertFalse(self.errors)

    def setUp(self):
        settings_folder = tempfile.TemporaryDirectory()
        self.addCleanup(settings_folder.cleanup)
        self.backend = Backend(QSettings(str(Path(settings_folder.name) / 'settings.ini'), QSettings.IniFormat), Path(settings_folder.name) / 'Saved_Data')
        self.backend.session = Session(complete_data(), Path('.'))
        self.backend.session.set_key(all_sevens_key())
        self.backend.page_number = 1
        self.backend.refresh()
        self.errors = []
        self.backend.error.connect(self.errors.append)

    def test_qml_window_and_controls_load(self):
        engine = create_window(app, self.backend)
        app.processEvents()
        root = engine.rootObjects()[0]
        self.assertEqual(root.objectName(), 'mainWindow')
        self.assertIsNotNone(root.findChild(QObject, 'answerEditor'))
        self.assertIsNotNone(root.findChild(QObject, 'pagesList'))
        self.assertIsNotNone(root.findChild(QObject, 'resultsList'))
        selector = root.findChild(QObject, 'answerTypeSelector')
        self.assertIsNotNone(selector)
        self.backend.setAnswerType('digits')
        app.processEvents()
        self.assertEqual(selector.property('currentValue'), 'digits')
        self.backend.session.dirty = False
        root.close()
        engine.deleteLater()
        app.processEvents()

    def test_edit_recalculates_and_next_field(self):
        self.backend.editField('8')
        self.assertEqual(self.backend.state['results'][0]['total'], '18')
        self.assertEqual(self.backend.session.data['pages'][0]['fields'][0]['corrected_text'], '8')
        self.backend.nextField()
        self.assertEqual(self.backend.field_id, '1:answer_02')

    def test_cell_type_selection_saves_key_and_preserves_recognized_text(self):
        field = self.backend.field()
        before = dict(field)
        self.backend.setAnswerType('digits')
        self.assertFalse(self.errors)
        self.assertEqual(self.backend.state['selected']['answerType'], 'digits')
        self.assertTrue(self.backend.state['selected']['canSetType'])
        self.assertEqual(field, before)
        self.assertTrue(Path(self.backend.activeKeyPath).is_file())
        self.assertEqual(Session(self.backend.session.snapshot(), self.backend.session.root).key['variants']['demo']['1']['format']['type'], 'digits')
        self.backend.setAnswerType('cyrillic')
        self.assertTrue(self.errors)
        self.assertEqual(self.backend.state['selected']['answerType'], 'digits')
        self.assertEqual(field, before)

    def test_fio_is_fixed_to_cyrillic_and_manual_text_is_validated(self):
        field = dict(id='1:surname', name='surname', label='Фамилия', candidate='ИВАН0В', raw_text='ИВАН0В', corrected_text=None, confidence=.8)
        self.backend.page()['fields'].append(field)
        self.backend.selectField('1:surname')
        self.assertEqual(self.backend.state['selected']['answerType'], 'cyrillic')
        self.assertFalse(self.backend.state['selected']['canSetType'])
        self.assertTrue(self.backend.state['selected']['warning'])
        self.backend.editField('IVANOV')
        self.assertIsNone(field['corrected_text'])
        self.backend.editField('СЕМЁНОВА-')
        self.backend.editField('СЕМЁНОВА-ПЕТРОВА')
        self.assertEqual(field['corrected_text'], 'СЕМЁНОВА-ПЕТРОВА')
        self.assertEqual(field['raw_text'], 'ИВАН0В')

    def test_report_cell_format_does_not_change_active_scan_key(self):
        self.backend.remember_key(all_sevens_key())
        active = self.backend.activeKeyPath
        report = self.backend.store.save_results(self.backend.session)[0]
        self.backend.openArtifact(report, 'result')
        self.wait_worker()
        self.backend.setAnswerType('digits')
        self.assertFalse(self.errors)
        self.assertEqual(self.backend.activeKeyPath, active)
        self.assertNotIn('format', self.backend.pending_key['variants']['demo']['1'])
        self.assertEqual(self.backend.session.key['variants']['demo']['1']['format']['type'], 'digits')

    def test_replacements_validate_before_application(self):
        self.backend.applyReplacements('1=8')
        self.assertEqual(self.backend.state['results'][0]['total'], '18')
        self.backend.applyReplacements('bad input')
        self.assertTrue(self.errors)
        self.assertEqual(self.backend.page()['replacement_answers'], {'1': '8'})

    def test_key_editor_round_trip_and_variants(self):
        self.backend.beginKeys()
        self.backend.setKeyName('Пробник по математике')
        self.backend.editKeyCell(0, 'answer', '007|-0,5')
        self.assertTrue(self.backend.applyKeys(False))
        self.assertEqual(self.backend.session.key['variants']['demo']['1']['accepted'], ['007', '-0,5'])
        self.assertTrue(self.backend.session.key['demo'])
        self.backend.addVariant('2')
        self.assertEqual(len(self.backend.key_rows), 38)
        self.backend.removeVariant('2')
        self.assertEqual(len(self.backend.key_rows), 19)
        self.assertTrue(self.backend.active_key_path)
        self.assertTrue(Path(self.backend.active_key_path).is_file())
        self.assertEqual(self.backend.state['activeKeyName'], 'Пробник по математике — вариант demo')
        self.backend.beginKeys()
        self.assertEqual(self.backend.keyName, 'Пробник по математике')

    def test_key_format_validation_reports_alternatives_and_lengths(self):
        self.assertEqual(self.backend.keyAnswerIssue('007|123', 'digits', 3, 3), '')
        self.assertIn('Альтернатива 2', self.backend.keyAnswerIssue('007|АБВ', 'digits', 0, 0))
        self.assertIn('не заполнен', self.backend.keyAnswerIssue('007|', 'digits', 0, 0))
        self.assertIn('Минимальная длина', self.backend.keyAnswerIssue('7', 'digits', 3, 0))
        self.assertIn('Максимальная длина', self.backend.keyAnswerIssue('007', 'digits', 0, 1))
        self.assertTrue(self.backend.keyAnswerIssue('АБ', 'cyrillic', 3, 2))
        self.backend.beginKeys()
        self.assertEqual(self.backend.keyVisibleRows[6]['maxLength'], 1)

    def test_reset_key_formats_keeps_answers_and_weights(self):
        self.backend.beginKeys()
        self.backend.selectKeySubject('informatics')
        index = next(i for i, row in enumerate(self.backend.key_rows) if row['number'] == '7')
        self.backend.editKeyCell(index, 'answer', 'АБВГ')
        self.backend.editKeyCell(index, 'points', '2')
        self.backend.editKeyCell(index, 'type', 'mixed')
        self.backend.resetKeyFormats()
        row = self.backend.key_rows[index]
        self.assertEqual(row['answer'], 'АБВГ')
        self.assertEqual(row['points'], '2')
        self.assertEqual(row['type'], 'cyrillic')
        self.assertFalse(row['manual'])

    def test_key_editor_highlights_bad_answer_as_text_changes(self):
        self.backend.beginKeys()
        engine = create_window(app, self.backend)
        root = engine.rootObjects()[0]
        messages = []
        engine.warnings.connect(lambda warnings: messages.extend(w.toString() for w in warnings))
        dialog = root.findChild(QObject, 'keyEditorDialog')
        dialog.setProperty('visible', True)
        for _ in range(5):
            app.processEvents()
        def find_visual(name):
            items = [dialog.property('contentItem')]
            while items:
                item = items.pop()
                if item.objectName() == name:
                    return item
                items.extend(item.childItems())
        answer = find_visual('keyAnswer_0')
        hint = find_visual('keyFormatIssue_0')
        self.assertIsNotNone(answer)
        self.assertFalse(answer.property('invalid'))
        answer.setProperty('text', 'АБВ')
        app.processEvents()
        self.assertTrue(answer.property('invalid'))
        self.assertIn('Ожидается', hint.property('text'))
        answer.setProperty('text', '7')
        app.processEvents()
        self.assertFalse(answer.property('invalid'))
        self.assertFalse(hint.property('visible'))
        self.assertFalse(messages)
        dialog.setProperty('visible', False)
        self.backend.session.dirty = False
        root.close()
        engine.deleteLater()
        app.processEvents()

    def test_key_save_locates_error_in_another_variant(self):
        self.backend.beginKeys()
        self.backend.addVariant('2')
        for i, row in enumerate(self.backend.key_rows):
            if row['variant'] == '2':
                self.backend.editKeyCell(i, 'answer', '7')
        bad_index = next(i for i, row in enumerate(self.backend.key_rows) if row['variant'] == '2')
        self.backend.editKeyCell(bad_index, 'answer', 'АБВ')
        self.backend.selectKeyVariant('demo')
        locations = []
        self.backend.keyInvalid.connect(locations.append)
        self.assertFalse(self.backend.applyKeys(False))
        self.assertEqual(self.backend.keyVariant, '2')
        self.assertEqual(locations, [0])
        self.assertIn('задание 1', self.errors[-1])
        self.assertEqual(self.backend.keyVisibleRows[0]['answer'], 'АБВ')

    def test_library_selection_report_switch_and_scan_key_are_independent(self):
        self.backend.remember_key(all_sevens_key())
        original = self.backend.session
        result = self.backend.store.save_results(original)[0]
        self.backend.refreshLibrary()
        key = all_sevens_key()
        key['variants']['demo']['1']['accepted'] = ['8']
        selected = self.backend.store.save_key(key)['demo']
        self.backend.openArtifact(result, 'result')
        self.wait_worker()
        self.assertTrue(self.backend.viewing_result)
        self.backend.openArtifact(selected, 'key')
        self.assertEqual(self.backend.session.key['variants']['demo']['1']['accepted'], ['7'])
        self.assertEqual(self.backend.pending_key['variants']['demo']['1']['accepted'], ['8'])
        with patch('oge_checker.qt_backend.PdfWorker.start'):
            self.backend.start_worker(Path('scan.pdf'), Path('unused'), [1])
            self.assertEqual(self.backend.worker.key['variants']['demo']['1']['accepted'], ['8'])
            self.assertEqual(self.backend.worker.key['default_variant'], 'demo')
            self.backend._busy = False
        self.backend.resumeWorkspace()
        self.assertIs(self.backend.session, original)
        self.assertFalse(self.backend.viewing_result)
        restored = Backend(self.backend.settings, self.backend.store.root)
        self.assertEqual(restored.activeKeyPath, selected)
        Path(selected).unlink()
        self.backend.start_worker(Path('scan.pdf'), Path('unused'), [1])
        self.assertFalse(self.backend.busy)
        self.assertIn('удалён', self.errors[-1])

    def test_scan_requires_key_and_tabbed_resizable_sidebar_loads(self):
        self.backend.start_worker(Path('scan.pdf'), Path('unused'), [1])
        self.assertFalse(self.backend.busy)
        self.assertIn('ключ', self.errors[-1])
        self.backend.remember_key(all_sevens_key())
        self.backend.store.save_results(self.backend.session)
        self.backend.refreshLibrary()
        self.assertEqual(self.backend.library_model.rowCount(), 1)
        self.assertEqual(self.backend.saved_results_model.rowCount(), 1)
        self.assertFalse(self.backend.library_model.hasChildren(self.backend.library_model.index(0, 0)))
        engine = create_window(app, self.backend)
        messages = []
        engine.warnings.connect(lambda warnings: messages.extend(w.toString() for w in warnings))
        for _ in range(5):
            app.processEvents()
        root = engine.rootObjects()[0]
        self.backend.resultOpened.emit()
        app.processEvents()
        self.assertIsNotNone(root.findChild(QObject, 'resultsTable'))
        library_tabs = root.findChild(QObject, 'libraryTabs')
        self.assertEqual(library_tabs.property('count'), 2)
        self.assertEqual(root.findChild(QObject, 'savedResultsList').property('count'), 1)
        self.assertEqual(root.findChild(QObject, 'keysList').property('count'), 1)
        library_tabs.setProperty('currentIndex', 1)
        app.processEvents()
        self.assertEqual(library_tabs.property('currentIndex'), 1)
        for name, orientation in (('workspaceSplit', Qt.Horizontal), ('sidebarSplit', Qt.Vertical)):
            splitter = root.findChild(QObject, name)
            self.assertIsNotNone(splitter)
            self.assertEqual(splitter.property('orientation'), orientation)
        sidebar = root.findChild(QObject, 'sidebarSplit')
        workspace_split = root.findChild(QObject, 'workspaceSplit')
        width = sidebar.width()
        handle = workspace_split.mapToScene(QPointF(sidebar.x() + width + 5, 80)).toPoint()
        QTest.mousePress(root, Qt.LeftButton, Qt.NoModifier, handle)
        QTest.mouseMove(root, handle + QPointF(60, 0).toPoint(), 20)
        QTest.mouseRelease(root, Qt.LeftButton, Qt.NoModifier, handle + QPointF(60, 0).toPoint())
        app.processEvents()
        self.assertGreater(sidebar.width(), width + 30)
        artifacts = root.findChild(QObject, 'savedArtifactsPane')
        height = artifacts.height()
        handle = sidebar.mapToScene(QPointF(80, artifacts.y() + height + 5)).toPoint()
        QTest.mousePress(root, Qt.LeftButton, Qt.NoModifier, handle)
        QTest.mouseMove(root, handle + QPointF(0, -55).toPoint(), 20)
        QTest.mouseRelease(root, Qt.LeftButton, Qt.NoModifier, handle + QPointF(0, -55).toPoint())
        app.processEvents()
        self.assertLess(artifacts.height(), height - 25)
        self.backend.setDarkTheme(False)
        app.processEvents()
        self.assertFalse(messages)
        self.backend.session.dirty = False
        root.close()
        engine.deleteLater()
        app.processEvents()

    def test_deleting_active_key_preserves_result_and_clears_selection(self):
        self.backend.remember_key(all_sevens_key())
        active_path = Path(self.backend.activeKeyPath)
        reports = self.backend.store.save_results(self.backend.session)
        original_key = self.backend.session.key
        def trash(path):
            Path(path).unlink()
            return True
        with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.No):
            self.backend.deleteKey(str(active_path))
        self.assertTrue(active_path.exists())
        with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.Yes), \
                patch('oge_checker.storage.QFile.moveToTrash', side_effect=trash):
            self.backend.deleteKey(str(active_path))
        self.assertFalse(active_path.exists())
        self.assertIsNone(self.backend.pending_key)
        self.assertEqual(self.backend.activeKeyPath, '')
        self.assertIs(self.backend.session.key, original_key)
        self.assertTrue(Path(reports[0]).exists())
        self.assertFalse(self.backend.settings.contains('library/activeKey'))
        self.backend.start_worker(Path('scan.pdf'), Path('unused'), [1])
        self.assertFalse(self.backend.busy)

    def test_trash_failure_and_result_deletion_leave_key_active(self):
        self.backend.remember_key(all_sevens_key())
        path = self.backend.activeKeyPath
        with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.Yes), \
                patch('oge_checker.storage.QFile.moveToTrash', return_value=False):
            self.backend.deleteKey(path)
        self.assertTrue(Path(path).exists())
        self.assertEqual(self.backend.activeKeyPath, path)
        report = self.backend.store.save_results(self.backend.session)[0]
        self.backend.deleteKey(report)
        self.assertTrue(Path(report).exists())
        self.assertEqual(len(self.errors), 2)

    def test_deleting_open_result_restores_workspace_and_preserves_key(self):
        self.backend.remember_key(all_sevens_key())
        workspace = self.backend.session
        workspace.dirty = True
        key_path = self.backend.activeKeyPath
        report, = self.backend.store.save_results(workspace)
        self.backend.openArtifact(report, 'result')
        self.wait_worker()
        self.assertEqual(self.backend.activeResultPath, report)
        self.backend.session.dirty = True
        with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.No):
            self.backend.deleteResult(report)
        self.assertTrue(Path(report).exists())
        self.assertTrue(self.backend.viewing_result)
        with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.Yes), \
                patch('oge_checker.storage.QFile.moveToTrash', return_value=False):
            self.backend.deleteResult(report)
        self.assertTrue(self.backend.viewing_result)
        self.assertTrue(self.backend.session.dirty)
        self.assertTrue(Path(report).exists())
        self.errors.clear()
        def trash(path):
            Path(path).unlink()
            return True
        with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.Yes), \
                patch('oge_checker.storage.QFile.moveToTrash', side_effect=trash):
            self.backend.deleteResult(report)
        self.assertFalse(Path(report).exists())
        self.assertFalse(self.backend.viewing_result)
        self.assertIs(self.backend.session, workspace)
        self.assertTrue(workspace.dirty)
        self.assertEqual(self.backend.activeKeyPath, key_path)
        self.assertTrue(Path(key_path).exists())
        self.assertEqual(self.backend.saved_results_model.rowCount(), 0)
        self.assertFalse(self.errors)

    def test_deleting_other_result_preserves_current_report_and_handles_missing_files(self):
        self.backend.remember_key(all_sevens_key())
        first = self.backend.store.save_results(self.backend.session)[0]
        second = self.backend.store.save_results(self.backend.session)[0]
        self.backend.openArtifact(first, 'result')
        self.wait_worker()
        current = self.backend.session
        def trash(path):
            Path(path).unlink()
            return True
        with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.Yes), \
                patch('oge_checker.storage.QFile.moveToTrash', side_effect=trash):
            self.backend.deleteResult(second)
        self.assertIs(self.backend.session, current)
        self.assertTrue(self.backend.viewing_result)
        self.assertEqual(self.backend.activeResultPath, first)
        self.backend.deleteResult(second)
        self.assertIn('удалён', self.errors[-1])
        self.backend.deleteResult(self.backend.activeKeyPath)
        self.assertEqual(len(self.errors), 2)
        self.assertTrue(Path(first).exists())

    def test_results_table_matches_grades_and_updates_after_edit(self):
        model = self.backend.results_model
        self.assertEqual(model.columnCount(), 22)
        self.assertEqual(model.rowCount(), 3)
        self.assertEqual(model.item(0, 1).text(), '1')
        self.assertEqual(model.item(0, 20).text(), '19')
        self.assertEqual(model.item(1, 1).text(), '1')
        self.assertEqual(model.item(2, 1).text(), '100.0%')
        self.backend.editField('8')
        self.assertEqual(model.item(0, 1).text(), '0')
        self.assertEqual(model.item(0, 20).text(), '18')
        self.assertEqual(model.item(1, 1).text(), '0')
        self.backend.session.data['pages'][0]['status'] = 'needs_review'
        self.backend.refresh()
        self.assertEqual(model.item(0, 20).text(), '—')

    def test_close_from_report_protects_unsaved_workspace(self):
        original = self.backend.session
        self.backend.editField('8')
        path = self.backend.store.save_results(original)[0]
        self.backend.openArtifact(path, 'result')
        self.wait_worker()
        self.assertTrue(self.backend.viewing_result)
        self.backend.editField('9')
        with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.Cancel):
            self.assertFalse(self.backend.canLeave())
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'workspace.json'
            report_destination = Path(temp) / 'report.json'
            with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.Save), \
                    patch('oge_checker.qt_backend.QFileDialog.getSaveFileName', side_effect=[(str(report_destination), ''), (str(destination), '')]):
                self.assertTrue(self.backend.canLeave())
            self.assertEqual(Session.open(destination).data['pages'][0]['fields'][0]['corrected_text'], '8')
            self.assertEqual(Session.open(report_destination).data['pages'][0]['fields'][0]['corrected_text'], '9')
        self.backend.resumeWorkspace()
        self.assertIs(self.backend.session, original)

    def test_save_cancel_and_close_cancel_preserve_dirty(self):
        with patch('oge_checker.qt_backend.QFileDialog.getSaveFileName', return_value=('', '')):
            self.assertFalse(self.backend.saveProject())
            self.assertTrue(self.backend.session.dirty)
        with patch('oge_checker.qt_backend.QMessageBox.question', return_value=QMessageBox.Cancel):
            self.assertFalse(self.backend.canLeave())

    def test_project_save_reopen_and_excel(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'project.json'
            self.backend.editField('007')
            with patch('oge_checker.qt_backend.QFileDialog.getSaveFileName', return_value=(str(path), '')):
                self.assertTrue(self.backend.saveProject())
            self.wait_worker()
            other = Backend()
            self.assertTrue(other.openPath(str(path)))
            self.assertEqual(other.state['selected']['value'], '007')
            other.session.export_excel(Path(temp) / 'results.xlsx')
            self.assertTrue((Path(temp) / 'results.xlsx').is_file())

    def test_subject_variants_count_and_format_validation(self):
        self.backend.beginKeys()
        self.backend.editKeyCell(0, 'answer', '007')
        self.backend.setTaskCount(10)
        self.backend.setTaskCount(11)
        self.assertEqual(self.backend.keySummary['count'], 11)
        self.assertEqual(self.backend.keyVisibleRows[0]['answer'], '007')
        self.backend.addVariant('2')
        self.backend.setTaskCount(10)
        self.backend.selectKeyVariant('demo')
        self.assertEqual(self.backend.keySummary['count'], 11)
        for index, row in enumerate(self.backend.key_rows):
            if not row['answer']:
                self.backend.editKeyCell(index, 'answer', '7')
        self.assertTrue(self.backend.applyKeys(False))
        self.backend.setVariant('demo', False)
        self.assertEqual(self.backend.format_for('answer_01')['type'], 'decimal')
        self.backend.session.key['variants']['demo']['1']['format'] = dict(type='digits', max_length=2)
        self.backend.editField('А07')
        self.assertIn('Ожидается', self.backend.state['selected']['warning'])
        self.backend.beginKeys()
        self.backend.selectKeySubject('chemistry')
        self.assertEqual(self.backend.keyVisibleRows[0]['answer'], '007')
        self.assertEqual(self.backend.keyVisibleRows[0]['type'], 'digits')
        self.assertEqual(self.backend.keySummary['fullMaximum'], 38)

    def test_progress_theme_duplicates_and_error_recovery(self):
        engine = create_window(app, self.backend)
        root = engine.rootObjects()[0]
        progress = root.findChild(QObject, 'progressWindow')
        self.assertIsNotNone(progress)
        released = Event()
        try:
            self.assertTrue(self.backend.run_operation('test', 'Проверка…', lambda: released.wait(10)))
            app.processEvents()
            self.assertTrue(progress.property('visible'))
            self.assertEqual(progress.property('color'), root.property('surfaceColor'))
            self.assertFalse(self.backend.run_operation('test', 'Дубль', lambda: self.fail('Duplicate operation')))
            self.backend.setDarkTheme(not self.backend.darkTheme)
            app.processEvents()
            self.assertEqual(progress.property('color'), root.property('surfaceColor'))
        finally:
            released.set()
            self.wait_worker()
            self.backend.session.dirty = False
            root.close()
            engine.deleteLater()
            app.processEvents()
        def fail():
            raise ValueError('Ошибка экспорта')
        self.backend.run_operation('export', 'Excel…', fail)
        self.backend.worker.wait(10000)
        app.processEvents()
        self.assertFalse(self.backend.busy)
        self.assertEqual(self.errors, ['Ошибка экспорта'])

    def test_failed_page_retains_reason(self):
        self.backend.session.data['pages'].append(dict(page=36, status='needs_review', fields=[], error='Missing markers'))
        self.backend.selectPage(36)
        self.assertEqual(self.backend.state['pageError'], 'Missing markers')
        self.assertEqual(self.backend.state['results'][1]['total'], '—')

    def test_theme_persists_without_changing_project(self):
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'settings.ini')
            first = Backend(QSettings(path, QSettings.IniFormat))
            self.assertTrue(first.darkTheme)
            first.setDarkTheme(False)
            second = Backend(QSettings(path, QSettings.IniFormat))
            self.assertFalse(second.darkTheme)
            second.setDarkTheme(True)
            self.assertTrue(Backend(QSettings(path, QSettings.IniFormat)).darkTheme)

    def test_qml_reacts_to_theme_switch(self):
        with tempfile.TemporaryDirectory() as temp:
            backend = Backend(QSettings(str(Path(temp) / 'theme.ini'), QSettings.IniFormat))
            engine = create_window(app, backend)
            root = engine.rootObjects()[0]
            app.processEvents()
            dark = root.property('backgroundColor')
            toggle = root.findChild(QObject, 'themeToggle')
            self.assertIsNotNone(toggle)
            backend.setDarkTheme(False)
            app.processEvents()
            self.assertNotEqual(root.property('backgroundColor'), dark)
            backend.setDarkTheme(True)
            app.processEvents()
            self.assertEqual(root.property('backgroundColor'), dark)
            root.close()
            engine.deleteLater()
            app.processEvents()

    @unittest.skipUnless(Path('data/raw/full_pdf.pdf').exists(), 'Local dataset required')
    def test_pdf_worker_keeps_event_loop_responsive(self):
        with tempfile.TemporaryDirectory() as temp:
            self.backend.remember_key(all_sevens_key())
            self.backend.start_worker(Path('data/raw/full_pdf.pdf'), Path(temp) / 'project', [1])
            deadline = time.monotonic() + 60
            ticks = 0
            while self.backend.busy and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(.01)
                ticks += 1
            self.backend.worker.wait(10000)
            app.processEvents()
            self.assertFalse(self.backend.busy)
            self.assertFalse(self.errors)
            self.assertGreater(ticks, 2)
            self.assertEqual(len(self.backend.page()['fields']), 23)
            saved = [f for group in self.backend.store.entries() for f in group['files'] if f['kind'] == 'result']
            self.assertEqual(len(saved), 1)
            loaded = Session.open(saved[0]['path'])
            self.assertEqual(len(loaded.data['pages'][0]['fields']), 23)
