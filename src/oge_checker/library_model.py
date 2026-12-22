from datetime import datetime
from pathlib import Path
import re

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItem, QStandardItemModel


class LibraryModel(QStandardItemModel):
    roles = {int(Qt.UserRole) + 1: b'nodeName', int(Qt.UserRole) + 2: b'nodePath', int(Qt.UserRole) + 3: b'nodeKind', int(Qt.UserRole) + 4: b'nodeDetails'}

    def roleNames(self):
        return dict(super().roleNames()) | self.roles

    def make_item(self, name, path, kind, details):
        item = QStandardItem(name)
        for role, value in zip(self.roles, (name, path, kind, details)):
            item.setData(value, role)
        item.setEditable(False)
        return item

    def reload(self, entries, kind):
        self.clear()
        files = []
        for entry in entries:
            variant = re.sub(r'_[0-9a-f]{8}$', '', entry['name'])
            variant = 'Общий' if variant == 'Default' else variant
            for file in entry['files']:
                if file['kind'] != kind:
                    continue
                try:
                    modified = Path(file['path']).stat().st_mtime
                except OSError:
                    continue
                date = datetime.fromtimestamp(modified).strftime('%d.%m.%Y %H:%M:%S')
                name = file['name'] if kind == 'key' else f'Проверка от {date}'
                files.append((modified, self.make_item(name, file['path'], kind, f'Вариант: {variant} · {date}')))
        for _, item in sorted(files, key=lambda value: value[0], reverse=True):
            self.appendRow(item)
