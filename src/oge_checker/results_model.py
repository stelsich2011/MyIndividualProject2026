from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItem, QStandardItemModel


class ResultsModel(QStandardItemModel):
    def roleNames(self):
        return dict(super().roleNames()) | {int(Qt.UserRole) + 1: b'pageNumber'}

    def reload(self, records, key, numbers):
        self.clear()
        self.setHorizontalHeaderLabels(['ФИО'] + [str(n) for n in numbers] + ['Сумма баллов', 'Оценка'])
        statistics = {n: [0, 0] for n in numbers}
        for record in records:
            score = record['score']
            tasks = {t['number']: t for t in score.get('tasks', [])}
            assigned = (key or {}).get('variants', {}).get(record['variant'], {})
            values = [record['name']] + [tasks.get(n, {}).get('points') for n in numbers] + [score.get('total'), score.get('grade')]
            self.add_values(values, record['page'], score.get('status', 'Ключи не загружены'))
            for n in numbers:
                statistics[n][1] += str(n) in assigned
                task = tasks.get(n, {})
                statistics[n][0] += task.get('points') is not None and task.get('points') == task.get('maximum')
        if records:
            self.add_values(['Решили полностью, чел.'] + [statistics[n][0] for n in numbers], 0, 'Ученики, набравшие максимальный балл за задание')
            self.add_values(['Решили полностью, %'] + [f'{statistics[n][0]/statistics[n][1]:.1%}' if statistics[n][1] else None for n in numbers], 0,
                            'Доля среди учеников, которым назначено задание')

    def add_values(self, values, page, status):
        items = []
        for value in values + [None] * (self.columnCount() - len(values)):
            item = QStandardItem('—' if value is None else str(value))
            item.setData(page, int(Qt.UserRole) + 1)
            item.setToolTip(status)
            item.setEditable(False)
            items.append(item)
        self.appendRow(items)
