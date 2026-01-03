# -*- coding: utf-8 -*-
"""
Скрипт для визуализации результатов обучения моделей
Создает графики loss и accuracy для всех моделей
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pickle
from config import *

# Настройка шрифтов для кириллицы
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

# Попытка использовать шрифт с поддержкой кириллицы
try:
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
except:
    pass


class ResultsVisualizer:
    """Класс для визуализации результатов обучения"""

    def __init__(self):
        self.models = {
            'BERT (frozen)': 'bert_frozen',
            'BERT (fine-tuned)': 'bert_finetuned',
            'Stacked LSTM': 'lstm_stacked',
            'Bidirectional LSTM': 'lstm_bidirectional'
        }
        self.histories = {}
        self.results = {}

    def load_histories(self):
        """Загрузка истории обучения для всех моделей"""
        print("Загрузка истории обучения...")

        for model_name, model_key in self.models.items():
            history_file = os.path.join(LOGS_DIR, f'{model_key}_history.json')

            if os.path.exists(history_file):
                with open(history_file, 'r', encoding='utf-8') as f:
                    self.histories[model_name] = json.load(f)
                print(f"  Загружено: {model_name}")
            else:
                print(f"  Не найдено: {model_name}")

    def load_results(self):
        """Загрузка результатов оценки для всех моделей"""
        print("\nЗагрузка результатов оценки...")

        for model_name, model_key in self.models.items():
            results_file = os.path.join(LOGS_DIR, f'{model_key}_results.json')

            if os.path.exists(results_file):
                with open(results_file, 'r', encoding='utf-8') as f:
                    self.results[model_name] = json.load(f)
                print(f"  Загружено: {model_name}")
            else:
                print(f"  Не найдено: {model_name}")

    def plot_training_curves(self, model_name, history, save_path):
        """
        Построение графиков обучения для одной модели
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=PLOT_FIGSIZE)

        epochs = range(1, len(history['train_loss']) + 1)

        # График Loss
        ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title(f'{model_name} - Loss', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # График Accuracy
        ax2.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
        ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title(f'{model_name} - Accuracy', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches='tight')
        plt.close()

        print(f"  Сохранен график: {save_path}")

    def plot_all_training_curves(self):
        """Построение графиков обучения для всех моделей"""
        print("\nПостроение графиков обучения...")

        for model_name, history in self.histories.items():
            save_path = os.path.join(PLOTS_DIR, f'{self.models[model_name]}_training.png')
            self.plot_training_curves(model_name, history, save_path)

    def plot_comparison(self):
        """Сравнительные графики для всех моделей"""
        print("\nПостроение сравнительных графиков...")

        if not self.histories:
            print("  Нет данных для построения графиков")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=PLOT_FIGSIZE)

        colors = ['b', 'r', 'g', 'm']

        for idx, (model_name, history) in enumerate(self.histories.items()):
            epochs = range(1, len(history['val_loss']) + 1)
            color = colors[idx % len(colors)]

            # Validation Loss
            ax1.plot(epochs, history['val_loss'], f'{color}-',
                    label=model_name, linewidth=2, alpha=0.7)

            # Validation Accuracy
            ax2.plot(epochs, history['val_acc'], f'{color}-',
                    label=model_name, linewidth=2, alpha=0.7)

        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Validation Loss', fontsize=12)
        ax1.set_title('Comparison: Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Validation Accuracy', fontsize=12)
        ax2.set_title('Comparison: Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(PLOTS_DIR, 'comparison_training.png')
        plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches='tight')
        plt.close()

        print(f"  Сохранен график: {save_path}")

    def plot_metrics_comparison(self):
        """Сравнение метрик на тестовой выборке"""
        print("\nПостроение графика сравнения метрик...")

        if not self.results:
            print("  Нет результатов для построения графика")
            return

        metrics = ['accuracy', 'precision', 'recall', 'f1']
        x = np.arange(len(metrics))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))

        for idx, (model_name, results) in enumerate(self.results.items()):
            values = [results.get(metric, 0) for metric in metrics]
            ax.bar(x + idx * width, values, width, label=model_name, alpha=0.8)

        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Comparison: Test Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
        ax.legend(fontsize=10)
        ax.grid(True, axis='y', alpha=0.3)
        ax.set_ylim([0, 1.1])

        # Добавляем значения на столбцы
        for idx, (model_name, results) in enumerate(self.results.items()):
            values = [results.get(metric, 0) for metric in metrics]
            for i, v in enumerate(values):
                ax.text(i + idx * width, v + 0.02, f'{v:.3f}',
                       ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        save_path = os.path.join(PLOTS_DIR, 'metrics_comparison.png')
        plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches='tight')
        plt.close()

        print(f"  Сохранен график: {save_path}")

    def create_results_table(self):
        """Создание таблицы с результатами"""
        print("\nСоздание таблицы результатов...")

        if not self.results:
            print("  Нет результатов для создания таблицы")
            return

        table_file = os.path.join(RESULTS_DIR, 'results_table.txt')

        with open(table_file, 'w', encoding='utf-8') as f:
            f.write("=" * 100 + "\n")
            f.write("СРАВНЕНИЕ РЕЗУЛЬТАТОВ МОДЕЛЕЙ\n")
            f.write("=" * 100 + "\n\n")

            # Заголовок таблицы
            f.write(f"{'Модель':<25} {'Accuracy':>12} {'Precision':>12} {'Recall':>12} {'F1-Score':>12}\n")
            f.write("-" * 100 + "\n")

            # Данные
            for model_name, results in self.results.items():
                f.write(f"{model_name:<25} ")
                f.write(f"{results['accuracy']:>12.4f} ")
                f.write(f"{results['precision']:>12.4f} ")
                f.write(f"{results['recall']:>12.4f} ")
                f.write(f"{results['f1']:>12.4f}\n")

            f.write("=" * 100 + "\n")

            # Лучшая модель
            best_model = max(self.results.items(), key=lambda x: x[1]['accuracy'])
            f.write(f"\nЛучшая модель по accuracy: {best_model[0]}\n")
            f.write(f"Accuracy: {best_model[1]['accuracy']:.4f}\n")

        print(f"  Сохранена таблица: {table_file}")

        # Вывод в консоль
        print("\n" + "=" * 100)
        print("СРАВНЕНИЕ РЕЗУЛЬТАТОВ МОДЕЛЕЙ")
        print("=" * 100)
        print(f"{'Модель':<25} {'Accuracy':>12} {'Precision':>12} {'Recall':>12} {'F1-Score':>12}")
        print("-" * 100)

        for model_name, results in self.results.items():
            print(f"{model_name:<25} ", end="")
            print(f"{results['accuracy']:>12.4f} ", end="")
            print(f"{results['precision']:>12.4f} ", end="")
            print(f"{results['recall']:>12.4f} ", end="")
            print(f"{results['f1']:>12.4f}")

        print("=" * 100)
        print(f"\nЛучшая модель по accuracy: {best_model[0]}")
        print(f"Accuracy: {best_model[1]['accuracy']:.4f}")

    def create_summary_report(self):
        """Создание итогового отчета"""
        print("\nСоздание итогового отчета...")

        report_file = os.path.join(RESULTS_DIR, 'summary_report.txt')

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 100 + "\n")
            f.write("ИТОГОВЫЙ ОТЧЕТ ПО ЛАБОРАТОРНОЙ РАБОТЕ №7\n")
            f.write("Классификация текстов по авторству\n")
            f.write("=" * 100 + "\n\n")

            f.write("1. ОПИСАНИЕ ЗАДАЧИ\n")
            f.write("-" * 100 + "\n")
            f.write("Задача: Классификация фрагментов поэтических текстов по авторству\n")
            f.write(f"Количество классов: {len(POETS)}\n")
            f.write(f"Поэты: {', '.join(POETS)}\n\n")

            f.write("2. ОБУЧЕННЫЕ МОДЕЛИ\n")
            f.write("-" * 100 + "\n")
            f.write("2.1. BERT с замороженными весами (Модель 1a)\n")
            f.write("2.2. BERT с fine-tuning (Модель 1b)\n")
            f.write("2.3. Стек LSTM (Модель 2)\n")
            f.write("2.4. Двунаправленная LSTM (Модель 3)\n\n")

            f.write("3. РЕЗУЛЬТАТЫ НА ТЕСТОВОЙ ВЫБОРКЕ\n")
            f.write("-" * 100 + "\n")
            f.write(f"{'Модель':<25} {'Accuracy':>12} {'Precision':>12} {'Recall':>12} {'F1-Score':>12}\n")
            f.write("-" * 100 + "\n")

            for model_name, results in self.results.items():
                f.write(f"{model_name:<25} ")
                f.write(f"{results['accuracy']:>12.4f} ")
                f.write(f"{results['precision']:>12.4f} ")
                f.write(f"{results['recall']:>12.4f} ")
                f.write(f"{results['f1']:>12.4f}\n")

            f.write("\n4. ВЫВОДЫ\n")
            f.write("-" * 100 + "\n")

            # Находим лучшую модель
            if self.results:
                best_model = max(self.results.items(), key=lambda x: x[1]['accuracy'])
                f.write(f"Лучшие результаты показала модель: {best_model[0]}\n")
                f.write(f"Достигнутая точность: {best_model[1]['accuracy']:.4f}\n\n")

            f.write("Все модели успешно обучены и протестированы.\n")
            f.write("Результаты сохранены в директории results/\n")
            f.write("Графики обучения сохранены в директории results/plots/\n")

            f.write("\n" + "=" * 100 + "\n")

        print(f"  Сохранен отчет: {report_file}")


def main():
    """Основная функция для визуализации результатов"""
    print("=" * 80)
    print("ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ОБУЧЕНИЯ")
    print("=" * 80)

    visualizer = ResultsVisualizer()

    # Загрузка данных
    visualizer.load_histories()
    visualizer.load_results()

    # Построение графиков
    visualizer.plot_all_training_curves()
    visualizer.plot_comparison()
    visualizer.plot_metrics_comparison()

    # Создание таблиц и отчетов
    visualizer.create_results_table()
    visualizer.create_summary_report()

    print("\n" + "=" * 80)
    print("ВИЗУАЛИЗАЦИЯ ЗАВЕРШЕНА")
    print("=" * 80)


if __name__ == '__main__':
    main()
