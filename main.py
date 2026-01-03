# -*- coding: utf-8 -*-
"""
Главный файл для запуска всего проекта
Лабораторная работа №7: Классификация текстов по авторству
"""

import os
import sys
import time
from datetime import datetime

# Импорт модулей проекта
from data_collection import PoetryDataCollector
from data_preprocessing import DataPreprocessor
import model_bert_frozen
import model_bert_finetuned
import model_lstm_stacked
import model_lstm_bidirectional
from visualize_results import ResultsVisualizer
from config import *


def print_header(text):
    """Красивый вывод заголовка"""
    print("\n" + "=" * 100)
    print(text.center(100))
    print("=" * 100 + "\n")


def print_step(step_num, text):
    """Вывод номера шага"""
    print(f"\n{'='*100}")
    print(f"ШАГ {step_num}: {text}")
    print(f"{'='*100}\n")


def step_1_collect_data():
    """Шаг 1: Сбор данных"""
    print_step(1, "СБОР ДАННЫХ")

    collector = PoetryDataCollector()
    data = collector.collect_data(use_cache=True)

    # Вывод статистики
    stats = collector.get_statistics()
    print("\nСтатистика собранных данных:")
    for poet, stat in stats.items():
        print(f"  {poet}: {stat['count']} фрагментов")

    return data


def step_2_preprocess_data(raw_data):
    """Шаг 2: Предобработка данных"""
    print_step(2, "ПРЕДОБРАБОТКА ДАННЫХ")

    preprocessor = DataPreprocessor()
    preprocessor.load_raw_data(raw_data)
    data_splits = preprocessor.split_data()
    preprocessor.create_statistics_report(data_splits)
    preprocessor.save_processed_data(data_splits)

    return data_splits


def step_3_train_bert_frozen():
    """Шаг 3: Обучение BERT с замороженными весами"""
    print_step(3, "ОБУЧЕНИЕ BERT С ЗАМОРОЖЕННЫМИ ВЕСАМИ (Модель 1a)")

    try:
        model_bert_frozen.main()
        print("\n✓ Модель BERT (frozen) успешно обучена")
        return True
    except Exception as e:
        print(f"\n✗ Ошибка при обучении BERT (frozen): {e}")
        return False


def step_4_train_bert_finetuned():
    """Шаг 4: Обучение BERT с fine-tuning"""
    print_step(4, "ОБУЧЕНИЕ BERT С FINE-TUNING (Модель 1b)")

    try:
        model_bert_finetuned.main()
        print("\n✓ Модель BERT (fine-tuned) успешно обучена")
        return True
    except Exception as e:
        print(f"\n✗ Ошибка при обучении BERT (fine-tuned): {e}")
        return False


def step_5_train_lstm_stacked():
    """Шаг 5: Обучение стека LSTM"""
    print_step(5, "ОБУЧЕНИЕ СТЕКА LSTM (Модель 2)")

    try:
        model_lstm_stacked.main()
        print("\n✓ Модель Stacked LSTM успешно обучена")
        return True
    except Exception as e:
        print(f"\n✗ Ошибка при обучении Stacked LSTM: {e}")
        return False


def step_6_train_lstm_bidirectional():
    """Шаг 6: Обучение двунаправленной LSTM"""
    print_step(6, "ОБУЧЕНИЕ ДВУНАПРАВЛЕННОЙ LSTM (Модель 3)")

    try:
        model_lstm_bidirectional.main()
        print("\n✓ Модель Bidirectional LSTM успешно обучена")
        return True
    except Exception as e:
        print(f"\n✗ Ошибка при обучении Bidirectional LSTM: {e}")
        return False


def step_7_visualize_results():
    """Шаг 7: Визуализация результатов"""
    print_step(7, "ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")

    try:
        visualizer = ResultsVisualizer()
        visualizer.load_histories()
        visualizer.load_results()
        visualizer.plot_all_training_curves()
        visualizer.plot_comparison()
        visualizer.plot_metrics_comparison()
        visualizer.create_results_table()
        visualizer.create_summary_report()

        print("\n✓ Визуализация завершена")
        return True
    except Exception as e:
        print(f"\n✗ Ошибка при визуализации: {e}")
        return False


def main():
    """Главная функция"""
    start_time = time.time()

    print_header("ЛАБОРАТОРНАЯ РАБОТА №7")
    print_header("КЛАССИФИКАЦИЯ ТЕКСТОВ ПО АВТОРСТВУ")
    print(f"\nНачало выполнения: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Создаем лог файл
    log_file = os.path.join(RESULTS_DIR, 'execution_log.txt')
    sys.stdout = Logger(log_file)

    success_steps = []
    failed_steps = []

    # Шаг 1: Сбор данных
    try:
        raw_data = step_1_collect_data()
        success_steps.append("Сбор данных")
    except Exception as e:
        print(f"\n✗ ОШИБКА на шаге 1: {e}")
        failed_steps.append("Сбор данных")
        return

    # Шаг 2: Предобработка
    try:
        data_splits = step_2_preprocess_data(raw_data)
        success_steps.append("Предобработка данных")
    except Exception as e:
        print(f"\n✗ ОШИБКА на шаге 2: {e}")
        failed_steps.append("Предобработка данных")
        return

    # Шаг 3: BERT frozen
    if step_3_train_bert_frozen():
        success_steps.append("BERT (frozen)")
    else:
        failed_steps.append("BERT (frozen)")

    # Шаг 4: BERT fine-tuned
    if step_4_train_bert_finetuned():
        success_steps.append("BERT (fine-tuned)")
    else:
        failed_steps.append("BERT (fine-tuned)")

    # Шаг 5: Stacked LSTM
    if step_5_train_lstm_stacked():
        success_steps.append("Stacked LSTM")
    else:
        failed_steps.append("Stacked LSTM")

    # Шаг 6: Bidirectional LSTM
    if step_6_train_lstm_bidirectional():
        success_steps.append("Bidirectional LSTM")
    else:
        failed_steps.append("Bidirectional LSTM")

    # Шаг 7: Визуализация
    if step_7_visualize_results():
        success_steps.append("Визуализация результатов")
    else:
        failed_steps.append("Визуализация результатов")

    # Итоговый отчет
    end_time = time.time()
    elapsed_time = end_time - start_time

    print_header("ИТОГИ ВЫПОЛНЕНИЯ")

    print(f"\n✓ Успешно выполнено шагов: {len(success_steps)}")
    for step in success_steps:
        print(f"  - {step}")

    if failed_steps:
        print(f"\n✗ Не выполнено шагов: {len(failed_steps)}")
        for step in failed_steps:
            print(f"  - {step}")

    print(f"\nОбщее время выполнения: {elapsed_time/60:.2f} минут")
    print(f"Завершение: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print_header("РЕЗУЛЬТАТЫ СОХРАНЕНЫ")
    print(f"Директория с результатами: {RESULTS_DIR}")
    print(f"Графики: {PLOTS_DIR}")
    print(f"Модели: {MODELS_DIR}")
    print(f"Логи: {LOGS_DIR}")

    print("\n" + "=" * 100)


class Logger:
    """Класс для дублирования вывода в файл и консоль"""

    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✗ Выполнение прервано пользователем")
    except Exception as e:
        print(f"\n\n✗ КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
