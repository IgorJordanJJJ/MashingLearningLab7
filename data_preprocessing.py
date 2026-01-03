# -*- coding: utf-8 -*-
"""
Скрипт для предобработки данных
Загрузка, очистка, токенизация и разбиение на выборки
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
from config import *


class DataPreprocessor:
    """Класс для предобработки данных"""

    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.data = None
        self.labels = None
        self.poet_names = None

    def load_raw_data(self, data_dict):
        """
        Загрузка сырых данных из словаря
        data_dict: {poet_name: [text1, text2, ...]}
        """
        print("Загрузка сырых данных...")

        all_texts = []
        all_labels = []

        for poet, texts in data_dict.items():
            all_texts.extend(texts)
            all_labels.extend([poet] * len(texts))

        self.data = np.array(all_texts)
        self.poet_names = np.array(all_labels)

        # Кодируем метки классов
        self.labels = self.label_encoder.fit_transform(self.poet_names)

        print(f"Загружено {len(self.data)} текстов от {len(set(all_labels))} поэтов")
        print(f"Классы: {self.label_encoder.classes_}")

        return self.data, self.labels

    def split_data(self):
        """
        Разбиение данных на обучающую, валидационную и тестовую выборки
        """
        print("\nРазбиение данных на выборки...")

        # Сначала отделяем тестовую выборку
        X_temp, X_test, y_temp, y_test = train_test_split(
            self.data,
            self.labels,
            test_size=TEST_SIZE,
            random_state=RANDOM_SEED,
            stratify=self.labels
        )

        # Затем разбиваем оставшиеся данные на обучающую и валидационную
        val_size_adjusted = VAL_SIZE / (TRAIN_SIZE + VAL_SIZE)

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp,
            y_temp,
            test_size=val_size_adjusted,
            random_state=RANDOM_SEED,
            stratify=y_temp
        )

        print(f"Обучающая выборка: {len(X_train)} образцов")
        print(f"Валидационная выборка: {len(X_val)} образцов")
        print(f"Тестовая выборка: {len(X_test)} образцов")

        return {
            'train': {'X': X_train, 'y': y_train},
            'val': {'X': X_val, 'y': y_val},
            'test': {'X': X_test, 'y': y_test}
        }

    def save_processed_data(self, data_splits):
        """
        Сохранение обработанных данных в файлы
        """
        print("\nСохранение обработанных данных...")

        # Сохраняем разбиения
        for split_name, split_data in data_splits.items():
            filename = os.path.join(PROCESSED_DATA_DIR, f'{split_name}_data.npz')
            np.savez(
                filename,
                X=split_data['X'],
                y=split_data['y']
            )
            print(f"  Сохранено: {filename}")

        # Сохраняем label encoder
        encoder_file = os.path.join(PROCESSED_DATA_DIR, 'label_encoder.pkl')
        with open(encoder_file, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        print(f"  Сохранен label encoder: {encoder_file}")

        # Сохраняем информацию о классах
        classes_file = os.path.join(PROCESSED_DATA_DIR, 'classes.json')
        with open(classes_file, 'w', encoding='utf-8') as f:
            json.dump({
                'classes': self.label_encoder.classes_.tolist(),
                'num_classes': len(self.label_encoder.classes_)
            }, f, ensure_ascii=False, indent=2)
        print(f"  Сохранена информация о классах: {classes_file}")

    def load_processed_data(self):
        """
        Загрузка обработанных данных из файлов
        """
        print("Загрузка обработанных данных...")

        try:
            data_splits = {}

            for split_name in ['train', 'val', 'test']:
                filename = os.path.join(PROCESSED_DATA_DIR, f'{split_name}_data.npz')
                data = np.load(filename, allow_pickle=True)
                data_splits[split_name] = {
                    'X': data['X'],
                    'y': data['y']
                }
                print(f"  Загружено: {filename}")

            # Загружаем label encoder
            encoder_file = os.path.join(PROCESSED_DATA_DIR, 'label_encoder.pkl')
            with open(encoder_file, 'rb') as f:
                self.label_encoder = pickle.load(f)
            print(f"  Загружен label encoder: {encoder_file}")

            return data_splits

        except FileNotFoundError as e:
            print(f"Ошибка: файлы с обработанными данными не найдены: {e}")
            return None

    def get_class_distribution(self, y, split_name=""):
        """
        Получение распределения классов
        """
        unique, counts = np.unique(y, return_counts=True)
        class_names = self.label_encoder.inverse_transform(unique)

        print(f"\nРаспределение классов ({split_name}):")
        for name, count in zip(class_names, counts):
            percentage = (count / len(y)) * 100
            print(f"  {name}: {count} ({percentage:.1f}%)")

    def create_statistics_report(self, data_splits):
        """
        Создание отчета со статистикой данных
        """
        print("\n" + "=" * 80)
        print("СТАТИСТИКА ДАННЫХ")
        print("=" * 80)

        # Распределение по классам для каждой выборки
        for split_name, split_data in data_splits.items():
            self.get_class_distribution(split_data['y'], split_name.upper())

        # Статистика длины текстов
        print("\n" + "=" * 80)
        print("СТАТИСТИКА ДЛИНЫ ТЕКСТОВ")
        print("=" * 80)

        for split_name, split_data in data_splits.items():
            lengths = [len(text) for text in split_data['X']]
            print(f"\n{split_name.upper()}:")
            print(f"  Средняя длина: {np.mean(lengths):.1f} символов")
            print(f"  Мин. длина: {np.min(lengths)} символов")
            print(f"  Макс. длина: {np.max(lengths)} символов")
            print(f"  Медиана: {np.median(lengths):.1f} символов")

        # Сохраняем отчет в файл
        report_file = os.path.join(PROCESSED_DATA_DIR, 'data_statistics.txt')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("СТАТИСТИКА ДАННЫХ\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Количество классов: {len(self.label_encoder.classes_)}\n")
            f.write(f"Классы: {', '.join(self.label_encoder.classes_)}\n\n")

            for split_name, split_data in data_splits.items():
                f.write(f"\n{split_name.upper()} выборка:\n")
                f.write(f"  Размер: {len(split_data['X'])} образцов\n")

                unique, counts = np.unique(split_data['y'], return_counts=True)
                class_names = self.label_encoder.inverse_transform(unique)

                f.write("  Распределение классов:\n")
                for name, count in zip(class_names, counts):
                    percentage = (count / len(split_data['y'])) * 100
                    f.write(f"    {name}: {count} ({percentage:.1f}%)\n")

        print(f"\nОтчет сохранен: {report_file}")


def main():
    """Основная функция для предобработки данных"""
    print("=" * 80)
    print("ПРЕДОБРАБОТКА ДАННЫХ")
    print("=" * 80)

    # Загружаем сырые данные
    cache_file = CACHE_FILE
    if not os.path.exists(cache_file):
        print(f"Ошибка: файл с сырыми данными не найден: {cache_file}")
        print("Сначала запустите data_collection.py")
        return

    with open(cache_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    # Создаем препроцессор
    preprocessor = DataPreprocessor()

    # Загружаем и обрабатываем данные
    preprocessor.load_raw_data(raw_data)

    # Разбиваем на выборки
    data_splits = preprocessor.split_data()

    # Создаем статистику
    preprocessor.create_statistics_report(data_splits)

    # Сохраняем обработанные данные
    preprocessor.save_processed_data(data_splits)

    print("\n" + "=" * 80)
    print("ПРЕДОБРАБОТКА ЗАВЕРШЕНА")
    print("=" * 80)


if __name__ == '__main__':
    main()
