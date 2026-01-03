# -*- coding: utf-8 -*-
"""
Модель 3: Двунаправленная LSTM для классификации
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import pickle
from tqdm import tqdm
from collections import Counter
from config import *


class TextTokenizer:
    """Простой токенизатор для текстов"""

    def __init__(self, vocab_size=VOCAB_SIZE):
        self.vocab_size = vocab_size
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.vocab_built = False

    def build_vocab(self, texts):
        """Построение словаря из текстов"""
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)

        # Считаем частоты слов
        word_counts = Counter(all_words)

        # Берем самые частые слова
        most_common = word_counts.most_common(self.vocab_size - 2)

        for idx, (word, _) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        self.vocab_built = True
        print(f"Словарь построен: {len(self.word2idx)} слов")

    def encode(self, text, max_length=LSTM_MAX_LENGTH):
        """Кодирование текста в последовательность индексов"""
        words = text.lower().split()
        indices = []

        for word in words[:max_length]:
            idx = self.word2idx.get(word, 1)  # 1 - индекс <UNK>
            indices.append(idx)

        return indices

    def save(self, path):
        """Сохранение токенизатора"""
        with open(path, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
                'vocab_size': self.vocab_size
            }, f)

    def load(self, path):
        """Загрузка токенизатора"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.word2idx = data['word2idx']
            self.idx2word = data['idx2word']
            self.vocab_size = data['vocab_size']
            self.vocab_built = True


class LSTMDataset(Dataset):
    """Dataset для LSTM модели"""

    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        # Кодируем текст
        indices = self.tokenizer.encode(text, self.max_length)

        return {
            'input_ids': torch.tensor(indices, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }


def collate_fn(batch):
    """Функция для объединения батча с паддингом"""
    input_ids = [item['input_ids'] for item in batch]
    labels = torch.stack([item['label'] for item in batch])

    # Паддинг последовательностей
    input_ids_padded = pad_sequence(input_ids, batch_first=True, padding_value=0)

    return {
        'input_ids': input_ids_padded,
        'label': labels
    }


class BidirectionalLSTMClassifier(nn.Module):
    """
    Двунаправленная LSTM для классификации
    """

    def __init__(self, vocab_size, embedding_dim, hidden_size, num_classes, dropout=LSTM_DROPOUT):
        super(BidirectionalLSTMClassifier, self).__init__()

        # Embedding слой
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # Двунаправленная LSTM
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0,
            bidirectional=True  # Двунаправленная
        )

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Полносвязный слой для классификации
        # Умножаем на 2, потому что bidirectional LSTM выдает конкатенацию прямого и обратного
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids):
        # Embedding
        embedded = self.embedding(input_ids)  # [batch_size, seq_len, embedding_dim]

        # Двунаправленная LSTM
        lstm_out, (hidden, cell) = self.lstm(embedded)
        # hidden: [num_directions * num_layers, batch_size, hidden_size]
        # Для bidirectional: [2, batch_size, hidden_size]

        # Объединяем прямое и обратное направления
        # hidden[-2] - последнее состояние прямого направления
        # hidden[-1] - последнее состояние обратного направления
        hidden_concat = torch.cat((hidden[-2], hidden[-1]), dim=1)  # [batch_size, hidden_size * 2]

        # Dropout
        dropped = self.dropout(hidden_concat)

        # Классификация
        output = self.fc(dropped)

        return output


class BidirectionalLSTMTrainer:
    """Класс для обучения двунаправленной LSTM"""

    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() and DEVICE == 'cuda' else 'cpu')
        print(f"Используется устройство: {self.device}")

        # Токенизатор
        self.tokenizer = TextTokenizer(VOCAB_SIZE)

        # Модель (будет инициализирована после построения словаря)
        self.model = None

        # История обучения
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

    def prepare_tokenizer(self, train_texts):
        """Подготовка токенизатора"""
        print("Построение словаря...")
        self.tokenizer.build_vocab(train_texts)

        # Сохраняем токенизатор
        tokenizer_path = os.path.join(MODELS_DIR, 'lstm_bidirectional_tokenizer.pkl')
        self.tokenizer.save(tokenizer_path)
        print(f"Токенизатор сохранен: {tokenizer_path}")

    def initialize_model(self):
        """Инициализация модели"""
        self.model = BidirectionalLSTMClassifier(
            vocab_size=len(self.tokenizer.word2idx),
            embedding_dim=EMBEDDING_DIM,
            hidden_size=LSTM_HIDDEN_SIZE,
            num_classes=self.num_classes,
            dropout=LSTM_DROPOUT
        ).to(self.device)

    def create_data_loaders(self, train_data, val_data):
        """Создание DataLoader'ов"""

        train_dataset = LSTMDataset(
            train_data['X'],
            train_data['y'],
            self.tokenizer,
            LSTM_MAX_LENGTH
        )

        val_dataset = LSTMDataset(
            val_data['X'],
            val_data['y'],
            self.tokenizer,
            LSTM_MAX_LENGTH
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=LSTM_BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            collate_fn=collate_fn
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=LSTM_BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            collate_fn=collate_fn
        )

        return train_loader, val_loader

    def train_epoch(self, train_loader, optimizer, criterion):
        """Обучение одной эпохи"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []

        for batch in tqdm(train_loader, desc='Обучение'):
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['label'].to(self.device)

            # Обнуляем градиенты
            optimizer.zero_grad()

            # Forward pass
            outputs = self.model(input_ids)

            # Вычисляем loss
            loss = criterion(outputs, labels)

            # Backward pass
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Сохраняем предсказания
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_labels, all_preds)

        return avg_loss, accuracy

    def validate(self, val_loader, criterion):
        """Валидация модели"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Валидация'):
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['label'].to(self.device)

                # Forward pass
                outputs = self.model(input_ids)

                # Вычисляем loss
                loss = criterion(outputs, labels)
                total_loss += loss.item()

                # Сохраняем предсказания
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_labels, all_preds)

        return avg_loss, accuracy

    def train(self, train_data, val_data):
        """Полный цикл обучения"""
        print("\n" + "=" * 80)
        print("ОБУЧЕНИЕ ДВУНАПРАВЛЕННОЙ LSTM (Модель 3)")
        print("=" * 80)

        # Подготавливаем токенизатор
        self.prepare_tokenizer(train_data['X'])

        # Инициализируем модель
        self.initialize_model()

        # Создаем DataLoader'ы
        train_loader, val_loader = self.create_data_loaders(train_data, val_data)

        # Оптимизатор и функция потерь
        optimizer = torch.optim.Adam(self.model.parameters(), lr=LSTM_LR)
        criterion = nn.CrossEntropyLoss()

        # Early stopping
        best_val_acc = 0
        patience_counter = 0

        # Обучение
        for epoch in range(LSTM_EPOCHS):
            print(f"\nЭпоха {epoch + 1}/{LSTM_EPOCHS}")

            # Обучение
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)

            # Валидация
            val_loss, val_acc = self.validate(val_loader, criterion)

            # Сохраняем историю
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                # Сохраняем лучшую модель
                self.save_model('best')
            else:
                patience_counter += 1

            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping после {epoch + 1} эпох")
                break

        print("\n" + "=" * 80)
        print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
        print(f"Лучшая валидационная точность: {best_val_acc:.4f}")
        print("=" * 80)

        return self.history

    def evaluate(self, test_data, label_encoder):
        """Оценка модели на тестовой выборке"""
        print("\n" + "=" * 80)
        print("ОЦЕНКА МОДЕЛИ НА ТЕСТОВОЙ ВЫБОРКЕ")
        print("=" * 80)

        # Создаем DataLoader для тестовых данных
        test_dataset = LSTMDataset(
            test_data['X'],
            test_data['y'],
            self.tokenizer,
            LSTM_MAX_LENGTH
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=LSTM_BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            collate_fn=collate_fn
        )

        # Оценка
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(test_loader, desc='Тестирование'):
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['label'].to(self.device)

                outputs = self.model(input_ids)
                preds = torch.argmax(outputs, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Метрики
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted'
        )

        print(f"\nТестовая точность: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-score: {f1:.4f}")

        # Детальный отчет
        print("\nДетальный отчет по классам:")
        print(classification_report(
            all_labels,
            all_preds,
            target_names=label_encoder.classes_
        ))

        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': all_preds,
            'true_labels': all_labels
        }

        return results

    def save_model(self, suffix='final'):
        """Сохранение модели"""
        model_path = os.path.join(MODELS_DIR, f'lstm_bidirectional_{suffix}.pth')
        torch.save(self.model.state_dict(), model_path)

    def load_model(self, suffix='best'):
        """Загрузка модели"""
        # Загружаем токенизатор
        tokenizer_path = os.path.join(MODELS_DIR, 'lstm_bidirectional_tokenizer.pkl')
        self.tokenizer.load(tokenizer_path)

        # Инициализируем модель
        self.initialize_model()

        # Загружаем веса
        model_path = os.path.join(MODELS_DIR, f'lstm_bidirectional_{suffix}.pth')
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    def save_history(self):
        """Сохранение истории обучения"""
        history_path = os.path.join(LOGS_DIR, 'lstm_bidirectional_history.json')
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=2)


def main():
    """Основная функция для обучения и оценки модели"""
    # Загрузка обработанных данных
    train_data = np.load(os.path.join(PROCESSED_DATA_DIR, 'train_data.npz'), allow_pickle=True)
    val_data = np.load(os.path.join(PROCESSED_DATA_DIR, 'val_data.npz'), allow_pickle=True)
    test_data = np.load(os.path.join(PROCESSED_DATA_DIR, 'test_data.npz'), allow_pickle=True)

    train_data = {'X': train_data['X'], 'y': train_data['y']}
    val_data = {'X': val_data['X'], 'y': val_data['y']}
    test_data = {'X': test_data['X'], 'y': test_data['y']}

    # Загрузка label encoder
    with open(os.path.join(PROCESSED_DATA_DIR, 'label_encoder.pkl'), 'rb') as f:
        label_encoder = pickle.load(f)

    num_classes = len(label_encoder.classes_)

    # Создание и обучение модели
    trainer = BidirectionalLSTMTrainer(num_classes)
    history = trainer.train(train_data, val_data)

    # Сохранение истории
    trainer.save_history()

    # Загрузка лучшей модели и оценка
    trainer.load_model('best')
    results = trainer.evaluate(test_data, label_encoder)

    # Сохранение результатов
    results_path = os.path.join(LOGS_DIR, 'lstm_bidirectional_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump({
            'accuracy': results['accuracy'],
            'precision': results['precision'],
            'recall': results['recall'],
            'f1': results['f1']
        }, f, indent=2)


if __name__ == '__main__':
    main()
