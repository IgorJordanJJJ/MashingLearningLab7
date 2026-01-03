# -*- coding: utf-8 -*-
"""
Модель 1b: BERT с fine-tuning + полносвязные слои
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import pickle
from tqdm import tqdm
from config import *


class PoetryDataset(Dataset):
    """Dataset для текстов поэтов"""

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

        # Токенизация
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


class BERTFinetunedClassifier(nn.Module):
    """
    BERT модель с fine-tuning + полносвязные слои
    """

    def __init__(self, num_classes, dropout=BERT_DROPOUT, hidden_size=BERT_HIDDEN_SIZE):
        super(BERTFinetunedClassifier, self).__init__()

        # Загружаем предобученный BERT
        self.bert = BertModel.from_pretrained(BERT_MODEL_NAME)

        # НЕ замораживаем веса BERT - будем делать fine-tuning
        # Все параметры будут обучаться

        # Полносвязные слои для классификации
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(self.bert.config.hidden_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        # Получаем выходы BERT
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Используем [CLS] токен (первый токен)
        pooled_output = outputs.pooler_output

        # Проходим через полносвязные слои
        x = self.dropout(pooled_output)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class BERTFinetunedTrainer:
    """Класс для обучения BERT модели с fine-tuning"""

    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() and DEVICE == 'cuda' else 'cpu')
        print(f"Используется устройство: {self.device}")

        # Инициализация токенизатора
        self.tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)

        # Инициализация модели
        self.model = BERTFinetunedClassifier(num_classes).to(self.device)

        # История обучения
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

    def create_data_loaders(self, train_data, val_data):
        """Создание DataLoader'ов"""

        train_dataset = PoetryDataset(
            train_data['X'],
            train_data['y'],
            self.tokenizer,
            BERT_MAX_LENGTH
        )

        val_dataset = PoetryDataset(
            val_data['X'],
            val_data['y'],
            self.tokenizer,
            BERT_MAX_LENGTH
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BERT_BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BERT_BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS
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
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device)

            # Обнуляем градиенты
            optimizer.zero_grad()

            # Forward pass
            outputs = self.model(input_ids, attention_mask)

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
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)

                # Forward pass
                outputs = self.model(input_ids, attention_mask)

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
        print("ОБУЧЕНИЕ BERT МОДЕЛИ С FINE-TUNING (Модель 1b)")
        print("=" * 80)

        # Создаем DataLoader'ы
        train_loader, val_loader = self.create_data_loaders(train_data, val_data)

        # Оптимизатор с разными learning rates для BERT и полносвязных слоев
        optimizer = torch.optim.Adam([
            {'params': self.model.bert.parameters(), 'lr': BERT_FINETUNED_LR},
            {'params': self.model.fc1.parameters(), 'lr': BERT_FROZEN_LR},
            {'params': self.model.fc2.parameters(), 'lr': BERT_FROZEN_LR}
        ])

        criterion = nn.CrossEntropyLoss()

        # Early stopping
        best_val_acc = 0
        patience_counter = 0

        # Обучение
        for epoch in range(BERT_FINETUNED_EPOCHS):
            print(f"\nЭпоха {epoch + 1}/{BERT_FINETUNED_EPOCHS}")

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
        test_dataset = PoetryDataset(
            test_data['X'],
            test_data['y'],
            self.tokenizer,
            BERT_MAX_LENGTH
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=BERT_BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS
        )

        # Оценка
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(test_loader, desc='Тестирование'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)

                outputs = self.model(input_ids, attention_mask)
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
        model_path = os.path.join(MODELS_DIR, f'bert_finetuned_{suffix}.pth')
        torch.save(self.model.state_dict(), model_path)

    def load_model(self, suffix='best'):
        """Загрузка модели"""
        model_path = os.path.join(MODELS_DIR, f'bert_finetuned_{suffix}.pth')
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    def save_history(self):
        """Сохранение истории обучения"""
        history_path = os.path.join(LOGS_DIR, 'bert_finetuned_history.json')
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
    trainer = BERTFinetunedTrainer(num_classes)
    history = trainer.train(train_data, val_data)

    # Сохранение истории
    trainer.save_history()

    # Загрузка лучшей модели и оценка
    trainer.load_model('best')
    results = trainer.evaluate(test_data, label_encoder)

    # Сохранение результатов
    results_path = os.path.join(LOGS_DIR, 'bert_finetuned_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump({
            'accuracy': results['accuracy'],
            'precision': results['precision'],
            'recall': results['recall'],
            'f1': results['f1']
        }, f, indent=2)


if __name__ == '__main__':
    main()
