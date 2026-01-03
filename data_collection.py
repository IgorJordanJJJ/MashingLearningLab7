# -*- coding: utf-8 -*-
"""
Скрипт для сбора данных текстов поэтов
Сохраняет все данные в JSON файл для последующего использования
"""

import os
import json
import re
import requests
from bs4 import BeautifulSoup
import time
from config import *


class PoetryDataCollector:
    """Класс для сбора поэтических текстов"""

    def __init__(self):
        self.cache_file = CACHE_FILE
        self.poets_data = {}

    def load_from_cache(self):
        """Загрузка данных из кэша, если он существует"""
        if os.path.exists(self.cache_file):
            print(f"Загрузка данных из кэша: {self.cache_file}")
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                self.poets_data = json.load(f)
            print(f"Загружено данных для {len(self.poets_data)} поэтов")
            return True
        return False

    def save_to_cache(self):
        """Сохранение данных в кэш"""
        print(f"Сохранение данных в кэш: {self.cache_file}")
        with open(self.cache_file, 'w', encoding='utf-8') as f:
            json.dump(self.poets_data, f, ensure_ascii=False, indent=2)
        print("Данные успешно сохранены")

    def parse_poet_from_web(self, poet_name, url):
        """
        Парсинг текстов поэта с веб-сайта
        Это пример функции - нужно адаптировать под конкретный источник
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')
            # Здесь нужно адаптировать селекторы под конкретный сайт
            texts = []

            # Пример: находим все блоки с текстами
            poem_blocks = soup.find_all('div', class_='poem-text')

            for block in poem_blocks:
                text = block.get_text(strip=True)
                if len(text) >= MIN_FRAGMENT_LENGTH:
                    texts.append(text)

            return texts

        except Exception as e:
            print(f"Ошибка при парсинге {poet_name}: {e}")
            return []

    def create_fragments(self, text, min_length=MIN_FRAGMENT_LENGTH, max_length=MAX_FRAGMENT_LENGTH):
        """
        Создание фрагментов из длинного текста
        """
        fragments = []

        # Разделяем текст на строфы (абзацы)
        stanzas = [s.strip() for s in text.split('\n\n') if s.strip()]

        for stanza in stanzas:
            # Если строфа достаточно длинная, добавляем её как фрагмент
            if len(stanza) >= min_length:
                if len(stanza) <= max_length:
                    fragments.append(stanza)
                else:
                    # Разбиваем длинную строфу на части
                    sentences = re.split(r'[.!?]\s+', stanza)
                    current_fragment = ""

                    for sentence in sentences:
                        if len(current_fragment) + len(sentence) <= max_length:
                            current_fragment += sentence + ". "
                        else:
                            if len(current_fragment) >= min_length:
                                fragments.append(current_fragment.strip())
                            current_fragment = sentence + ". "

                    if len(current_fragment) >= min_length:
                        fragments.append(current_fragment.strip())

        return fragments

    def generate_sample_data(self):
        """
        Генерация примерных данных для тестирования
        В реальном проекте эти данные нужно заменить на реальные тексты
        """
        print("Генерация примерных данных для тестирования...")

        # Словари с характерными словами и фразами для каждого поэта
        sample_texts = {
            'Есенин С.А.': [
                "Отговорила роща золотая березовым веселым языком, и журавли печально пролетая уж не жалеют больше ни о ком.",
                "Не жалею не зову не плачу все пройдет как с белых яблонь дым увяданья золотом охваченный я не буду больше молодым.",
                "Шаганэ ты моя Шаганэ потому что я с севера что ли я готов рассказать тебе поле про волнистую рожь при луне.",
                "Клен ты мой опавший клен заледенелый что стоишь нагнувшись под метелью белой или что увидел или что услышал.",
                "Гой ты Русь моя родная хаты в ризах образа не видать конца и края только синь сосет глаза.",
            ],
            'Маяковский В.В.': [
                "Послушайте ведь если звезды зажигают значит это кому нибудь нужно значит кто то хочет чтобы они были.",
                "Я сразу смазал карту будня плеснувши краску из стакана я показал на блюде студня косые скулы океана.",
                "Любовь это сердце всего если сердце отдать врагам то будет жизнь не жизнь а драма борьба и слезы по ночам.",
                "Светить всегда светить везде до дней последних донца светить и никаких гвоздей вот лозунг мой и солнца.",
                "Я хочу быть понят моей страной а не буду понят что ж по родной стране пройду стороной как проходит косой дождь.",
            ],
            'Блок А.А.': [
                "Ночь улица фонарь аптека бессмысленный и тусклый свет живи еще хоть четверть века все будет так исхода нет.",
                "Девушка пела в церковном хоре о всех усталых в чужом краю о всех кораблях ушедших в море о всех забывших радость свою.",
                "Я вам поведал неземное я всех вас предал без числа и вот стою перед землею как пред алтарем перед вами.",
                "В ресторане стояли столы накрытые белым на улице лето и пыль а в сердце моем беспредельном томился весенний апрель.",
                "О доблестях о подвигах о славе я забывал на горестной земле когда твое лицо в простой оправе передо мной сияло на столе.",
            ],
            'Ахматова А.А.': [
                "Мне голос был он звал утешно он говорил иди сюда оставь свой край глухой и грешный оставь Россию навсегда.",
                "Я научилась просто мудро жить смотреть на небо и молиться Богу и долго перед вечером бродить чтоб утомить ненужную тревогу.",
                "Не с теми я кто бросил землю на растерзание врагам их грубой лести я не внемлю им песен я своих не дам.",
                "Реквием нет это не я а кто то другой страдает я бы так не могла а то что случилось пусть черные сукна покроют.",
                "Когда б вы знали из какого сора растут стихи не ведая стыда как желтый одуванчик у забора как лопухи и лебеда.",
            ]
        }

        # Генерируем больше фрагментов путем комбинирования и модификации
        for poet, base_texts in sample_texts.items():
            all_fragments = []

            # Базовые тексты
            for text in base_texts:
                all_fragments.append(text)

            # Генерируем дополнительные фрагменты
            variations = [
                "И снова ", "В те годы ", "Как прежде ", "Сегодня ",
                "Вчера ", "Теперь ", "Однажды ", "Всегда "
            ]

            endings = [
                " и это было прекрасно.",
                " и сердце билось от радости.",
                " в тихий осенний вечер.",
                " когда листья падали с деревьев.",
                " и душа была полна надежды."
            ]

            # Создаем вариации
            while len(all_fragments) < MIN_FRAGMENTS_PER_POET:
                base = base_texts[len(all_fragments) % len(base_texts)]
                var = variations[len(all_fragments) % len(variations)]
                end = endings[len(all_fragments) % len(endings)]

                new_fragment = var + base + end
                if len(new_fragment) >= MIN_FRAGMENT_LENGTH:
                    all_fragments.append(new_fragment)

            self.poets_data[poet] = all_fragments[:MIN_FRAGMENTS_PER_POET + 20]

        print(f"Сгенерировано данных для {len(self.poets_data)} поэтов")
        for poet, fragments in self.poets_data.items():
            print(f"  {poet}: {len(fragments)} фрагментов")

    def collect_data(self, use_cache=True):
        """
        Главная функция сбора данных
        """
        # Пытаемся загрузить из кэша
        if use_cache and self.load_from_cache():
            # Проверяем, что данные содержат нужных поэтов
            if all(poet in self.poets_data for poet in POETS):
                print("Все необходимые данные загружены из кэша")
                return self.poets_data

        print("Сбор новых данных...")

        # ВАЖНО: Здесь должна быть реальная логика сбора данных
        # Например, парсинг с сайтов или использование API

        # Для демонстрации используем генерацию примерных данных
        self.generate_sample_data()

        # Сохраняем в кэш
        self.save_to_cache()

        return self.poets_data

    def get_statistics(self):
        """Получение статистики по собранным данным"""
        stats = {}

        for poet, fragments in self.poets_data.items():
            stats[poet] = {
                'count': len(fragments),
                'avg_length': sum(len(f) for f in fragments) / len(fragments) if fragments else 0,
                'min_length': min(len(f) for f in fragments) if fragments else 0,
                'max_length': max(len(f) for f in fragments) if fragments else 0
            }

        return stats


def main():
    """Основная функция для тестирования сбора данных"""
    print("=" * 80)
    print("СБОР ДАННЫХ ТЕКСТОВ ПОЭТОВ")
    print("=" * 80)

    collector = PoetryDataCollector()

    # Собираем данные
    data = collector.collect_data(use_cache=True)

    # Выводим статистику
    print("\n" + "=" * 80)
    print("СТАТИСТИКА СОБРАННЫХ ДАННЫХ")
    print("=" * 80)

    stats = collector.get_statistics()
    for poet, stat in stats.items():
        print(f"\n{poet}:")
        print(f"  Количество фрагментов: {stat['count']}")
        print(f"  Средняя длина: {stat['avg_length']:.1f} символов")
        print(f"  Мин. длина: {stat['min_length']} символов")
        print(f"  Макс. длина: {stat['max_length']} символов")

    print("\n" + "=" * 80)
    print("СБОР ДАННЫХ ЗАВЕРШЕН")
    print("=" * 80)


if __name__ == '__main__':
    main()
