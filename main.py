from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re
import random

app = Flask(__name__)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

# База игр с описаниями
GAMES_DB = {
    "хорошее": [
        {"name": "Stardew Valley", "description": "уютная ферма, где можно расслабиться и забыть о проблемах"},
        {"name": "Mario Kart 8 Deluxe", "description": "веселая аркадная гонка, поднимающая настроение"},
        {"name": "It Takes Two", "description": "кооперативное приключение, полное радости и смеха"},
        {"name": "Ratchet & Clank: Rift Apart", "description": "красочный платформер с отличным юмором"},
        {"name": "Super Mario Odyssey", "description": "яркое приключение, дарящее ощущение детского восторга"}
    ],
    "плохое": [
        {"name": "Journey", "description": "красивое и успокаивающее путешествие, помогающее обрести покой"},
        {"name": "Stardew Valley", "description": "уютный мир, отвлекающий от грустных мыслей"},
        {"name": "Animal Crossing", "description": "медленная и расслабляющая игра без стресса"},
        {"name": "Spiritfarer", "description": "душевная игра о принятии и утешении"},
        {"name": "Flower", "description": "медитативный опыт, снимающий напряжение"}
    ],
    "нейтральное": [
        {"name": "The Witcher 3", "description": "захватывающее RPG с глубоким сюжетом"},
        {"name": "Portal 2", "description": "умные головоломки с отличным юмором"},
        {"name": "Minecraft", "description": "безграничная свобода творчества"},
        {"name": "Hades", "description": "динамичный рогалик с увлекательным сюжетом"},
        {"name": "Disco Elysium", "description": "глубокое детективное RPG без боев"}
    ]
}


def get_manual_recommendation(mood, count=2):
    """Возвращает случайные игры из базы данных с описаниями"""
    games = GAMES_DB.get(mood, GAMES_DB["нейтральное"])
    # Берем случайные игры, чтобы не повторялись
    selected = random.sample(games, min(count, len(games)))

    result = []
    for i, game in enumerate(selected, 1):
        result.append(f"{i}. {game['name']} - {game['description']}")

    return ". ".join(result)


def generate_recommendation(mood):
    """Пытается сгенерировать рекомендации через нейросеть"""

    # Улучшенный промпт с четкой структурой
    prompt = (f"Ты игровой советник. У пользователя {mood} настроение. "
              f"Посоветуй 2 разные игры. Для каждой игры напиши название и короткое описание в 2-3 словах. "
              f"Формат ответа:\n"
              f"1. Название игры - описание.\n"
              f"2. Название игры - описание.\n\n"
              f"Игры:")

    try:
        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,  # Увеличиваем для полных описаний
            do_sample=True,
            top_p=0.85,
            temperature=0.7,
            num_return_sequences=1,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1  # Штраф за повторения
        )

        text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Извлекаем часть после промпта
        if "Игры:" in text:
            ai_text = text.split("Игры:")[-1].strip()
        else:
            ai_text = text[len(prompt):].strip()

        # Проверяем качество ответа
        ai_text = clean_and_validate(ai_text)

        # Если ответ содержит мусор или слишком короткий - используем базу
        if not ai_text or len(ai_text) < 30 or ai_text.count("\n") < 1:
            print(f"Низкое качество ответа, используем базу данных")
            return get_manual_recommendation(mood)

        # Проверяем, что есть описание, а не только названия
        if "-" not in ai_text and "—" not in ai_text:
            print("Нет описаний, используем базу")
            return get_manual_recommendation(mood)

        return ai_text

    except Exception as e:
        print(f"Ошибка генерации: {e}")
        return get_manual_recommendation(mood)


def clean_and_validate(text):
    """Очищает и проверяет качество текста"""
    # Удаляем мусорные фразы
    garbage = [
        r'Какие документы.*?\.',
        r'Свидетельство.*?ИП',
        r'Как вы думаете.*',
        r'Какие есть игры.*?\?',
        r'Скайрим.*',
        r'на андроид.*',
        r'ИП\??'
    ]

    for pattern in garbage:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)

    # Разбиваем на строки и чистим
    lines = []
    for line in text.split('\n'):
        line = line.strip()
        if line and not any(bad in line.lower() for bad in ['документ', 'ип', 'андроид', 'регистрац']):
            # Проверяем, что в строке есть название игры и описание
            if re.match(r'^\d+\.', line) or ('-' in line or '—' in line):
                lines.append(line)

    # Форматируем результат
    if lines:
        # Берем не более 3 игр
        return '\n'.join(lines[:3])

    return ""


@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["message"]

        if user_text.strip():
            try:
                # Анализ настроения
                result = sentiment_analyzer(user_text)[0]
                label = result["label"]

                if label == "POSITIVE":
                    mood = "хорошее"
                elif label == "NEGATIVE":
                    mood = "плохое"
                else:
                    mood = "нейтральное"

                # Генерируем рекомендацию
                ai_text = generate_recommendation(mood)

                # Форматируем для отображения
                formatted_text = ai_text.replace('\n', '<br>')
                recommendation = f"Настроение: {mood}.<br><br>Рекомендация:<br>{formatted_text}"

            except Exception as e:
                print(f"Ошибка: {e}")
                recommendation = "Извините, произошла ошибка. Пожалуйста, попробуйте еще раз."
        else:
            recommendation = "Пожалуйста, введите описание вашего настроения."

    return render_template("index.html", recommendation=recommendation, user_text=user_text)


if __name__ == "__main__":
    app.run(debug=True)