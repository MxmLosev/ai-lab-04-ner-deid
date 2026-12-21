import json
from pathlib import Path

from corpus import tokenize_words, validate, with_tokens

PROBES = [
    ("lowercase_name", [("Пациент ", None), ("иванов иван иванович", "ИМЯ"), (" явился на приём.", None)]),
    ("initials_no_space", [("Врач: ", None), ("Петров А.С.", "ИМЯ")]),
    ("phone_parentheses", [("Перезвонить ", None), ("+7 (900) 111-22-33", "ТЕЛЕФОН")]),
    ("phone_dashes", [("Тел. ", None), ("8-900-111-22-33", "ТЕЛЕФОН")]),
    ("policy_no_space", [("Полис ", None), ("1234567890", "ИДЕНТИФИКАТОР")]),
    ("enp_16_digits", [("ЕНП ", None), ("1234567890123456", "ИДЕНТИФИКАТОР")]),
    ("snils_compact", [("СНИЛС ", None), ("112-233-44595", "ИДЕНТИФИКАТОР")]),
    ("date_short_year", [("Явка ", None), ("12.03.26", "ДАТА")]),
    ("date_words_only", [("Операция состоялась ", None), ("5 марта", "ДАТА"), (".", None)]),
    ("ambiguous_room", [("Пациент в палате 12, пост 3, температура 37,2.", None)]),
    ("ambiguous_dose", [("Назначено 500 мг 2 раза в день, курс 10 дней.", None)]),
    ("clinical_eponym", [("Подозрение на болезнь Паркинсона и синдром Гийена — Барре.", None)]),
    ("clinical_scale", [("По шкале Глазго 15 баллов, проба Манту отрицательная, индекс Кетле в норме.", None)]),
    ("clinical_abbrev", [("КТ и МРТ без патологии, СОЭ 4, УЗИ брюшной полости выполнено.", None)]),
    ("org_and_address", [("Приём в ", None), ("ГБУЗ «Учебная больница»", "ОРГАНИЗАЦИЯ"), (", ", None), ("г. Петрозаводск", "МЕСТО"), (", ", None), ("ул. Ленина, д. 1", "МЕСТО"), (".", None)]),
    ("year_only", [("Наблюдается с 2019 года, группа инвалидности II установлена ранее.", None)]),
    ("child_age", [("Ребёнок ", None), ("Смирнов И. И.", "ИМЯ"), (", ", None), ("2 года", "ВОЗРАСТ"), (".", None)]),
    ("hyphen_surname", [("Амбулаторная карта ", None), ("Иванов-Петров Пётр Ильич", "ИМЯ"), (", дата рождения ", None), ("3 февраля 1950 г.", "ДАТА"), (".", None)]),
    ("email_long", [("Почта для связи: ", None), ("ivanov.petrovich@example.org", "ПОЧТА"), (", запасная ", None), ("i.p@example.com", "ПОЧТА"), (".", None)]),
    ("clinical_eponym_2", [("Диагноз: синдром Бадда — Киари, клетки Лангерганса, тельца Ашоффа, узелки Бушара и Гебердена.", None)]),
    ("clinical_method", [("Вакцина БЦЖ, реакция Кумбса, метод Иванова — Папаниколау, проба Аддисона.", None)]),
    ("clinical_experience", [("Врач высшей категории по специальности «неврология», стаж 12 лет, кабинет 305, пост 3.", None)]),
    ("multi_entity", [("Вызов: ", None), ("г. Сегежа", "МЕСТО"), (", ", None), ("пр-т Ленина, д. 4, кв. 9", "МЕСТО"), (". Пациент ", None), ("Попова Анна Сергеевна", "ИМЯ"), (", ", None), ("44 года", "ВОЗРАСТ"), (", полис ", None), ("9876 543210", "ИДЕНТИФИКАТОР"), (".", None)]),
]


def build():
    records = []
    for i, (category, parts) in enumerate(PROBES):
        text, entities = "", []
        for value, etype in parts:
            start = len(text)
            text += value
            if etype:
                entities.append({"start": start, "end": start + len(value), "type": etype, "text": value})
        records.append({"id": f"probe{i + 1:02d}", "split": "probe", "group": f"probe_{category}", "template": category, "text": text, "entities": entities})
    return with_tokens(records)


def main():
    records = build()
    problems = validate(records)
    if problems:
        raise SystemExit("\n".join(problems))
    out = Path(__file__).resolve().parents[1] / "data" / "probes.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"saved {len(records)} probes to {out}")


if __name__ == "__main__":
    main()
