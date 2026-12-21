import argparse
import json
import random
import re
from pathlib import Path

TYPES = ["ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА", "ИДЕНТИФИКАТОР", "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ"]
LABELS = ["O"] + [f"B-{t}" for t in TYPES] + [f"I-{t}" for t in TYPES]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
SPLITS = ["train", "val", "test"]
SEED = 42

PATIENTS = {"train": 70, "val": 28, "test": 32}
RECORDS_PER_PATIENT = 4
NEG_PER_TEMPLATE = {"train": 6, "val": 2, "test": 2}

TOKEN_RE = re.compile(r"\w+(?:-\w+)*|[^\w\s]", re.UNICODE)

MALE_SURNAMES = ["Иванов", "Петров", "Сидоров", "Смирнов", "Кузнецов", "Попов", "Соколов", "Лебедев", "Козлов", "Новиков", "Морозов", "Волков", "Соловьёв", "Виноградов", "Иванов-Петров", "Соколов-Смирнов", "Рабинович", "Васнецов"]
FEMALE_SURNAMES = ["Иванова", "Петрова", "Сидорова", "Смирнова", "Кузнецова", "Попова", "Соколова", "Лебедева", "Козлова", "Новикова", "Морозова", "Волкова", "Соловьёва", "Виноградова", "Иванова-Петрова", "Рабинович"]
MALE_NAMES = ["Иван", "Пётр", "Алексей", "Сергей", "Андрей", "Николай", "Михаил", "Дмитрий", "Артём", "Игорь", "Олег", "Виктор", "Павел", "Роман", "Максим"]
FEMALE_NAMES = ["Ирина", "Ольга", "Мария", "Анна", "Дарья", "Софья", "Вера", "Нина", "Екатерина", "Полина", "Татьяна", "Светлана", "Юлия", "Ксения", "Людмила"]
MALE_PATRONYMICS = ["Иванович", "Петрович", "Сидорович", "Алексеевич", "Сергеевич", "Андреевич", "Николаевич", "Михайлович", "Дмитриевич", "Олегович", "Игоревич", "Викторович", "Павлович", "Романович", "Максимович"]
FEMALE_PATRONYMICS = ["Ивановна", "Петровна", "Сидоровна", "Алексеевна", "Сергеевна", "Андреевна", "Николаевна", "Михайловна", "Дмитриевна", "Олеговна", "Игоревна", "Викторовна", "Павловна", "Романовна", "Ильинична"]

CITIES = ["Петрозаводск", "Кондопога", "Сегежа", "Костомукша", "Сортавала", "Медвежьегорск", "Питкяранта", "Олонец", "Беломорск", "Кемь", "Лахденпохья", "Пудож", "Надвоицы"]
STREETS = ["Садовая", "Ленина", "Мира", "Пушкина", "Гоголя", "Заречная", "Набережная", "Комсомольская", "Заводская", "Лесная", "Школьная", "Речная", "Парковая", "Гористая"]
CITY_PREPOSITIONS = ["г. {city}", "г. {city}", "г. {city}", "с. {city}", "г.{city}", "город {city}", "г. {city_в}", "в г. {city_п}"]
ADDRESS_TEMPLATES = ["ул. {street}, д. {n1}, кв. {n2}", "ул. {street}, д. {n1}", "{street} ул., {n1}-{n2}", "пр-т {street}, д. {n1}, кв. {n2}", "ул. {street_р}, д. {n1}"]

ORGS = ["ГБУЗ «Учебная больница»", "ООО «Учебная клиника»", "Учебная поликлиника № 3", "Учебная городская больница", "Кафедра учебной терапии", "Учебный центр диагностики", "ГБУЗ «Учебная стоматология»", "Учебная районная больница"]

DATE_FORMATS = ["%d.%m.%Y", "%d.%m.%Y", "%d.%m.%Y", "%d/%m/%Y", "%d %B %Y г.", "%Y-%m-%d"]
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]
PHONE_FORMATS = ["+7 9{a} {b}-{c}-{d}", "8 (9{a}) {b}-{c}-{d}", "+7 9{a} {b} {c} {d}", "9{a} {b}-{c}-{d}", "+7-9{a}-{b}-{c}-{d}", "8 9{a} {b} {c} {d}"]


def to_cyrillic_month(date):
    return f"{date.day} {MONTHS[date.month - 1]} {date.year}"


def decline_city(city):
    return {"city_в": city[:-2] + "е" if city.endswith("а") else city, "city_п": city[:-1] + "е" if city.endswith("а") else city + "е"}


def decline_street(street):
    return street[:-2] + "ой" if street.endswith("ая") else street


def decline_person(surname, name, patronymic, female):
    if female:
        if surname.endswith("а") or surname.endswith("я"):
            s = surname[:-1]
            gen, dat = s + "ой", s + "ой"
        else:
            gen, dat = surname, surname
    else:
        gen, dat = surname + "а", surname + "у"
    if female:
        if name.endswith("ия") or name.endswith("ья"):
            ngen, ndat = name[:-1] + "и", name[:-1] + "и"
        elif name.endswith("а"):
            ngen, ndat = name[:-1] + "ы", name[:-1] + "е"
        elif name.endswith("я"):
            ngen, ndat = name[:-1] + "и", name[:-1] + "е"
        else:
            ngen, ndat = name, name
        if name == "Ольга":
            ngen, ndat = "Ольги", "Ольге"
        if name == "Дарья" or name == "Софья":
            ndat = ngen
        p = patronymic[:-1]
        pgen, pdat = p + "ы", p + "е"
    else:
        male = {"Артём": ("Артёма", "Артёму"), "Пётр": ("Петра", "Петру"), "Павел": ("Павла", "Павлу")}
        if name in male:
            ngen, ndat = male[name]
        elif name.endswith("й") or name.endswith("ь"):
            ngen, ndat = name[:-1] + "я", name[:-1] + "ю"
        else:
            ngen, ndat = name + "а", name + "у"
        pgen, pdat = patronymic + "а", patronymic + "у"
    return {"gen": f"{gen} {ngen} {pgen}", "dat": f"{dat} {ndat} {pdat}"}


TEMPLATES = [
    (1, "train", "Пациент {name}, {date} рождения, поступил в {org} по направлению из {org2}."),
    (2, "train", "ФИО: {name}.\nДата рождения: {date}.\nПолис ОМС: {polis}.\nТелефон для связи: {phone}."),
    (3, "train", "Анамнез: {name_short}, {age}, {city}. Жалобы на головную боль в течение 5 дней."),
    (4, "train", "Карта {n} от {date}. Пациент {name}, СНИЛС {snils}, зарегистрирован: {address}."),
    (5, "train", "{name} ({age}) обратился в {org}. E-mail: {email}."),
    (6, "train", "Выписка для {name_short}. ЕНП: {enp}. Лечащий врач: {doctor}."),
    (7, "train", "Пациентка {name_f}, {date} г. р., проживает в {city0}, телефон {phone}."),
    (8, "train", "Заключение {org}: больной {name_short}, палата {room}, температура 38,6, АД 120/80."),
    (9, "train", "Плановая госпитализация {name} на {date}. Контактное лицо: {name2}, {phone}."),
    (10, "train", "{name}, пол: мужской, возраст {age}, документ: полис серии {ser} № {polis}."),
    (11, "train", "Адрес: {address}. Организация: {org}. Пациент: {name}, {email}."),
    (12, "val", "Осмотр проведён {date} в {org}. Пациент {name}, {age}. Диагноз: гипертоническая болезнь II стадии."),
    (13, "test", "{name_short}, {age}; направлен в {city} для консультации. Запись по телефону {phone}."),
    (14, "train", "История болезни № {n}. {name}, дата рождения {date}, СНИЛС {snils}, ЕНП {enp}, полис {polis}."),
    (15, "train", "Письмо от {email}: прошу выдать выписку по карте пациента {name}, {date} рождения."),
    (16, "train", "Перевод из {org} в {org2}. Пациент {name}, {age}, зарегистрирован: {city}, {address}."),
    (17, "test", "Звонок на {phone} в {time}. Абонент {name} уточнил запись к врачу на {date}."),
    (18, "train", "Врач {doctor} провёл приём {date}. Пациент {name}, {age}, оплата по договору № {n}."),
    (19, "train", "{name_f}, {age}, инвалидность {grp} группы с {year} года."),
    (20, "train", "Родитель: {name2}, {phone}. Ребёнок {name3}, {age_c}, {address}."),
    (21, "val", "Консультация {name} у врача {doctor} ({email}) назначена на {date} в {room} кабинете."),
    (22, "train", "Приёмный покой {org}. Доставлен {name_short}, {age}, без документов, полис неизвестен, телефон {phone}."),
    (23, "test", "Контрольный осмотр: {name}, {city}, рост 172 см, вес 70 кг, пульс 72."),
    (24, "train", "Эпикриз: {name_f}, {date}, операция в {org}, наблюдается по адресу {address}, e-mail {email}."),
    (25, "train", "Пациент {name} подписал согласие {date}. Копия направлена на {email}, оригинал хранится в {org}."),
    (26, "val", "Скорая помощь: вызов к {name2}, {address}, {city}, телефон {phone}."),
    (27, "test", "Диспансерный учёт: {name_short}, {age}, полис {polis}, следующая явка {date}."),
    (28, "train", "Запись в журнале: {time}, {name}, {age}, направлен на КТ, счёт-договор {n} от {date}."),
    (29, "test", "Уведомление {org}: пациент {name} ({date}) не явился. Связаться по адресу {email}."),
    (30, "test", "Справка выдана {name_f}, {age}, по месту требования, {city}, {date}."),
    (31, "train", "Выдать справку {name_dat}. Организация: {org}. Проверить полис {polis} и СНИЛС {snils}."),
    (32, "test", "Пациент из {address} набрал {phone} и попросил перенести визит с {date} на {date2}."),
    (33, "val", "Повторный приём в ГБУЗ «Учебная\nбольница»: {name}, {age}, {email}, {phone}."),
    (34, "train", "Заключение подписано врачом {doctor_dat}, {date}, {org}. Пациент {name_f}."),
    (35, "test", "Кабинет {room}, {city}, {address}: явка {name2} с ребёнком {name3} ({age_c}), {date}."),
    (36, "val", "Пациент {name}, {date}, телефон {phone}, ЕНП {enp}, {org2}."),
    (37, "test", "Контакт: {name2}, {phone}, {email}. Осмотр {name_short} ({age}) выполнен {date}."),
]

NEGATIVE_TEMPLATES = [
    (101, "Пациент поступил с жалобами на головную боль в течение 5 дней. Назначена терапия, контроль через 7 дней."),
    (102, "Анализ крови от прошлой недели: гемоглобин 138 г/л, лейкоциты 6,2, СОЭ 4 мм/ч."),
    (103, "Температура 38,6, АД 120/80, пульс 72. Диагноз: гипертоническая болезнь II стадии."),
    (104, "Проведена процедура УЗИ брюшной полости, патологий не выявлено. Рекомендовано повторить через 3 месяца."),
    (105, "Назначение: препарат по 1 таблетке 2 раза в день курсом 10 дней, дозировка 500 мг."),
    (106, "Палата № 12, пост 2, дневной стационар. Обход выполнен в 9:00."),
    (107, "Аллергологический анамнез не отягощён. Вакцинация проведена по графику."),
    (108, "Заключение: клинически здоров, к спортивным нагрузкам годен с ограничением по кардиологии."),
    (109, "План лечения: физиотерапия 10 сеансов, ЛФК, контрольный осмотр через 2 недели."),
    (110, "Рентгенография грудной клетки в двух проекциях, патологии органов дыхания не обнаружены."),
    (111, "Счёт за услуги сформирован в соответствии с прейскурантом, скидка по договору 5 процентов."),
    (112, "Консилиум рекомендовал продолжить наблюдение в дневном стационаре до улучшения состояния."),
]


class RNG(random.Random):
    pass


def make_person(rng, used, female=None):
    while True:
        female = rng.random() < 0.5 if female is None else female
        s = rng.choice(FEMALE_SURNAMES if female else MALE_SURNAMES)
        n = rng.choice(FEMALE_NAMES if female else MALE_NAMES)
        p = rng.choice(FEMALE_PATRONYMICS if female else MALE_PATRONYMICS)
        if (s, n, p) not in used:
            used.add((s, n, p))
            return s, n, p, female


def name_forms(person):
    s, n, p, female = person
    return {
        "name": f"{s} {n} {p}",
        "name_f" if female else "name_m": f"{s} {n} {p}",
        "name_short": f"{s} {n[0]}. {p[0]}.",
        **decline_person(s, n, p, female),
    }


def build_patient(rng, used_names, used_values):
    person = make_person(rng, used_names)
    doctor = make_person(rng, used_names)
    contact = make_person(rng, used_names)
    child = make_person(rng, used_names)
    import datetime

    birth = datetime.date(1930, 1, 1) + datetime.timedelta(days=rng.randrange(0, 33000))
    age = (datetime.date(2026, 1, 1) - birth).days // 365
    city = rng.choice(CITIES)
    street = rng.choice(STREETS)
    while True:
        parts = {"a": f"{rng.randrange(0, 100):02d}", "b": f"{rng.randrange(0, 1000):03d}", "c": f"{rng.randrange(0, 100):02d}", "d": f"{rng.randrange(0, 100):02d}"}
        phone = rng.choice(PHONE_FORMATS).format(**parts)
        if phone not in used_values:
            break
    while True:
        email = f"user{rng.randrange(0, 100000):05d}@{rng.choice(['example.org', 'example.com', 'example.net'])}"
        if email not in used_values:
            break
    while True:
        polis = f"{rng.randrange(0, 10000):04d} {rng.randrange(0, 1000000):06d}"
        snils = f"{rng.randrange(100, 1000)}-{rng.randrange(100, 1000)}-{rng.randrange(100, 1000)} {rng.randrange(0, 100):02d}"
        enp = f"{rng.randrange(10**15, 10**16)}"
        if not {polis, snils, enp} & used_values:
            break
    used_values.update({phone, email, polis, snils, enp})
    return {
        "person": person,
        "doctor": doctor,
        "contact": contact,
        "child": child,
        "birth": birth,
        "age": age,
        "city": city,
        "street": street,
        "phone": phone,
        "email": email,
        "polis": polis,
        "snils": snils,
        "enp": enp,
    }


def age_c(rng):
    years = rng.randrange(1, 18)
    return f"{years} {year_word(years)}" if rng.random() < 0.5 else f"{years} мес."


def year_word(age):
    if age % 100 in (11, 12, 13, 14):
        return "лет"
    return {1: "год", 2: "года", 3: "года", 4: "года"}.get(age % 10, "лет")


def date_str(rng, date):
    fmt = rng.choice(DATE_FORMATS)
    if "%B" in fmt:
        return to_cyrillic_month(date)
    return date.strftime(fmt)


def fill(rng, patient, template_id, text, record_id, split, group):
    import datetime

    nf = name_forms(patient["person"])
    df = name_forms(patient["doctor"])
    cf = name_forms(patient["contact"])
    chf = name_forms(patient["child"])
    birth = patient["birth"]
    birth2 = birth + datetime.timedelta(days=rng.randrange(1, 500))
    slots = {
        **nf,
        "name_f": nf["name"] if patient["person"][3] else cf["name"],
        "name_m": nf["name"],
        "doctor": df["name"],
        "doctor_dat": df["dat"],
        "name2": cf["name"],
        "name3": chf["name"],
        "name_short": nf["name_short"],
        "name_dat": nf["dat"],
        "date": date_str(rng, birth),
        "date2": date_str(rng, birth2),
        "age": f"{patient['age']} {year_word(patient['age'])}",
        "age_c": age_c(rng),
        "phone": patient["phone"],
        "email": patient["email"],
        "polis": patient["polis"],
        "snils": patient["snils"],
        "enp": patient["enp"],
        "city0": f"г. {patient['city']}",
        "city": rng.choice(CITY_PREPOSITIONS).format(**{"city": patient["city"], **decline_city(patient["city"])}),
        "address": rng.choice(ADDRESS_TEMPLATES).format(street=patient["street"], street_р=decline_street(patient["street"]), n1=rng.randrange(1, 120), n2=rng.randrange(1, 200)),
        "org": rng.choice(ORGS),
        "org2": rng.choice(ORGS),
        "n": rng.randrange(100, 9999),
        "ser": rng.randrange(10, 100),
        "room": rng.randrange(1, 500),
        "time": f"{rng.randrange(8, 19):02d}:{rng.randrange(0, 60):02d}",
        "year": rng.randrange(2008, 2025),
        "grp": rng.choice(["I", "II", "III"]),
    }
    pii = {"name", "name_f", "name_m", "name_short", "name_dat", "doctor", "doctor_dat", "name2", "name3", "date", "date2", "age", "age_c", "phone", "email", "polis", "snils", "enp", "city", "city0", "address", "org", "org2"}
    type_of = {
        "name": "ИМЯ", "name_f": "ИМЯ", "name_m": "ИМЯ", "name_short": "ИМЯ", "name_dat": "ИМЯ",
        "doctor": "ИМЯ", "doctor_dat": "ИМЯ", "name2": "ИМЯ", "name3": "ИМЯ",
        "date": "ДАТА", "date2": "ДАТА", "age": "ВОЗРАСТ", "age_c": "ВОЗРАСТ",
        "phone": "ТЕЛЕФОН", "email": "ПОЧТА", "polis": "ИДЕНТИФИКАТОР", "snils": "ИДЕНТИФИКАТОР", "enp": "ИДЕНТИФИКАТОР",
        "city": "МЕСТО", "city0": "МЕСТО", "address": "МЕСТО", "org": "ОРГАНИЗАЦИЯ", "org2": "ОРГАНИЗАЦИЯ",
    }
    out, entities = [], []
    pos = 0
    for m in re.finditer(r"\{(\w+)\}", text):
        out.append(text[pos:m.start()])
        key = m.group(1)
        value = str(slots[key])
        start = sum(len(x) for x in out)
        out.append(value)
        if key in pii:
            entities.append({"start": start, "end": start + len(value), "type": type_of[key], "text": value})
        pos = m.end()
    out.append(text[pos:])
    return {"id": record_id, "split": split, "group": group, "template": template_id, "text": "".join(out), "entities": entities}


def generate(seed=SEED):
    rng = RNG(seed)
    used_names, used_values = set(), set()
    records = []
    counter = 0
    for split in SPLITS:
        common = [t for t in TEMPLATES if t[1] == "train"]
        own = [t for t in TEMPLATES if t[1] == split]
        for i in range(PATIENTS[split]):
            patient = build_patient(rng, used_names, used_values)
            group = f"p_{split}_{i:03d}"
            chosen = rng.sample(common, 3) if split == "train" else rng.sample(common, RECORDS_PER_PATIENT - 1) + [rng.choice(own)]
            for tid, _, text in chosen:
                counter += 1
                records.append(fill(rng, patient, tid, text, f"r{counter:04d}", split, group))
        for tid, text in NEGATIVE_TEMPLATES:
            for k in range(NEG_PER_TEMPLATE[split]):
                counter += 1
                records.append({"id": f"r{counter:04d}", "split": split, "group": f"neg_{split}_{tid}", "template": tid, "text": text, "entities": []})
    return records


def tokenize_words(text):
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def words_to_bio(words, entities):
    labels = []
    for _, ws, we in words:
        label = "O"
        for e in entities:
            if ws >= e["start"] and we <= e["end"]:
                label = ("B-" if ws == e["start"] else "I-") + e["type"]
                break
        labels.append(label)
    return labels


def bio_to_entities(words, labels):
    entities, cur = [], None
    for (tok, ws, we), lab in zip(words, labels):
        if lab.startswith("B-"):
            if cur:
                entities.append(cur)
            cur = {"start": ws, "end": we, "type": lab[2:]}
        elif lab.startswith("I-") and cur and cur["type"] == lab[2:]:
            cur["end"] = we
        else:
            if cur:
                entities.append(cur)
            cur = None
    if cur:
        entities.append(cur)
    return entities


def validate(records):
    problems = []
    for r in records:
        text = r["text"]
        spans = sorted((e["start"], e["end"]) for e in r["entities"])
        prev_end = 0
        for s, e in spans:
            if s < 0 or e > len(text) or s >= e:
                problems.append(f"{r['id']}: range out of bounds {s}-{e}")
            if s < prev_end:
                problems.append(f"{r['id']}: overlapping ranges at {s}")
            prev_end = max(prev_end, e)
        for ent in r["entities"]:
            if text[ent["start"]:ent["end"]] != ent["text"]:
                problems.append(f"{r['id']}: span text mismatch")
            if ent["type"] not in TYPES:
                problems.append(f"{r['id']}: unknown type {ent['type']}")
    return problems


def with_tokens(records):
    out = []
    for r in records:
        words = tokenize_words(r["text"])
        labels = words_to_bio(words, r["entities"])
        out.append({**r, "tokens": [w[0] for w in words], "token_spans": [[w[1], w[2]] for w in words], "labels": labels})
    return out


def load_corpus(path=None):
    path = path or Path(__file__).resolve().parents[1] / "data" / "corpus.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stats(records):
    from collections import Counter

    result = {}
    for split in SPLITS + ["all"]:
        rs = records if split == "all" else [r for r in records if r["split"] == split]
        c = Counter(e["type"] for r in rs for e in r["entities"])
        result[split] = {
            "records": len(rs),
            "negative_records": sum(1 for r in rs if not r["entities"]),
            "groups": len({r["group"] for r in rs}),
            "entities": dict(c),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default="data/corpus.jsonl")
    args = parser.parse_args()
    records = with_tokens(generate(args.seed))
    problems = validate(records)
    if problems:
        raise SystemExit("\n".join(problems[:20]))
    out = Path(__file__).resolve().parents[1] / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = stats(records)
    for k, v in st.items():
        print(k, v)
    print(f"saved {len(records)} records to {out}")


if __name__ == "__main__":
    main()
