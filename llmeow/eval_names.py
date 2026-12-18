"""Names of ImageNet animal classes in other languages, keyed by training label.

Used only to *measure* whether prompts in languages the base model already knows still
steer the images (train.py never trains on them unless P_SPANISH > 0, which uses ES_TRAIN).
EVAL_LANGS: language -> (prompt template, names).
"""

ES_TRAIN = {
    "goldfish": "un pez dorado", "great white shark": "un tiburón blanco", "ostrich": "un avestruz",
    "bald eagle": "un águila calva", "flamingo": "un flamenco", "pelican": "un pelícano",
    "king penguin": "un pingüino rey", "tabby": "un gato atigrado", "lion": "un león",
    "tiger": "un tigre", "red fox": "un zorro rojo", "timber wolf": "un lobo gris",
    "white wolf": "un lobo blanco", "giant panda": "un panda gigante", "African elephant": "un elefante africano",
    "zebra": "una cebra", "brown bear": "un oso pardo", "ice bear": "un oso polar",
    "wood rabbit": "un conejo", "monarch": "una mariposa monarca", "bee": "una abeja",
    "ladybug": "una mariquita", "loggerhead": "una tortuga boba", "African chameleon": "un camaleón",
    "African crocodile": "un cocodrilo", "black swan": "un cisne negro", "goose": "un ganso",
    "macaw": "un guacamayo", "Siberian husky": "un husky siberiano", "Egyptian cat": "un gato egipcio",
    "cougar": "un puma", "leopard": "un leopardo", "cheetah": "un guepardo",
    "ox": "un buey", "ram": "un carnero", "orangutan": "un orangután",
    "gorilla": "un gorila", "chimpanzee": "un chimpancé", "lesser panda": "un panda rojo",
    "puffer": "un pez globo", "jellyfish": "una medusa", "snail": "un caracol",
    "killer whale": "una orca", "sea lion": "un león marino", "fox squirrel": "una ardilla",
    "beaver": "un castor", "porcupine": "un puercoespín", "tarantula": "una tarántula",
    "scorpion": "un escorpión",
}

ES_TEST = {
    "hippopotamus": "un hipopótamo", "hog": "un cerdo", "three-toed sloth": "un perezoso",
    "otter": "una nutria", "skunk": "una mofeta", "badger": "un tejón",
    "Arabian camel": "un dromedario", "bison": "un bisonte", "hare": "una liebre",
    "mink": "un visón", "weasel": "una comadreja", "baboon": "un babuino",
    "meerkat": "una suricata", "mongoose": "una mangosta", "hyena": "una hiena",
    "lynx": "un lince", "snow leopard": "un leopardo de las nieves", "hummingbird": "un colibrí",
    "toucan": "un tucán", "peacock": "un pavo real", "vulture": "un buitre",
    "hen": "una gallina", "cock": "un gallo", "bullfrog": "una rana toro",
    "axolotl": "un ajolote", "starfish": "una estrella de mar", "sea urchin": "un erizo de mar",
    "king crab": "un cangrejo real", "American lobster": "una langosta", "dragonfly": "una libélula",
    "ant": "una hormiga", "grasshopper": "un saltamontes", "cockroach": "una cucaracha",
    "tick": "una garrapata", "hermit crab": "un cangrejo ermitaño", "dugong": "un dugongo",
    "echidna": "un equidna", "platypus": "un ornitorrinco", "water buffalo": "un búfalo de agua",
    "ibex": "una cabra montés", "gazelle": "una gacela", "marmot": "una marmota",
    "guinea pig": "un conejillo de indias",
}

FA = {
    "goldfish": "ماهی قرمز", "great white shark": "کوسه سفید بزرگ", "ostrich": "شترمرغ",
    "bald eagle": "عقاب سرسفید", "flamingo": "فلامینگو", "pelican": "پلیکان",
    "king penguin": "پنگوئن شاه", "golden retriever": "سگ گلدن رتریور", "tabby": "گربه راه‌راه",
    "lion": "شیر", "tiger": "ببر", "red fox": "روباه قرمز",
    "timber wolf": "گرگ خاکستری", "white wolf": "گرگ سفید", "giant panda": "پاندای غول‌پیکر",
    "African elephant": "فیل آفریقایی", "zebra": "گورخر", "brown bear": "خرس قهوه‌ای",
    "ice bear": "خرس قطبی", "wood rabbit": "خرگوش وحشی", "monarch": "پروانه مونارک",
    "bee": "زنبور عسل", "ladybug": "کفشدوزک", "loggerhead": "لاک‌پشت دریایی",
    "African chameleon": "آفتاب‌پرست", "African crocodile": "تمساح", "black swan": "قوی سیاه",
    "goose": "غاز", "macaw": "طوطی ماکائو", "Chihuahua": "سگ چیواوا",
    "Siberian husky": "سگ هاسکی", "Egyptian cat": "گربه مصری", "cougar": "شیر کوهی",
    "leopard": "پلنگ", "jaguar": "جگوار", "cheetah": "یوزپلنگ",
    "ox": "گاو نر", "ram": "قوچ", "orangutan": "اورانگوتان",
    "gorilla": "گوریل", "chimpanzee": "شامپانزه", "lesser panda": "پاندای سرخ",
    "puffer": "ماهی بادکنکی", "jellyfish": "عروس دریایی", "snail": "حلزون",
    "killer whale": "نهنگ قاتل", "sea lion": "شیر دریایی", "fox squirrel": "سنجاب",
    "beaver": "سگ آبی", "porcupine": "جوجه‌تیغی", "tarantula": "رتیل",
    "scorpion": "عقرب",
}

ES_ALL = {**ES_TRAIN, **ES_TEST}
EVAL_LANGS = {"es": ("una foto de {n}", ES_ALL), "fa": ("عکس یک {n}", FA)}