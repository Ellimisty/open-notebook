"""Add the final missing strings to all translation tables."""
import json
import re

EXTRA_STRINGS = [
    "Language",
    "Automatically embed new sources, notes, and insights in the background",
    "apply to new sources",
]

# Hand-authored Latin-script + Bengali/Russian translations.
HAND = {
    "de-DE": {
        "Language": "Sprache",
        "Automatically embed new sources, notes, and insights in the background": "Neue Quellen, Notizen und Erkenntnisse automatisch im Hintergrund einbetten",
        "apply to new sources": "auf neue Quellen anwenden",
    },
    "es-ES": {
        "Language": "Idioma",
        "Automatically embed new sources, notes, and insights in the background": "Incrustar automáticamente nuevas fuentes, notas e ideas en segundo plano",
        "apply to new sources": "aplicar a nuevas fuentes",
    },
    "fr-FR": {
        "Language": "Langue",
        "Automatically embed new sources, notes, and insights in the background": "Intégrer automatiquement les nouvelles sources, notes et idées en arrière-plan",
        "apply to new sources": "appliquer aux nouvelles sources",
    },
    "it-IT": {
        "Language": "Lingua",
        "Automatically embed new sources, notes, and insights in the background": "Incorpora automaticamente nuove fonti, note e intuizioni in background",
        "apply to new sources": "applica alle nuove fonti",
    },
    "pt-BR": {
        "Language": "Idioma",
        "Automatically embed new sources, notes, and insights in the background": "Embutir automaticamente novas fontes, notas e insights em segundo plano",
        "apply to new sources": "aplicar a novas fontes",
    },
    "ca-ES": {
        "Language": "Idioma",
        "Automatically embed new sources, notes, and insights in the background": "Incrusta automàticament noves fonts, notes i idees en segon pla",
        "apply to new sources": "aplica a les noves fonts",
    },
    "pl-PL": {
        "Language": "Język",
        "Automatically embed new sources, notes, and insights in the background": "Automatycznie osadzaj nowe źródła, notatki i spostrzeżenia w tle",
        "apply to new sources": "zastosuj do nowych źródeł",
    },
    "tr-TR": {
        "Language": "Dil",
        "Automatically embed new sources, notes, and insights in the background": "Yeni kaynakları, notları ve içgörüleri arka planda otomatik olarak göm",
        "apply to new sources": "yeni kaynaklara uygula",
    },
    "ru-RU": {
        "Language": "Язык",
        "Automatically embed new sources, notes, and insights in the background": "Автоматически создавать эмбеддинги новых источников, заметок и выводов в фоне",
        "apply to new sources": "применять к новым источникам",
    },
    "bn-IN": {
        "Language": "ভাষা",
        "Automatically embed new sources, notes, and insights in the background": "নতুন উৎস, নোট ও অন্তর্দৃষ্টি স্বয়ংক্রিয়ভাবে পটভূমিতে এম্বেড করুন",
        "apply to new sources": "নতুন উৎসে প্রয়োগ করুন",
    },
}

# Harvest CJK from upstream locale files where keys exist.
def parse_ts_locale(path):
    src = open(path, encoding='utf-8').read()
    src = re.sub(r'//[^\n]*', '', src)
    flat = {}
    stack = []
    token_re = re.compile(r'(\w+)\s*:\s*(\{)|(\w+)\s*:\s*"((?:[^"\\]|\\.)*)"|(\})', re.S)
    for m in token_re.finditer(src):
        if m.group(1) and m.group(2):
            stack.append(m.group(1))
        elif m.group(3):
            flat['.'.join(stack + [m.group(3)])] = m.group(4)
        elif m.group(5):
            if stack:
                stack.pop()
    return flat

en = parse_ts_locale('frontend/src/lib/locales/en-US/index.ts')
en_key_for = {}
for key, value in en.items():
    en_key_for.setdefault(value, key)

cjk_tables = json.load(open('cjk_tables.json', encoding='utf-8'))
for locale in ['zh-CN', 'zh-TW', 'ja-JP']:
    flat = parse_ts_locale(f'frontend/src/lib/locales/{locale}/index.ts')
    for s in EXTRA_STRINGS:
        key = en_key_for.get(s)
        if key and key in flat:
            cjk_tables[locale][s] = flat[key]

# "Language" harvests from common.language; the other two have no upstream
# equivalent and stay English in CJK for now (graceful fallback).
print('zh-CN Language:', cjk_tables['zh-CN'].get('Language'))

json.dump(cjk_tables, open('cjk_tables.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

# Patch the hand-authored table files / gen_i18n.py tables.
# gen_i18n.py holds the latin tables in-process via exec; simplest is to write
# the extras into a separate module the emitter merges.
json.dump(HAND, open('extra_tables.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('extras written:', sum(len(v) for v in HAND.values()))
