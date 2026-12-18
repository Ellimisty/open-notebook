"""Harvest exact-match translations from upstream locale TypeScript files.

Upstream locales are nested TS objects. We flatten them to key-path -> value,
then map the Rust UI's English strings to upstream keys by exact English value
match, and harvest the same key path in each target locale.
"""
import json
import os as _os
import re

def parse_ts_locale(path):
    src = open(path, encoding='utf-8').read()
    # strip comments
    src = re.sub(r'//[^\n]*', '', src)
    # flatten: track nesting by braces; entries look like  key: "value",
    flat = {}
    stack = []
    i = 0
    token_re = re.compile(r'(\w+)\s*:\s*(\{)|(\w+)\s*:\s*"((?:[^"\\]|\\.)*)"|(\})', re.S)
    for m in token_re.finditer(src):
        if m.group(1) and m.group(2):
            stack.append(m.group(1))
        elif m.group(3):
            key = '.'.join(stack + [m.group(3)])
            flat[key] = m.group(4)
        elif m.group(5):
            if stack:
                stack.pop()
    return flat

def reverse_index(flat):
    """English value -> key path (first occurrence wins)."""
    idx = {}
    for key, value in flat.items():
        if '{{' in value:
            continue
        idx.setdefault(value, key)
    return idx

en = parse_ts_locale('frontend/src/lib/locales/en-US/index.ts')
print('en keys:', len(en))
en_by_value = reverse_index(en)

with open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'ui_strings.json'), encoding='utf-8') as f:
    strings = sorted(set(json.load(f)) | {"Notebook", "Models"})

# loose matching: exact, or case-insensitive single-word match
def find_match(s):
    if s in en_by_value:
        return en_by_value[s]
    low = s.lower()
    for value, key in en_by_value.items():
        if value.lower() == low:
            return key
    return None

matched = {}
for s in strings:
    key = find_match(s)
    if key:
        matched[s] = key

print('matched:', len(matched), 'of', len(strings))
for s, k in sorted(matched.items()):
    print(f'  {s!r} -> {k}')

with open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'cjk_matches.json'), 'w', encoding='utf-8') as f:
    json.dump(matched, f, ensure_ascii=False, indent=1)

# harvest translations
out = {}
for locale in ['zh-CN', 'zh-TW', 'ja-JP']:
    flat = parse_ts_locale(f'frontend/src/lib/locales/{locale}/index.ts')
    table = {}
    for en_str, key in matched.items():
        if key in flat:
            table[en_str] = flat[key]
    out[locale] = table
    print(locale, 'harvested:', len(table))

with open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'cjk_tables.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
