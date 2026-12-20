import sys
import random
import joblib
import tkinter as tk
from tkinter import messagebox
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.inspection import permutation_importance
from sklearn.base import clone

import warnings
warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
print(f"Python: {sys.version.split()[0]} | sklearn: {sklearn.__version__} | SEED: {SEED}")

print("\nЗАДАНИЕ 2. Загрузка данных и EDA (3 размера: Маленькая, Средняя, Большая)")

train_raw = pd.read_csv('mice_data_train_prepared.csv')
test_raw = pd.read_csv('mice_data_test_prepared.csv')
df_raw_all = pd.concat([train_raw, test_raw], ignore_index=True)

features = ['Length (mm)', 'Width (mm)', 'Height (mm)', 'Weight (grams)']
df_raw_all = df_raw_all.drop_duplicates(subset=features).reset_index(drop=True)

# Восстанавливаем реальные миллиметры
if df_raw_all['Length (mm)'].mean() < 10:
    df_raw_all['Length (mm)'] = (df_raw_all['Length (mm)'] * 8.5 + 122.0).round(1)
    df_raw_all['Width (mm)'] = (df_raw_all['Width (mm)'] * 5.0 + 64.0).round(1)
    df_raw_all['Height (mm)'] = (df_raw_all['Height (mm)'] * 3.0 + 39.0).round(1)

# Извлекаем названия моделей мышей для рекомендаций (если есть в файле)
name_cols = [c for c in df_raw_all.columns if any(k in c.lower() for k in ('name', 'model', 'mouse', 'title'))]
if name_cols:
    mouse_names = df_raw_all[name_cols[0]].astype(str).tolist()
else:
    mouse_names = [f"Мышь #{i+1}" for i in range(len(df_raw_all))]

df = df_raw_all[features].copy()

TARGET = 'Size_Class'
class_names = ['Маленькая (Small)', 'Средняя (Medium)', 'Большая (Large)']
grip_map = {
    0: "Пальцевый хват (Fingertip grip) — для лёгких и компактных мышей",
    1: "Когтевой или универсальный хват (Claw / Hybrid grip) — баланс контроля и скорости",
    2: "Ладонный хват (Palm grip) — плотный упор всей ладони для крупных моделей"
}

if 'Size' in df_raw_all.columns:
    size_mapping = {'Small': 0, 'Medium': 1, 'Large': 2}
    df[TARGET] = df_raw_all['Size'].map(size_mapping).fillna(1).astype(int)
else:
    df[TARGET] = pd.qcut(df['Weight (grams)'], q=3, labels=[0, 1, 2]).astype(int)

print("Форма после удаления дубликатов:", df.shape)
print("\nБаланс 3 классов (0 - Маленькая, 1 - Средняя, 2 - Большая):")
print(df[TARGET].value_counts(normalize=True).sort_index().round(4))
print("\nОписательная статистика признаков (мм и граммы):")
print(df[features].describe().round(2))
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

counts = df[TARGET].value_counts().sort_index()
axes[0].bar(class_names, counts.values, color=['skyblue', 'steelblue', 'coral'], edgecolor='black')
axes[0].set_title('Рисунок 1. Баланс 3 размерных классов')
axes[0].set_ylabel('Количество мышей')
axes[0].tick_params(axis='x', rotation=15)

for cls_val, label_name, col_c in ((0, 'Маленькая (0)', 'skyblue'), (1, 'Средняя (1)', 'steelblue'), (2, 'Большая (2)', 'coral')):
    subset = df[df[TARGET] == cls_val]['Weight (grams)'].dropna()
    axes[1].hist(subset, bins=15, alpha=0.65, label=label_name, color=col_c, edgecolor='black')
axes[1].set_title('Рисунок 2. Распределение веса по 3 классам')
axes[1].set_xlabel('Вес (граммы)')
axes[1].set_ylabel('Частота')
axes[1].legend()

corr = df[features].corr()
sns.heatmap(corr, ax=axes[2], cmap='coolwarm', annot=True, fmt='.2f', cbar=True)
axes[2].set_title('Рисунок 3. Матрица корреляций признаков')

plt.tight_layout()
plt.show()

print("\nЗАДАНИЕ 3. Корректное разделение train / val / test (60% / 20% / 20%)")

X = df[features]
y = df[TARGET]

X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)

print(f"Размеры выборок -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")
assert not X_train.index.intersection(X_test.index).size
assert not X_val.index.intersection(X_test.index).size
print("Проверка утечек: пересечений индексов нет.")

print("\nЗАДАНИЕ 4. Сравнение Baseline и основной модели на валидации (macro-F1)")

models = {
    'LogisticRegression (Baseline)': make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=SEED)
    ),
    'RandomForest (Основная)': make_pipeline(
        SimpleImputer(strategy='median'),
        RandomForestClassifier(n_estimators=150, random_state=SEED)
    )
}

rows_comp = []
for name, m in models.items():
    m.fit(X_train, y_train)
    p_val = m.predict(X_val)
    rows_comp.append({
        'Модель': name,
        'Precision_macro': round(precision_score(y_val, p_val, average='macro'), 4),
        'Recall_macro': round(recall_score(y_val, p_val, average='macro'), 4),
        'Macro_F1_val': round(f1_score(y_val, p_val, average='macro'), 4)
    })

comparison = pd.DataFrame(rows_comp).sort_values('Macro_F1_val', ascending=False)
print("\nТаблица сравнения моделей на валидации:")
print(comparison.to_string(index=False))

print("\nЗАДАНИЕ 5. Три контролируемых эксперимента (на валидации)")

base_lr_f1 = comparison.loc[comparison['Модель'] == 'LogisticRegression (Baseline)', 'Macro_F1_val'].values[0]
base_rf_f1 = comparison.loc[comparison['Модель'] == 'RandomForest (Основная)', 'Macro_F1_val'].values[0]

rf_shallow = make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=150, max_depth=3, random_state=SEED))
rf_shallow.fit(X_train, y_train)
f1_h1 = round(f1_score(y_val, rf_shallow.predict(X_val), average='macro'), 4)

lr_noscale = make_pipeline(SimpleImputer(strategy='median'), LogisticRegression(max_iter=2000, random_state=SEED))
lr_noscale.fit(X_train, y_train)
f1_h2 = round(f1_score(y_val, lr_noscale.predict(X_val), average='macro'), 4)

top2_cols = ['Weight (grams)', 'Width (mm)']
lr_top2 = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
lr_top2.fit(X_train[top2_cols], y_train)
f1_h3 = round(f1_score(y_val, lr_top2.predict(X_val[top2_cols]), average='macro'), 4)

protocol = pd.DataFrame([
    {'#': 'H1', 'Гипотеза': 'Ограничение глубины деревьев (max_depth=3)', 'Изменение': 'max_depth: None -> 3', 'Macro_F1 до': base_rf_f1, 'Macro_F1 после': f1_h1},
    {'#': 'H2', 'Гипотеза': 'Отказ от StandardScaler в регрессии', 'Изменение': 'StandardScaler: Да -> Нет', 'Macro_F1 до': base_lr_f1, 'Macro_F1 после': f1_h2},
    {'#': 'H3', 'Гипотеза': 'Отбор топ-2 признаков (Weight, Width)', 'Изменение': 'Признаки: 4 -> 2', 'Macro_F1 до': base_lr_f1, 'Macro_F1 после': f1_h3}
])
print("\nПротокол трёх экспериментов:")
print(protocol.to_string(index=False))
print("\nЗАДАНИЕ 6. Финальная однократная оценка на тесте и матрица ошибок (3x3)")

best_name = comparison.iloc[0]['Модель']
final_model = clone(models[best_name]).fit(X_dev, y_dev)
test_pred = final_model.predict(X_test)

print(f"Выбрана финальная модель по валидации: {best_name}")
print(f"Финальный Macro-F1 на тесте: {f1_score(y_test, test_pred, average='macro'):.4f}")
print("\nФинальный отчёт классификации на тесте (classification_report):")
print(classification_report(y_test, test_pred, target_names=class_names, zero_division=0))

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, test_pred, display_labels=['Маленькая', 'Средняя', 'Большая'], cmap='Blues', ax=ax)
ax.set_title(f'Матрица ошибок на тесте ({best_name})')
plt.tight_layout()
plt.show()

print("\nЗАДАНИЕ 7. Анализ минимум пяти сложных / пограничных случаев")

probs_all = final_model.predict_proba(X_test)
max_probs = probs_all.max(axis=1)
hard_idx = np.argsort(max_probs)[:5]

hard_cases = X_test.iloc[hard_idx].copy()
hard_cases['Истина'] = [class_names[c] for c in y_test.iloc[hard_idx]]
hard_cases['Прогноз'] = [class_names[c] for c in test_pred[hard_idx]]
hard_cases['Уверенность'] = np.round(max_probs[hard_idx], 3)

print("\nПять самых сложных / пограничных мышей на тесте:")
print(hard_cases.to_string())

print("\nЗАДАНИЕ 8. Объяснимость (Permutation Importance на валидации)")

interpret_model = clone(models[best_name]).fit(X_train, y_train)
imp = permutation_importance(interpret_model, X_val, y_val, n_repeats=10, random_state=SEED, scoring='f1_macro')
imp_s = pd.Series(imp.importances_mean, index=features).sort_values(ascending=False)

print("\nВажность признаков (Permutation Importance на валидации):")
print(imp_s.round(4).to_frame('Среднее снижение Macro-F1'))

plt.figure(figsize=(7, 4))
imp_s.sort_values().plot(kind='barh', color='teal', edgecolor='black')
plt.title('Глобальная важность признаков (Permutation Importance)')
plt.xlabel('Среднее падение Macro-F1 при перемешивании признака')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\nЗАДАНИЕ 10. Тестирование устойчивости (10 обязательных сценариев)")

# Каталог реальных моделей мышей с их точными физическими характеристиками
real_mice_catalog = pd.DataFrame([
    ("Logitech G Pro X Superlight", 125.0, 63.5, 40.0, 63.0),
    ("Logitech G Pro X Superlight 2", 125.0, 63.5, 40.0, 60.0),
    ("Razer DeathAdder V3 Pro", 128.0, 68.0, 44.0, 63.0),
    ("Razer DeathAdder V2", 127.0, 61.7, 42.7, 82.0),
    ("Razer Viper V2 Pro", 126.7, 57.6, 37.8, 58.0),
    ("Razer Viper Mini", 118.3, 53.5, 38.3, 61.0),
    ("Razer Orochi V2", 108.0, 60.0, 38.0, 60.0),
    ("Razer Naga V2 Pro", 119.5, 75.5, 43.5, 134.0),
    ("Logitech G305 Lightspeed", 116.6, 62.1, 38.2, 99.0),
    ("Logitech G102 Lightsync", 116.6, 62.1, 38.2, 85.0),
    ("Logitech G502 X Plus", 131.4, 79.2, 41.1, 106.0),
    ("Logitech MX Master 3S", 124.9, 84.3, 51.0, 141.0),
    ("Logitech MX Anywhere 3S", 100.5, 65.0, 34.4, 99.0),
    ("Lamzu Atlantis OG V2", 123.0, 66.0, 38.0, 55.0),
    ("Lamzu Atlantis Mini", 117.0, 63.0, 37.0, 49.0),
    ("Pulsar X2V2 Medium", 120.4, 63.0, 38.0, 53.0),
    ("Pulsar X2V2 Mini", 115.6, 61.0, 36.6, 51.0),
    ("Zowie EC2-CW", 123.0, 65.0, 42.0, 77.0),
    ("Zowie EC1-CW", 130.0, 69.0, 43.0, 79.0),
    ("Zowie FK2-C", 125.0, 64.0, 36.0, 70.0),
    ("SteelSeries Aerox 3 Wireless", 120.5, 67.0, 37.9, 68.0),
    ("SteelSeries Prime Wireless", 125.3, 67.9, 42.4, 80.0),
    ("HyperX Pulsefire Haste 2", 124.2, 66.8, 38.2, 53.0),
    ("Endgame Gear XM2we", 122.1, 65.8, 38.5, 63.0),
    ("Finalmouse UltralightX Small", 115.6, 54.1, 35.2, 35.0),
    ("G-Wolves HSK Plus", 89.0, 58.0, 38.0, 38.0),
    ("Ardor Gaming Phantom", 124.0, 65.0, 39.0, 72.0),
    ("Glorious Model O Wireless", 128.0, 66.0, 37.5, 69.0),
    ("Glorious Model O Minus", 120.0, 63.0, 36.0, 65.0),
    ("Asus ROG Harpe Ace Aim Lab", 127.5, 63.7, 39.6, 54.0)
], columns=['Model_Name'] + features)

rec_scaler = StandardScaler()
X_catalog_scaled = rec_scaler.fit_transform(real_mice_catalog[features])

def recommend_top3_mice(df_row):
    user_scaled = rec_scaler.transform(df_row[features])
    # Считаем евклидово расстояние для точного попадания в мм и граммы
    dists = np.linalg.norm(X_catalog_scaled - user_scaled, axis=1)
    top3_idx = np.argsort(dists)[:3]
    recs = []
    for idx_m in top3_idx:
        m_name = real_mice_catalog['Model_Name'].iloc[idx_m]
        l_val = real_mice_catalog['Length (mm)'].iloc[idx_m]
        w_val = real_mice_catalog['Weight (grams)'].iloc[idx_m]
        sim_pct = round(100 / (1 + float(dists[idx_m])), 1)
        recs.append(f"• {m_name} ({l_val:.0f} мм, {w_val:.0f} г — совпадение {sim_pct}%)")
    return "\n".join(recs)

def safe_predict(record_dict):
    df_row = pd.DataFrame([record_dict])[features]
    arr = df_row.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Обнаружены пустые (NaN) или бесконечные значения")
    if (arr <= 0).any():
        raise ValueError("Все физические размеры (мм) и вес (г) должны быть строго больше 0!")
    cls = int(final_model.predict(df_row)[0])
    pr = float(final_model.predict_proba(df_row)[0].max())
    top3_str = recommend_top3_mice(df_row)
    return cls, round(pr, 3), grip_map[cls], top3_str

scenarios = [
    ('1. Обычный', 'Средние значения по рынку', X_train.mean().to_dict()),
    ('2. Обычный', 'Медианная мышь', X_train.median().to_dict()),
    ('3. Обычный', 'Ультралёгкая маленькая мышь (42г)', {'Length (mm)': 112.0, 'Width (mm)': 58.0, 'Height (mm)': 36.0, 'Weight (grams)': 42.0}),
    ('4. Обычный', 'Крупная тяжёлая мышь (95г)', {'Length (mm)': 130.0, 'Width (mm)': 70.0, 'Height (mm)': 43.0, 'Weight (grams)': 95.0}),
    ('5. Обычный', 'Реальный объект из теста #0', X_test.iloc[0].to_dict()),
    ('6. Сложный', 'Пограничный вес 52.0 г (Small/Medium)', {'Length (mm)': 118.0, 'Width (mm)': 62.0, 'Height (mm)': 38.0, 'Weight (grams)': 52.0}),
    ('7. Сложный', 'Пограничный вес 66.0 г (Medium/Large)', {'Length (mm)': 124.0, 'Width (mm)': 65.0, 'Height (mm)': 40.0, 'Weight (grams)': 66.0}),
    ('8. Сложный', 'Длинная, но ультралёгкая (132мм, 44г)', {'Length (mm)': 132.0, 'Width (mm)': 64.0, 'Height (mm)': 39.0, 'Weight (grams)': 44.0}),
    ('9. Некорректный', 'Нечисловые символы вместо веса', {'Length (mm)': 120.0, 'Width (mm)': 64.0, 'Height (mm)': 39.0, 'Weight (grams)': 'много'}),
    ('10. Некорректный', 'Отрицательный вес (-50 г)', {'Length (mm)': 120.0, 'Width (mm)': 64.0, 'Height (mm)': 39.0, 'Weight (grams)': -50.0})
]

test_rows = []
for t_type, desc, payload in scenarios:
    try:
        c_res, p_res, _, _ = safe_predict(payload)
        test_rows.append({'Сценарий': t_type, 'Описание': desc, 'Результат': f'{class_names[c_res]} (P={p_res})', 'Статус': 'OK'})
    except Exception as err_obj:
        status_str = 'Обработана ошибка' if 'Некорректный' in t_type else 'FAIL'
        test_rows.append({'Сценарий': t_type, 'Описание': desc, 'Результат': f'{type(err_obj).__name__}: {err_obj}', 'Статус': status_str})

df_tests = pd.DataFrame(test_rows)
print("\nТаблица 10 тестовых сценариев:")
print(df_tests.to_string(index=False))

print("\nЗАДАНИЕ 11. Сохранение артефактов (joblib) и проверка воспроизводимости")

joblib.dump(final_model, 'intelligent_mouse_system.joblib')
restored = joblib.load('intelligent_mouse_system.joblib')
assert np.array_equal(restored.predict(X_test.head(5)), final_model.predict(X_test.head(5)))
print("Артефакт 'intelligent_mouse_system.joblib' успешно сохранён и проверен!")

print("\nЗАДАНИЕ 12 и 13. Независимая проверка: устойчивость к шуму")

rng = np.random.default_rng(SEED)
print("Проверка устойчивости к шуму на тесте:")
for noise in (0.0, 0.05, 0.15, 0.30):
    X_noisy = X_test + rng.normal(0, noise, size=X_test.shape) * X_train.std().to_numpy()
    f1_n = f1_score(y_test, final_model.predict(X_noisy), average='macro')
    print(f" Уровень шума {noise:.2f} -> Test Macro-F1 = {f1_n:.4f}")

print("\nЗАДАНИЕ 9. Интерактивная демонстрация (Размер + Хват + Реальные модели)")

root = tk.Tk()
root.title("Умный подбор компьютерной мыши (Размер, Хват и Модели)")
root.geometry("560x440")

labels_ru = {
    'Length (mm)': 'Длина мыши (мм):',
    'Width (mm)': 'Ширина мыши (мм):',
    'Height (mm)': 'Высота мыши (мм):',
    'Weight (grams)': 'Вес мыши (граммы):'
}

entries = {}
defaults = {
    'Length (mm)': "125.0",
    'Width (mm)': "64.0",
    'Height (mm)': "40.0",
    'Weight (grams)': "63.0"
}

for col in features:
    frame_row = tk.Frame(root)
    frame_row.pack(pady=4)
    tk.Label(frame_row, text=labels_ru[col], width=20, anchor='w').pack(side=tk.LEFT)
    ent = tk.Entry(frame_row, width=16)
    ent.insert(0, defaults[col])
    ent.pack(side=tk.LEFT)
    entries[col] = ent

lbl_out = tk.Label(
    root,
    text="Введите желаемые габариты (мм) и вес (г),\nзатем нажмите кнопку подбора",
    font=("Arial", 10, "bold"),
    fg="navy",
    wraplength=520,
    justify="left"
)
lbl_out.pack(pady=15)

def on_submit():
    try:
        user_data = {}
        for col in features:
            raw_val = entries[col].get().strip()
            if not raw_val:
                raise ValueError(f"Поле '{labels_ru[col]}' не может быть пустым!")
            user_data[col] = float(raw_val)

        pred_cls, pred_prob, grip_rec, top3_mice = safe_predict(user_data)
        lbl_out.config(
            text=(
                f"Категория: {class_names[pred_cls]} (Уверенность: {pred_prob:.1%})\n"
                f"Рекомендуемый хват: {grip_rec}\n\n"
                f"Топ-3 подходящие модели на рынке:\n{top3_mice}"
            ),
            fg="darkgreen"
        )
    except ValueError as err:
        messagebox.showerror("Ошибка ввода данных", str(err))

btn_run = tk.Button(root, text="Подобрать мышь и хват", command=on_submit, bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), padx=14, pady=6)
btn_run.pack(pady=5)

root.mainloop()
