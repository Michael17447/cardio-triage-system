import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
import pickle
import os
import warnings

# Игнорируем безобидные предупреждения sklearn (о малом количестве примеров в классе)
warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------
# 1. ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО ДАТАСЕТА
# ----------------------------------------------
np.random.seed(42)
n = 2000

sex = np.random.binomial(1, 0.5, n)
age = np.random.triangular(0, 40, 100, n).astype(int)
arrival = np.random.choice([0, 1, 2], n, p=[0.5, 0.4, 0.1])  # 0-сам, 1-скорая, 2-санавиация
complaint = np.random.choice([0, 1, 2, 3], n, p=[0.25, 0.35, 0.2, 0.2])  # 0-травма, 1-боль в груди, 2-одышка, 3-другое

pulse = np.random.normal(80, 15, n).clip(40, 180).astype(int)
resp_rate = np.random.normal(18, 5, n).clip(8, 40).astype(int)
sbp = np.random.normal(120, 20, n).clip(70, 220).astype(int)
temp = np.random.normal(36.6, 0.8, n).clip(34, 42)
spo2 = np.random.normal(97, 3, n).clip(80, 100).astype(int)

# Целевая переменная на основе признаков
severity_score = (
    (age > 70).astype(int) * 2 +
    (arrival == 2).astype(int) * 3 +
    (complaint == 1).astype(int) * 1 +
    ((pulse > 110) | (pulse < 50)).astype(int) * 2 +
    ((resp_rate > 25) | (resp_rate < 10)).astype(int) * 2 +
    ((sbp < 90) | (sbp > 180)).astype(int) * 2 +
    ((temp > 38.5) | (temp < 35.5)).astype(int) * 2 +
    (spo2 < 92).astype(int) * 3
)
target = pd.cut(severity_score, bins=[-1, 2, 5, 8, 20], labels=[3, 2, 1, 0]).astype(int)

df = pd.DataFrame({
    'sex': sex, 'age': age, 'arrival': arrival, 'complaint': complaint,
    'pulse': pulse, 'resp_rate': resp_rate, 'sbp': sbp, 'temp': temp,
    'spo2': spo2, 'triage': target
})

# ----------------------------------------------
# 2. АНАЛИЗ ДАННЫХ (ОСМЫСЛЕННЫЕ ГРАФИКИ)
# ----------------------------------------------
os.makedirs("output", exist_ok=True)

# График 1: Возраст по категориям тяжести
plt.figure(figsize=(10, 5))
sns.boxplot(x='triage', y='age', data=df, order=[3, 2, 1, 0])
plt.title("Возраст пациентов в зависимости от категории тяжести")
plt.xlabel("Категория (3-низкая, 0-критическая)")
plt.ylabel("Возраст")
plt.savefig("output/age_by_triage.png")
plt.close()

# График 2: Способ прибытия по категориям
arrival_triage = df.groupby(['triage', 'arrival']).size().unstack()
arrival_triage.plot(kind='bar', stacked=True, figsize=(8, 4))
plt.title("Способ прибытия по категориям тяжести")
plt.xlabel("Категория тяжести (0-критическая, 3-низкая)")
plt.ylabel("Количество пациентов")
plt.legend(["Сам", "Скорая", "Санавиация"])
plt.tight_layout()
plt.savefig("output/arrival_by_triage.png")
plt.close()

# График 3: Сатурация – критические vs остальные
df['critical'] = df['triage'].apply(lambda x: 1 if x == 0 else 0)
sns.histplot(data=df, x='spo2', hue='critical', kde=True, bins=20)
plt.title("Сатурация O2: критическая vs остальные")
plt.savefig("output/spo2_dist.png")
plt.close()

# ----------------------------------------------
# 3. ПОДГОТОВКА ДАННЫХ
# ----------------------------------------------
features = ['sex', 'age', 'arrival', 'complaint', 'pulse', 'resp_rate', 'sbp', 'temp', 'spo2']
X = df[features]
y = df['triage']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# ----------------------------------------------
# 4. ОБУЧЕНИЕ МОДЕЛЕЙ С БАЛАНСИРОВКОЙ И ТАБЛИЦЕЙ CV
# ----------------------------------------------
models = {
    "LogisticRegression": LogisticRegression(multi_class='multinomial', max_iter=1000,
                                             class_weight='balanced', random_state=42),
    "RandomForest": RandomForestClassifier(class_weight='balanced', random_state=42)
}

param_grids = {
    "LogisticRegression": {"C": [0.01, 0.1, 1, 10]},
    "RandomForest": {"n_estimators": [50, 100, 200], "max_depth": [3, 5, None]}
}

best_estimators = {}
cv_info = []

for name, model in models.items():
    gs = GridSearchCV(
        model, param_grids[name],
        cv=StratifiedKFold(3),          # 3 фолда, чтобы не было ворнингов о малых классах
        scoring='f1_weighted',
        n_jobs=-1,
        return_train_score=False
    )
    gs.fit(X_train, y_train)
    best_estimators[name] = gs.best_estimator_
    
    best_idx = gs.best_index_
    mean_score = gs.cv_results_['mean_test_score'][best_idx]
    std_score = gs.cv_results_['std_test_score'][best_idx]
    cv_info.append({
        'Модель': name,
        'Лучшие гиперпараметры': str(gs.best_params_),
        'Средний CV F1_weighted': f"{mean_score:.4f}",
        'Стандартное отклонение': f"{std_score:.4f}"
    })
    print(f"{name}: best params {gs.best_params_}, CV F1_weighted {mean_score:.3f} ± {std_score:.3f}")

cv_df = pd.DataFrame(cv_info)
cv_df.to_csv('output/cv_results.csv', index=False, encoding='utf-8')
print("\nТаблица результатов кросс-валидации сохранена в output/cv_results.csv")

# ----------------------------------------------
# 5. КРИВЫЕ ОБУЧЕНИЯ
# ----------------------------------------------
print("\nПостроение кривых обучения...")
for name, model in best_estimators.items():
    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train,
        cv=StratifiedKFold(3),          # 3 фолда
        scoring='f1_weighted',
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        random_state=42
    )
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Обучающая выборка')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.1, color='blue')
    plt.plot(train_sizes, val_mean, 'o-', color='orange', label='Валидация (CV)')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                     alpha=0.1, color='orange')
    plt.title(f'Кривые обучения: {name}')
    plt.xlabel('Количество обучающих примеров')
    plt.ylabel('F1_weighted')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'output/learning_curve_{name}.png')
    plt.close()
    print(f"  learning_curve_{name}.png сохранён")

# ----------------------------------------------
# 6. ОНЛАЙН-МЕТРИКИ (безопасный ROC AUC)
# ----------------------------------------------
results = []
for name, model in best_estimators.items():
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    present_classes = np.unique(y_test)
    if len(present_classes) > 1:
        try:
            auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted', labels=present_classes)
        except ValueError:
            aucs, weights = [], []
            for i, cls in enumerate([0, 1, 2, 3]):
                if cls in present_classes:
                    y_true_cls = (y_test == cls).astype(int)
                    if len(np.unique(y_true_cls)) > 1:
                        aucs.append(roc_auc_score(y_true_cls, y_proba[:, i]))
                        weights.append(np.sum(y_true_cls))
            auc = np.average(aucs, weights=weights) if aucs else None
    else:
        auc = None

    results.append({
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_weighted": precision_score(y_test, y_pred, average='weighted', zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average='weighted'),
        "f1_weighted": f1_score(y_test, y_pred, average='weighted'),
        "roc_auc_ovr": auc
    })

results_df = pd.DataFrame(results)
print("\nОнлайн‑метрики на тестовой выборке:")
print(results_df.to_string())
results_df.to_csv("output/metrics.csv", index=False)

# ----------------------------------------------
# 7. ОФЛАЙН-ОЦЕНКА
# ----------------------------------------------
best_row = results_df.loc[results_df['f1_weighted'].idxmax()]
best_model_name = best_row['model']
best_model = best_estimators[best_model_name]
y_best = best_model.predict(X_test)

cost_matrix = np.array([
    [0, 200, 500, 1000],    # истина 0 (крит)
    [5000, 0, 200, 500],    # 1 (высокая)
    [10000, 5000, 0, 200],  # 2 (средняя)
    [20000, 10000, 5000, 0] # 3 (низкая)
])

cm = confusion_matrix(y_test, y_best, labels=[0, 1, 2, 3])
total_cost = np.sum(cm * cost_matrix)

all_critical_pred = np.zeros_like(y_test)
cm_all = confusion_matrix(y_test, all_critical_pred, labels=[0, 1, 2, 3])
cost_all_critical = np.sum(cm_all * cost_matrix)

saving = cost_all_critical - total_cost

print("\nОфлайн‑оценка:")
print(f"Лучшая модель: {best_model_name}")
print("Матрица ошибок (строки - истина, столбцы - предсказание):")
print(cm)
print(f"Стоимость при использовании модели: ${total_cost:,}")
print(f"Стоимость при стратегии 'все критические': ${cost_all_critical:,}")
print(f"Экономия: ${saving:,} ({(saving/cost_all_critical*100):.1f}%)")

with open("output/business_metrics.txt", "w") as f:
    f.write(f"cost_model={total_cost}\n")
    f.write(f"cost_all_critical={cost_all_critical}\n")
    f.write(f"saving={saving}\n")
    f.write(f"n_test={len(y_test)}\n")

# ----------------------------------------------
# 8. СРАВНЕНИЕ ДО И ПОСЛЕ БАЛАНСИРОВКИ (RECALL)
# ----------------------------------------------
print("\nОбучаю модели без балансировки для сравнения...")
models_unbalanced = {
    "LR_unbal": LogisticRegression(multi_class='multinomial', max_iter=1000, random_state=42),
    "RF_unbal": RandomForestClassifier(random_state=42)
}
models_balanced = {
    "LR_bal": LogisticRegression(multi_class='multinomial', max_iter=1000,
                                 class_weight='balanced', random_state=42),
    "RF_bal": RandomForestClassifier(class_weight='balanced', random_state=42)
}

recalls = {'model': [], 'class': [], 'recall': [], 'type': []}

for name, model in {**models_unbalanced, **models_balanced}.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    for cls in sorted(np.unique(y_test)):
        rec = recall_score(y_test, y_pred, labels=[cls], average=None, zero_division=0)[0]
        recalls['model'].append(name)
        recalls['class'].append(cls)
        recalls['recall'].append(rec)
        recalls['type'].append('Balanced' if 'bal' in name else 'Unbalanced')

recall_df = pd.DataFrame(recalls)
print("Recall по классам до и после балансировки:")
print(recall_df.to_string())

# Определим, какие классы реально есть в тесте
present_classes = sorted(np.unique(y_test))
class_names = {0: 'Критическая (0)', 1: 'Высокая (1)', 2: 'Средняя (2)', 3: 'Низкая (3)'}
tick_labels = [class_names[c] for c in present_classes]

x = np.arange(len(present_classes))
width = 0.35

# График для случайного леса
plt.figure(figsize=(10, 5))
rf_unbal = recall_df[(recall_df['model'] == 'RF_unbal') & (recall_df['class'].isin(present_classes))]
rf_bal   = recall_df[(recall_df['model'] == 'RF_bal')   & (recall_df['class'].isin(present_classes))]

plt.bar(x - width/2, rf_unbal['recall'], width, label='RandomForest без балансировки', color='orange')
plt.bar(x + width/2, rf_bal['recall'],   width, label='RandomForest с балансировкой', color='green')
plt.xticks(x, tick_labels)
plt.ylim(0, 1.1)
plt.ylabel('Recall')
plt.title('Сравнение Recall по классам: RandomForest')
plt.legend()
plt.tight_layout()
plt.savefig('output/recall_comparison_rf.png')
plt.close()

# График для логистической регрессии
plt.figure(figsize=(10, 5))
lr_unbal = recall_df[(recall_df['model'] == 'LR_unbal') & (recall_df['class'].isin(present_classes))]
lr_bal   = recall_df[(recall_df['model'] == 'LR_bal')   & (recall_df['class'].isin(present_classes))]

plt.bar(x - width/2, lr_unbal['recall'], width, label='LogisticRegression без балансировки', color='orange')
plt.bar(x + width/2, lr_bal['recall'],   width, label='LogisticRegression с балансировкой', color='blue')
plt.xticks(x, tick_labels)
plt.ylim(0, 1.1)
plt.ylabel('Recall')
plt.title('Сравнение Recall по классам: логистическая регрессия')
plt.legend()
plt.tight_layout()
plt.savefig('output/recall_comparison_lr.png')
plt.close()

print("Графики сравнения Recall сохранены в output/recall_comparison_rf.png и output/recall_comparison_lr.png")

# ----------------------------------------------
# 9. СОХРАНЕНИЕ ЛУЧШЕЙ МОДЕЛИ И СКЕЙЛЕРА
# ----------------------------------------------
with open("output/model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("output/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\nМодель и скейлер сохранены в output/. Проект полностью готов к деплою.")