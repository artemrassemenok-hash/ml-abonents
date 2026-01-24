import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import matplotlib.pyplot as plt

def load_and_prepare_data(filepath):

    df = pd.read_csv(filepath)
    print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} колонок")

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors="coerce")
    median_val = df['TotalCharges'].median()
    df['TotalCharges'] = df['TotalCharges'].fillna(median_val)
    print(f"   Пропуски в TotalCharges заполнены медианой: {median_val:.2f}")

    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    df = df.drop('customerID', axis=1)

    binary_cols = ['gender', 'Partner', 'Dependents', 
                   'PhoneService', 'PaperlessBilling']
    
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'Male': 0, 'Female': 1, 'Yes': 1, 'No': 0})
    
    categorical_cols = [
        'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport',
        'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'
    ]
    
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    print(f"   После обработки: {df.shape[1]} признаков")
    return df

def train_model(X_train, y_train):
    print("   Параметры модели: n_estimators=100, max_depth=10")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=10,
        n_jobs=-1  
    )
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Оценка модели"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("РЕЗУЛЬТАТЫ:")
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Точность (Accuracy): {accuracy:.2%}")
    
    print("\nДетальный отчёт:")
    print(classification_report(y_test, y_pred, target_names=['Не уйдёт', 'Уйдёт']))
    
    from sklearn.metrics import confusion_matrix, roc_auc_score
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"ROC-AUC: {roc_auc:.3f}")
    print(f"\nМатрица ошибок:")
    print(f"               Предсказано:")
    print(f"               Не уйдёт | Уйдёт")
    print(f"Факт: Не уйдёт    {cm[0,0]:4d}    |   {cm[0,1]:4d}")
    print(f"      Уйдёт       {cm[1,0]:4d}    |   {cm[1,1]:4d}")
    
    return accuracy, roc_auc

def plot_feature_importance(model, feature_names, top_n=10):
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(top_n)
    
    plt.figure(figsize=(12, 6))
    bars = plt.barh(range(len(importance)), importance['importance'], 
                    color='skyblue', edgecolor='black')
    
    plt.yticks(range(len(importance)), importance['feature'])
    plt.xlabel('Важность признака', fontsize=12)
    plt.title(f'{top_n} важных признаков для предсказания оттока', fontsize=14)
    plt.gca().invert_yaxis()
    
    for i, (bar, value) in enumerate(zip(bars, importance['importance'])):
        plt.text(value + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{value:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_target_distribution(y):
    counts = pd.Series(y).value_counts()
    labels = ['Остаются', 'Уходят']
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, counts.values, color=['green', 'red'], 
                   alpha=0.7, edgecolor='black')
    
    plt.title('Распределение оттока клиентов', fontsize=14)
    plt.ylabel('Количество клиентов', fontsize=12)
    
    total = sum(counts.values)
    for bar, count in zip(bars, counts.values):
        height = bar.get_height()
        percentage = count / total * 100
        plt.text(bar.get_x() + bar.get_width()/2, height + 10,
                f'{percentage:.1f}%', ha='center', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('churn_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    print("ПРОЕКТ: ПРЕДСКАЗАНИЕ ОТТОКА КЛИЕНТОВ")

    print("\n[1/4] Загрузка и подготовка данных")
    df = load_and_prepare_data('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')

    print("\n[2/4] Разделение на обучающую и тестовую выборки")
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Обучающая: {X_train.shape[0]} клиентов")
    print(f"   Тестовая:  {X_test.shape[0]} клиентов")

    print("\n[3/4] Обучение модели Random Forest")
    model = train_model(X_train, y_train)

    print("\n[4/4] Оценка модели...")
    accuracy, roc_auc = evaluate_model(model, X_test, y_test)

    print("ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
    
    print("\n1. Распределение оттока")
    plot_target_distribution(y)
    
    print("\n2. Важность признаков")
    plot_feature_importance(model, X.columns.tolist())

    print("СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
    
    joblib.dump(model, 'models/churn_model.pkl')
    print("✓ Модель сохранена: churn_model.pkl")

    metrics = pd.DataFrame({
        'metric': ['accuracy', 'roc_auc'],
        'value': [accuracy, roc_auc]
    })
    metrics.to_csv('model_metrics.csv', index=False)

    print("ИТОГИ ПРОЕКТА:")
    print(f"• Точность модели: {accuracy:.2%}")
    print(f"• ROC-AUC: {roc_auc:.3f}")
    print(f"• Всего признаков: {X.shape[1]}")
    print(f"• Размер модели: {X_train.shape[0]} обучающих примеров")
    print("Графики сохранены: churn_distribution.png, feature_importance.png")

if __name__ == "__main__":
    main()