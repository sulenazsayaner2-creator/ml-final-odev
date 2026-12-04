"""
Proje Amacı:
    Bu betik, uçtan uca bir denetimli makine öğrenmesi iş akışını uygular:
    veri inceleme, eksik değer/aykırı değer yönetimi, kategorik kodlama,
    öznitelik mühendisliği ve seçimi, train/validation/test ayrımı, model
    karşılaştırma, hiperparametre ayarlama, test değerlendirmesi ve açıklanabilirlik.

Kullanılan Kütüphaneler:
    - numpy, pandas: Veri manipülasyonu ve sayısal işlemler
    - scikit-learn: Veri seti, ön işleme, ölçekleme, modelleme, metrikler ve GridSearchCV

Çalıştırma Adımları:
    1. Gerekli paketleri kurun: pip install -r requirements.txt
    2. Betiği çalıştırın: python main.py
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42


def main() -> None:
    # -------------------------------------------------------------------------
    # 2. Veri Setini Okuma ve Problem Açıklaması
    # -------------------------------------------------------------------------
    raw_data = load_breast_cancer(as_frame=True)
    df = raw_data.frame.copy()

    df["diagnosis"] = np.where(df["target"] == 0, "malignant", "benign")
    df = df.drop(columns=["target"])

    # Kategorik encoding adımını göstermek için örnek kategorik sütunlar
    df["radius_tier"] = pd.cut(
        df["mean radius"],
        bins=[0, 12, 16, 100],
        labels=["small", "medium", "large"],
    ).astype(str)
    df["texture_level"] = np.where(df["mean texture"] > df["mean texture"].median(), "high", "low")

    print("=== 2. VERİ SETİ AÇIKLAMASI ===")
    print(
        "Çözülen Problem: Tümör özelliklerine göre teşhisin kötü huylu (malignant) "
        "mu yoksa iyi huylu (benign) mu olduğunu tahmin etmek."
    )

    # -------------------------------------------------------------------------
    # 3. Hedef Değişken ve Problem Türü
    # -------------------------------------------------------------------------
    target_col = "diagnosis"
    y = (df[target_col] == "malignant").astype(int)
    X = df.drop(columns=[target_col]).copy()

    print("\n=== 3. HEDEF DEĞİŞKEN VE PROBLEM TÜRÜ ===")
    print(f"Hedef Değişken: {target_col} (1: malignant, 0: benign)")
    print("Problem Türü: İkili Sınıflandırma (Binary Classification)")

    # -------------------------------------------------------------------------
    # 4. Temel Veri İnceleme
    # -------------------------------------------------------------------------
    print("\n=== 4. TEMEL VERİ İNCELEME ===")
    print("İlk 5 satır:")
    print(X.head())
    print(f"\nSatır ve Sütun Sayısı (X): {X.shape}")
    print("\nVeri Tipleri:")
    print(X.dtypes.value_counts())
    print("\nTemel İstatistikler (sayısal sütunlar):")
    print(X.describe().T[["mean", "std", "min", "50%", "max"]].head(8))

    # -------------------------------------------------------------------------
    # 9. Öznitelik Mühendisliği - Yeni Anlamlı Öznitelikler Üretme
    # -------------------------------------------------------------------------
    X["area_to_perimeter_ratio"] = X["mean area"] / (X["mean perimeter"] + 1e-6)
    X["radius_spread"] = X["worst radius"] - X["mean radius"]
    X["worst_area_texture_index"] = X["worst area"] * X["worst texture"]

    print("\n=== 9. ÖZNİTELİK MÜHENDİSLİĞİ (YENİ ÖZNİTELİKLER) ===")
    print(
        "Üretilen yeni sütunlar: area_to_perimeter_ratio, radius_spread, worst_area_texture_index"
    )

    # -------------------------------------------------------------------------
    # 11. Train / Validation / Test Ayrımı (Stratified)
    # -------------------------------------------------------------------------
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, random_state=RANDOM_STATE, stratify=y_temp
    )

    print("\n=== 11. VERİ BÖLÜMLEME (STRATIFIED) ===")
    print(
        f"Train: {X_train.shape[0]} satır | Validation: {X_val.shape[0]} satır | "
        f"Test: {X_test.shape[0]} satır"
    )

    # -------------------------------------------------------------------------
    # 5, 6, 7, 8. Veri Ön İşleme
    # -------------------------------------------------------------------------
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    # 5. Eksik Değer Kontrolü ve Doldurma
    missing_counts = X_train.isna().sum()
    print("\n=== 5. EKSİK DEĞER KONTROLÜ ===")
    print(f"Train setindeki toplam eksik değer sayısı: {int(missing_counts.sum())}")

    num_imputer = SimpleImputer(strategy="median")
    cat_imputer = SimpleImputer(strategy="most_frequent")

    X_train_num = pd.DataFrame(
        num_imputer.fit_transform(X_train[numeric_cols]),
        columns=numeric_cols,
        index=X_train.index,
    )
    X_val_num = pd.DataFrame(
        num_imputer.transform(X_val[numeric_cols]),
        columns=numeric_cols,
        index=X_val.index,
    )
    X_test_num = pd.DataFrame(
        num_imputer.transform(X_test[numeric_cols]),
        columns=numeric_cols,
        index=X_test.index,
    )

    X_train_cat = pd.DataFrame(
        cat_imputer.fit_transform(X_train[categorical_cols]),
        columns=categorical_cols,
        index=X_train.index,
    )
    X_val_cat = pd.DataFrame(
        cat_imputer.transform(X_val[categorical_cols]),
        columns=categorical_cols,
        index=X_val.index,
    )
    X_test_cat = pd.DataFrame(
        cat_imputer.transform(X_test[categorical_cols]),
        columns=categorical_cols,
        index=X_test.index,
    )

    # 7. Aykırı Değer İnceleme ve IQR Sınırlandırma (Clipping)
    lower_bounds = {}
    upper_bounds = {}
    outlier_counts = {}
    for col in numeric_cols:
        q1 = X_train_num[col].quantile(0.25)
        q3 = X_train_num[col].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        lower_bounds[col] = low
        upper_bounds[col] = high
        outlier_counts[col] = int(((X_train_num[col] < low) | (X_train_num[col] > high)).sum())

    total_outliers = sum(outlier_counts.values())
    print("\n=== 7. AYKIRI DEĞER İNCELEME (IQR) ===")
    print(f"Train sayısal sütunlarında IQR dışı toplam hücre sayısı: {total_outliers}")
    print("Yaklaşım: Uç değerler eğitim seti IQR sınırlarına clip (sınırlandırma) ile çekildi.")

    for col in numeric_cols:
        X_train_num[col] = X_train_num[col].clip(lower_bounds[col], upper_bounds[col])
        X_val_num[col] = X_val_num[col].clip(lower_bounds[col], upper_bounds[col])
        X_test_num[col] = X_test_num[col].clip(lower_bounds[col], upper_bounds[col])

    # 6. Kategorik Encoding (One-Hot Encoding)
    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    train_encoded = encoder.fit_transform(X_train_cat)
    val_encoded = encoder.transform(X_val_cat)
    test_encoded = encoder.transform(X_test_cat)
    encoded_cols = encoder.get_feature_names_out(categorical_cols).tolist()

    X_train_cat_df = pd.DataFrame(train_encoded, columns=encoded_cols, index=X_train.index)
    X_val_cat_df = pd.DataFrame(val_encoded, columns=encoded_cols, index=X_val.index)
    X_test_cat_df = pd.DataFrame(test_encoded, columns=encoded_cols, index=X_test.index)

    print("\n=== 6. KATEGORİK ENCODING ===")
    print(f"One-Hot Encoding sonrası oluşan sütunlar: {encoded_cols}")

    # 8. Ölçekleme (StandardScaler)
    scaler = StandardScaler()
    X_train_num_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_num), columns=numeric_cols, index=X_train.index
    )
    X_val_num_scaled = pd.DataFrame(
        scaler.transform(X_val_num), columns=numeric_cols, index=X_val.index
    )
    X_test_num_scaled = pd.DataFrame(
        scaler.transform(X_test_num), columns=numeric_cols, index=X_test.index
    )

    X_train_proc = pd.concat([X_train_num_scaled, X_train_cat_df], axis=1)
    X_val_proc = pd.concat([X_val_num_scaled, X_val_cat_df], axis=1)
    X_test_proc = pd.concat([X_test_num_scaled, X_test_cat_df], axis=1)

    print("\n=== 8. ÖLÇEKLEME ===")
    print("StandardScaler (ortalama=0, standart sapma=1) sayısal değişkenlere uygulandı.")

    # -------------------------------------------------------------------------
    # 10. Öznitelik Seçimi (Random Forest Feature Importance)
    # -------------------------------------------------------------------------
    selector_rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    selector_rf.fit(X_train_proc, y_train)
    selector = SelectFromModel(selector_rf, threshold="median", prefit=True)

    selected_mask = selector.get_support()
    selected_features = X_train_proc.columns[selected_mask].tolist()

    X_train_sel = X_train_proc[selected_features]
    X_val_sel = X_val_proc[selected_features]
    X_test_sel = X_test_proc[selected_features]

    print("\n=== 10. ÖZNİTELİK SEÇİMİ ===")
    print(
        f"Toplam {X_train_proc.shape[1]} öznitelikten medyan önem eşiği ile "
        f"{len(selected_features)} öznitelik seçildi."
    )
    print("Seçilen ilk 10 öznitelik:", selected_features[:10])

    # -------------------------------------------------------------------------
    # 12 & 13. En Az 3 Farklı Model Eğitimi ve Validation Karşılaştırması
    # -------------------------------------------------------------------------
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    }

    val_results = []
    print("\n=== 12 & 13. MODEL EĞİTİMİ VE VALIDATION KARŞILAŞTIRMASI ===")
    for name, model in models.items():
        model.fit(X_train_sel, y_train)
        val_preds = model.predict(X_val_sel)
        val_results.append(
            {
                "Model": name,
                "Val Accuracy": accuracy_score(y_val, val_preds),
                "Val Precision": precision_score(y_val, val_preds, zero_division=0),
                "Val Recall": recall_score(y_val, val_preds, zero_division=0),
                "Val F1": f1_score(y_val, val_preds, zero_division=0),
            }
        )

    results_df = pd.DataFrame(val_results).sort_values(by="Val F1", ascending=False)
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    print(f"\nValidation F1 skoruna göre öne çıkan model: {best_model_name}")

    # -------------------------------------------------------------------------
    # 14. Hiperparametre Ayarlama (GridSearchCV - StratifiedKFold)
    # -------------------------------------------------------------------------
    X_train_val = pd.concat([X_train_sel, X_val_sel], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    if best_model_name == "Logistic Regression":
        estimator = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        param_grid = {
            "C": [0.01, 0.1, 1.0, 10.0],
            "penalty": ["l2"],
            "solver": ["lbfgs", "liblinear"],
        }
    elif best_model_name == "Random Forest":
        estimator = RandomForestClassifier(random_state=RANDOM_STATE)
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5],
        }
    else:
        estimator = SVC(probability=True, random_state=RANDOM_STATE)
        param_grid = {
            "C": [0.1, 1.0, 10.0],
            "gamma": ["scale", 0.01, 0.1],
            "kernel": ["rbf"],
        }

    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    grid_search.fit(X_train_val, y_train_val)
    best_model = grid_search.best_estimator_

    print("\n=== 14. HİPERPARAMETRE AYARLAMA (GRID SEARCH) ===")
    print(f"En İyi Parametreler: {grid_search.best_params_}")
    print(f"5-Katlı Stratified CV En İyi F1 Skoru: {grid_search.best_score_:.4f}")

    # -------------------------------------------------------------------------
    # 15. En İyi Modelin Test Kümesinde Değerlendirilmesi
    # -------------------------------------------------------------------------
    test_preds = best_model.predict(X_test_sel)
    cm = confusion_matrix(y_test, test_preds)

    print("\n=== 15. TEST KÜMESİ DEĞERLENDİRMESİ ===")
    print("Confusion Matrix (satır: gerçek [0,1], sütun: tahmin [0,1]):")
    print(cm)
    print(f"Accuracy : {accuracy_score(y_test, test_preds):.4f}")
    print(f"Precision: {precision_score(y_test, test_preds, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, test_preds, zero_division=0):.4f}")
    print(f"F1-Score : {f1_score(y_test, test_preds, zero_division=0):.4f}")
    print("\nSınıflandırma Raporu:")
    print(classification_report(y_test, test_preds, target_names=["benign (0)", "malignant (1)"]))

    # -------------------------------------------------------------------------
    # 16 & 17. Sonuç Yorumu ve Açıklanabilirlik
    # -------------------------------------------------------------------------
    print("\n=== 16 & 17. SONUÇ YORUMU VE AÇIKLANABİLİRLİK ===")

    perm = permutation_importance(
        best_model,
        X_test_sel,
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="f1",
    )
    imp_df = pd.DataFrame(
        {
            "feature": selected_features,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values(by="importance_mean", ascending=False)

    print("Test setinde Permutation Importance sıralaması (ilk 8 öznitelik):")
    print(imp_df.head(8).to_string(index=False))

    if hasattr(best_model, "coef_"):
        coef_df = pd.DataFrame(
            {"feature": selected_features, "coef": best_model.coef_[0]}
        ).sort_values(by="coef", ascending=False)
        print("\nLojistik Regresyon Katsayıları (pozitif değer -> malignant eğilimi):")
        print("En yüksek pozitif katsayılar:", coef_df.head(4).to_dict(orient="records"))
        print("En düşük negatif katsayılar:", coef_df.tail(4).to_dict(orient="records"))

    print(
        "\nKısa Değerlendirme:\n"
        "- Model seçimi ve doğrulama/test ayrımı birlikte kullanıldığında aşırı öğrenme (overfitting) "
        "riski kontrol altında tutulmuştur.\n"
        "- Tıbbi sınıflandırmada 'malignant' (1) sınıfını kaçırmamak için Recall ve F1 metrikleri "
        "özellikle dikkate alınmalıdır.\n"
        "- Sınırlılıklar: Veri seti boyutunun sınırlı olması (569 örnek) ve yapay olarak eklenen "
        "kategorik sütunların gerçek klinik değişkenlerin yerini tutmaması nedeniyle sonuçlar "
        "klinik karar desteği yerine eğitim amaçlı yorumlanmalıdır."
    )


if __name__ == "__main__":
    main()
