# model.py - drzewo decyzyjne, eksperymenty, baseline, rekomendacje i douczanie na feedbacku
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from dane import wczytaj_dane, MIN_OCENA, MIN_LICZBA_OCEN

DLUGOSCI = ["krótka", "średnia", "długa"]
MIN_OCENY_UZYTKOWNIKA = [3.5, 4.0, 4.5]
NAZWY_CECH = ["gatunek_pasuje", "dlugosc_pasuje", "roznica_oceny", "popularnosc"]
PLIK_FEEDBACKU = "feedback_uzytkownikow.csv"


def policz_cechy(ksiazki, G, numery, nr_gatunku, dlugosc, min_ocena):
  # Cechy opisujące PARĘ: (preferencje użytkownika, książka)
    gatunek_pasuje = G[numery, nr_gatunku]
    dlugosc_pasuje = (ksiazki["dlugosc"].values[numery] == dlugosc).astype(int)
    roznica_oceny = ksiazki["rating"].values[numery] - min_ocena
    popularnosc = np.log10(ksiazki["numRatings"].values[numery] + 1)
    return np.column_stack([gatunek_pasuje, dlugosc_pasuje, roznica_oceny, popularnosc])


def policz_etykiete(X):
   # Etykieta 1 = książka pasuje do preferencji:
   # pasuje gatunek, pasuje długość i ocena nie jest niższa niż żądana
    return ((X[:, 0] == 1) & (X[:, 1] == 1) & (X[:, 2] >= 0)).astype(int)


def wczytaj_feedback_uzytkownikow(ksiazki, gatunki, G, waga_probki=25):
    # Wczytuje oceny użytkowników z asystenta i zamienia je na cechy treningowe
    if not os.path.exists(PLIK_FEEDBACKU):
        return None, None

    df_fb = pd.read_csv(PLIK_FEEDBACKU)
    if df_fb.empty:
        return None, None

    X_list, y_list = [], []
    for _, row in df_fb.iterrows():
        idx = int(row["book_idx"])
        gat = row["gatunek"]
        if idx < len(ksiazki) and gat in gatunki:
            nr_gat = gatunki.index(gat)
            cechy = policz_cechy(
                ksiazki, G,
                np.array([idx]),
                np.array([nr_gat]),
                np.array([row["dlugosc"]]),
                np.array([float(row["min_ocena"])])
            )
            X_list.append(cechy[0])
            y_list.append(int(row["etykieta"]))

    if not X_list:
        return None, None

    # Powielamy prawdziwe głosy użytkowników, aby miały zauważalny wpływ na drzewo
    X_fb = np.repeat(np.array(X_list), waga_probki, axis=0)
    y_fb = np.repeat(np.array(y_list), waga_probki, axis=0)
    print(f"Załadowano {len(X_list)} ocen użytkowników z '{PLIK_FEEDBACKU}' do douczenia modelu.")
    return X_fb, y_fb


def zbuduj_zbior_treningowy(ksiazki, gatunki, G, ile_par=100000, ziarno=42):
    losowy = np.random.RandomState(ziarno)
    numery = losowy.randint(0, len(ksiazki), ile_par)
    nr_gatunku = losowy.randint(0, G.shape[1], ile_par)
    dlugosc = losowy.choice(DLUGOSCI, ile_par)
    min_ocena = losowy.uniform(3.0, 5.0, ile_par)

    X = policz_cechy(ksiazki, G, numery, nr_gatunku, dlugosc, min_ocena)
    y = policz_etykiete(X)

    # Szum ludzkich decyzji (8% przypadków)
    szum = losowy.rand(len(y)) < 0.08
    y = np.where(szum, 1 - y, y)

    # Wyrównujemy liczebność klas
    poz = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    neg = losowy.choice(neg, len(poz), replace=False)
    wybrane = np.concatenate([poz, neg])
    X_final, y_final = X[wybrane], y[wybrane]

    # Dołączamy prawdziwy feedback od użytkowników (jeśli istnieje)
    X_fb, y_fb = wczytaj_feedback_uzytkownikow(ksiazki, gatunki, G)
    if X_fb is not None:
        X_final = np.vstack([X_final, X_fb])
        y_final = np.concatenate([y_final, y_fb])

    return X_final, y_final


def eksperymentuj_i_rysuj(X_tr, X_te, y_tr, y_te):
  # strojenie hiperparametrów drzewa decyzyjnego
    print("=== EKSPERYMENTY: STROJENIE HIPERPARAMETRÓW DRZEWA ===")
    konfiguracje = [
        ("Drzewo płytkie (max_depth=2, gini)", DecisionTreeClassifier(max_depth=2, criterion="gini", random_state=42)),
        ("Drzewo średnie (max_depth=3, gini)", DecisionTreeClassifier(max_depth=3, criterion="gini", random_state=42)),
        ("Drzewo główne (max_depth=5, entropy)", DecisionTreeClassifier(max_depth=5, criterion="entropy", min_samples_leaf=15, random_state=42)),
        ("Drzewo bez limitu (max_depth=None)", DecisionTreeClassifier(max_depth=None, criterion="gini", random_state=42)),
    ]

    for nazwa, model in konfiguracje:
        model.fit(X_tr, y_tr)
        f1_tr = f1_score(y_tr, model.predict(X_tr))
        f1_te = f1_score(y_te, model.predict(X_te))
        acc_te = accuracy_score(y_te, model.predict(X_te))
        print(f"  {nazwa:38s} | Train F1: {f1_tr:.3f} | Test F1: {f1_te:.3f} | Test Acc: {acc_te:.3f}")

    # Rysuje schemat 3 pierwszych poziomów drzewa do dokumentacji
    drzewo_wykres = DecisionTreeClassifier(max_depth=3, criterion="entropy", random_state=42)
    drzewo_wykres.fit(X_tr, y_tr)
    plt.figure(figsize=(16, 7))
    plot_tree(
        drzewo_wykres,
        feature_names=NAZWY_CECH,
        class_names=["Nie pasuje (0)", "Pasuje (1)"],
        filled=True,
        rounded=True,
        fontsize=9
    )
    plt.title("Reguły decyzyjne wyuczone przez Drzewo Decyzyjne")
    plt.tight_layout()
    plt.savefig("drzewo_wizualizacja.png", dpi=150)
    plt.close()
    print("\nZapisano wizualizację drzewa do pliku: drzewo_wizualizacja.png")


def wytrenuj():
    ksiazki, gatunki, G = wczytaj_dane()
    X, y = zbuduj_zbior_treningowy(ksiazki, gatunki, G)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    drzewo = DecisionTreeClassifier(max_depth=5, criterion="entropy", min_samples_leaf=15, random_state=42)
    drzewo.fit(X_tr, y_tr)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_tr, y_tr)

    wyniki = {
        "drzewo_accuracy": accuracy_score(y_te, drzewo.predict(X_te)),
        "drzewo_f1": f1_score(y_te, drzewo.predict(X_te)),
        "dummy_accuracy": accuracy_score(y_te, baseline.predict(X_te)),
        "dummy_f1": f1_score(y_te, baseline.predict(X_te), zero_division=0),
    }
    return drzewo, ksiazki, gatunki, G, wyniki


def rekomenduj(drzewo, ksiazki, gatunki, G, gatunek, dlugosc, min_ocena, ile=5):
  # Zwraca 5 książek, które drzewo uznaje za najlepiej dopasowane
    nr_gatunku = gatunki.index(gatunek)
    numery = np.arange(len(ksiazki))
    X = policz_cechy(ksiazki, G, numery, nr_gatunku, dlugosc, min_ocena)

    nr_klasy_1 = list(drzewo.classes_).index(1)
    prawdopodobienstwo = drzewo.predict_proba(X)[:, nr_klasy_1]

    tabela = ksiazki.copy()
    tabela["dopasowanie"] = prawdopodobienstwo
    tabela["gatunek_ok"] = G[:, nr_gatunku]
    tabela = tabela[tabela["rating"] >= MIN_OCENA]  # FILTR NISKICH OCEN
    tabela = tabela[tabela["numRatings"] >= MIN_LICZBA_OCEN]  # tylko książki z sensowną liczbą ocen
    # Sortujemy po pewności drzewa, zgodności gatunku, ocenie i liczbie głosów
    tabela = tabela.sort_values(
        ["dopasowanie", "gatunek_ok", "rating", "numRatings"],
        ascending=False
    )
    return tabela.head(ile)


def rekomenduj_baseline(ksiazki, ile=5):
  # Baseline: najpopularniejsze książki, bez patrzenia na preferencje
    tabela = ksiazki[ksiazki["rating"] >= MIN_OCENA]
    tabela = tabela[tabela["numRatings"] >= MIN_LICZBA_OCEN]
    return tabela.sort_values("numRatings", ascending=False).head(ile)


if __name__ == "__main__":
    ksiazki, gatunki, G = wczytaj_dane()
    X, y = zbuduj_zbior_treningowy(ksiazki, gatunki, G)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Uruchomienie eksperymentów i wygenerowanie wykresu drzewa
    eksperymentuj_i_rysuj(X_tr, X_te, y_tr, y_te)
    
    # Standardowy test modelu i przykładowa rekomendacja
    drzewo, ksiazki, gatunki, G, wyniki = wytrenuj()
    print("\nWyniki głównego modelu vs DummyClassifier na zbiorze testowym:")
    for nazwa, wartosc in wyniki.items():
        print(" ", nazwa, round(wartosc, 3))
    print("\nPrzykładowe rekomendacje (gatunek:", gatunki[0], "):")
    print(rekomenduj(drzewo, ksiazki, gatunki, G, gatunki[0], "średnia", 4.0)[["title", "author", "rating", "pages", "dopasowanie"]])