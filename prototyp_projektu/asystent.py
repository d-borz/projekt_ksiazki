# asystent.py - rozmowa z użytkownikiem, rekomendacje i zbieranie ocen do douczania modelu
import os
import csv
from model import wytrenuj, rekomenduj, DLUGOSCI
from dane import PROG_KROTKA, PROG_SREDNIA, MIN_OCENA

PLIK_FEEDBACKU = "feedback_uzytkownikow.csv"


def zapytaj_o_wybor(pytanie, opcje):
    print(pytanie)
    for i, opcja in enumerate(opcje, start=1):
        print("  " + str(i) + ". " + str(opcja))
    while True:
        odpowiedz = input("Twój wybór (numer): ").strip()
        if odpowiedz.isdigit() and 1 <= int(odpowiedz) <= len(opcje):
            return opcje[int(odpowiedz) - 1]
        print("Podaj numer z listy.")


def zapytaj_o_ocene():
    while True:
        odp = input(f"\nPodaj minimalną ocenę czytelników ({MIN_OCENA} - 5.0, np. 4.2): ").strip().replace(",", ".")
        try:
            wartosc = float(odp)
            if MIN_OCENA <= wartosc <= 5.0:
                return round(wartosc, 2)
            print(f"Wpisz liczbę z zakresu od {MIN_OCENA} do 5.0.")
        except ValueError:
            print("Niepoprawna wartość. Wpisz liczbę, np. 4.0.")


def zbierz_preferencje(gatunki):
    gatunek = zapytaj_o_wybor("\nJaki gatunek Cię interesuje?", gatunki)
    dlugosc = zapytaj_o_wybor(
        f"\nJak długa ma być książka? (krótka <{PROG_KROTKA} str., średnia do {PROG_SREDNIA}, długa powyżej)",
        DLUGOSCI
    )
    min_ocena = zapytaj_o_ocene()
    return gatunek, dlugosc, min_ocena


def pokaz_rekomendacje(wynik):
    print("\nPolecam te 5 książek:")
    for i, (_, ksiazka) in enumerate(wynik.iterrows(), start=1):
        dopasowanie_proc = round(ksiazka["dopasowanie"] * 100, 1)
        gatunki_tekst = ", ".join(ksiazka["gatunki"][:3])
        print(f"  {i}. {ksiazka['title']} - {ksiazka['author']}")
        print(f"     [Gatunki: {gatunki_tekst} | Ocena: {round(ksiazka['rating'], 2)} | {int(ksiazka['pages'])} str. | Dopasowanie modelu: {dopasowanie_proc}%]")


def zbierz_i_zapisz_feedback(wynik, gatunek, dlugosc, min_ocena):
    print("\n--- POMÓŻ ULEPSZYĆ MODEL ---")
    print("Oceń zaproponowane książki w skali 1.0 - 5.0 (lub wciśnij Enter, aby pominąć):")
    
    nowe_wiersze = []
    for i, (idx_ksiazki, ksiazka) in enumerate(wynik.iterrows(), start=1):
        while True:
            odp = input(f"  Ocena dla '{ksiazka['title']}' (1.0 - 5.0): ").strip().replace(",", ".")
            if odp == "":
                print("Pominięto ocenianie.")
                return
            try:
                ocena = float(odp)
                if 1.0 <= ocena <= 5.0:
                    ocena = round(ocena, 2)
                    etykieta = 1 if ocena >= 4.0 else 0
                    nowe_wiersze.append([idx_ksiazki, gatunek, dlugosc, min_ocena, ocena, etykieta])
                    break
                print("  Podaj liczbę z zakresu od 1.0 do 5.0.")
            except ValueError:
                print("  Niepoprawna wartość. Podaj liczbę z zakresu 1.0 - 5.0 (lub wciśnij Enter, aby pominąć).")

    nowy_plik = not os.path.exists(PLIK_FEEDBACKU)
    with open(PLIK_FEEDBACKU, "a", newline="", encoding="utf-8") as plik:
        zapis = csv.writer(plik)
        if nowy_plik:
            zapis.writerow(["book_idx", "gatunek", "dlugosc", "min_ocena", "ocena_uzytkownika", "etykieta"])
        zapis.writerows(nowe_wiersze)
    print(f"Zapisano {len(nowe_wiersze)} ocen do '{PLIK_FEEDBACKU}'. Model uwzględni je przy kolejnym treningu.")


if __name__ == "__main__":
    print("Trenuję model...")
    drzewo, ksiazki, gatunki, G, wyniki = wytrenuj()
    gatunek, dlugosc, min_ocena = zbierz_preferencje(gatunki)
    wynik = rekomenduj(drzewo, ksiazki, gatunki, G, gatunek, dlugosc, min_ocena)
    pokaz_rekomendacje(wynik)
    zbierz_i_zapisz_feedback(wynik, gatunek, dlugosc, min_ocena)