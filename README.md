# Klasyfikacja uderzeń serca z EKG

W projekcie klasyfikujemy pojedyncze uderzenia serca za pomocą sieci 1D CNN w TensorFlow/Keras. Model przyjmuje 187 wartości sygnału z jednego kanału i zwraca jedną z pięciu klas: N (prawidłowe i pokrewne), S (nadkomorowe ektopowe), V (komorowe ektopowe), F (zespolone) lub Q (pozostałe lub nieklasyfikowane).

## Wyniki

### Walidacja

Porównaliśmy trzy warianty na 13 134 próbkach walidacyjnych. W tabeli podajemy średnie z trzech treningów (ziarna 42, 63 i 123), z partią 128 i limitem 30 epok.

| Metryka | Bez wag | Wykładnik 0,25 | Wykładnik 0,5 |
| --- | ---: | ---: | ---: |
| Dokładność | 98,38% | 98,21% | 97,92% |
| Średnia czułość klas | 89,42% | 91,10% | 91,70% |
| Macro-F1 | 90,89% | 90,53% | 89,26% |
| Średnia trzech metryk | 92,90% | **93,28%** | 92,96% |

Do testu wybraliśmy wariant ćwierćwagowy (wykładnik 0,25), ponieważ miał najwyższą średnią trzech metryk na walidacji.

### Test

Model z wykładnikiem 0,25, partią 128 i ziarnem 123 poprawnie sklasyfikował **21 488 z 21 892 uderzeń**. W pozostałych **404 przypadkach** przewidziana klasa różniła się od etykiety testowej. Uzyskał **98,15% dokładności**, **89,73% średniej czułości klas** i **90,31% macro-F1**.

| Klasa | Poprawnie rozpoznane | Wszystkie próbki | Czułość |
| --- | ---: | ---: | ---: |
| N | 17 986 | 18 118 | 99,27% |
| S | 426 | 556 | 76,62% |
| V | 1 355 | 1 448 | 93,58% |
| F | 130 | 162 | 80,25% |
| Q | 1 591 | 1 608 | 98,94% |

Najniższą czułość uzyskaliśmy dla klasy S. Model przypisał 118 z 556 uderzeń S do klasy N. W jednym przykładzie testowym model poprawnie wskazał S z wynikiem 50,0%, przy 49,9% dla N.

## Interfejs użytkownika

Stworzyliśmy interfejs do przeglądania przebiegów EKG i porównywania klasy przewidzianej przez model z etykietą w pliku. Aby go uruchomić, pobierz [Klasyfikator-EKG.html](Klasyfikator-EKG.html) i otwórz w przeglądarce. Działa offline.

- **Import danych.** Wybierz pliki CSV lub TXT albo przeciągnij je do okna. Każdy wiersz to jedno uderzenie. Przy 188 wartościach program odczytuje ostatnią liczbę całkowitą od 0 do 4 jako etykietę MIT-BIH. Do modelu trafia pierwszych 187 próbek sygnału. Krótsze przebiegi program dopełnia zerami.
- **Porównanie wyników.** Po wybraniu uderzenia zobaczysz jego wykres, przewidzianą klasę i procentowe wyniki modelu dla wszystkich pięciu klas. Jeśli wiersz zawiera etykietę, zobaczysz też klasę referencyjną.
- **Analiza pomyłek.** Możesz filtrować listę według klasy przewidzianej przez model i zaznaczyć „Tylko błędnie rozpoznane”. Na przykład wybór F z tym filtrem pokazuje uderzenia przypisane przez model do F, które w danych mają inną etykietę.
- **Nawigacja.** Strony listy zmienisz strzałkami lub wpisując numer strony i naciskając Enter.

## Podział prac

- **Konrad Igras** – przygotowanie danych, kontrola jakości i podział zbioru.
- **Kacper Kukla** – implementacja sieci, trening, strojenie i zapis modelu.
- **Norbert Bukała** – ocena modelu, metryki, analiza macierzy pomyłek i demonstracja.
