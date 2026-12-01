# Klasyfikacja uderzeń serca z EKG

W projekcie klasyfikujemy pojedyncze uderzenia serca za pomocą sieci 1D CNN w TensorFlow/Keras. Model przyjmuje 187 wartości sygnału z jednego kanału i zwraca jedną z pięciu klas: N (prawidłowe i pokrewne), S (nadkomorowe ektopowe), V (komorowe ektopowe), F (zespolone) lub Q (pozostałe lub nieklasyfikowane).

## Wyniki

Model 1D CNN oceniony na 21 892 próbkach testowych MIT-BIH uzyskał **98,15% dokładności**, **89,73% średniej czułości klas** i **0,9031 macro-F1**.

## Podział prac

- **Konrad Igras** – przygotowanie danych, kontrola jakości i podział zbioru.
- **Kacper Kukla** – implementacja sieci, trening, strojenie i zapis modelu.
- **Norbert Bukała** – ocena modelu, metryki, analiza macierzy pomyłek i demonstracja.
