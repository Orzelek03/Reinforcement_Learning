# Raport z treningu i ewaluacji modelu RL (Aim Trainer DDA)

## 1. Parametry eksperymentu
- Tryb uruchomienia: `local`
- Tryb obliczania celności stanu: `window` (okno 15 strzałów)
- Liczba epizodów treningowych: **300** (30 kroków RL / epizod, łącznie **45000** symulowanych strzałów)
- Liczba sesji ewaluacyjnych na profil (ε = 0): **20**
- Cel strefy Flow: **75%** celności (akceptowalny przedział: **65%–85%**)
- Ziarno losowości (`seed`): `42`

## 2. Postęp treningu
- Średnia nagroda Flow (pierwsze 10 epizodów → ostatnie 10 epizodów): **-0.375 → +0.254**
- Średni błąd bezwzględny MAE od 75% (pierwsze 10 → ostatnie 10 epizodów): **28.1 pp → 9.9 pp**

## 3. Porównanie strategii (ewaluacja deterministyczna, druga połowa sesji)

| Strategia | Profil gracza | Śr. prawd. trafienia | MAE od 75% [pp] | Czas w strefie Flow [%] | Końcowy rozmiar [px] | Końcowy czas [ms] |
|---|---|---:|---:|---:|---:|---:|
| Statyczny (bez DDA) | Początkujący | 14.2% ± 0.0% | 60.8 ± 0.0 | 0.0% | 50 | 1200 |
| Statyczny (bez DDA) | Średniozaawansowany | 50.0% ± 0.0% | 25.0 ± 0.0 | 0.0% | 50 | 1200 |
| Statyczny (bez DDA) | Zaawansowany (Pro) | 89.1% ± 0.0% | 14.1 ± 0.0 | 0.0% | 50 | 1200 |
| Statyczny (bez DDA) | Dynamiczny (Rozgrzewka) | 74.6% ± 0.0% | 8.2 ± 0.0 | 60.0% | 50 | 1200 |
| Losowy | Początkujący | 17.5% ± 14.2% | 57.6 ± 13.9 | 3.3% | 49 | 1130 |
| Losowy | Średniozaawansowany | 42.7% ± 24.8% | 36.2 ± 19.2 | 16.0% | 44 | 985 |
| Losowy | Zaawansowany (Pro) | 77.7% ± 20.6% | 19.9 ± 6.3 | 13.0% | 51 | 1063 |
| Losowy | Dynamiczny (Rozgrzewka) | 66.3% ± 22.4% | 20.5 ± 13.5 | 32.0% | 51 | 1087 |
| DQN (RL) | Początkujący | 73.1% ± 4.2% | 8.3 ± 1.8 | 65.3% | 109 | 1859 |
| DQN (RL) | Średniozaawansowany | 72.9% ± 3.8% | 8.0 ± 2.8 | 71.0% | 61 | 1463 |
| DQN (RL) | Zaawansowany (Pro) | 80.4% ± 3.0% | 6.6 ± 2.0 | 78.0% | 43 | 1013 |
| DQN (RL) | Dynamiczny (Rozgrzewka) | 81.0% ± 2.9% | 8.0 ± 2.4 | 63.3% | 48 | 1086 |

### Podsumowanie zbiorcze po wszystkich profilach

| Strategia | Średnie MAE od 75% [pp] | Średni % czasu w strefie Flow | Średnia nagroda Flow |
|---|---:|---:|---:|
| **Statyczny (bez DDA)** | **27.0 pp** | **15.0%** | **-0.314** |
| **Losowy** | **33.5 pp** | **16.1%** | **-0.491** |
| **DQN (RL)** | **7.7 pp** | **69.4%** | **+0.394** |

## 4. Tabela gotowa do wklejenia w LaTeX

```latex
\begin{table}[htbp]
\centering
\caption{Porównanie skuteczności adaptacji poziomu trudności (cel: 75\% celności)}
\label{tab:dda_results}
\begin{tabular}{llcccc}
\hline
Strategia & Profil gracza & Trafienia [\%] & MAE [pp] & Strefa Flow [\%] & Rozmiar [px] \\
\hline
Statyczny (bez DDA) & Początkujący & 14.2 $\pm$ 0.0 & 60.8 & 0.0 & 50 \\
Statyczny (bez DDA) & Średniozaawansowany & 50.0 $\pm$ 0.0 & 25.0 & 0.0 & 50 \\
Statyczny (bez DDA) & Zaawansowany (Pro) & 89.1 $\pm$ 0.0 & 14.1 & 0.0 & 50 \\
Statyczny (bez DDA) & Dynamiczny (Rozgrzewka) & 74.6 $\pm$ 0.0 & 8.2 & 60.0 & 50 \\
Losowy & Początkujący & 17.5 $\pm$ 14.2 & 57.6 & 3.3 & 49 \\
Losowy & Średniozaawansowany & 42.7 $\pm$ 24.8 & 36.2 & 16.0 & 44 \\
Losowy & Zaawansowany (Pro) & 77.7 $\pm$ 20.6 & 19.9 & 13.0 & 51 \\
Losowy & Dynamiczny (Rozgrzewka) & 66.3 $\pm$ 22.4 & 20.5 & 32.0 & 51 \\
DQN (RL) & Początkujący & 73.1 $\pm$ 4.2 & 8.3 & 65.3 & 109 \\
DQN (RL) & Średniozaawansowany & 72.9 $\pm$ 3.8 & 8.0 & 71.0 & 61 \\
DQN (RL) & Zaawansowany (Pro) & 80.4 $\pm$ 3.0 & 6.6 & 78.0 & 43 \\
DQN (RL) & Dynamiczny (Rozgrzewka) & 81.0 $\pm$ 2.9 & 8.0 & 63.3 & 48 \\
\hline
\end{tabular}
\end{table}
```

## 5. Wyuczona polityka Q(s, a) dla wybranych stanów (step_norm = 0.5)

| Celność stanu | Wybrana akcja | Mnożnik (rozmiar, czas) | Q(0) | Q(1) | Q(2) | Q(3) | Q(4) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 4 | (1.15, 1.15) | 1.21 | 2.47 | 2.14 | 3.80 | 4.26 |
| 20% | 4 | (1.15, 1.15) | 2.42 | 3.38 | 3.12 | 4.44 | 4.74 |
| 40% | 4 | (1.15, 1.15) | 3.77 | 4.47 | 4.37 | 5.32 | 5.46 |
| 60% | 3 | (1.05, 1.05) | 6.37 | 6.78 | 6.95 | 7.39 | 7.33 |
| 75% | 3 | (1.05, 1.05) | 7.71 | 7.98 | 7.92 | 8.06 | 7.78 |
| 85% | 1 | (0.95, 0.95) | 7.83 | 7.90 | 7.76 | 7.85 | 7.48 |
| 100% | 0 | (0.85, 0.85) | 7.34 | 7.06 | 6.98 | 7.03 | 6.40 |