# Lab 03 · HMM comme générateur de texte

Ce TP compare trois générateurs de phrases anglaises et utilise l’algorithme de Viterbi pour retrouver les catégories grammaticales d’une phrase. L’interface Streamlit permet de faire varier la température, de consulter les états cachés et de comparer les résultats sur plusieurs centaines de phrases.

![Interface de génération de phrases](results/screenshot_generate.png)

## Installation et lancement

Prérequis : Python 3.11 et Git. Exécuter les commandes depuis la racine du dépôt.

```bash
git clone https://github.com/oussamafelouach-etu-lgtm/lab03-hmm-text-generator.git
cd lab03-hmm-text-generator
python -m venv .venv
```

Activer l’environnement avec `.\.venv\Scripts\Activate.ps1` sous PowerShell ou `source .venv/bin/activate` sous macOS et Linux, puis lancer :

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

L’interface s’ouvre généralement sur [localhost:8501](http://localhost:8501).

## Utiliser l’application

| Onglet | Utilisation |
|---|---|
| **Generate** | Choisir le modèle, la température, une graine et un nombre de phrases (10 à 500). Cliquer sur **Generate** pour afficher les phrases, les états cachés disponibles et les métriques. Le tableau est exportable en CSV. |
| **Tagger (Viterbi)** | Saisir une phrase comme `the dogs watch the birds .`. L’application affiche la catégorie estimée de chaque mot et signale les mots absents du vocabulaire. |
| **Compare models** | Comparer les trois modèles avec les mêmes paramètres et observer comment le taux de structures grammaticales reconnues varie avec la température. |

## Données et modèles

Le corpus synthétique fourni dans [`data/corpus.csv`](data/corpus.csv) contient **1 200 phrases annotées** issues d’une petite grammaire anglaise. Il comporte six catégories : déterminant, nom, verbe, adjectif, préposition et ponctuation. L’évaluation utilise **960 phrases d’entraînement et 240 de test**, séparées par document.

| Modèle | Principe |
|---|---|
| HMM simple | Un état caché représente une catégorie grammaticale. Les transitions décrivent le passage d’un état au suivant et les émissions décrivent les mots associés à chaque état. |
| HMM à états affinés | Des états comme `NOUN_S`, `NOUN_O` et `NOUN_P` distinguent les rôles avant le verbe, après le verbe et dans un groupe prépositionnel. |
| Trigramme | Le prochain mot est échantillonné en fonction des deux mots précédents, avec repli sur un contexte plus court si nécessaire. |

Pour générer, le HMM échantillonne les états, puis les mots correspondants. La température transforme chaque poids de fréquence `c` en `c^(1/T)` avant normalisation. Une température basse favorise les choix fréquents. Une température haute donne davantage de poids aux choix rares. Pour analyser une phrase existante, **Viterbi** trouve la séquence d’états la plus probable compte tenu des mots observés. Le lissage permet de traiter les événements non observés pendant l’entraînement.

## Reproduire les évaluations

```bash
python -m src.evaluate
python -m src.evaluate_real
```

- `src.evaluate` génère **500 phrases par modèle et par température** à T = 0,5, 1,0, 1,5 et 2,5, avec la graine 42. Les résultats sont dans [`metrics.json`](results/metrics.json), la [figure de synthèse](results/hmm_results.png) et les [exemples d’échecs](results/failures.txt).
- `src.evaluate_real` réutilise le HMM et Viterbi sur les partitions d’entraînement et de test du corpus anglais **Universal Dependencies English EWT** (CC BY-SA 4.0). Le script télécharge les données au premier lancement dans `data/ewt/`. Il évalue l’étiquetage grammatical et exporte [`ewt_results.json`](results/ewt_results.json). [Corpus et licence](https://github.com/UniversalDependencies/UD_English-EWT)

### Génération sur le corpus synthétique à T = 1,0

| Modèle | Structure reconnue | Couple sujet-verbe observé | Phrases nouvelles | Distinct-2 |
|---|---:|---:|---:|---:|
| HMM simple | 16,2 % | 14,8 % | 99,8 % | 0,198 |
| HMM à états affinés | 100,0 % | 60,6 % | 99,4 % | 0,148 |
| Trigramme | 57,0 % | 76,0 % | 91,2 % | 0,105 |

Une **structure reconnue** suit un motif grammatical de la grammaire synthétique. Le **couple sujet-verbe** indique si l’association figurait dans l’entraînement. Une **phrase nouvelle** est absente de l’entraînement. **Distinct-2** est la proportion de bigrammes distincts parmi les bigrammes générés.

### Étiquetage sur le corpus réel

| Méthode | Exactitude par mot | Mots inconnus | Phrases entièrement correctes |
|---|---:|---:|---:|
| Catégorie la plus fréquente du mot | 86,16 % | 28,59 % | 31,87 % |
| HMM + Viterbi | 88,04 % | 28,21 % | 40,39 % |

Sur le corpus synthétique, les deux HMM obtiennent 100 % en étiquetage par mot. Le mot ambigu `watch` est correctement étiqueté dans 37 cas sur 37 avec les états simples. Sur EWT, le contexte améliore l’exactitude globale d’environ **1,88 point**, tandis que les mots inconnus restent difficiles à étiqueter.

## Limites

- Une phrase conforme au motif synthétique peut rester peu naturelle. La structure, la diversité et la plausibilité des associations mesurent des propriétés différentes.
- Le générateur choisit ses mots dans le vocabulaire appris. Les états affinés exploitent les rôles définis par la grammaire synthétique.
- Les résultats sur EWT portent sur l’étiquetage grammatical du texte réel. Les métriques de génération du tableau précédent concernent le corpus synthétique.

## Fichiers principaux

| Chemin | Contenu |
|---|---|
| [`app.py`](app.py) | Interface Streamlit |
| [`src/pipeline.py`](src/pipeline.py) | HMM, Viterbi, trigramme et métriques |
| [`src/evaluate.py`](src/evaluate.py) | Évaluation et graphiques sur le corpus synthétique |
| [`src/evaluate_real.py`](src/evaluate_real.py) | Évaluation d’étiquetage sur English EWT |
| [`data/make_data.py`](data/make_data.py) | Génération du corpus synthétique avec la graine 42 |
| [`results/`](results/) | Scores, captures de l’application et exemples d’échecs |
| [`report.pdf`](report.pdf) | Compte rendu du TP |
