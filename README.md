# Creative Technology — Intelligence Artificielle

Ce dépôt rassemble le code, les slides et les ressources du module, séance après séance. Il est complété à la fin de chaque bloc.

Revenez-y pour retrouver ce qui a été fait et pour continuer à vous entraîner de votre côté.

## Objectif du module

Comprendre le deep learning en le reconstruisant à la main : de la dérivée d'une fonction à un réseau de neurones qui apprend, jusqu'au réseau convolutif qui reconnaît des images, puis au petit GPT qui écrit du texte. Ensuite, adapter des modèles pré-entraînés plutôt que de tout réentraîner (transfer learning, LoRA), et leur donner accès à des documents avec un RAG.

## Contenu du dépôt

```text
.
├── seance-1/
│   ├── slides.pdf
│   ├── micrograd.ipynb
│   ├── mnist.ipynb
│   ├── cifar10.ipynb
│   └── data/
├── seance-2/
│   ├── 01_texte_vers_nombres.ipynb
│   ├── 02_bigram.ipynb
│   ├── 03_embeddings.ipynb
│   ├── 04_rnn.ipynb
│   ├── 05_self_attention.ipynb
│   ├── 06_transformer.ipynb
│   ├── 07_generation.ipynb
│   ├── 08_bpe.ipynb
│   └── data/
├── seance-3/
│   ├── 01_transfert_learning.ipynb
│   ├── 02_lora.ipynb
│   ├── 03_rag.ipynb
│   ├── 04_ingestion.ipynb
│   ├── 05_indexation.ipynb
│   ├── 06_reranking.ipynb
│   ├── 07_generation.ipynb
│   ├── 08_securite.ipynb
│   ├── rag_commun.py
│   └── data/
├── recapitulatif-deep-learning.pdf
├── pyproject.toml
├── uv.lock
└── .python-version
```

## Installation

### 1. Installer uv

Le projet utilise [uv](https://docs.astral.sh/uv/) pour gérer Python et les dépendances. Il n'y a rien d'autre à installer : uv télécharge lui-même Python 3.13 s'il manque.

```bash
brew install uv                                                       # macOS (Homebrew)
curl -LsSf https://astral.sh/uv/install.sh | sh                       # macOS / Linux
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
```

Vérifiez l'installation :

```bash
uv --version
```

### 2. Créer l'environnement

Depuis la racine du dépôt :

```bash
uv sync
```

Cette commande crée le dossier `.venv/` et y installe, aux versions exactes de `uv.lock`, tout ce dont les notebooks ont besoin : PyTorch, torchvision, NumPy, Matplotlib, scikit-learn, TensorBoard, Graphviz, tiktoken et JupyterLab, plus, pour la séance 3, Transformers, Accelerate, Sentence Transformers, pypdf et FAISS. Elle est à relancer si `pyproject.toml` ou `uv.lock` changent.

### 3. Graphviz (pour `micrograd.ipynb`)

Le premier notebook dessine le graphe de calcul avec Graphviz. Le paquet Python est installé par `uv sync`, mais il a aussi besoin du **binaire système** `dot` :

```bash
brew install graphviz              # macOS
sudo apt install graphviz          # Linux (Debian/Ubuntu)
winget install Graphviz.Graphviz   # Windows
```

## Utiliser l'environnement

Il y a deux façons équivalentes de travailler dans l'environnement `.venv`.

**Option A — sans l'activer, avec `uv run` (recommandé).** Chaque commande préfixée par `uv run` s'exécute dans l'environnement du projet, et uv le resynchronise au besoin.

```bash
uv run python --version
uv run jupyter lab
uv run tensorboard --logdir seance-1/runs
```

**Option B — en l'activant, comme un venv classique.** Le prompt affiche alors `(createch)` et `python`, `jupyter` et `tensorboard` pointent vers `.venv/`.

```bash
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows (PowerShell / cmd)

jupyter lab                      # les commandes s'écrivent sans `uv run`
deactivate                       # pour en sortir
```

Pour vérifier que tout fonctionne :

```bash
uv run python -c "import torch; print(torch.__version__)"
```

## Ce qu'on a fait

### Séance 1 — Des dérivées au réseau convolutif

- **`seance-1/micrograd.ipynb`** — reconstruction, à la main, du moteur de différentiation automatique de [micrograd](https://github.com/karpathy/micrograd) : dérivée, classe `Value`, graphe de calcul, rétropropagation, puis `Neuron` / `Layer` / `MLP` entraînés sur un petit exemple.
- **`seance-1/mnist.ipynb`** — premier vrai réseau de neurones avec PyTorch, entraîné sur MNIST : tenseurs et autograd, `Dataset` / `DataLoader`, boucle d'entraînement, évaluation (matrice de confusion).
- **`seance-1/cifar10.ipynb`** — passage aux réseaux convolutifs (CNN) sur CIFAR-10, puis un duel CNN contre MLP à budget égal.
- **`seance-1/slides.pdf`** — slides : présentation du Deep Learning.

### Séance 2 — Du bigramme au GPT

Deux journées de traitement du langage (NLP) : on construit un modèle de langue caractère par caractère, du plus simple (compter) jusqu'au Transformer, l'architecture des GPT.

- **`seance-2/01_texte_vers_nombres.ipynb`** — transformer du texte en nombres : vocabulaire, `encode` / `decode`, découpage train / validation, contexte et lots d'entraînement.
- **`seance-2/02_bigram.ipynb`** — le modèle de langue le plus simple : compter les paires de caractères, générer des prénoms, mesurer avec la log-vraisemblance négative (NLL), lisser, puis voir la table exploser avec les n-grammes.
- **`seance-2/03_embeddings.ipynb`** — donner à chaque caractère un vecteur appris : le MLP de Bengio, les embeddings dessinés en 2D, la similarité cosinus et les plus proches voisins.
- **`seance-2/04_rnn.ipynb`** — le réseau récurrent : un contexte de longueur quelconque, le gradient qui s'évanouit dans le temps, et la réponse du LSTM.
- **`seance-2/05_self_attention.ipynb`** — la self-attention pas à pas : des moyennes du passé à query / key / value, le masque, le facteur 1/√d, l'encodage positionnel, les têtes multiples.
- **`seance-2/06_transformer.ipynb`** — assembler un GPT caractère sur Shakespeare : têtes d'attention, feed-forward, connexions résiduelles et LayerNorm, avec une boucle d'entraînement comptée en pas comme pour les vrais LLM.
- **`seance-2/07_generation.ipynb`** — tirer dans la distribution du modèle : température, top-k et leurs effets sur le texte généré.
- **`seance-2/08_bpe.ipynb`** — la tokenisation BPE : Unicode et UTF-8, l'algorithme des fusions, un tokenizer entraîné sur Shakespeare, puis le vrai tokenizer de GPT avec `tiktoken`.

### Séance 3 — Adapter un modèle pré-entraîné, puis le RAG

Personne n'entraîne de zéro. On part d'un modèle déjà entraîné et on l'adapte à son problème avec peu de données et peu de calcul (notebooks 01 et 02). Puis on lui donne accès à des documents qu'il n'a jamais vus, sans toucher à ses poids : le RAG, construit brique par brique sur un corpus que vous connaissez, les notebooks et les slides du cours (notebooks 03 à 08).

- **`seance-3/01_transfert_learning.ipynb`** — CIFAR-10 avec seulement 100 images par classe : le CNN de la séance 1 entraîné de zéro contre un ResNet-18 pré-entraîné sur ImageNet. Backbone gelé et tête linéaire, combien d'images il faut, fine-tuning partiel puis complet, et le piège du learning rate trop fort.
- **`seance-3/02_lora.ipynb`** — adapter le GPT de la séance 2 au style de Sherlock Holmes : de zéro, fine-tuning complet, tête seule, et l'oubli de Shakespeare. Puis LoRA écrit à la main : la couche `LoRALinear`, son injection dans le GPT, le rang, activer / désactiver l'adaptateur, la fusion dans les poids.
- **`seance-3/03_rag.ipynb`** — un RAG à la main, avec NumPy : le LLM seul, lire le corpus, découper en chunks, les embeddings, chercher par similarité cosinus, générer avec les passages dans le prompt, puis construire un jeu d'évaluation pour mesurer au lieu de faire une démo.
- **`seance-3/04_ingestion.ipynb`** — ce qui entre dans l'index décide de tout : taille des chunks et troncature, chevauchement, découpage selon la structure du document, métadonnées, et le choix du modèle d'embedding, mesurés au Recall@5.
- **`seance-3/05_indexation.ipynb`** — l'intérieur d'une base vectorielle : à partir de quand un index approché devient utile, le compromis vitesse / justesse, et ce qui se complique pour filtrer et supprimer.
- **`seance-3/06_reranking.ipynb`** — ce que le dense retrieval rate : BM25 écrit à la main, la fusion RRF, puis un cross-encoder qui relit les candidats. On mesure la promesse « un reranker améliore tout ».
- **`seance-3/07_generation.ipynb`** — le LLM utilise-t-il ce qu'on lui donne ? Citer ses sources, combien de chunks fournir, refuser de répondre hors sujet, la fidélité au contexte et les limites de la métrique.
- **`seance-3/08_securite.ipynb`** — le RAG en production : réécrire les questions de suivi, mettre à jour l'index sans tout recalculer, le piège du cache sémantique, le coût, l'injection de prompt par un document et les droits d'accès.
- **`seance-3/rag_commun.py`** — les briques des notebooks RAG, rangées dans un module pour que chaque notebook réutilise celles des précédents sans les réécrire.

Les notebooks s'enchaînent et se lancent dans l'ordre : `02_lora.ipynb` repart du GPT sauvegardé par `seance-2/06_transformer.ipynb` (`seance-2/checkpoints/gpt_char.pt`), et `05_indexation.ipynb` relit l'index produit à la fin de `04_ingestion.ipynb`. Le corpus du RAG (`seance-3/data/corpus/`) et ses questions d'évaluation (`seance-3/data/evaluation.jsonl`) sont fournis dans le dépôt.

Les notebooks RAG téléchargent au premier lancement un modèle d'embedding (multilingual-e5-small), un reranker et le LLM SmolLM3-3B (~11 Go sur le disque, ~6 Go de mémoire) : fermez les applications gourmandes avant de lancer la génération.

## Ressources externes

### Micrograd et rétropropagation

- Andrej Karpathy — [_The spelled-out intro to neural networks and backpropagation: building micrograd_](https://www.youtube.com/watch?v=VMj-3S1tku0) (vidéo)
- Notebooks originaux de la vidéo : [`micrograd_lecture_first_half_roughly.ipynb`](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/micrograd/micrograd_lecture_first_half_roughly.ipynb) et [`micrograd_lecture_second_half_roughly.ipynb`](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/micrograd/micrograd_lecture_second_half_roughly.ipynb)
- Dépôt [karpathy/micrograd](https://github.com/karpathy/micrograd)
- 3Blue1Brown — la série _Neural networks_, pour les bases que le CNN réutilise (couches, loss, descente de gradient, rétropropagation) :
  1. [_But what is a neural network?_](https://www.youtube.com/watch?v=aircAruvnKk)
  2. [_Gradient descent, how neural networks learn_](https://www.3blue1brown.com/lessons/gradient-descent/)
  3. [_What is backpropagation really doing?_](https://www.3blue1brown.com/lessons/backpropagation/)
  4. [_Backpropagation calculus_](https://www.3blue1brown.com/lessons/backpropagation-calculus/)

### PyTorch

- [PyTorch — Training a Classifier](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html) (le tutoriel suivi dans `cifar10.ipynb`)
- [Documentation officielle PyTorch](https://pytorch.org/docs/stable/index.html)

### Réseaux convolutifs (CNN)

Des vidéos pour _voir_ ce que fait une convolution et ce que calcule un réseau, en complément de `cifar10.ipynb`.

- [Deepia](https://www.youtube.com/@Deepia-ls2fo) — chaîne d'animations sur le deep learning :
  - [_Convolutional Neural Networks_](https://www.youtube.com/watch?v=8NbXFoVk1mo) : le contexte, les filtres, le fonctionnement d'une couche convolutive, les fonctions d'activation et le pooling.
  - [_CNN Receptive Field_](https://www.youtube.com/watch?v=ip2HYPC_T9Q) : ce que « voit » chaque neurone à mesure qu'on empile les couches.
- 3Blue1Brown — [_But what is a convolution?_](https://www.youtube.com/watch?v=KuXjwB4LzSA) : la convolution discrète, des moyennes glissantes au traitement d'image (flou, détection de contours), c'est-à-dire l'opération que les filtres d'un CNN appliquent aux pixels.

### Modèles de langue et Transformer (séance 2)

Les notebooks de la séance 2 suivent la série _Neural Networks: Zero to Hero_ d'Andrej Karpathy :

- [_Building makemore_](https://www.youtube.com/watch?v=PaCmpygFfXo) — le bigramme et la NLL (`02_bigram.ipynb`).
- [_Building makemore Part 2: MLP_](https://youtu.be/TCH_1BHY58I) — les embeddings et le MLP de Bengio (`03_embeddings.ipynb`).
- [_Let's build GPT: from scratch, in code, spelled out_](https://www.youtube.com/watch?v=kCc8FmEb1nY) — la self-attention et le Transformer (`05_self_attention.ipynb`, `06_transformer.ipynb`) ; code de référence : [karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture).
- [_Let's build the GPT Tokenizer_](https://www.youtube.com/watch?v=zduSFxRajkE) — le BPE (`08_bpe.ipynb`) ; code de référence : [karpathy/minbpe](https://github.com/karpathy/minbpe).
- [_The Unreasonable Effectiveness of Recurrent Neural Networks_](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) — l'article de Karpathy sur les RNN (`04_rnn.ipynb`).
- [Tiktokenizer](https://tiktokenizer.vercel.app) — pour voir comment les tokenizers de GPT découpent n'importe quel texte.

### Transfer learning, LoRA et RAG (séance 3)

- [PyTorch — Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) — le tutoriel officiel, proche de `01_transfert_learning.ipynb`.
- Hu et al., 2021 — [_LoRA: Low-Rank Adaptation of Large Language Models_](https://arxiv.org/abs/2106.09685) — l'article d'origine de LoRA (`02_lora.ipynb`).
- Lewis et al., 2020 — [_Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks_](https://arxiv.org/abs/2005.11401) — l'article qui a nommé le RAG.
- [Sentence Transformers](https://sbert.net) — la bibliothèque des embeddings et du reranker utilisés dans les notebooks RAG.
- [Documentation LangChain](https://python.langchain.com/docs/introduction/) — le framework le plus répandu pour assembler un RAG : chargement de documents, découpage, retrievers, chaînes. Voir en particulier le tutoriel [_Build a RAG App_](https://python.langchain.com/docs/tutorials/rag/).
- [Documentation LlamaIndex](https://docs.llamaindex.ai/en/stable/) — un framework centré sur l'indexation et l'interrogation de documents. Point de départ : le [_Starter Tutorial_](https://docs.llamaindex.ai/en/stable/getting_started/starter_example/).

### uv

- [Documentation uv](https://docs.astral.sh/uv/) — en particulier [Working on projects](https://docs.astral.sh/uv/guides/projects/)
