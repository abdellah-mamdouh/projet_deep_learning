# Projet Deep Learning - EMSI Casablanca

## Conception, implémentation et analyse critique de modèles pour données tabulaires, images et séquences

---

**Module** : Deep Learning  
**Année universitaire** : 2025–2026  
**Encadré par** : Mme. HIDILA Zineb  
**Auteur** : [TON NOM ET PRÉNOM ICI]  
**Filière** : Informatique

---

## 📋 Table des matières

1. [Présentation du projet](#-présentation-du-projet)
2. [Structure du projet](#-structure-du-projet)
3. [Prérequis techniques](#-prérequis-techniques)
4. [Installation et configuration](#-installation-et-configuration)
5. [Exécution](#-exécution)
6. [Résultats attendus](#-résultats-attendus)

---

## 🎯 Présentation du projet

Ce projet constitue l'évaluation finale du module Deep Learning. Il démontre la capacité à adapter une architecture neuronale à la nature intrinsèque des données traitées. Le travail est divisé en trois parties indépendantes :

| Partie | Architecture | Dataset | Objectif pédagogique |
|--------|--------------|---------|---------------------|
| **I** | MLP (Perceptron Multicouche) | Breast Cancer Wisconsin | Classification binaire sur données tabulaires médicales, prévention du data leakage, initialisation des poids. |
| **II** | CNN (Réseau Convolutif) | CIFAR-10 | Vision par ordinateur (images 32x32 RGB), gestion du padding, stride, pooling et convolutions 1x1. |
| **III** | RNN / Seq2Seq (GRU) | Tatoeba (Français-Anglais) | Traduction automatique, modélisation de séquences, teacher forcing et stratégies de décodage. |

---

## 📂 Structure du projet

\`\`\`text
📦 Projet_Deep_Learning_EMSI
 ┣ 📂 data/               # Dossier contenant les datasets (téléchargés automatiquement)
 ┣ 📂 models/             # Dossier où sont sauvegardés les poids des modèles (.pth)
 ┣ 📜 partie1_mlp.py      # Script principal pour la Partie I (Tabulaire)
 ┣ 📜 partie2_cnn.py      # Script principal pour la Partie II (Images)
 ┣ 📜 partie3_seq2seq.py  # Script principal pour la Partie III (Séquences)
 ┣ 📜 Rapport_Deep_Learning_EMSI.pdf # Rapport final d'analyse
 ┗ 📜 README.md           # Ce fichier
\`\`\`

---

## 🛠 Prérequis techniques

Le projet est implémenté en Python et utilise la bibliothèque **PyTorch** pour le Deep Learning. Le calcul sur GPU (CUDA) est supporté et recommandé pour les parties II et III.

Bibliothèques nécessaires :
* `torch` et `torchvision` (Modélisation Deep Learning)
* `scikit-learn` (Prétraitement tabulaire et métriques)
* `numpy` (Manipulation de matrices)
* `matplotlib` (Visualisation des courbes de perte, optionnel)

---

## 🚀 Installation et configuration

1. **Cloner ou extraire le projet :**
   \`\`\`bash
   # Si utilisation de Git
   git clone <lien-de-ton-repo>
   cd Projet_Deep_Learning_EMSI
   \`\`\`

2. **Créer un environnement virtuel (recommandé) :**
   \`\`\`bash
   python -m venv env
   source env/bin/activate  # Sur Windows : env\Scripts\activate
   \`\`\`

3. **Installer les dépendances :**
   \`\`\`bash
   pip install torch torchvision scikit-learn numpy matplotlib
   \`\`\`

---

## ▶️ Exécution

Chaque partie du projet possède son propre script indépendant. Les jeux de données (comme CIFAR-10) se téléchargeront automatiquement lors de la première exécution dans le dossier `./data`.

**Exécuter la Partie I (MLP) :**
\`\`\`bash
python partie1_mlp.py
\`\`\`
*Sauvegardera le meilleur modèle sous `best_mlp.pth`.*

**Exécuter la Partie II (CNN) :**
\`\`\`bash
python partie2_cnn.py
\`\`\`

**Exécuter la Partie III (Seq2Seq) :**
\`\`\`bash
python partie3_seq2seq.py
\`\`\`

---

## 📊 Résultats attendus

L'exécution des scripts affichera dans la console :
* La vérification des dimensions (shapes) des paramètres du réseau.
* La progression de l'entraînement (Loss d'entraînement et de validation par époque).
* Les métriques d'évaluation sur l'ensemble de test (Accuracy, Précision, Rappel, F1-Score).

Pour une analyse critique détaillée des résultats (Biais inductif, impact des hyperparamètres, interprétation), veuillez consulter le document **Rapport_Deep_Learning_EMSI.pdf** joint à ce projet.