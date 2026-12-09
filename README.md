# Entraîneur IA

Application desktop Windows pour créer, entraîner et exporter des IA locales.
Le fine-tuning LoRA et la génération se font sur ta machine : aucun service en
ligne n'est nécessaire pour entraîner.

## Fonctionnalités

- Projets d'IA séparés : dataset, identité et prompt système par projet.
- Chat avec sauvegarde des échanges comme exemples d'entraînement.
- Dataset éditable : recherche, filtres, import `.jsonl`, suppression.
- Entraînement LoRA avec PEFT / TRL / Transformers.
- Bibliothèque des versions entraînées.
- Export GGUF multi-formats (Q4_K_M, Q5_K_M, Q8_0, F16, mmproj).
- Guide interactif au premier démarrage, section par section.
- Installation automatique de Python 3.11 si nécessaire.
- Interface française et anglaise, thème clair ou sombre.

## Installation

1. Double-clique sur **`Installer_Dependances.bat`**.
   - Il installe automatiquement **Python 3.11.9 64 bits** s'il est absent
     (via winget, puis téléchargement officiel si nécessaire).
   - Choisis `1` pour PyTorch CUDA (carte NVIDIA).
   - Choisis `2` pour PyTorch CPU (plus lent).
2. Lance **`EntraineurIA.exe`**.

Le script installe Python 3.11 si nécessaire, puis les bibliothèques, ajoute
l'application à la recherche Windows et propose de la lancer à la fin. Une
connexion Internet est nécessaire. Le premier démarrage peut prendre une
minute : les bibliothèques d'IA se chargent en mémoire.

Si l'installation automatique de Python échoue, installe-le manuellement :
<https://www.python.org/downloads/release/python-3119/> en cochant
**« Add python.exe to PATH »**.

À la fin de l'installation, un raccourci **« Entraîneur IA »** est ajouté au
menu Démarrer. Appuie sur la touche Windows et tape « Entraineur IA » pour
lancer l'application. S'il manque, relance **`Installer_Dependances.bat`** :
il recrée le raccourci automatiquement.

## Démarrage rapide

Au premier lancement, un guide interactif s'ouvre et présente chaque section de
l'application. Tu peux le passer ou le rouvrir depuis le bouton **« ❓ Tutoriel »**
dans la barre latérale, ou depuis **Paramètres → Aide & tutoriel**.

1. Au premier lancement, un projet vierge **« Mon IA »** est créé. Son créateur
   est pré-rempli avec **« l'équipe de développement »**.
2. Va dans **Chat**, renomme ton IA et son créateur, puis discute.
3. Clique sur **Sauvegarder** pour ajouter les échanges au dataset.
4. Va dans **Dataset** pour vérifier ou compléter les exemples.
5. Va dans **Entraînement**, choisis le modèle de base et lance le LoRA.
6. Retrouve la version dans **Bibliothèque**, puis exporte-la en **GGUF**.

Un guide plus détaillé se trouve dans **`TUTO_DEMARRAGE.txt`**.

## Matériel conseillé

- Windows 10/11 64 bits.
- Python 3.11.9 64 bits.
- Carte NVIDIA avec 6 Go de VRAM minimum, 8 Go recommandés.
- Le mode CPU fonctionne, mais l'entraînement est beaucoup plus lent.
- Pour l'export GGUF : Git, CMake et Visual Studio Build Tools avec la charge
  « Développement Desktop en C++ ».

## Structure du projet

```text
Entraineur IA/
├─ EntraineurIA.exe                     lanceur
├─ Installer_Dependances.bat           installation complète et raccourci Windows
├─ requirements.txt                    dépendances
├─ TUTO_DEMARRAGE.txt                  guide utilisateur
├─ app/                                code de l'application
│  ├─ desktop_app.py
│  ├─ launcher.py
│  ├─ core.py
│  ├─ projects.py
│  ├─ settings.py
│  ├─ config.py
│  ├─ creer_raccourci.ps1
│  └─ theme_entraineur.json
├─ data/                     datasets (créé au lancement)
├─ mes-ia/                   versions entraînées (créé au lancement)
├─ merged-models/            modèles fusionnés
└─ gguf-export/              exports GGUF
```

Les dossiers `data/`, `mes-ia/`, `merged-models/` et `gguf-export/` sont créés
automatiquement. Ils contiennent tes données personnelles et ne doivent pas être
publiés sur GitHub : le fichier `.gitignore` les exclut déjà.

## Crédits

Entraîneur IA — développé par **Capitaine JACOB**
Code - OpenCode
