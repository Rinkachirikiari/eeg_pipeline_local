import config
import os 
import json
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def scan_all_models(results_path):
    """
    Parcourt tous les modèles dans results_path et affiche des statistiques pour chacun.

    Args:
        results_path (str): Chemin contenant les sous-dossiers de chaque modèle.
    """
    if not os.path.exists(results_path):
        print(f"❌ Chemin invalide : {results_path}")
        return

    print(f"\n📊 Analyse des résultats dans : {results_path}\n")

    for model_name in os.listdir(results_path):
        model_path = os.path.join(results_path, model_name)
        if not os.path.isdir(model_path):
            continue

        accuracies = []

        for subj_dir in os.listdir(model_path):
            result_file = os.path.join(model_path, subj_dir, f"{subj_dir}_results.json")
            if os.path.exists(result_file):
                try:
                    with open(result_file, "r") as f:
                        data = json.load(f)
                        if "accuracy_test" in data:
                            accuracies.append(data["accuracy_test"])
                        if "test_accuracy" in data:
                            accuracies.append(data["test_accuracy"])
                except Exception as e:
                    print(f"⚠️ Erreur dans {result_file}: {e}")

        if accuracies:
            print(f"\n📁 Modèle: {model_name}")
            print(f" - Nombre de sujets     : {len(accuracies)}")
            print(f" - Moyenne accuracy     : {np.mean(accuracies):.5f}")
            print(f" - Min accuracy         : {np.min(accuracies):.5f}")
            print(f" - Max accuracy         : {np.max(accuracies):.5f}")
            print(f" - Écart-type (std)     : {np.std(accuracies):.5f}")
        else:
            print(f"\n⚠️ Aucun résultat valide pour {model_name}")




def plot_model_comparison_boxplot(results_path, model_names, save_path="boxplot_comparaison_modeles.png"):
    """
    Génère un boxplot des accuracy_test pour plusieurs modèles.

    Args:
        results_path (str): Chemin vers le dossier des résultats.
        model_names (list): Liste des noms de modèles à comparer.
        save_path (str): Chemin où sauvegarder la figure.
    """
    all_data = []

    for model in model_names:
        model_path = os.path.join(results_path, model)
        if not os.path.exists(model_path):
            print(f"❌ Dossier introuvable pour {model}, ignoré.")
            continue

        for subj_dir in os.listdir(model_path):
            result_file = os.path.join(model_path, subj_dir, f"{subj_dir}_results.json")
            if os.path.exists(result_file):
                try:
                    with open(result_file, "r") as f:
                        data = json.load(f)
                        if "accuracy_test" in data:
                            all_data.append({
                                "Modèle": model,
                                "Accuracy": data["accuracy_test"]
                            })
                except Exception as e:
                    print(f"⚠️ Erreur lecture {result_file}: {e}")

    if not all_data:
        print("⚠️ Aucun résultat trouvé pour les modèles spécifiés.")
        return

    df = pd.DataFrame(all_data)

    # 🎨 Tracer le boxplot
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="Modèle", y="Accuracy")
    sns.stripplot(data=df, x="Modèle", y="Accuracy", color='black', size=3, alpha=0.5, jitter=True)
    plt.title("Comparaison des performances par modèle")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"📦 Figure sauvegardée ici : {save_path}")

