import config
import os 
import json
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import random
import torch


def set_global_seed(seed=config.RANDOM_STATE):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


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


def plot_model_comparison_boxplot(results_path, model_names, save_path="./eeg_pipeline_local/results/boxplot_model_comparison.png"):
    """
    Generates a boxplot of test accuracies for multiple models, 
    with soft grayscale boxplots and colored points by dataset origin (Laval or McGill).

    Args:
        results_path (str): Path to the directory containing model results.
        model_names (list): List of model names to compare.
        save_path (str): Path to save the generated plot.
    """
    all_data = []

    for model in model_names:
        model_path = os.path.join(results_path, model)
        if not os.path.exists(model_path):
            print(f"❌ Folder not found for model '{model}', skipping.")
            continue

        for subj_dir in os.listdir(model_path):
            result_file = os.path.join(model_path, subj_dir, f"{subj_dir}_results.json")
            if os.path.exists(result_file):
                try:
                    with open(result_file, "r") as f:
                        data = json.load(f)
                        accuracy = data.get("accuracy_test") or data.get("test_accuracy")
                        if accuracy is not None:
                            origin = "Laval" if "laval" in subj_dir.lower() else "McGill"
                            all_data.append({
                                "Model": model,
                                "Accuracy": accuracy,
                                "Dataset": origin
                            })
                except Exception as e:
                    print(f"⚠️ Error reading {result_file}: {e}")

    if not all_data:
        print("⚠️ No valid results found for the specified models.")
        return

    df = pd.DataFrame(all_data)

    # 🔢 Mapping model names to numbered labels like (1), (2), ...
    unique_models = model_names  # conserve l'ordre original
    model_to_number = {model: f"({i+1})" for i, model in enumerate(unique_models)}
    df['ModelNum'] = df['Model'].map(model_to_number)

    # 🧭 Forcer l'ordre sur l'axe X
    df['ModelNum'] = pd.Categorical(df['ModelNum'], categories=[f"({i+1})" for i in range(len(unique_models))], ordered=True)

    # 🎨 Plotting
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")

    # 🩶 Soft grayscale for boxplots
    sns.boxplot(data=df, x="ModelNum", y="Accuracy", color="whitesmoke", showfliers=False, linewidth=1.2)

    # 🎯 Color points by dataset
    sns.stripplot(data=df, x="ModelNum", y="Accuracy", hue="Dataset", dodge=True, jitter=True,
                  palette={"Laval": "#7CAFC4", "McGill": "#E28F83"}, alpha=0.7, size=4)

    plt.xlabel("")
    plt.ylabel("Test Accuracy", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(title="Dataset", loc="upper left", fontsize=8, title_fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📦 Plot saved to: {save_path}")




def boxplot_laval_mcgill_per_model(results_base_path="./eeg_pipeline_local/results/CROSS", save_path="./eeg_pipeline_local/results"):
    """
    Génère un boxplot comparant les accuracies test des sujets Laval et McGill pour chaque modèle.
    
    Args:
        results_base_path (str): Chemin vers le dossier contenant les résultats par modèle.
    """
    data = []

    for model_name in os.listdir(results_base_path):
        model_dir = os.path.join(results_base_path, model_name)
        if not os.path.isdir(model_dir):
            continue

        for subject_dir in os.listdir(model_dir):
            result_file = os.path.join(model_dir, subject_dir, f"{subject_dir}_results.json")
            if os.path.exists(result_file):
                try:
                    with open(result_file, "r") as f:
                        result_data = json.load(f)
                        acc = result_data.get("accuracy_test", result_data.get("test_accuracy", None))
                        if acc is not None:
                            dataset = "Laval" if "laval" in subject_dir.lower() else (
                                      "McGill" if "mcgill" in subject_dir.lower() else "Autre")
                            data.append({"Dataset": dataset, "Accuracy": acc})
                except Exception as e:
                    print(f"⚠️ Erreur dans {result_file}: {e}")

    if not data:
        print("❌ Aucun résultat trouvé.")
        return

    df = pd.DataFrame(data)

    plt.figure(figsize=(6, 6))
    sns.boxplot(data=df, x="Dataset", y="Accuracy", palette="Set2")
    plt.title("Test Accuracy – Laval vs McGill ")
    plt.grid(True)
    plt.tight_layout()

    # Création du dossier de sauvegarde
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"📦 Figure sauvegardée à : {save_path}")
    plt.close()