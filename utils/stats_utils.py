import config
import os 
import json
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import random
import torch 
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd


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
    Generates a boxplot of test accuracies for multiple models.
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
                            all_data.append({
                                "Model": model,
                                "Accuracy": accuracy
                            })
                except Exception as e:
                    print(f"⚠️ Error reading {result_file}: {e}")

    if not all_data:
        print("⚠️ No valid results found for the specified models.")
        return

    df = pd.DataFrame(all_data)

    # 🔢 Mapping model names to numbered labels like (1), (2), ...
    unique_models = model_names  # Keep original order
    model_to_number = {model: f"({i+1})" for i, model in enumerate(unique_models)}
    df['ModelNum'] = df['Model'].map(model_to_number)

    # 🧭 Force order on X-axis
    df['ModelNum'] = pd.Categorical(df['ModelNum'], categories=[f"({i+1})" for i in range(len(unique_models))], ordered=True)

    # 🎨 Plot
    plt.figure(figsize=(12, 7))
    sns.set_style("whitegrid")

    # 🩶 Boxplots in grayscale
    sns.boxplot(data=df, x="ModelNum", y="Accuracy", color="whitesmoke", showfliers=False, linewidth=1.5)

    # 🎯 Soft blue points
    sns.stripplot(data=df, x="ModelNum", y="Accuracy", color="#7CAFC4", jitter=True, alpha=0.7, size=5)

    # ➡️ Add dotted line at 50%
    plt.axhline(0.5, color="#555555", linestyle=(0, (6, 8)), linewidth=1.5, label="Chance level (50%)")

    plt.xlabel("")
    plt.ylabel("", fontsize=13)
    plt.title("", fontsize=15)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📦 Plot saved to: {save_path}")




def boxplot_per_model(results_base_path="./eeg_pipeline_local/results/CROSS", save_path="./eeg_pipeline_local/results"):
    """
    Génère un boxplot comparant les accuracies test des sujets institution_B et institution_A pour chaque modèle.
    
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
                            dataset = "Institution_B" if "institution_B" in subject_dir.lower() else (
                                      "Institution_A" if "institution_A" in subject_dir.lower() else "Autre")
                            data.append({"Dataset": dataset, "Accuracy": acc})
                except Exception as e:
                    print(f"⚠️ Erreur dans {result_file}: {e}")

    if not data:
        print("❌ Aucun résultat trouvé.")
        return

    df = pd.DataFrame(data)

    plt.figure(figsize=(6, 6))
    sns.boxplot(data=df, x="Dataset", y="Accuracy", palette="Set2")
    plt.title("Test Accuracy – institution_B vs institution_A ")
    plt.grid(True)
    plt.tight_layout()

    # Création du dossier de sauvegarde
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"📦 Figure sauvegardée à : {save_path}")
    plt.close()


def plot_model_comparison_violinplot(results_path, model_names, save_path="./eeg_pipeline_local/results/violin_model_comparison.png"):
    """
    Generates a violin plot of test accuracies for multiple models.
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
                            all_data.append({
                                "Model": model,
                                "Accuracy": accuracy
                            })
                except Exception as e:
                    print(f"⚠️ Error reading {result_file}: {e}")

    if not all_data:
        print("⚠️ No valid results found for the specified models.")
        return

    df = pd.DataFrame(all_data)

    # 🔢 Mapping model names to numbered labels like (1), (2), ...
    unique_models = model_names  # Keep original order
    model_to_number = {model: f"({i+1})" for i, model in enumerate(unique_models)}
    df['ModelNum'] = df['Model'].map(model_to_number)

    # 🧭 Force order on X-axis
    df['ModelNum'] = pd.Categorical(df['ModelNum'], categories=[f"({i+1})" for i in range(len(unique_models))], ordered=True)

    # 🎨 Plot
    plt.figure(figsize=(12, 7))
    sns.set_style("whitegrid")

    # 🩶 Violin plots in grayscale
    sns.violinplot(data=df, x="ModelNum", y="Accuracy", inner=None, color="lightgray", linewidth=1.5)

    # 🎯 Overlay individual accuracy points
    sns.stripplot(data=df, x="ModelNum", y="Accuracy", color="#7CAFC4", jitter=True, alpha=0.7, size=5)

    # ➡️ Add dotted line at 50%
    plt.axhline(0.5, color="#555555", linestyle=(0, (6, 8)), linewidth=1.5, label="Chance level (50%)")

    plt.xlabel("")
    plt.ylabel("Accuracy", fontsize=13)
    plt.title("Model Accuracy Comparison (Violin Plot)", fontsize=15)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📦 Violin plot saved to: {save_path}")

  

def perform_anova_on_models(results_path):
    """
    Parcourt tous les modèles dans results_path, récupère les accuracy par sujet
    et effectue une ANOVA (modèle à X niveaux).
    
    Args:
        results_path (str): Chemin contenant les sous-dossiers de chaque modèle.
    
    Returns:
        pd.DataFrame: DataFrame contenant les accuracies et les modèles associés.
    """
    model_results = {}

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
                        elif "test_accuracy" in data:
                            accuracies.append(data["test_accuracy"])
                except Exception as e:
                    print(f"⚠️ Erreur dans {result_file}: {e}")

        if accuracies:
            model_results[model_name] = accuracies

    # Vérifie que les tailles sont cohérentes
    lengths = [len(v) for v in model_results.values()]
    if len(set(lengths)) > 1:
        print("⚠️ Tous les modèles n'ont pas le même nombre de sujets. Troncature à la taille minimale.")
        min_len = min(lengths)
        model_results = {k: v[:min_len] for k, v in model_results.items()}

    # ANOVA
    f_val, p_val = f_oneway(*model_results.values())
    print(f"\n📊 ANOVA (modèle à {len(model_results)} niveaux) : F = {f_val:.3f}, p = {p_val:.5f}")

    # Regroupe toutes les données pour Tukey HSD
    all_accuracies = []
    model_names = []
    for model, accs in model_results.items():
        all_accuracies.extend(accs)
        model_names.extend([model] * len(accs))

    df = pd.DataFrame({"accuracy": all_accuracies, "model": model_names})

    # Post-hoc Tukey HSD si p < 0.05
    if p_val < 0.05:
        print("\n🔬 Post-hoc Tukey HSD test :")
        tukey = pairwise_tukeyhsd(endog=df["accuracy"], groups=df["model"], alpha=0.05)
        print(tukey.summary())

    return df

import os
import json
import pandas as pd
from scipy.stats import ttest_rel
from itertools import combinations

def pair_test_analysis(results_path):
    """
    Effectue des tests t appariés entre tous les modèles présents dans le dossier.
    Chaque paire est comparée sujet par sujet (paired t-test).
    
    Args:
        results_path (str): Dossier contenant les sous-dossiers des modèles.
    
    Returns:
        pd.DataFrame: Résultats des tests (modèle A vs B, t, p).
    """
    # Collecte les résultats
    model_scores = {}
    for model_name in os.listdir(results_path):
        model_path = os.path.join(results_path, model_name)
        if not os.path.isdir(model_path):
            continue

        accuracies = []
        for subj_dir in sorted(os.listdir(model_path)):  # tri pour garder le même ordre
            result_file = os.path.join(model_path, subj_dir, f"{subj_dir}_results.json")
            if os.path.exists(result_file):
                try:
                    with open(result_file, "r") as f:
                        data = json.load(f)
                        acc = data.get("accuracy_test") or data.get("test_accuracy")
                        if acc is not None:
                            accuracies.append(acc)
                except Exception as e:
                    print(f"⚠️ Erreur lecture {result_file}: {e}")

        model_scores[model_name] = accuracies

    # Vérifie les tailles et tronque si nécessaire
    lengths = [len(scores) for scores in model_scores.values()]
    if len(set(lengths)) > 1:
        print("⚠️ Modèles de tailles différentes. Troncature à la taille minimale.")
        lengths = min(lengths)
        model_scores = {k: v[:lengths] for k, v in model_scores.items()}

    print(f"✅ Nombre de sujets utilisés par comparaison : {lengths}")
    print(f"📐 Degré de liberté : df = {lengths[0] - 1}")

    # Pairwise t-tests
    results = []
    model_list = list(model_scores.keys())
    for model_a, model_b in combinations(model_list, 2):
        scores_a = model_scores[model_a]
        scores_b = model_scores[model_b]

        t_stat, p_val = ttest_rel(scores_a, scores_b)
        results.append({
            "Model A": model_a,
            "Model B": model_b,
            "t-stat": round(t_stat, 4),
            "p-value": round(p_val, 5)
        })

    df_results = pd.DataFrame(results)
    print("\n📊 Paired t-tests (modèle par modèle) :")
    print(df_results)

    return df_results
