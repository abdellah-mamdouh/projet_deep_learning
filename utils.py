import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

# ==========================================
# GESTION DU MATÉRIEL (DEVICE)
# ==========================================
def try_gpu(i=0):
    """
    Retourne le GPU spécifié s'il est disponible, sinon retourne le CPU.
    """
    if torch.cuda.device_count() >= i + 1:
        return torch.device(f"cuda:{i}")
    return torch.device("cpu")

# ==========================================
# INITIALISATION DES POIDS
# ==========================================
def init_weights(module, strategy='xavier'):
    """
    Applique une stratégie d'initialisation (gaussienne, constante ou Xavier) 
    aux couches linéaires et convolutives[cite: 881, 882, 883, 888, 889, 895, 896].
    """
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        if strategy == 'gaussian':
            nn.init.normal_(module.weight, mean=0, std=0.01) [cite: 884]
        elif strategy == 'constant':
            nn.init.constant_(module.weight, 1.0) [cite: 890]
        elif strategy == 'xavier':
            nn.init.xavier_uniform_(module.weight) [cite: 897]
            
        # Initialisation des biais à zéro s'ils existent [cite: 885, 891, 897]
        if module.bias is not None:
            nn.init.zeros_(module.bias)

# ==========================================
# VISUALISATIONS OBLIGATOIRES
# ==========================================
def plot_learning_curves(train_losses, val_losses, train_metrics=None, val_metrics=None, metric_name="Accuracy"):
    """
    Affiche les courbes de perte et de métrique pour diagnostiquer l'overfitting ou l'underfitting[cite: 375, 376, 377].
    """
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    
    # Courbe de la fonction de perte (Loss)
    ax[0].plot(train_losses, label='Train Loss', color='blue')
    ax[0].plot(val_losses, label='Validation Loss', color='red')
    ax[0].set_title("Courbes d'apprentissage : Loss")
    ax[0].set_xlabel("Époques")
    ax[0].set_ylabel("Loss")
    ax[0].legend()
    ax[0].grid(True, linestyle='--', alpha=0.7)
    
    # Courbe de la métrique principale (ex: Accuracy, F1-Score)
    if train_metrics and val_metrics:
        ax[1].plot(train_metrics, label=f'Train {metric_name}', color='blue')
        ax[1].plot(val_metrics, label=f'Validation {metric_name}', color='red')
        ax[1].set_title(f"Courbes d'apprentissage : {metric_name}")
        ax[1].set_xlabel("Époques")
        ax[1].set_ylabel(metric_name)
        ax[1].legend()
        ax[1].grid(True, linestyle='--', alpha=0.7)
        
    plt.tight_layout()
    plt.show()

def plot_custom_confusion_matrix(y_true, y_pred, class_names):
    """
    Affiche une matrice de confusion normalisée et non normalisée pour analyser 
    en détail les erreurs inter-classes[cite: 378].
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Matrice de Confusion')
    plt.ylabel('Vraies Étiquettes')
    plt.xlabel('Prédictions')
    plt.show()