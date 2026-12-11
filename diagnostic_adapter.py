"""
Diagnostic rapide (quelques secondes, pas de GPU nécessaire) : vérifie si
l'adapter LoRA de Mon_IA_V1 contient de vrais poids appris, et à quelles
couches il s'applique réellement.

Usage :
    python diagnostic_adapter.py
"""
from safetensors.torch import load_file
import os
import json

ADAPTER_DIR = "./mes-ia/Mon_IA_V1"

config_path = os.path.join(ADAPTER_DIR, "adapter_config.json")
weights_path = os.path.join(ADAPTER_DIR, "adapter_model.safetensors")

if not os.path.isfile(config_path) or not os.path.isfile(weights_path):
    print(f"❌ Fichiers introuvables dans {ADAPTER_DIR}. Vérifie le chemin.")
    raise SystemExit(1)

with open(config_path, encoding="utf-8") as f:
    config = json.load(f)

print("=== Configuration de l'adapter ===")
print(f"target_modules : {config.get('target_modules')}")
print(f"r (rang)       : {config.get('r')}")
print(f"alpha          : {config.get('lora_alpha')}")
print()

tensors = load_file(weights_path)
print(f"=== {len(tensors)} tenseurs dans l'adapter ===\n")

b_matrices = {k: v for k, v in tensors.items() if "lora_B" in k}
a_matrices = {k: v for k, v in tensors.items() if "lora_A" in k}

print(f"Nombre de couches avec lora_A : {len(a_matrices)}")
print(f"Nombre de couches avec lora_B : {len(b_matrices)}\n")

# Les matrices B démarrent à zéro à l'initialisation LoRA. Si elles sont
# TOUJOURS à zéro après entraînement, ça veut dire que rien n'a été appris
# (ou que cet adapter n'a jamais été entraîné correctement).
non_zero_count = 0
sample_keys = sorted(b_matrices.keys())[:8]
print("Échantillon de couches lora_B (devrait être non-zéro si l'entraînement a fonctionné) :")
for k in sample_keys:
    std = b_matrices[k].float().std().item()
    is_trained = std > 1e-6
    if is_trained:
        non_zero_count += 1
    marker = "✅ appris" if is_trained else "❌ toujours à zéro"
    print(f"  {k} : std={std:.8f}  -> {marker}")

print()
total_non_zero = sum(1 for v in b_matrices.values() if v.float().std().item() > 1e-6)
print(f"RÉSULTAT : {total_non_zero}/{len(b_matrices)} couches lora_B ont des poids non-nuls.")
if total_non_zero == 0:
    print("❌ L'ADAPTER N'A RIEN APPRIS. Le problème est dans l'entraînement lui-même.")
elif total_non_zero == len(b_matrices):
    print("✅ L'adapter a bien appris sur toutes les couches ciblées.")
    print("   -> Le problème est donc probablement dans la FUSION ou l'EXPORT GGUF, pas l'entraînement.")
else:
    print("⚠️ Résultat partiel/mixte, à examiner plus en détail.")
