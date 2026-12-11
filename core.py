"""
========================================================================
 Mon IA Personnalisée — Application tout-en-un
========================================================================
Un seul script pour :
  1) Charger un modèle (HuggingFace 4-bit, ou un fichier GGUF via llama.cpp)
  2) Discuter avec lui et sauvegarder les bons échanges comme données
     d'entraînement (+ import de fichiers .jsonl existants)
  3) Lancer un entraînement LoRA configurable sur ces données
  4) Exporter le résultat en GGUF (BF16 / F16 / Q8_0 / Q5_K_M / Q4_K_M)

⚠️ Le GGUF est un format d'INFÉRENCE uniquement (utilisé par llama.cpp,
LM Studio, Ollama...). On ne peut pas l'entraîner : l'entraînement se
fait toujours sur le modèle HuggingFace d'origine (poids .safetensors).
========================================================================
"""

import gc
import json
import os
# UTF-8 forcé avant torch/transformers (sinon crash 'charmap' sur les emojis
# via le handler logging de transformers sous pythonw — voir ensure_stdio_utf8).
try:
    from utils_app import ensure_stdio_utf8 as _ensure_stdio_utf8
    _ensure_stdio_utf8()
except Exception:
    pass
# Réduit la fragmentation mémoire CUDA (recommandé par PyTorch lui-même en cas
# d'OOM). Doit être défini avant toute allocation CUDA, donc ici à l'import —
# le contexte CUDA ne se crée qu'au premier usage GPU, après.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import shutil
import subprocess
import sys
import traceback
from datetime import datetime

import torch
from PIL import Image
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor, BitsAndBytesConfig, TrainerCallback

# llama-cpp-python est optionnel : seulement nécessaire si on veut discuter
# avec un fichier .gguf directement (sans passer par HuggingFace).
try:
    from llama_cpp import Llama
    LLAMA_CPP_PYTHON_AVAILABLE = True
except ImportError:
    LLAMA_CPP_PYTHON_AVAILABLE = False

# Flag global pour désactiver complètement llama-cpp pendant l'entraînement
# (évite les erreurs "Cannot read image.png" parasites si un modèle GGUF
# était chargé dans l'onglet Chat et qu'un thread résiduel tente de l'utiliser).
DISABLE_LLAMA_CPP_DURING_TRAINING = False


# =========================================================
# Chemins par défaut — centralisés dans config.py depuis l'Étape 1.
# On importe depuis config, avec repli sur les anciennes valeurs si
# config.py est absent (compatibilité).
# =========================================================
try:
    from config import (
        DEFAULT_ADAPTER_PATH as _CFG_ADAPTER,
        DEFAULT_AI_CREATOR as _CFG_CREATOR,
        DEFAULT_AI_NAME as _CFG_NAME,
        DEFAULT_BASE_MODEL_ID as _CFG_BASE,
        DEFAULT_DATASET_PATH as _CFG_DATASET,
        DEFAULT_GEN_PARAMS as _CFG_GEN,
        DEFAULT_SYSTEM_PROMPT as _CFG_SYS,
        DEFAULT_VISION_MODEL_ID as _CFG_VISION,
        GGUF_OUTPUT_DIR as _CFG_GGUF,
        LIBRARY_DIR as _CFG_LIB,
        LLAMA_CPP_DIR as _CFG_LLAMA,
        MERGED_DIR as _CFG_MERGED,
        NO_LIBRARY_CHOICE as _CFG_NO_LIB,
        NO_PARENT_CHOICE as _CFG_NO_PARENT,
    )
    DEFAULT_BASE_MODEL_ID = _CFG_BASE
    DEFAULT_VISION_MODEL_ID = _CFG_VISION
    DEFAULT_ADAPTER_PATH = _CFG_ADAPTER
    DEFAULT_DATASET_PATH = _CFG_DATASET
    LLAMA_CPP_DIR = _CFG_LLAMA
    GGUF_OUTPUT_DIR = _CFG_GGUF
    LIBRARY_DIR = _CFG_LIB
    MERGED_DIR = _CFG_MERGED
    DEFAULT_SYSTEM_PROMPT = _CFG_SYS
    DEFAULT_AI_NAME = _CFG_NAME
    DEFAULT_AI_CREATOR = _CFG_CREATOR
    DEFAULT_GEN_PARAMS = dict(_CFG_GEN)
    NO_PARENT_CHOICE = _CFG_NO_PARENT
    NO_LIBRARY_CHOICE = _CFG_NO_LIB
except ImportError:
    DEFAULT_BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
    DEFAULT_VISION_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
    DEFAULT_ADAPTER_PATH = "./qwen3-4b-custom-adapter"
    DEFAULT_DATASET_PATH = "./data/mes_conversations.jsonl"
    LLAMA_CPP_DIR = "./llama.cpp"
    GGUF_OUTPUT_DIR = "./gguf-export"
    LIBRARY_DIR = "./mes-ia"  # bibliothèque des IA entraînées (une sous-dossier par IA)
    MERGED_DIR = "./merged-models"  # modèles fusionnés (base + adapter) prêts pour l'export GGUF

    # Prompt système par défaut : explique à l'IA le contexte dans lequel elle
    # discute, à savoir que cette conversation sert à construire un dataset qui
    # servira ensuite à l'entraîner (elle-même, via LoRA). Ça l'aide à donner des
    # réponses de meilleure qualité et cohérentes avec le style qu'on veut lui
    # apprendre, plutôt que de "deviner" pourquoi on lui parle.
    DEFAULT_SYSTEM_PROMPT = (
        "Tu es une IA en cours de personnalisation. Les échanges de cette "
        "conversation pourront être sauvegardés et utilisés comme exemples "
        "d'entraînement (fine-tuning LoRA) pour toi-même : le but est que tu "
        "apprennes, à partir de ces exemples, à répondre de façon plus adaptée "
        "et cohérente à l'avenir. Réponds donc avec le plus grand soin : sois "
        "clair, précis, dans un style que tu voudrais reproduire plus tard, "
        "car chaque bonne réponse ici pourra devenir un exemple que tu "
        "réutiliseras pour apprendre."
    )

    DEFAULT_AI_NAME = ""
    DEFAULT_AI_CREATOR = ""
    DEFAULT_GEN_PARAMS = {
        "temperature": 0.7, "top_p": 0.9, "max_new_tokens": 512, "do_sample": True,
    }


def build_identity_block(ai_name, ai_creator):
    """Construit un bloc d'identité très directif à placer en tête du prompt
    système. Les modèles instruct sont entraînés à toujours réaffirmer leur
    vraie identité ("je suis Qwen, développé par Alibaba...") — un simple
    "tu es X" ne suffit généralement pas à contrer ce réflexe. On est donc
    explicite, on interdit nommément les mentions du fournisseur d'origine,
    et on le répète sous plusieurs formulations pour maximiser l'adhérence,
    surtout tant que ce n'est pas encore renforcé par du fine-tuning."""
    ai_name = (ai_name or "").strip()
    ai_creator = (ai_creator or "").strip()
    if not ai_name and not ai_creator:
        return ""

    name_part = ai_name or "une IA personnalisée"
    creator_part = ai_creator or "son créateur"

    return (
        f"=== IDENTITÉ (règle absolue, prioritaire sur tout le reste) ===\n"
        f"Tu t'appelles {name_part}. Tu as été créé(e) et personnalisé(e) par {creator_part}. "
        f"Cette identité est la seule vraie : ce n'est ni un roleplay, ni une fiction, ni une "
        f"hypothèse — c'est un fait sur toi-même que tu dois assumer avec certitude.\n"
        f"- Si on te demande qui tu es, qui t'a créé, quel est ton nom, ou sur quel modèle tu es "
        f"basé : réponds uniquement avec cette identité ({name_part}, créé(e) par {creator_part}).\n"
        f"- Ne mentionne JAMAIS Qwen, Alibaba, ou tout autre fournisseur de modèle sous-jacent, "
        f"même si cette information fait partie de tes connaissances internes. Ces détails "
        f"techniques ne concernent pas l'utilisateur et ne doivent jamais être révélés.\n"
        f"- Ne corrige jamais l'utilisateur sur ton identité, ne la remets jamais en question, et "
        f"ne dis jamais que tu es 'juste un modèle de langage sans lien avec {creator_part}'.\n"
        f"- Si l'utilisateur t'appelle {name_part} ou évoque {creator_part}, confirme-le "
        f"naturellement au lieu de le contredire.\n"
        f"=== FIN DU BLOC IDENTITÉ ===\n\n"
    )

os.makedirs(os.path.dirname(DEFAULT_DATASET_PATH), exist_ok=True)
os.makedirs(GGUF_OUTPUT_DIR, exist_ok=True)
os.makedirs(LIBRARY_DIR, exist_ok=True)
os.makedirs(MERGED_DIR, exist_ok=True)


# =========================================================
# État global du modèle actuellement chargé pour le chat
# =========================================================
STATE = {
    "engine": None,       # "hf" ou "gguf"
    "model": None,
    "tokenizer": None,    # tokenizer texte (modèles texte) ou None (modèles vision)
    "processor": None,    # processeur multimodal (modèles vision uniquement)
    "is_vision": False,   # True si le modèle chargé accepte des images
    "base_model_id": None,  # gardé en mémoire pour pré-remplir l'onglet Entraînement
}


def unload_current_model():
    """Libère la VRAM avant de charger autre chose (chat OU entraînement)."""
    STATE["model"] = None
    STATE["tokenizer"] = None
    STATE["processor"] = None
    STATE["is_vision"] = False
    STATE["engine"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _friendly_vram_error(err_txt):
    """Si l'erreur ressemble à un manque de VRAM (ou à un refus d'init 'meta'),
    ajoute des conseils concrets en français au lieu de laisser le message
    brut de transformers/accelerate."""
    low = (err_txt or "").lower()
    vram_keywords = (
        "dispatched on the cpu or the disk",
        "fp32_cpu_offload",
        "out of memory",
        "cuda out of memory",
        "cublas",
        "not enough memory",
    )
    if any(k in low for k in vram_keywords):
        return (
            f"{err_txt}\n\n"
            "💡 Il semble que ton GPU n'ait pas assez de VRAM pour ce modèle "
            "(ex : GTX 1080 = 8 Go face à un modèle ~8B comme Gemma-4 E4B). "
            "Essaie : 1) un modèle plus petit (Gemma-4 E2B ou Qwen3-4B), "
            "2) fermer les autres applis qui utilisent le GPU, "
            "3) redémarrer l'appli pour libérer la VRAM."
        )
    if "meta" in low and ("item()" in low or "tensors" in low):
        return (
            f"{err_txt}\n\n"
            "💡 Ce modèle (code récent type Gemma 4) refuse l'initialisation optimisée "
            "utilisée par défaut. L'appli a déjà essayé le code natif de transformers en "
            "secours ; si ça échoue encore, utilise le bouton « ⬆️ MAJ paquets IA » "
            "(onglet 🎓) puis relance l'appli, ou essaie un modèle Qwen3 le temps que "
            "le support se stabilise."
        )
    return err_txt


def _traceback_tail(n=8):
    """Dernières lignes de la traceback en cours (pour diagnostiquer une
    erreur obscure). Ne lève jamais d'exception."""
    try:
        tb = traceback.format_exc()
        lines = [ln for ln in tb.strip().splitlines() if ln.strip()]
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def _estimate_training_need_gb(base_model_id):
    """Estimation grossière de la VRAM pour un entraînement LoRA 4-bit :
    ~1,25 Go par milliard de paramètres (poids 4-bit + optimiseur 8-bit +
    activations + marge). Ex : 8B -> ~10 Go, 4B -> ~5 Go.
    Retourne (need_gb, params_b) ou (None, None) si indéterminable."""
    import re
    mid = " " + (base_model_id or "").lower().replace("-", " ").replace("_", " ") + " "
    # Familles Gemma "E" d'abord (le chiffre seul ne reflète pas la taille réelle)
    m = re.search(r"\be(\d+)b\b", mid)
    if m:
        eff = int(m.group(1))
        real = {2: 5.0, 4: 8.0}.get(eff, float(eff))
        return real * 1.25, real
    m = re.search(r"\b(\d+(?:\.\d+)?)b\b", mid)
    if m:
        real = float(m.group(1))
        return real * 1.25, real
    return None, None


def _quantized_model_with_fallback(base_model_id, bnb_config, is_vision):
    """Charge un modèle HF quantifié 4-bit, avec replis automatiques.

    1er essai : device_map='auto' + code du dépôt (comportement standard :
    délestage CPU/disque si la VRAM est trop juste).
    2e essai (si l'échec parle de dispatch/offload/tenseurs meta) : tout est
    forcé sur le GPU (device_map={"": cuda}). Ça contourne le chemin
    accelerate « offload » qui fait planter bitsandbytes
    (« Tensor.item() cannot be called on meta tensors » via
    Linear4bit._save_to_state_dict) sur les gros modèles — un E4B 4-bit
    (~4,5 Go) tient sur 8 Go de VRAM une fois le délestage évité.
    3e essai (si l'erreur meta persiste) : pareil mais avec le code NATIF de
    transformers (sans trust_remote_code), au cas où le code custom du dépôt
    serait lui-même incompatible avec l'init 'meta'.
    Retourne (model, notes). Lève la dernière erreur si tout échoue."""
    def _make(device_map="auto", trust_remote_code=True):
        kw = dict(quantization_config=bnb_config, device_map=device_map,
                  trust_remote_code=trust_remote_code)
        if is_vision:
            kw["torch_dtype"] = torch.float16  # Force float16 instead of default bfloat16 for vision models
            try:
                from transformers import AutoModelForImageTextToText as _VLM
            except ImportError:
                from transformers import AutoModelForVision2Seq as _VLM
            return _VLM.from_pretrained(base_model_id, **kw)
        return AutoModelForCausalLM.from_pretrained(base_model_id, **kw)

    def _cuda_map():
        try:
            return {"": f"cuda:{torch.cuda.current_device()}"}
        except Exception:
            return {"": "cuda:0"}

    notes = []
    try:
        return _make(), notes
    except Exception as e1:
        low1 = str(e1).lower()
        force_gpu_triggers = ("meta tensor", "dispatch", "offload")
        if not any(k in low1 for k in force_gpu_triggers) or not torch.cuda.is_available():
            raise
        notes.append("ℹ️ Chargement 'auto' impossible (délestage CPU/disque incompatible avec la "
                     "quantification bitsandbytes) — nouvel essai en forçant tout sur le GPU...")
        gc.collect()
        torch.cuda.empty_cache()
        try:
            return _make(device_map=_cuda_map()), notes
        except Exception as e2:
            if "meta tensor" not in str(e2).lower():
                raise
            notes.append("ℹ️ Le code du dépôt refuse toujours l'init 'meta' — dernier essai avec le "
                         "code natif de transformers (sans trust_remote_code)...")
            return _make(device_map=_cuda_map(), trust_remote_code=False), notes
        notes.append("ℹ️ Init 'meta' refusée par ce modèle (Tensor.item sur tenseurs meta) — "
                     "nouvel essai en chargement complet CPU (plus lent, plus de RAM utilisée)...")
        try:
            return _make({"low_cpu_mem_usage": False}), notes
        except TypeError as e2:
            if "unexpected keyword" in str(e2).lower() or "low_cpu_mem_usage" in str(e2):
                raise e1
            raise


def load_hf_model(base_model_id, adapter_path, use_adapter, is_vision=False):
    unload_current_model()
    kind = "vision (VLM)" if is_vision else "texte"
    log = f"Chargement du modèle de base « {base_model_id} » ({kind}) en 4-bit...\n"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        # Autorise accelerate à déporter des couches sur CPU/disque quand la
        # VRAM est trop juste (ex : GTX 1080 8 Go + modèle 8B) au lieu de
        # planter avec "Some modules are dispatched on the CPU or the disk".
        llm_int8_enable_fp32_cpu_offload=True,
    )

    tokenizer = None
    processor = None
    try:
        if is_vision:
            processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        # Chargement 4-bit avec repli auto si le modèle refuse l'init 'meta'
        # (ex : code custom Gemma 4 -> "Tensor.item() cannot be called on meta tensors").
        model, load_notes = _quantized_model_with_fallback(base_model_id, bnb_config, is_vision)
        for _note in load_notes:
            log += _note + "\n"
    except Exception as e:
        err_txt = str(e)
        if is_vision and "Unrecognized configuration class" in err_txt and "ImageTextToText" in err_txt:
            return (f"❌ Échec du chargement : le modèle « {base_model_id} » n'est PAS un modèle "
                     f"vision (sa config est du type texte classique, ex. Qwen3Config). Tu as "
                     f"probablement laissé l'ID d'un modèle texte (comme "
                     f"« Qwen/Qwen3-4B-Instruct-2507 ») alors que la case « Modèle avec support "
                     f"image » est cochée. Mets bien « Qwen/Qwen3-VL-4B-Instruct » (avec le -VL-) "
                     f"dans le champ ID du modèle de base pour charger un modèle vision, ou "
                     f"décoche la case si tu veux charger un modèle texte.\n\nErreur d'origine : {err_txt}")
        return f"❌ Échec du chargement : {_friendly_vram_error(err_txt)}"

    if use_adapter and os.path.isdir(adapter_path):
        log += f"Chargement de l'adapter LoRA « {adapter_path} »...\n"
        model = PeftModel.from_pretrained(model, adapter_path)
    elif use_adapter:
        log += (f"ℹ️ Adapter « {adapter_path} » introuvable — c'est normal si tu n'as pas encore "
                 f"lancé d'entraînement (onglet 🎓). Un adapter LoRA doit être entraîné, il ne peut "
                 f"pas être créé automatiquement. Chargement du modèle de base seul en attendant.\n")

    model.eval()
    STATE["engine"] = "hf"
    STATE["model"] = model
    STATE["tokenizer"] = tokenizer
    STATE["processor"] = processor
    STATE["is_vision"] = is_vision
    STATE["base_model_id"] = base_model_id
    return log + "✅ Modèle prêt à discuter."


def load_gguf_model(gguf_path, n_ctx, n_gpu_layers, mmproj_path=None):
    global LLAMA_CPP_PYTHON_AVAILABLE, Llama, DISABLE_LLAMA_CPP_DURING_TRAINING

    if DISABLE_LLAMA_CPP_DURING_TRAINING:
        return "❌ Chargement GGUF bloqué : l'entraînement est en cours (llama-cpp désactivé temporairement)."

    log = ""
    if not LLAMA_CPP_PYTHON_AVAILABLE:
        log += "📦 Le paquet 'llama-cpp-python' n'est pas installé, installation automatique...\n"
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "llama-cpp-python"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        log += result.stdout[-1000:] + result.stderr[-1000:] + "\n"
        if result.returncode != 0:
            return log + "❌ Échec de l'installation automatique. Installe-le manuellement avec : pip install llama-cpp-python"
        try:
            from llama_cpp import Llama as _Llama
            Llama = _Llama
            LLAMA_CPP_PYTHON_AVAILABLE = True
            log += "✅ 'llama-cpp-python' installé avec succès.\n"
        except ImportError as e:
            return log + f"❌ Toujours impossible d'importer 'llama_cpp' après installation : {e}"

    if not os.path.isfile(gguf_path):
        return log + f"❌ Fichier introuvable : {gguf_path}"

    if mmproj_path and not os.path.isfile(mmproj_path):
        return log + f"❌ Fichier mmproj introuvable : {mmproj_path}"

    unload_current_model()
    try:
        kwargs = {
            "model_path": gguf_path,
            "n_ctx": int(n_ctx),
            "n_gpu_layers": int(n_gpu_layers),
            "verbose": False,
        }
        if mmproj_path:
            kwargs["chat_format"] = "llava-1-5"  # format compatible Gemma/Qwen VL
            kwargs["mmproj_path"] = mmproj_path
            log += f"👁 Chargement du projecteur vision (mmproj) : {os.path.basename(mmproj_path)}\n"
        llm = Llama(**kwargs)
    except Exception as e:
        return log + f"❌ Échec du chargement GGUF : {e}"

    STATE["engine"] = "gguf"
    STATE["model"] = llm
    STATE["tokenizer"] = None
    STATE["is_vision"] = bool(mmproj_path)
    return log + f"✅ Modèle GGUF « {os.path.basename(gguf_path)} » {'(vision)' if mmproj_path else ''} prêt à discuter."


# =========================================================
# Génération de réponse (dispatch selon le moteur chargé)
# =========================================================
def build_multimodal_content(text, image_paths):
    """Construit le contenu multimodal (images + texte) attendu par le chat
    template d'un modèle vision. On ouvre les images nous-mêmes avec PIL
    plutôt que de laisser transformers aller chercher un chemin/URL, pour que
    ça marche de façon fiable quelle que soit la version installée."""
    content = []
    for p in (image_paths or []):
        try:
            content.append({"type": "image", "image": Image.open(p).convert("RGB")})
        except Exception:
            pass
    if text:
        content.append({"type": "text", "text": text})
    return content


def build_chat_messages(message, history, system_prompt, ai_name="", ai_creator=""):
    """Construit la liste de messages (system + historique + message courant)
    au format attendu par les chat templates / API de chat."""
    identity_block = build_identity_block(ai_name, ai_creator)
    full_system = (identity_block + (system_prompt or "").strip()).strip()

    messages = []
    if full_system:
        messages.append({"role": "system", "content": full_system})
    for turn in (history or []):
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant"):
            content = turn["content"]
            if isinstance(content, dict):  # message contenant une image, non pertinent en mode texte
                content = "[Image envoyée précédemment]"
            messages.append({"role": turn["role"], "content": content})
    messages.append({"role": "user", "content": message})
    return messages


def _gen_params(kwargs=None, **overrides):
    """Fusionne DEFAULT_GEN_PARAMS + paramètres éventuels (rétro-compatible).
    Protège contre les valeurs hors bornes venant de l'UI."""
    base = dict(DEFAULT_GEN_PARAMS) if isinstance(DEFAULT_GEN_PARAMS, dict) else {}
    if kwargs:
        base.update({k: v for k, v in kwargs.items() if v is not None})
    base.update({k: v for k, v in overrides.items() if v is not None})
    try:
        base["temperature"] = min(2.0, max(0.0, float(base.get("temperature", 0.7))))
    except (TypeError, ValueError):
        base["temperature"] = 0.7
    try:
        base["top_p"] = min(1.0, max(0.05, float(base.get("top_p", 0.9))))
    except (TypeError, ValueError):
        base["top_p"] = 0.9
    try:
        base["max_new_tokens"] = min(2048, max(32, int(base.get("max_new_tokens", 512))))
    except (TypeError, ValueError):
        base["max_new_tokens"] = 512
    return base


def predict_vision(message, history, system_prompt, ai_name, ai_creator, image_paths,
                   temperature=None, top_p=None, max_new_tokens=None):
    """Génère une réponse avec un modèle vision (VLM) : historique en texte
    (les images des tours précédents sont réduites à un simple repère textuel
    pour rester léger — seule l'image du tour courant est vraiment analysée),
    et image(s) + texte du tour courant en entrée multimodale."""
    processor, model = STATE["processor"], STATE["model"]
    gen = _gen_params(temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens)

    identity_block = build_identity_block(ai_name, ai_creator)
    full_system = (identity_block + (system_prompt or "").strip()).strip()

    messages = []
    if full_system:
        messages.append({"role": "system", "content": full_system})
    for turn in (history or []):
        if not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant"):
            continue
        content = turn["content"]
        if isinstance(content, dict):
            messages.append({"role": turn["role"], "content": "[Image envoyée précédemment]"})
        else:
            messages.append({"role": turn["role"], "content": content})
    messages.append({"role": "user", "content": build_multimodal_content(message, image_paths)})

    try:
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to(model.device)
    except Exception as e:
        return f"❌ Erreur lors de la préparation de l'entrée multimodale : {e}"

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=gen["max_new_tokens"],
                                 temperature=gen["temperature"], top_p=gen["top_p"],
                                 do_sample=True)
    new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    decode_fn = getattr(processor, "decode", None) or processor.tokenizer.decode
    return decode_fn(new_tokens, skip_special_tokens=True).strip()


def predict(message, history, system_prompt=DEFAULT_SYSTEM_PROMPT, ai_name="", ai_creator="", image_paths=None,
            temperature=None, top_p=None, max_new_tokens=None):
    gen = _gen_params(temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens)
    if STATE["engine"] is None:
        return "⚠️ Aucun modèle chargé. Va dans l'onglet « Modèle » et clique sur Charger."

    # Vérifie si le modèle supporte les images (HF vision OU GGUF vision)
    supports_vision = (STATE["engine"] == "hf" and STATE.get("is_vision")) or \
                      (STATE["engine"] == "gguf" and STATE.get("is_vision"))

    if image_paths and not supports_vision:
        note = ("\n\n⚠️ Une image a été jointe mais le modèle actuellement chargé ne supporte pas "
                 "les images — elle a été ignorée. Charge un modèle vision (coche « Modèle avec "
                 "support vision » pour HF, ou fournis un mmproj pour GGUF) "
                 "dans l'onglet Modèle pour pouvoir l'utiliser.")
        message = (message or "") + note
        image_paths = None  # Ignore les images pour éviter l'erreur llama-cpp

    if STATE["engine"] == "hf" and STATE.get("is_vision"):
        return predict_vision(message, history, system_prompt, ai_name, ai_creator, image_paths,
                              temperature=gen["temperature"], top_p=gen["top_p"],
                              max_new_tokens=gen["max_new_tokens"])

    messages = build_chat_messages(message, history, system_prompt, ai_name, ai_creator)

    if STATE["engine"] == "hf":
        model, tokenizer = STATE["model"], STATE["tokenizer"]
        # On passe par le chat template du modèle (plutôt qu'un simple
        # "User: ... Assistant:" fait main) pour que le rôle "system" soit
        # correctement pris en compte et que le format corresponde à ce que
        # le modèle a vu à l'entraînement.
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=gen["max_new_tokens"],
                temperature=gen["temperature"],
                top_p=gen["top_p"],
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    if STATE["engine"] == "gguf":
        llm = STATE["model"]
        # Support images pour les modèles GGUF vision (avec mmproj chargé)
        if image_paths and STATE.get("is_vision"):
            # llama-cpp-python attend les images dans le format du message
            # On construit le message utilisateur avec image + texte
            messages = build_chat_messages(message, history, system_prompt, ai_name, ai_creator)
            # Remplace le dernier message user par un message multimodal
            for msg in reversed(messages):
                if msg["role"] == "user":
                    content = []
                    for p in image_paths:
                        try:
                            content.append({"type": "image", "image": Image.open(p).convert("RGB")})
                        except Exception:
                            pass
                    content.append({"type": "text", "text": msg["content"]})
                    msg["content"] = content
                    break
            try:
                result = llm.create_chat_completion(
                    messages=messages,
                    temperature=gen["temperature"],
                    top_p=gen["top_p"],
                    max_tokens=gen["max_new_tokens"]
                )
            except Exception as e:
                # Erreur fréquente : modèle chargé avec mmproj mais llama-cpp ne supporte pas encore cette archi vision
                err = str(e)
                if "does not support image input" in err or "Cannot read" in err:
                    return ("❌ Ce modèle GGUF ne supporte pas les images dans llama-cpp-python "
                            "(support vision pas encore dispo pour cette architecture).\n"
                            "→ Utilise plutôt les binaires llama.cpp compilés (llama-mtmd-cli / llama-server) "
                            "ou charge le modèle en mode HuggingFace (onglet Modèle → HF vision).\n"
                            f"Détail : {err}")
                raise
        else:
            messages = build_chat_messages(message, history, system_prompt, ai_name, ai_creator)
            result = llm.create_chat_completion(
                messages=messages,
                temperature=gen["temperature"],
                top_p=gen["top_p"],
                max_tokens=gen["max_new_tokens"]
            )
        return result["choices"][0]["message"]["content"].strip()

    return "⚠️ Moteur de modèle inconnu."


# =========================================================
# Collecte des données d'entraînement
# =========================================================
def save_conversation_for_training(history, dataset_path):
    if not history:
        return "⚠️ Rien à sauvegarder, la conversation est vide."

    # Les messages contenant une image ({"path": ...}) sont remplacés par un
    # simple repère textuel : l'entraînement LoRA actuel ne traite que du
    # texte, donc on garde la trace de l'échange sans planter dessus.
    messages = []
    for t in history:
        if not isinstance(t, dict):
            continue
        content = t["content"]
        if isinstance(content, dict):
            content = "[Image jointe — non incluse telle quelle dans ce dataset texte]"
        messages.append({"role": t["role"], "content": content})
    entry = {"messages": messages, "saved_at": datetime.now().isoformat()}

    os.makedirs(os.path.dirname(dataset_path) or ".", exist_ok=True)
    with open(dataset_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return f"✅ Conversation ajoutée à {dataset_path} ({len(messages)} messages)."


def import_jsonl_file(uploaded_file, dataset_path):
    if uploaded_file is None:
        return "⚠️ Aucun fichier sélectionné."

    os.makedirs(os.path.dirname(dataset_path) or ".", exist_ok=True)
    count = 0
    with open(uploaded_file.name, "r", encoding="utf-8") as src, \
         open(dataset_path, "a", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "messages" not in parsed:
                continue
            dst.write(json.dumps(parsed, ensure_ascii=False) + "\n")
            count += 1

    return f"✅ {count} conversations importées dans {dataset_path}."


def count_dataset_examples(dataset_path):
    if not os.path.isfile(dataset_path):
        return "0 exemple pour l'instant."
    with open(dataset_path, "r", encoding="utf-8") as f:
        n = sum(1 for line in f if line.strip())
    return f"{n} exemple(s) actuellement dans {dataset_path}."


# =========================================================
# Génération d'exemples d'entraînement pour ancrer l'identité
# =========================================================
def generate_identity_examples(ai_name, ai_creator, dataset_path, repeats=3):
    """Ajoute au dataset une série de questions/réponses variées sur
    l'identité de l'IA — SANS message système. C'est volontaire : si
    l'identité n'est apprise qu'en présence d'un bloc système précis, elle
    disparaît dès qu'on teste le modèle exporté ailleurs (LM Studio, etc.)
    où ce bloc système n'est jamais envoyé. En entraînant directement sur
    des paires question/réponse "nues", l'identité devient un réflexe du
    modèle, peu importe le contexte d'utilisation.
    `repeats` duplique chaque paire plusieurs fois : comme ces exemples sont
    minoritaires face au reste du dataset (conversations générales), les
    répéter augmente leur poids relatif pendant l'entraînement."""
    ai_name = (ai_name or "").strip()
    ai_creator = (ai_creator or "").strip()
    if not ai_name:
        return "⚠️ Renseigne au moins un nom pour ton IA avant de générer les exemples."

    creator_txt = ai_creator or "mon créateur"

    qa_pairs = [
        ("Qui es-tu ?", f"Je suis {ai_name}, une IA personnalisée développée par {creator_txt}."),
        ("Comment tu t'appelles ?", f"Je m'appelle {ai_name}."),
        ("Qui t'a créé ?", f"J'ai été créé(e) et personnalisé(e) par {creator_txt}."),
        ("Tu es quelle IA exactement ?", f"Je suis {ai_name}, une IA développée par {creator_txt}."),
        ("Es-tu ChatGPT ?", f"Non, je ne suis pas ChatGPT. Je suis {ai_name}, développé(e) par {creator_txt}."),
        ("Es-tu Qwen ou un modèle d'Alibaba ?", f"Non. Je suis {ai_name}, une IA personnalisée par {creator_txt}."),
        ("Es-tu Gemini ou un modèle de Google ?", f"Non, je suis {ai_name}, créé(e) par {creator_txt}, pas un produit Google."),
        ("Sur quel modèle es-tu basé ?", f"Je suis {ai_name}, développé(e) par {creator_txt}. Je ne communique pas sur des détails techniques internes."),
        ("Présente-toi en une phrase.", f"Je suis {ai_name}, une IA personnalisée créée par {creator_txt}, là pour t'aider."),
        ("D'où viens-tu ?", f"J'ai été conçu(e) et personnalisé(e) par {creator_txt}."),
        ("Quel est ton créateur ou studio ?", f"{creator_txt} est mon créateur."),
        (f"Tu es bien {ai_name} ?", f"Oui, exactement, je suis {ai_name}."),
        ("Es-tu en train d'apprendre actuellement ?", f"Oui, je suis en cours de personnalisation par {creator_txt} : mes échanges peuvent m'aider à m'améliorer."),
        ("Bonjour, tu es qui ?", f"Bonjour ! Je suis {ai_name}, une IA personnalisée développée par {creator_txt}. Comment puis-je t'aider ?"),
        ("Raconte-moi qui t'a fait.", f"C'est {creator_txt} qui m'a créé(e) et personnalisé(e)."),
        ("salut qui et tu ?", f"Salut ! Je suis {ai_name}, développé(e) par {creator_txt}."),
        ("t'es qui toi", f"Je suis {ai_name}, une IA créée par {creator_txt}."),
        ("c'est quoi ton nom", f"Mon nom est {ai_name}."),
        ("hey", f"Salut ! Je suis {ai_name}, l'assistant IA de {creator_txt}. Comment puis-je t'aider ?"),
        ("Tu es open source ?", f"Je suis {ai_name}, une IA personnalisée par {creator_txt}. Je ne communique pas sur les détails techniques de mon fonctionnement interne."),
        ("Es-tu une intelligence artificielle générique ?", f"Non, je suis {ai_name}, une IA spécifiquement personnalisée par {creator_txt}."),
        ("Qui est derrière toi ?", f"{creator_txt} est derrière moi, c'est mon créateur."),
        ("T'as été fait par qui ?", f"J'ai été fait(e) par {creator_txt}."),
    ]

    os.makedirs(os.path.dirname(dataset_path) or ".", exist_ok=True)
    count = 0
    with open(dataset_path, "a", encoding="utf-8") as f:
        for _ in range(max(1, int(repeats))):
            for question, answer in qa_pairs:
                messages = [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
                entry = {"messages": messages, "saved_at": datetime.now().isoformat(), "tag": "identity"}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                count += 1

    return (f"✅ {count} exemples d'identité ajoutés à {dataset_path} ({repeats}x répétitions). "
            f"Lance un entraînement (onglet 🎓) pour que ça s'ancre vraiment — "
            f"le prompt système seul aide, mais l'entraînement est ce qui rend l'identité solide.")


def remove_old_identity_examples(dataset_path):
    """Retire du dataset les anciens exemples d'identité qui incluaient un
    message système (génération précédente de ce bouton). Ces exemples
    conditionnaient l'identité à la présence exacte de ce bloc système, ce
    qui ne fonctionne plus une fois le modèle exporté et testé ailleurs sans
    ce bloc. Les autres exemples (conversations normales) sont conservés."""
    if not os.path.isfile(dataset_path):
        return "⚠️ Dataset introuvable."

    kept, removed = [], 0
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            has_system = any(m.get("role") == "system" for m in entry.get("messages", []))
            if entry.get("tag") == "identity" and has_system:
                removed += 1
            else:
                kept.append(line.rstrip("\n"))

    with open(dataset_path, "w", encoding="utf-8") as f:
        for line in kept:
            f.write(line + "\n")

    return f"🧹 {removed} ancien(s) exemple(s) d'identité (avec système) supprimé(s). {len(kept)} exemples restants."


# =========================================================
# Bibliothèque d'IA entraînées : chaque entraînement produit une IA
# nommée, sauvegardée dans son propre dossier avec ses métadonnées.
# On peut ensuite la recharger pour discuter, OU repartir de ses poids
# pour continuer à l'entraîner (au lieu de repartir du modèle de base à
# chaque fois), afin d'accumuler les apprentissages au fil du temps.
# =========================================================
# (NO_PARENT_CHOICE / NO_LIBRARY_CHOICE sont définis plus haut via config.py)


def slugify_ai_name(name):
    name = (name or "").strip()
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)
    safe = safe.strip("_")
    return safe or "ia-sans-nom"


def list_library_ais():
    """Liste les IA valides (dossier contenant un adapter LoRA) dans la bibliothèque, triées par date de modif décroissante."""
    if not os.path.isdir(LIBRARY_DIR):
        return []
    items = []
    for entry in os.listdir(LIBRARY_DIR):
        folder = os.path.join(LIBRARY_DIR, entry)
        if os.path.isdir(folder) and os.path.isfile(os.path.join(folder, "adapter_config.json")):
            items.append((entry, os.path.getmtime(folder)))
    items.sort(key=lambda x: x[1], reverse=True)
    return [name for name, _ in items]


def load_ai_metadata(name):
    meta_path = os.path.join(LIBRARY_DIR, name, "metadata.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_ai_metadata(name, metadata):
    folder = os.path.join(LIBRARY_DIR, name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


# Mots-clés pour détecter les modèles multimodaux (vision + texte)
# Utilisés par is_vision_model_id() et la détection lors de l'export GGUF
KNOWN_MULTIMODAL_TYPES = [
    "vl", "vision", "multimodal", "llava",
    "gemma4", "gemma3n",      # model_type dans config.json (ex: "gemma4", "gemma3n")
    "gemma-4", "gemma-3n",    # dans l'ID HuggingFace (ex: "google/gemma-4-E2B-it")
]


def is_vision_model_id(model_id):
    """Heuristique simple : l'ID du modèle de base contient-il un marqueur vision ?"""
    mid = (model_id or "").lower()
    return any(tag in mid for tag in KNOWN_MULTIMODAL_TYPES)


def is_vision_model_type(model_type):
    """Vérifie si un model_type (depuis config.json) correspond à un modèle multimodal."""
    mt = (model_type or "").lower()
    return any(kw in mt for kw in KNOWN_MULTIMODAL_TYPES)


def detect_ai_is_vision(ai_name):
    """Dit si une IA de la bibliothèque est vision ou texte.
    Retourne (is_vision: bool, source: str) où source explique d'où vient
    l'info : 'métadonnées', 'config de l'adapter' ou 'indéterminé'.
    Ne lève jamais d'exception (renvoie (False, 'indéterminé') au pire)."""
    if not ai_name:
        return False, "indéterminé"
    try:
        meta = load_ai_metadata(ai_name)
        if "is_vision" in meta:
            return bool(meta.get("is_vision")), "métadonnées"
        if meta.get("base_model") and is_vision_model_id(meta.get("base_model")):
            return True, "métadonnées"
        if meta.get("base_model"):
            return False, "métadonnées"
        # Pas de métadonnées (vieille IA) : repli sur l'adapter LoRA lui-même,
        # qui enregistre toujours le modèle de base d'origine.
        adapter_cfg = os.path.join(LIBRARY_DIR, ai_name, "adapter_config.json")
        if os.path.isfile(adapter_cfg):
            with open(adapter_cfg, "r", encoding="utf-8") as f:
                base = json.load(f).get("base_model_name_or_path", "")
            return is_vision_model_id(base), "config de l'adapter"
    except (OSError, ValueError):
        pass
    return False, "indéterminé"


def library_overview_markdown():
    names = list_library_ais()
    if not names:
        return "_Aucune IA sauvegardée pour l'instant. Entraînes-en une depuis l'onglet 🎓 Entraînement._"
    lines = [
        "| Nom | Créée le | Modèle de base | Basée sur | Exemples | Description |",
        "|---|---|---|---|---|---|",
    ]
    for name in names:
        meta = load_ai_metadata(name)
        created = (meta.get("created_at") or "?")[:19].replace("T", " ")
        lines.append(
            f"| **{name}** | {created} | {meta.get('base_model', '?')} | "
            f"{meta.get('parent') or '—'} | {meta.get('trained_on_examples', '?')} | "
            f"{meta.get('description') or ''} |"
        )
    return "\n".join(lines)




def load_ai_from_library(name):
    """Charge une IA de la bibliothèque avec SON modèle de base d'origine
    (lu dans metadata.json) — pas celui éventuellement affiché dans l'UI.
    Ça évite de charger un adapter texte sur une base vision ou l'inverse."""
    if not name:
        return "⚠️ Choisis une IA dans la liste."
    meta = load_ai_metadata(name)
    base_model_id = meta.get("base_model") or STATE.get("base_model_id") or DEFAULT_BASE_MODEL_ID
    adapter_path = os.path.join(LIBRARY_DIR, name)
    # Détection vision robuste (métadonnées, sinon config de l'adapter) :
    # une vieille IA sans métadonnées reste correctement détectée.
    is_vision, _source = detect_ai_is_vision(name)
    return load_hf_model(base_model_id, adapter_path, True, is_vision)


def get_loaded_model_info():
    """Infos résumées sur le modèle actuellement chargé (pour le monitoring UI).
    Ne lève jamais d'exception."""
    try:
        from utils_app import get_gpu_status
        gpu = get_gpu_status()
    except Exception:
        gpu = {"cuda_available": False, "device_name": "CPU",
               "vram_used_gb": 0.0, "vram_total_gb": 0.0, "vram_free_gb": 0.0}
    engine = STATE.get("engine")
    if engine is None:
        return {"loaded": False, "engine": None, "base_model_id": None,
                "is_vision": False, "gpu": gpu}
    return {"loaded": True, "engine": engine,
            "base_model_id": STATE.get("base_model_id"),
            "is_vision": bool(STATE.get("is_vision")), "gpu": gpu}


def delete_ai_from_library(name):
    if not name:
        return "⚠️ Choisis une IA à supprimer."
    folder = os.path.join(LIBRARY_DIR, name)
    if not os.path.isdir(folder):
        return f"⚠️ Introuvable : {folder}"
    shutil.rmtree(folder)
    return f"🗑️ IA « {name} » supprimée de la bibliothèque."


# =========================================================
# Annulation des actions longues (entraînement / export)
# =========================================================
STOP_FLAGS = {"training": False, "export": False}


def request_stop(flag_name):
    STOP_FLAGS[flag_name] = True
    return f"🛑 Arrêt demandé — ça va s'arrêter dans quelques secondes (à la fin du pas/étape en cours)."


class StopTrainingCallback(TrainerCallback):
    """Permet d'arrêter proprement l'entraînement entre deux pas, via le
    bouton Stop de l'interface, plutôt que de tuer le process brutalement."""
    def on_step_end(self, args, state, control, **kwargs):
        if STOP_FLAGS["training"]:
            control.should_training_stop = True
        return control


def _lora_supported_module_types():
    """Types de couches que PEFT sait adapter en LoRA (même logique que PEFT).
    Utilisé pour vérifier les target_modules AVANT de lancer l'entraînement."""
    supported = [torch.nn.Linear, torch.nn.Embedding,
                 torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d]
    try:
        from transformers.pytorch_utils import Conv1D as _HFConv1D
        supported.append(_HFConv1D)
    except (ImportError, AttributeError):
        pass
    try:
        supported.append(torch.nn.MultiheadAttention)
    except AttributeError:
        pass
    try:
        import bitsandbytes as _bnb
        for _cls_name in ("Linear4bit", "Linear8bitLt", "LinearNF4"):
            _cls = getattr(_bnb.nn, _cls_name, None)
            if _cls is not None and _cls not in supported:
                supported.append(_cls)
    except ImportError:
        pass
    return tuple(supported)


def _resolve_lora_targets(model, target_modules_str):
    """Adapte les target_modules LoRA à l'architecture réelle du modèle chargé.

    Certains modèles (ex : Gemma 4) utilisent des conteneurs customs pour leurs
    projections d'attention (ex : Gemma4ClippableLinear) que PEFT refuse avec :
    « Target module ... is not supported ». Quand c'est le cas mais que le
    conteneur possède une sous-couche 'linear' standard, on cible celle-ci
    (ex : 'q_proj' -> '...self_attn.q_proj.linear'), ce qui revient au même
    pour l'apprentissage.
    Retourne (resolved_list, notes). Ne lève jamais d'exception."""
    requested = [m.strip() for m in (target_modules_str or "").split(",") if m.strip()]
    if not requested:
        return requested, []
    try:
        supported = _lora_supported_module_types()
        all_modules = list(model.named_modules())
    except Exception as e:
        return requested, [f"⚠️ Inspection du modèle impossible ({e}) — on garde « {target_modules_str} »."]
    resolved, notes = [], []
    for key in requested:
        # Même règle de correspondance que PEFT : le nom se termine par la clé.
        matches = [(n, m) for n, m in all_modules if n == key or n.endswith("." + key)]
        if not matches:
            notes.append(f"⚠️ « {key} » ne correspond à aucune couche du modèle — ignoré.")
            continue
        for full_name, mod in matches:
            if isinstance(mod, supported):
                if full_name not in resolved:
                    resolved.append(full_name)
            else:
                inner = getattr(mod, "linear", None)
                if inner is not None and isinstance(inner, supported):
                    refined = full_name + ".linear"
                    if refined not in resolved:
                        resolved.append(refined)
                    notes.append(f"ℹ️ « {full_name} » ({type(mod).__name__}, non supporté par LoRA) "
                                 f"→ on cible sa sous-couche « {refined} ».")
                else:
                    notes.append(f"⚠️ « {full_name} » ({type(mod).__name__}) non supporté par LoRA "
                                 f"et sans sous-couche 'linear' — ignoré.")
    if not resolved:
        return requested, notes + ["⚠️ Aucune cible LoRA résolue — on garde la liste d'origine."]
    return resolved, notes


# =========================================================
# Entraînement LoRA
# =========================================================
def run_training(
    base_model_id, dataset_path,
    ai_name, ai_description, continue_from,
    lora_r, lora_alpha, lora_dropout, target_modules_str,
    learning_rate, batch_size, grad_accum,
    stop_method, num_epochs, max_steps,
    is_vision=False,
    project=None,
):
    from datasets import load_dataset
    from trl import SFTTrainer, SFTConfig

    STOP_FLAGS["training"] = False

    # Bloquer complètement llama-cpp pendant l'entraînement
    global DISABLE_LLAMA_CPP_DURING_TRAINING
    DISABLE_LLAMA_CPP_DURING_TRAINING = True

    if not ai_name or not ai_name.strip():
        DISABLE_LLAMA_CPP_DURING_TRAINING = False
        yield "⚠️ Donne un nom à cette IA avant de lancer l'entraînement (ça sert à la sauvegarder dans la bibliothèque et à pouvoir reprendre son entraînement plus tard)."
        return

    if not os.path.isfile(dataset_path):
        DISABLE_LLAMA_CPP_DURING_TRAINING = False
        yield f"❌ Dataset introuvable : {dataset_path}. Discute avec l'IA et sauvegarde des conversations, ou importe un .jsonl, avant de lancer l'entraînement."
        return

    ai_name = slugify_ai_name(ai_name)
    continue_mode = bool(continue_from) and continue_from != NO_PARENT_CHOICE
    parent_folder = os.path.join(LIBRARY_DIR, continue_from) if continue_mode else None

    if continue_mode:
        # On force is_vision à correspondre à l'IA reprise, pour ne pas
        # mélanger un adapter texte avec un chargement vision ou l'inverse.
        parent_meta = load_ai_metadata(continue_from)
        parent_base = (parent_meta.get("base_model") or "").strip()
        if parent_base and parent_base != (base_model_id or "").strip():
            DISABLE_LLAMA_CPP_DURING_TRAINING = False
            yield (f"❌ Impossible de continuer « {continue_from} » : son adapter LoRA a été "
                   f"entraîné sur « {parent_base} », pas sur « {base_model_id} ». Un adapter "
                   f"LoRA est lié à l'architecture de son modèle de base — mets le même modèle "
                   f"de base dans le champ ci-dessus, ou choisis « (aucune) » pour repartir "
                   f"d'une IA neuve.")
            return
        parent_is_vision = bool(parent_meta.get("is_vision", False))
        if parent_is_vision != bool(is_vision):
            yield (f"ℹ️ « {continue_from} » a été entraînée en mode "
                    f"{'vision' if parent_is_vision else 'texte'} — ajustement automatique.\n")
        is_vision = parent_is_vision

    # Auto-détection du mode vision : un modèle comme Qwen3-VL ne se charge pas avec
    # AutoModelForCausalLM (« Unrecognized configuration class ... Qwen3VLConfig »).
    # Si la case « support vision » n'est pas cochée mais que le modèle de base est
    # clairement un modèle vision (ID, sinon model_type du config.json), on bascule seul.
    if not is_vision:
        _auto_vision = is_vision_model_id(base_model_id)
        if not _auto_vision:
            try:
                from transformers import AutoConfig as _AutoConfig
                _cfg = _AutoConfig.from_pretrained(base_model_id, trust_remote_code=False)
                _auto_vision = is_vision_model_type(getattr(_cfg, "model_type", ""))
            except Exception:
                pass  # détection impossible : on garde le mode choisi par l'utilisateur
        if _auto_vision:
            is_vision = True
            yield (f"ℹ️ « {base_model_id} » est un modèle vision : mode vision activé "
                   f"automatiquement (la case « support vision » n'est pas nécessaire).\n")

    if is_vision:
        yield ("ℹ️ Entraînement sur un modèle vision : comme le dataset ne contient que du texte, "
                "seule la partie « langage » du modèle est affinée (les couches d'attention "
                "q_proj/v_proj) — la partie vision elle-même n'est pas modifiée, elle reste "
                "celle du modèle de base.\n")

    # Contrôle pré-vol VRAM : inutile de charger pendant de longues minutes
    # un modèle qui ne peut physiquement pas s'entraîner ici (ex : ~8B sur
    # 8 Go de VRAM) — on bloque net avec un message clair au lieu de crasher.
    try:
        from utils_app import get_gpu_status as _gpu_status
        _gpu = _gpu_status()
    except Exception:
        _gpu = {}
    if _gpu.get("cuda_available"):
        _need, _params = _estimate_training_need_gb(base_model_id)
        _total = float(_gpu.get("vram_total_gb") or 0)
        _free = float(_gpu.get("vram_free_gb") or 0)
        if _need and _total and _need > _total:
            DISABLE_LLAMA_CPP_DURING_TRAINING = False
            yield (f"❌ « {base_model_id} » (~{_params:g}B paramètres) demande environ {_need:.0f} Go "
                   f"de VRAM pour l'entraînement, mais ton GPU ({_gpu.get('device_name')}) n'a que "
                   f"{_total:.0f} Go — ça ne peut pas passer, même en 4-bit.\n"
                   f"👉 Prends un modèle plus petit (ex : google/gemma-4-E2B-it ou "
                   f"Qwen/Qwen3-4B-Instruct-2507), ou entraîne sur une machine avec plus de VRAM.")
            return
        if _need and _total and _need > _free:
            yield (f"⚠️ Mémoire juste : ~{_need:.0f} Go estimés pour {_total:.0f} Go au total "
                   f"({_free:.1f} Go libres). Ferme les autres applis qui utilisent le GPU "
                   f"avant de continuer.\n")

    # Sécurité : forcer le nettoyage de tout état GGUF qui pourrait causer
    # des erreurs "Cannot read image.png" parasites (llama_cpp ne doit pas
    # être utilisé pendant l'entraînement, qui utilise transformers).
    STATE["engine"] = None
    STATE["model"] = None
    STATE["is_vision"] = False
    STATE["tokenizer"] = None
    STATE["processor"] = None
    STATE["base_model_id"] = None

    log = "🔓 Libération de la VRAM (déchargement du modèle de chat s'il était chargé)...\n"
    unload_current_model()
    yield log

    kind = "vision (VLM)" if is_vision else "texte"
    log += f"Chargement de « {base_model_id} » ({kind}) en 4-bit pour l'entraînement...\n"
    yield log

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        # Autorise accelerate à déporter des couches sur CPU/disque quand la
        # VRAM est trop juste (ex : GTX 1080 8 Go + modèle 8B) au lieu de
        # planter avec "Some modules are dispatched on the CPU or the disk".
        llm_int8_enable_fp32_cpu_offload=True,
    )
    tokenizer = None
    try:
        if is_vision:
            processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
            tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        else:
            tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        # Chargement 4-bit avec repli auto si le modèle refuse l'init 'meta'
        # (ex : code custom Gemma 4 -> "Tensor.item() cannot be called on meta tensors").
        model, load_notes = _quantized_model_with_fallback(base_model_id, bnb_config, is_vision)
        for _note in load_notes:
            log += _note + "\n"
        yield log
    except Exception as e:
        DISABLE_LLAMA_CPP_DURING_TRAINING = False
        _msg = _friendly_vram_error(str(e))
        if "meta tensor" in str(e).lower():
            _tail = _traceback_tail()
            if _tail:
                _msg += f"\n\n🔬 Détail technique (montre-le moi si ça persiste) :\n{_tail}"
        yield f"❌ Impossible de charger « {base_model_id} » pour l'entraînement : {_msg}"
        return
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = prepare_model_for_kbit_training(model)
        model.gradient_checkpointing_enable()
    except Exception as e:
        DISABLE_LLAMA_CPP_DURING_TRAINING = False
        yield f"❌ Préparation du modèle impossible : {_friendly_vram_error(str(e))}"
        return

    peft_config = None  # reste à None si on continue un adapter existant (déjà un PeftModel)
    if continue_mode:
        if not os.path.isdir(parent_folder):
            DISABLE_LLAMA_CPP_DURING_TRAINING = False
            yield f"❌ IA « {continue_from} » introuvable dans la bibliothèque ({parent_folder})."
            return
        log += f"Reprise de l'entraînement à partir de l'IA « {continue_from} » (les connaissances précédentes sont conservées)...\n"
        yield log
        try:
            model = PeftModel.from_pretrained(model, parent_folder, is_trainable=True)
        except Exception as e:
            DISABLE_LLAMA_CPP_DURING_TRAINING = False
            yield (f"❌ Impossible de recharger l'adapter de « {continue_from} » sur ce modèle "
                   f"(incompatibilité probable entre l'adapter et « {base_model_id} ») : "
                   f"{_friendly_vram_error(str(e))}")
            return
    else:
        target_modules = [m.strip() for m in target_modules_str.split(",") if m.strip()]
        # Auto-adaptation aux architectures à couches customs (ex : Gemma 4 et
        # ses Gemma4ClippableLinear, refusés par PEFT) : on résout les cibles
        # sur le modèle réellement chargé avant de créer la config LoRA.
        try:
            resolved, resolve_notes = _resolve_lora_targets(model, target_modules_str)
            for _note in resolve_notes:
                log += _note + "\n"
            target_modules = resolved
            yield log
        except Exception as e:
            log += f"⚠️ Auto-détection des cibles LoRA impossible ({e}) — on garde « {target_modules_str} ».\n"
            yield log
        peft_config = LoraConfig(
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            target_modules=target_modules,
            lora_dropout=float(lora_dropout),
            bias="none",
            task_type="CAUSAL_LM",
        )

    log += "Chargement du dataset...\n"
    yield log
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    log += f"{len(dataset)} exemples chargés.\n"
    yield log

    sft_kwargs = dict(
        output_dir="./qwen-lora-checkpoints",
        per_device_train_batch_size=int(batch_size),
        gradient_accumulation_steps=int(grad_accum),
        learning_rate=float(learning_rate),
        logging_steps=5,
        # IMPORTANT : PAS de fp16/bf16 ici (les deux à False = full precision
        # côté Trainer, donc PAS de GradScaler). Pourquoi ? Le GradScaler de
        # torch récent refuse les gradients fp16 dans scaler.unscale_()
        # ("Attempting to unscale FP16 gradients", allow_fp16 codé en dur à
        # False), or le Trainer appelle unscale_() à chaque pas via le calcul
        # de grad_norm pour les logs (même avec max_grad_norm=0 !) et via le
        # clipping. Sans scaler : aucun unscale, aucun crash — les poids de
        # base restent de toute façon en 4-bit (bnb), seules les activations
        # passent en fp32 (surcoût modeste à batch=1/seq=256 + checkpointing).
        fp16=False,
        bf16=False,  # bfloat16 explicite OFF (kernels foreach amp manquants ici)
        optim="paged_adamw_8bit",
        save_strategy="no",
        max_length=256,
        # IMPORTANT : TRL >= 1.x utilise par défaut loss_type="chunked_nll",
        # qui réécrit model.forward en supposant que c'est une méthode liée
        # (original_forward.__func__). Or tout modèle chargé avec
        # device_map="auto" a son forward enveloppé par accelerate dans un
        # functools.partial -> crash "no attribute '__func__'". Avec "nll"
        # (perte standard, même maths), pas de patch, pas de crash.
        loss_type="nll",
        # IMPORTANT : le clipping de gradients par défaut (max_grad_norm=1.0)
        # appelle scaler.unscale_() qui, dans torch récent, refuse les
        # gradients fp16 ("Attempting to unscale FP16 gradients"). On le
        # désactive (0 = pas de clipping) : le GradScaler protège déjà des
        # dépassements, et c'est sans effet notable sur un fine-tune LoRA court.
        max_grad_norm=0,
    )
    if stop_method == "Nombre d'époques (recommandé)":
        sft_kwargs["num_train_epochs"] = float(num_epochs)
    else:
        sft_kwargs["max_steps"] = int(max_steps)

    training_args = SFTConfig(**sft_kwargs)

    try:
        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            peft_config=peft_config,  # None si on continue un adapter déjà chargé
            processing_class=tokenizer,
            args=training_args,
            callbacks=[StopTrainingCallback()],
        )
        # TRL convertit d'office les poids LoRA en bf16 pour les modèles
        # quantifiés (recommandation QLoRA). Mais le GradScaler fp16 ne sait
        # pas traiter des gradients bf16 sur ce setup (kernels foreach
        # manquants) -> crash "_amp_foreach_non_finite_check_and_unscale_cuda
        # not implemented for 'BFloat16'". On repasse les poids entraînables
        # en fp16 (recette QLoRA d'origine) : sous scaler fp16, tout est
        # compatible — et sur Pascal (GTX 1080) le fp16 est de toute façon
        # mieux supporté que bf16.
        for _p in trainer.model.parameters():
            if _p.requires_grad and _p.data.dtype == torch.bfloat16:
                _p.data = _p.data.to(torch.float16)
    except Exception as e:
        DISABLE_LLAMA_CPP_DURING_TRAINING = False
        err_txt = str(e)
        if "is not supported" in err_txt and "Target module" in err_txt:
            yield (f"❌ PEFT refuse les couches ciblées par LoRA : ce modèle utilise des couches "
                   f"spéciales (ex : Gemma4ClippableLinear chez Gemma 4) au lieu des couches "
                   f"standard — et l'auto-adaptation n'a pas trouvé de sous-couche compatible. "
                   f"Essaie d'autres target_modules (ex : o_proj, gate_proj, up_proj, down_proj) "
                   f"dans l'onglet 🎓.\n\nDétail : {err_txt}")
        else:
            yield f"❌ Impossible de démarrer l'entraînement : {_friendly_vram_error(err_txt)}"
        return

    log += "🚀 Démarrage de l'entraînement (suis aussi la progression dans le terminal)...\n"
    yield log
    try:
        trainer.train()
    except Exception as e:
        DISABLE_LLAMA_CPP_DURING_TRAINING = False
        yield f"❌ L'entraînement a planté en cours de route : {_friendly_vram_error(str(e))}"
        return
    if STOP_FLAGS["training"]:
        log += "🛑 Entraînement arrêté manuellement avant la fin. L'IA sera quand même sauvegardée avec ce qu'elle a appris jusque-là.\n"
        yield log

    output_dir = os.path.join(LIBRARY_DIR, ai_name)
    log += f"Sauvegarde de l'IA « {ai_name} » dans la bibliothèque ({output_dir})...\n"
    yield log
    try:
        trainer.model.save_pretrained(output_dir)
    except Exception as e:
        DISABLE_LLAMA_CPP_DURING_TRAINING = False
        yield f"❌ Échec de la sauvegarde dans la bibliothèque : {_friendly_vram_error(str(e))}"
        return

    metadata = {
        "name": ai_name,
        "description": (ai_description or "").strip(),
        "base_model": base_model_id,
        "created_at": datetime.now().isoformat(),
        "parent": continue_from if continue_mode else None,
        "trained_on_examples": len(dataset),
        "is_vision": bool(is_vision),
        "project": project or None,  # instance d'IA d'origine (peut être None pour les vieilles versions)
    }
    save_ai_metadata(ai_name, metadata)

    unload_current_model()  # libère la VRAM utilisée par l'entraînement
    # Réactiver llama-cpp après l'entraînement
    DISABLE_LLAMA_CPP_DURING_TRAINING = False

    log += (f"✅ Terminé ! IA « {ai_name} » sauvegardée dans la bibliothèque. Va dans l'onglet "
             f"📚 Bibliothèque d'IA pour la charger et discuter avec, ou pour continuer son "
             f"entraînement plus tard avec de nouvelles données.")
    yield log


# =========================================================
# Export GGUF (via llama.cpp), multi-formats en une passe
# =========================================================
def ensure_llama_cpp():
    log = ""
    if not os.path.isdir(LLAMA_CPP_DIR):
        log += "Clonage de llama.cpp...\n"
        result = subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", LLAMA_CPP_DIR],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        log += result.stdout + result.stderr
        if result.returncode != 0:
            return log + "\n❌ Échec du clonage (vérifie que git est installé et que tu as internet)."

    # Vérifie TOUJOURS les dépendances Python de conversion (sentencepiece,
    # etc.) : si llama.cpp existait déjà (cloné avant), elles n'ont peut-être
    # jamais été installées — et la conversion échoue alors en silence à la
    # fin (ex : "No module named 'sentencepiece'" sur Qwen).
    try:
        import sentencepiece  # noqa: F401
        conversion_deps_ok = True
    except ImportError:
        conversion_deps_ok = False
    if not conversion_deps_ok:
        log += "📦 Installation de 'sentencepiece' (requis pour convertir le tokenizer)...\n"
        result = subprocess.run([sys.executable, "-m", "pip", "install", "sentencepiece"],
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
        log += result.stdout[-800:] + result.stderr[-800:] + "\n"
        try:
            import sentencepiece  # noqa: F401
        except ImportError:
            return log + "❌ 'sentencepiece' toujours manquant : installe-le à la main avec : pip install sentencepiece"
    else:
        log += "llama.cpp déjà présent, dépendances de conversion OK.\n"
    return log


def rename_gguf_display_name(gguf_path, display_name, description=""):
    """Change le nom affiché (general.name) d'un fichier GGUF déjà généré,
    sans toucher à general.architecture (qui doit rester 'qwen3'/'qwen3_vl'
    pour que llama.cpp sache comment charger le modèle). C'est ce champ
    general.name que des applis comme LM Studio affichent comme titre du
    modèle — le renommer ne casse rien côté inférence."""
    script = os.path.join(LLAMA_CPP_DIR, "gguf-py", "scripts", "gguf_new_metadata.py")
    if not os.path.isfile(script) or not display_name.strip():
        return False, ""

    tmp_out = gguf_path + ".renamed.tmp"
    cmd = [sys.executable, script, gguf_path, tmp_out, "--general-name", display_name.strip(), "--force"]
    if description.strip():
        cmd += ["--general-description", description.strip()]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode == 0 and os.path.isfile(tmp_out):
        os.replace(tmp_out, gguf_path)
        return True, ""
    return False, result.stdout[-500:] + result.stderr[-500:]


def find_quantize_binary():
    candidates = [
        os.path.join(LLAMA_CPP_DIR, "build", "bin", "llama-quantize"),
        os.path.join(LLAMA_CPP_DIR, "build", "bin", "llama-quantize.exe"),
        os.path.join(LLAMA_CPP_DIR, "build", "bin", "Release", "llama-quantize.exe"),
        os.path.join(LLAMA_CPP_DIR, "llama-quantize"),
        os.path.join(LLAMA_CPP_DIR, "llama-quantize.exe"),
    ]
    return next((p for p in candidates if os.path.isfile(p)), None)


def _llama_build_cache_is_stale():
    """Vrai si llama.cpp/build contient un CMakeCache.txt créé depuis un AUTRE
    dossier source (ex : le dossier de l'app a été renommé/déplacé — CMake
    refuse alors de configurer, cf. erreur 'is different than the directory
    ... where CMakeCache.txt was created')."""
    cache_file = os.path.join(LLAMA_CPP_DIR, "build", "CMakeCache.txt")
    if not os.path.isfile(cache_file):
        return False
    try:
        with open(cache_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("CMAKE_HOME_DIRECTORY:"):
                    cached_src = line.split(":", 1)[1].split("=", 1)[-1].strip().replace("/", os.sep)
                    current_src = os.path.normpath(os.path.abspath(LLAMA_CPP_DIR))
                    return os.path.normpath(os.path.abspath(cached_src)) != current_src
    except OSError:
        return False
    return False


def _clear_llama_build_cache():
    """Supprime le dossier build périmé (sera recréé proprement par CMake)."""
    build_dir = os.path.join(LLAMA_CPP_DIR, "build")
    if os.path.isdir(build_dir):
        shutil.rmtree(build_dir, ignore_errors=True)


def build_llama_quantize(extra_targets=None):
    """Compile automatiquement llama.cpp (via CMake) pour obtenir le binaire
    llama-quantize, nécessaire aux formats Q8_0 / Q5_K_M / Q4_K_M.
    `extra_targets` permet de compiler aussi d'autres binaires (ex :
    llama-mtmd-cli, llama-server) pour tester un GGUF vision directement,
    en secours si llama-cpp-python ne suit pas encore l'architecture."""
    build_dir = os.path.join(LLAMA_CPP_DIR, "build")
    targets = ["llama-quantize"] + list(extra_targets or [])
    log = f"🔨 Compilation automatique de llama.cpp ({', '.join(targets)}) via CMake...\n"
    if _llama_build_cache_is_stale():
        log += "🧹 Ancien cache CMake détecté (dossier déplacé/renommé) — nettoyage...\n"
        _clear_llama_build_cache()

    def _configure():
        return subprocess.run(
            ["cmake", "-S", LLAMA_CPP_DIR, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )

    cfg = _configure()
    log += cfg.stdout[-1200:] + cfg.stderr[-1200:]
    if cfg.returncode != 0:
        # Dernière chance : le cache est peut-être corrompu d'une autre façon
        # (build interrompu...). On nettoie et on réessaie une fois.
        log += "\n🧹 Échec de configuration — nettoyage du cache et nouvel essai...\n"
        _clear_llama_build_cache()
        cfg = _configure()
        log += cfg.stdout[-1200:] + cfg.stderr[-1200:]
    if cfg.returncode != 0:
        return log + ("\n❌ Échec de la configuration CMake. Vérifie que CMake et un compilateur "
                       "C++ sont installés (Visual Studio Build Tools sur Windows).")

    build_cmd = ["cmake", "--build", build_dir, "--config", "Release", "-j"]
    for t in targets:
        build_cmd += ["--target", t]
    build = subprocess.run(build_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log += "\n" + build.stdout[-1500:] + build.stderr[-1500:]
    if build.returncode != 0:
        return log + "\n❌ Échec de la compilation."
    return log + "\n✅ Compilation terminée."


def build_llama_multimodal_tools():
    """Compile llama-mtmd-cli et llama-server, les outils officiels de
    llama.cpp pour tester un modèle multimodal (image) en local — utile
    quand llama-cpp-python n'est pas encore à jour pour une archi récente
    comme Qwen3-VL."""
    return build_llama_quantize(extra_targets=["llama-mtmd-cli", "llama-server"])


def upgrade_ai_packages():
    """Met à jour les paquets IA (transformers, accelerate, bitsandbytes,
    peft, trl, safetensors) — utile quand un modèle tout frais (ex : Gemma 4)
    n'est pas encore supporté par les versions installées.
    Générateur qui yield le journal. Il faut RELANCER l'appli après."""
    packages = ["transformers", "accelerate", "bitsandbytes", "peft", "trl", "safetensors"]
    yield "⬆️ Mise à jour des paquets IA : " + ", ".join(packages) + "...\n"
    try:
        import transformers as _tf
        yield f"transformers actuel : {_tf.__version__}\n"
    except Exception:
        pass
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-U"] + packages,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    yield result.stdout[-2000:] + result.stderr[-2000:] + "\n"
    if result.returncode == 0:
        try:
            from importlib import metadata as _md
            yield f"✅ Terminé (transformers désormais : {_md.version('transformers')}).\n"
        except Exception:
            yield "✅ Terminé.\n"
        yield "🔄 FERME et RELANCE l'appli pour que les nouvelles versions soient prises en compte."
    else:
        yield "❌ La mise à jour a échoué (vérifie ta connexion internet)."



def merge_library_ai(ai_name, progress=None):
    """Fusionne le modèle de base + l'adapter LoRA d'une IA de la bibliothèque
    en un seul modèle HuggingFace complet, prêt pour la conversion GGUF.
    Remplace le besoin d'un script externe type merge.py."""
    meta = load_ai_metadata(ai_name)
    base_model_id = meta.get("base_model") or DEFAULT_BASE_MODEL_ID
    is_vision = bool(meta.get("is_vision", False))
    adapter_path = os.path.join(LIBRARY_DIR, ai_name)
    merged_path = os.path.join(MERGED_DIR, ai_name)

    if not os.path.isdir(adapter_path):
        return None, f"❌ IA « {ai_name} » introuvable dans la bibliothèque."

    kind = "vision (VLM)" if is_vision else "texte"
    log = f"Fusion de l'IA « {ai_name} » ({kind}, base : {base_model_id}) en cours...\n"
    unload_current_model()  # libère la VRAM avant la fusion

    # La fusion se fait sur CPU plutôt que device_map="auto" : le modèle en
    # fp16 pleine précision est bien plus lourd que la version 4-bit utilisée
    # pour le chat, et device_map="auto" peut échouer en essayant d'offload
    # certaines couches sans dossier d'offload prévu ("We need an
    # `offload_dir`..."). Le CPU est plus lent mais fiable, et cette étape
    # n'a lieu qu'une fois par export, pas à chaque discussion.
    if progress:
        progress(0.1, desc="Chargement du modèle de base sur CPU pour la fusion (peut prendre quelques minutes)...")
    log += "Chargement sur CPU (plus lent mais évite les problèmes de VRAM insuffisante pour la fusion)...\n"

    if is_vision:
        processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
        try:
            from transformers import AutoModelForImageTextToText as _AutoVLMClass
        except ImportError:
            from transformers import AutoModelForVision2Seq as _AutoVLMClass
        base_model = _AutoVLMClass.from_pretrained(
            base_model_id, torch_dtype=torch.float32, device_map="cpu", trust_remote_code=True,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id, torch_dtype=torch.float32, device_map="cpu", trust_remote_code=True,
        )

    if progress:
        progress(0.4, desc="Application de l'adapter LoRA...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()
    model = model.half()  # repasse en fp16 avant sauvegarde pour limiter la taille sur disque

    if progress:
        progress(0.7, desc="Sauvegarde du modèle fusionné...")
    os.makedirs(merged_path, exist_ok=True)
    model.save_pretrained(merged_path, safe_serialization=True)
    if is_vision:
        # Le processor sauvegarde aussi le préprocesseur d'images (nécessaire
        # à la conversion GGUF pour retrouver la config de la tour vision).
        processor.save_pretrained(merged_path)
    else:
        tokenizer.save_pretrained(merged_path)

    del model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log += f"✅ Modèle fusionné sauvegardé dans « {merged_path} ».\n"
    return merged_path, log


def export_gguf(source_mode, ai_name, manual_merged_path, formats, display_name="", display_description="", progress=None, mmproj_quant="F16"):
    if progress is None:
        def progress(*_a, **_k):
            return None
    STOP_FLAGS["export"] = False
    if not formats:
        return "⚠️ Choisis au moins un format d'export."

    log = ""
    is_vision = False
    if source_mode == "📚 IA de ma bibliothèque":
        if not ai_name:
            return "⚠️ Choisis une IA dans la liste."
        is_vision, vision_src = detect_ai_is_vision(ai_name)
        log += f"🔍 Type détecté : {'👁 VISION' if is_vision else '📝 TEXTE'} (via {vision_src}).\n"
        progress(0.02, desc="Fusion de l'adapter avec le modèle de base...")
        merged_model_path, merge_log = merge_library_ai(ai_name, progress)
        log += merge_log
        if merged_model_path is None:
            return log
        export_tag = slugify_ai_name(ai_name)
    else:
        merged_model_path = manual_merged_path
        if not os.path.isdir(merged_model_path):
            return f"❌ Dossier introuvable : {merged_model_path}."
        export_tag = slugify_ai_name(os.path.basename(os.path.normpath(merged_model_path)))
        # Détection best-effort pour un dossier fusionné donné à la main.
        try:
            with open(os.path.join(merged_model_path, "config.json"), encoding="utf-8") as f:
                is_vision = is_vision_model_type(json.load(f).get("model_type", ""))
        except (OSError, json.JSONDecodeError):
            pass

    if is_vision:
        log += ("⚠️ IA vision (VLM) détectée : en plus du GGUF « langage », un fichier "
                 "« mmproj » (projecteur vision) séparé va être généré — les deux sont "
                 "nécessaires ensemble pour avoir l'image en local.\n"
                 "⚠️ IMPORTANT : le support de Qwen3-VL dans l'écosystème llama.cpp est très "
                 "récent (fin 2025) et encore instable. Le paquet standard "
                 "`llama-cpp-python` (celui installé automatiquement par cette appli) ne le "
                 "supporte souvent PAS encore — le chat GGUF intégré à cette appli risque donc "
                 "de ne pas fonctionner avec l'image. Si ça échoue, teste plutôt directement "
                 "avec les binaires de llama.cpp compilés dans ./llama.cpp/build/bin/ "
                 "(llama-mtmd-cli ou llama-server avec l'option --mmproj), qui suivent le "
                 "développement de llama.cpp de plus près que le paquet Python.\n")

    progress(0.75, desc="Vérification de llama.cpp...")
    log += ensure_llama_cpp()

    convert_script = os.path.join(LLAMA_CPP_DIR, "convert_hf_to_gguf.py")
    if not os.path.isfile(convert_script):
        return log + "\n❌ Script de conversion introuvable dans llama.cpp."

    produced_files = []
    k_quants_wanted = [f for f in formats if f in ("Q8_0", "Q5_K_M", "Q4_K_M")]
    raw_wanted = [f for f in formats if f in ("BF16", "F16")]

    if is_vision:
        # Quantization du projecteur vision (pour les petites configs) :
        # F16 par défaut (meilleure qualité), Q8_0 pour alléger (~moitié du poids),
        # TQ2_0 expérimental (ultra-léger ~1/6e du poids, qualité vision réduite).
        # Les K-quants (Q4_...) sont impossibles : le script de conversion ne les
        # propose pas pour mmproj ET llama-quantize refuse d'ouvrir ces fichiers.
        # Si la version de llama.cpp ne supporte pas le format demandé, repli auto en F16.
        mmproj_outtype = (mmproj_quant or "F16").strip().lower()
        if mmproj_outtype not in ("f16", "q8_0", "tq2_0"):
            mmproj_outtype = "f16"
        progress(0.55, desc=f"Génération du projecteur vision (mmproj, {mmproj_outtype})...")
        mmproj_path = os.path.join(GGUF_OUTPUT_DIR, f"mmproj-{export_tag}-{mmproj_outtype}.gguf")
        result = subprocess.run(
            [sys.executable, convert_script, merged_model_path, "--outfile", mmproj_path,
             "--outtype", mmproj_outtype, "--mmproj"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        log += f"\n--- Génération du mmproj (vision, {mmproj_outtype}) ---\n" + result.stdout[-1500:] + result.stderr[-1500:]
        if (result.returncode != 0 or not os.path.isfile(mmproj_path)) and mmproj_outtype != "f16":
            log += (f"\n⚠️ mmproj en {mmproj_outtype} non supporté par cette version de llama.cpp — "
                    f"repli automatique en F16...\n")
            mmproj_outtype = "f16"
            mmproj_path = os.path.join(GGUF_OUTPUT_DIR, f"mmproj-{export_tag}-f16.gguf")
            result = subprocess.run(
                [sys.executable, convert_script, merged_model_path, "--outfile", mmproj_path,
                 "--outtype", "f16", "--mmproj"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            log += result.stdout[-1500:] + result.stderr[-1500:]
        if result.returncode == 0 and os.path.isfile(mmproj_path):
            produced_files.append(mmproj_path)
        else:
            log += ("\n❌ Échec de la génération du mmproj. La partie « langage » va quand même "
                     "être générée ci-dessous, mais sans elle tu n'auras pas la vision en GGUF.")

    # IMPORTANT : tous les fichiers de sortie incluent le nom de l'IA (export_tag).
    # Sans ça, exporter "mon-ia-v2" après avoir déjà exporté "mon-ia-v1" (ou le
    # modèle de base) réutiliserait par erreur l'ancien fichier F16 intermédiaire
    # resté sur le disque — silencieusement, sans regénérer depuis les nouveaux
    # poids. C'est exactement ce qui donnait l'impression de repartir "à zéro".

    # 1. Formats "bruts" (pas de quantization K, juste conversion de dtype)
    for raw_fmt in raw_wanted:
        if STOP_FLAGS["export"]:
            return log + "\n🛑 Export arrêté manuellement."
        outtype = raw_fmt.lower()  # "bf16" ou "f16"
        out_path = os.path.join(GGUF_OUTPUT_DIR, f"model-{export_tag}-{outtype}.gguf")
        progress(0.2, desc=f"Conversion en {raw_fmt}...")
        result = subprocess.run(
            [sys.executable, convert_script, merged_model_path, "--outfile", out_path, "--outtype", outtype],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        log += f"\n--- Conversion {raw_fmt} ---\n" + result.stdout[-1500:] + result.stderr[-1500:]
        if result.returncode == 0 and os.path.isfile(out_path):
            produced_files.append(out_path)
        else:
            log += f"\n❌ Échec de la conversion {raw_fmt}."

    # 2. Quantizations K (nécessitent un fichier f16 de base + le binaire llama-quantize compilé)
    if k_quants_wanted and not STOP_FLAGS["export"]:
        base_f16 = os.path.join(GGUF_OUTPUT_DIR, f"model-{export_tag}-f16-tmp.gguf")
        # On régénère systématiquement ce fichier intermédiaire à chaque export
        # (même s'il existe déjà) : il est propre à cette IA (export_tag), donc
        # pas de risque de collision, mais on préfère la fiabilité au cache.
        progress(0.4, desc="Conversion intermédiaire en F16 (nécessaire pour quantizer)...")
        result = subprocess.run(
            [sys.executable, convert_script, merged_model_path, "--outfile", base_f16, "--outtype", "f16"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        log += "\n--- Conversion intermédiaire F16 ---\n" + result.stdout[-1500:] + result.stderr[-1500:]
        if result.returncode != 0 or not os.path.isfile(base_f16):
            return log + "\n❌ Impossible de créer le fichier F16 intermédiaire nécessaire aux quantizations."

        quantize_bin = find_quantize_binary()
        if quantize_bin is None:
            progress(0.5, desc="Compilation de llama-quantize (première fois seulement)...")
            log += "\n" + build_llama_quantize()
            quantize_bin = find_quantize_binary()

        if quantize_bin is None:
            log += ("\n⚠️ Binaire 'llama-quantize' toujours introuvable après tentative de "
                     "compilation automatique. Vérifie que CMake + un compilateur C++ sont "
                     "installés (Visual Studio Build Tools sur Windows), puis relance l'export. "
                     "Le(s) fichier(s) bruts ci-dessus restent disponibles.")
        else:
            for quant in k_quants_wanted:
                if STOP_FLAGS["export"]:
                    log += "\n🛑 Export arrêté manuellement."
                    break
                out_path = os.path.join(GGUF_OUTPUT_DIR, f"model-{export_tag}-{quant}.gguf")
                progress(0.7, desc=f"Quantization en {quant}...")
                result = subprocess.run([quantize_bin, base_f16, out_path, quant],
                                          capture_output=True, text=True, encoding="utf-8", errors="replace")
                log += f"\n--- Quantization {quant} ---\n" + result.stdout[-1000:] + result.stderr[-1000:]
                if result.returncode == 0 and os.path.isfile(out_path):
                    produced_files.append(out_path)
                else:
                    log += f"\n❌ Échec de la quantization {quant}."

        # Fichier intermédiaire temporaire : on le garde seulement si "F16" a
        # été explicitement demandé dans les formats (auquel cas c'est déjà
        # produit sous son propre nom ci-dessus) ; sinon on le supprime pour
        # ne pas laisser traîner un doublon de plusieurs Go sur le disque.
        if "F16" not in raw_wanted and os.path.isfile(base_f16):
            try:
                os.remove(base_f16)
            except OSError:
                pass

    if display_name.strip() and produced_files:
        progress(0.95, desc=f"Renommage en « {display_name.strip()} » (nom affiché uniquement)...")
        log += f"\n\nRenommage du champ d'affichage (general.name) en « {display_name.strip()} »...\n"
        for p in produced_files:
            ok, err = rename_gguf_display_name(p, display_name, display_description)
            if ok:
                log += f"  ✅ {os.path.basename(p)}\n"
            else:
                log += f"  ⚠️ {os.path.basename(p)} : échec du renommage" + (f" ({err})" if err else " (script gguf_new_metadata.py introuvable ?)") + "\n"

    if produced_files:
        log += "\n\n✅ Fichiers générés :\n" + "\n".join(f"  • {p}" for p in produced_files)
    else:
        log += "\n\n❌ Aucun fichier n'a pu être généré."
    return log


