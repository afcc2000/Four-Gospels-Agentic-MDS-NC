import os
import numpy as np
from dotenv import load_dotenv

# Variáveis globais para cache
TOKENIZER = None
MODEL = None
_TORCH_AVAILABLE = None
_OPENAI_EMBEDDINGS = None

def _ensure_model_loaded():
    global TOKENIZER, MODEL, _TORCH_AVAILABLE, _OPENAI_EMBEDDINGS
    
    # Se já tentamos carregar e falhou (torch unavailable), tentamos OpenAI
    if _TORCH_AVAILABLE is False:
        return _ensure_openai_loaded()

    if TOKENIZER is not None and MODEL is not None:
        return True

    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
        from huggingface_hub import login
        
        _TORCH_AVAILABLE = True
        
        # Carregamento do .env e Login
        print("Carregando .env para login no Hugging Face...")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dotenv_path = os.path.join(script_dir, '..', '.env')
        load_dotenv(dotenv_path=dotenv_path) 
        
        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            login(token=hf_token)
            print("Login no Hugging Face bem-sucedido.")
        else:
            print("Aviso: Token HF_TOKEN não encontrado. O download do modelo pode falhar se for 'gated'.")

        print("Carregando modelo 'google/embeddinggemma-300m'...")
        MODEL_NAME = "google/embeddinggemma-300m"
        TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
        MODEL = AutoModel.from_pretrained(MODEL_NAME)
        print("Modelo e tokenizer carregados com sucesso.")
        return True
        
    except ImportError as e:
        print(f"AVISO: Bibliotecas locais não encontradas ({e}). Tentando fallback para OpenAI...")
        _TORCH_AVAILABLE = False
        return _ensure_openai_loaded()
    except Exception as e:
        print(f"AVISO: Falha ao carregar modelo local ({e}). Tentando fallback para OpenAI...")
        _TORCH_AVAILABLE = False
        return _ensure_openai_loaded()

def _ensure_openai_loaded():
    global _OPENAI_EMBEDDINGS
    if _OPENAI_EMBEDDINGS:
        return True
        
    try:
        from langchain_openai import OpenAIEmbeddings
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dotenv_path = os.path.join(script_dir, '..', '.env')
        load_dotenv(dotenv_path=dotenv_path)
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("ERRO: OPENAI_API_KEY não encontrada para fallback.")
            return False
            
        _OPENAI_EMBEDDINGS = OpenAIEmbeddings(api_key=api_key, model="text-embedding-3-small")
        print("Fallback: OpenAI Embeddings carregado com sucesso.")
        return True
    except Exception as e:
        print(f"ERRO CRÍTICO: Falha ao carregar OpenAI Embeddings: {e}")
        return False

def _get_embedding(text, max_length=2048):
    """(Interno) Gera o embedding de um único texto."""
    if not _ensure_model_loaded():
        print("ERRO: Nenhum modelo de embedding disponível.")
        return None
        
    # Caminho 1: Local Gemma (se disponível)
    if _TORCH_AVAILABLE:
        import torch
        inputs = TOKENIZER(
            text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=max_length
        )
        with torch.no_grad():
            outputs = MODEL(**inputs)
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze()
        embedding_cpu = embedding.cpu().numpy()
        norm = np.linalg.norm(embedding_cpu)
        if norm == 0:
            return embedding_cpu
        return embedding_cpu / norm

    # Caminho 2: OpenAI Fallback
    elif _OPENAI_EMBEDDINGS:
        try:
            embedding = _OPENAI_EMBEDDINGS.embed_query(text)
            return np.array(embedding)
        except Exception as e:
            print(f"Erro no OpenAI Embedding: {e}")
            return None
            
    return None

def _cosine_similarity_numpy(vec1, vec2):
    """(Interno) Calcula o produto escalar (similaridade) de vetores já normalizados."""
    # Para OpenAI, os vetores já vêm normalizados? Geralmente sim, mas produto escalar é seguro.
    # Se não estiverem normalizados, cosine similarity é dot(a,b)/(norm(a)*norm(b))
    # Vamos assumir normalização ou fazer manualmente se necessário.
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return np.dot(vec1, vec2) / (norm1 * norm2)

def calcular_similaridade_gemma_local(texto_1, texto_2):
    """
    Calcula a similaridade de cosseno entre dois textos.
    Tenta usar Gemma Local, se falhar, usa OpenAI.
    """
    try:
        embedding_a = _get_embedding(texto_1)
        embedding_b = _get_embedding(texto_2)
        
        if embedding_a is None or embedding_b is None:
            return None
            
        score = _cosine_similarity_numpy(embedding_a, embedding_b)
        return float(score) 
        
    except Exception as e:
        print(f"Erro ao calcular similaridade: {e}")
        return None

if __name__ == "__main__":
    print("\n" + "="*80)
    print("--- Testando o módulo de embeddings (Híbrido) ---")
    print("="*80)
    
    texto_a = """When he came near the place where the road goes down the Mount of Olives..."""
    texto_b = """The next day the great crowd that had come for the feast..."""
    
    print("Calculando similaridade para textos de teste...")
    
    similarity_score = calcular_similaridade_gemma_local(texto_a, texto_b)
    
    if similarity_score is not None:
        print("\n" + "="*80)
        print("RESULTADOS DO TESTE")
        print("="*80)
        print(f"\n📊 Score de Similaridade: {similarity_score:.4f}")
    else:
        print("\nFalha ao calcular a similaridade no teste.")
        
    print("\n" + "="*80)
    print("--- Fim do teste do módulo ---")
    print("="*80)