import os
import numpy as np
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# --- Configurações ---
MODEL_NAME = "google/embeddinggemma-300m"

def calcular_similaridade_cosseno(vec1, vec2):
    """
    Calcula a similaridade de cosseno entre dois vetores.
    Retorna um valor entre -1 e 1 (normalizado para 0-1 no final).
    """
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    
    # Normalizar os vetores
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    
    v1_normalized = v1 / norm_v1
    v2_normalized = v2 / norm_v2
    
    # Produto escalar de vetores normalizados = cosseno
    similarity = np.dot(v1_normalized, v2_normalized)
    
    return float(similarity)


def inicializar_cliente():
    """
    Inicializa o cliente da API Hugging Face.
    Carrega o token do arquivo .env
    """
    # Carregar .env
    load_dotenv()
    
    # Verificar token
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HF_API_KEY")
    
    if not hf_token:
        raise ValueError(
            "❌ Token não encontrado!\n"
            "Adicione no seu .env:\n"
            "HF_TOKEN=seu_token_aqui\n"
            "ou\n"
            "HF_API_KEY=seu_token_aqui"
        )
    
    print(f"✅ Token encontrado: {hf_token[:8]}...{hf_token[-4:]}")
    
    # Criar cliente (o token é lido automaticamente do ambiente)
    try:
        client = InferenceClient(token=hf_token)
        print("✅ Cliente InferenceClient inicializado")
        return client
    except Exception as e:
        raise RuntimeError(f"❌ Erro ao criar cliente: {e}")


def calcular_similaridade_api(texto1, texto2, client):
    """
    Calcula a similaridade entre dois textos usando a API.
    
    Args:
        texto1: Primeiro texto
        texto2: Segundo texto
        client: InferenceClient já inicializado
        
    Returns:
        float: Score de similaridade (0.0 a 1.0)
    """
    if not client:
        raise ValueError("Cliente não foi inicializado!")
    
    try:
        print("🔄 Gerando embeddings via API...")
        
        # Gerar embeddings para ambos os textos em uma única chamada (mais eficiente)
        embeddings = client.feature_extraction(
            text=[texto1, texto2],
            model=MODEL_NAME
        )
        
        print(f"✅ Embeddings recebidos: {len(embeddings)} vetores de dimensão {len(embeddings[0])}")
        
        # Calcular similaridade
        embedding1 = embeddings[0]
        embedding2 = embeddings[1]
        
        score = calcular_similaridade_cosseno(embedding1, embedding2)
        
        return score
        
    except Exception as e:
        print(f"❌ Erro na chamada da API: {e}")
        print(f"Tipo do erro: {type(e).__name__}")
        return None


def interpretar_score(score):
    """Interpreta o score de similaridade"""
    if score > 0.9:
        return "🟢 MUITO SIMILAR"
    elif score > 0.8:
        return "🟢 ALTA SIMILARIDADE"
    elif score > 0.7:
        return "🟡 SIMILARIDADE MODERADA-ALTA"
    elif score > 0.6:
        return "🟡 SIMILARIDADE MODERADA"
    elif score > 0.5:
        return "🟠 BAIXA SIMILARIDADE"
    else:
        return "🔴 MUITO DIFERENTE"


# =============================================================================
# BLOCO DE TESTE
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print(f"TESTE DO COMPARADOR VIA API - {MODEL_NAME}")
    print("=" * 80)
    
    try:
        # Inicializar cliente
        print("\n📡 Inicializando cliente da API...")
        client = inicializar_cliente()
        
        # Teste 1: Frases similares
        print("\n" + "-" * 80)
        print("📝 TESTE 1: Frases similares")
        print("-" * 80)
        
        t1 = """When he came near the place where the road goes down the Mount of Olives, the whole crowd of disciples began joyfully to praise God in loud voices for all the miracles they had seen. Blessed is the king who comes in the name of the Lord, peace in heaven and glory in the highest. Some of the Pharisees in the crowd said to Jesus to rebuke his disciples, but he replied that if they kept quiet, the stones would cry out. As he approached Jerusalem and saw the city, he wept over it and said that if they had only known on that day what would bring them peace, but now it was hidden from their eyes. The days would come when their enemies would build an embankment against them, encircle them, and hem them in on every side. They would dash them to the ground, they and their children within their walls, and not leave one stone on another, because they did not recognize the time of Gods coming to them."""
        t2 = """The next day the great crowd that had come for the feast heard that Jesus was on his way to Jerusalem. They took palm branches and went out to meet him, shouting hosanna, blessed is he who comes in the name of the Lord, blessed is the king of Israel. Jesus found a young donkey and sat upon it, as it is written, do not be afraid, O daughter of Zion, see, your king is coming, seated on a donkey's colt. At first his disciples did not understand all this, but only after Jesus was glorified did they realize that these things had been written about him and that they had done these things to him. The crowd that was with him when he called Lazarus from the tomb and raised him from the dead continued to spread the word. Many people, because they had heard that he had performed this miraculous sign, went out to meet him. So the Pharisees said to one another that this was getting them nowhere and that the whole world had gone after him."""
        
        score = calcular_similaridade_api(t1, t2, client)
        
        if score is not None:
            print(f"\nTexto 1: {t1}")
            print(f"Texto 2: {t2}")
            print(f"\n📊 Similaridade: {score:.4f} ({score*100:.2f}%)")
            print(f"Interpretação: {interpretar_score(score)}")
        
        # Teste 2: Frases diferentes
        print("\n" + "-" * 80)
        print("📝 TESTE 2: Frases diferentes")
        print("-" * 80)
        
        t3 = """When he came near the place where the road goes down the Mount of Olives, the whole crowd of disciples began joyfully to praise God in loud voices for all the miracles they had seen: “Blessed is the king who comes in the name of the Lord! Peace in heaven and glory in the highest!” Some of the Pharisees in the crowd said to Jesus, “Teacher, rebuke your disciples!” “I tell you,” he replied, “if they keep quiet, the stones will cry out.” As he approached Jerusalem and saw the city, he wept over it and said, “If you, even you, had only known on this day what would bring you peace — but now it is hidden from your eyes. The days will come upon you when your enemies will build an embankment against you and encircle you and hem you in on every side. They will dash you to the ground, you and the children within your walls. They will not leave one stone on another, because you did not recognize the time of God's coming to you."""
        
        score = calcular_similaridade_api(t1, t3, client)
        
        if score is not None:
            print(f"\nTexto 1: {t1}")
            print(f"Texto 3: {t3}")
            print(f"\n📊 Similaridade: {score:.4f} ({score*100:.2f}%)")
            print(f"Interpretação: {interpretar_score(score)}")
        
        # Teste 3: Textos longos (seus textos bíblicos)
        print("\n" + "-" * 80)
        print("📝 TESTE 3: Textos longos")
        print("-" * 80)
        
        texto_a = """When he came near the place where the road goes down the Mount of Olives, the whole crowd of disciples began joyfully to praise God in loud voices for all the miracles they had seen. Blessed is the king who comes in the name of the Lord, peace in heaven and glory in the highest."""
        
        texto_b = """The next day the great crowd that had come for the feast heard that Jesus was on his way to Jerusalem. They took palm branches and went out to meet him, shouting hosanna, blessed is he who comes in the name of the Lord, blessed is the king of Israel."""
        
        score = calcular_similaridade_api(texto_a, texto_b, client)
        
        if score is not None:
            print(f"\nTexto A: {len(texto_a)} caracteres")
            print(f"Texto B: {len(texto_b)} caracteres")
            print(f"\n📊 Similaridade: {score:.4f} ({score*100:.2f}%)")
            print(f"Interpretação: {interpretar_score(score)}")
        
        print("\n" + "=" * 80)
        print("✅ TODOS OS TESTES CONCLUÍDOS")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ ERRO CRÍTICO: {e}")
        print(f"Tipo: {type(e).__name__}")
        import traceback
        print("\nTraceback completo:")
        traceback.print_exc()
    
    print("\n--- Fim dos testes ---")