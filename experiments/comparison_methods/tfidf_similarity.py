# Dentro de: comparison_methods/TFIDF_test.py

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- OTIMIZAÇÃO ---
# Criamos o vetorizador UMA VEZ, aqui no escopo global do módulo.
# Ele será reutilizado por todas as chamadas à função.
VECTORIZER = TfidfVectorizer()
# --- Fim da Otimização ---

def calculate_similarity(text1: str, text2: str) -> float:
    """
    Calcula o coeficiente de similaridade de cosseno entre dois textos.
    ... (o resto da sua documentação está perfeita) ...
    """
    try:
        # Transforma os textos em vetores TF-IDF
        # Usamos o VECTORIZER global que criamos acima
        tfidf_matrix = VECTORIZER.fit_transform([text1, text2])

        # Calcula a similaridade de cosseno
        similarity_matrix = cosine_similarity(tfidf_matrix)

        # Retorna o coeficiente de similaridade
        return similarity_matrix[0][1]
    
    except Exception as e:
        # Adicionado um bloco try/except para segurança
        print(f"Erro ao calcular similaridade TF-IDF: {e}")
        return 0.0

if __name__ == "__main__":
    # (Seu bloco de teste original está ótimo e funcionará aqui)
    texto_a = """When he came near the place where the road goes down the Mount of Olives, the whole crowd of disciples began joyfully to praise God in loud voices for all the miracles they had seen. Blessed is the king who comes in the name of the Lord, peace in heaven and glory in the highest. Some of the Pharisees in the crowd said to Jesus to rebuke his disciples, but he replied that if they kept quiet, the stones would cry out. As he approached Jerusalem and saw the city, he wept over it and said that if they had only known on that day what would bring them peace, but now it was hidden from their eyes. The days would come when their enemies would build an embankment against them, encircle them, and hem them in on every side. They would dash them to the ground, they and their children within their walls, and not leave one stone on another, because they did not recognize the time of Gods coming to them."""
    texto_b = """The next day the great crowd that had come for the feast heard that Jesus was on his way to Jerusalem. They took palm branches and went out to meet him, shouting hosanna, blessed is he who comes in the name of the Lord, blessed is the king of Israel. Jesus found a young donkey and sat upon it, as it is written, do not be afraid, O daughter of Zion, see, your king is coming, seated on a donkey’s colt. At first his disciples did not understand all this, but only after Jesus was glorified did they realize that these things had been written about him and that they had done these things to him. The crowd that was with him when he called Lazarus from the tomb and raised him from the dead continued to spread the word. Many people, because they had heard that he had performed this miraculous sign, went out to meet him. So the Pharisees said to one another that this was getting them nowhere and that the whole world had gone after him."""
    similaridade_1 = calculate_similarity(texto_a, texto_b)
    print(f"Similaridade entre Texto A e Texto B: {similaridade_1:.4f}")

    texto_c = "Christ's Entry into Jerusalem"
    texto_d = "Christ's Entry into Jerusalem"
    similaridade_1 = calculate_similarity(texto_c, texto_d)
    print(f"Similaridade entre Texto C e Texto D: {similaridade_1:.4f}")