# -*- coding: utf-8 -*-
import os
from rapidfuzz.fuzz import ratio
from rapidfuzz.distance import Levenshtein

# --- 1. Similaridade de Levenshtein (Baseado em String) ---

def levenshtein_similarity(text1: str, text2: str) -> float:
    """
    Calcula a similaridade de Levenshtein normalizada entre dois textos.

    A similaridade é baseada na razão de correspondência (ratio) da rapidfuzz,
    que é 1.0 - (Distância de Levenshtein / Comprimento Máximo).

    Args:
        text1: O primeiro texto.
        text2: O segundo texto.

    Returns:
        Um float entre 0.0 e 100.0, onde 100.0 indica similaridade máxima.
    """
    # Usamos a função 'ratio' que retorna a similaridade em porcentagem (0 a 100)
    # A distância de Levenshtein é uma métrica de diferença, o ratio a transforma em similaridade.
    return ratio(text1, text2) / 100.0 # Normalizando para 0.0 a 1.0

# --- 2. Similaridade de Jaccard (Baseado em Conjuntos de Palavras) ---

def jaccard_similarity(text1: str, text2: str) -> float:
    """
    Calcula a similaridade de Jaccard entre dois textos.

    A similaridade de Jaccard é a razão entre o tamanho da intersecção e o tamanho da união
    dos conjuntos de palavras (tokens) dos dois textos.

    Args:
        text1: O primeiro texto.
        text2: O segundo texto.

    Returns:
        Um float entre 0.0 e 1.0, onde 1.0 indica similaridade máxima.
    """
    # Tokeniza e converte para conjunto para remover duplicatas
    set1 = set(text1.lower().split())
    set2 = set(text2.lower().split())

    # Calcula a intersecção e a união
    intersection = set1.intersection(set2)
    union = set1.union(set2)

    # Evita divisão por zero
    if not union:
        return 0.0

    # Similaridade de Jaccard
    return len(intersection) / len(union)

# --- Exemplos de Uso ---

if __name__ == "__main__":
    # Textos para teste
    texto_a =  """When he came near the place where the road goes down the Mount of Olives, the whole crowd of disciples began joyfully to praise God in loud voices for all the miracles they had seen. Blessed is the king who comes in the name of the Lord, peace in heaven and glory in the highest. Some of the Pharisees in the crowd said to Jesus to rebuke his disciples, but he replied that if they kept quiet, the stones would cry out. As he approached Jerusalem and saw the city, he wept over it and said that if they had only known on that day what would bring them peace, but now it was hidden from their eyes. The days would come when their enemies would build an embankment against them, encircle them, and hem them in on every side. They would dash them to the ground, they and their children within their walls, and not leave one stone on another, because they did not recognize the time of Gods coming to them."""
    texto_b = """The next day the great crowd that had come for the feast heard that Jesus was on his way to Jerusalem. They took palm branches and went out to meet him, shouting hosanna, blessed is he who comes in the name of the Lord, blessed is the king of Israel. Jesus found a young donkey and sat upon it, as it is written, do not be afraid, O daughter of Zion, see, your king is coming, seated on a donkey’s colt. At first his disciples did not understand all this, but only after Jesus was glorified did they realize that these things had been written about him and that they had done these things to him. The crowd that was with him when he called Lazarus from the tomb and raised him from the dead continued to spread the word. Many people, because they had heard that he had performed this miraculous sign, went out to meet him. So the Pharisees said to one another that this was getting them nowhere and that the whole world had gone after him."""
    texto_c = """When the Sabbath was over, Mary Magdalene, Mary the mother of James, and Salome bought spices so that they might go to anoint Jesus' body. Very early on the first day of the week, just after sunrise, they were on their way to the tomb and they asked each other, “Who will roll the stone away from the entrance of the tomb?” But when they looked up, they saw that the stone, which was very large, had been rolled away. As they entered the tomb, they saw a young man dressed in a white robe sitting on the right side, and they were alarmed. “Don't be alarmed,” he said. “You are looking for Jesus the Nazarene, who was crucified. He has risen! He is not here. See the place where they laid him. But go, tell his disciples and Peter, ‘He is going ahead of you into Galilee. There you will see him, just as he told you.’” Trembling and bewildered, the women went"""
    
    print("--- Similaridade de Levenshtein (Baseado em String) ---")
    # Levenshtein é sensível a pequenas diferenças de caracteres
    sim_lev_1 = levenshtein_similarity(texto_a, texto_b)
    print(f"Levenshtein (A vs B): {sim_lev_1:.4f} (A: 'When he came near...' | B: 'The next day the great crowd...')")

    sim_lev_2 = levenshtein_similarity(texto_a, texto_c)
    print(f"Levenshtein (A vs C): {sim_lev_2:.4f} (A: 'When he came near...' | C: 'When the Sabbath was over...')")

    sim_lev_3 = levenshtein_similarity(texto_b, texto_c)
    print(f"Levenshtein (B vs C): {sim_lev_3:.4f} (B: 'The next day the great crowd...' | C: 'When the Sabbath was over...')")

    print("\n--- Similaridade de Jaccard (Baseado em Conjuntos de Palavras) ---")
    # Jaccard é sensível à sobreposição de palavras
    sim_jac_1 = jaccard_similarity(texto_a, texto_b)
    print(f"Jaccard (A vs B): {sim_jac_1:.4f} (A: 'When he came near...' | B: 'The next day the great crowd...')")

    sim_jac_2 = jaccard_similarity(texto_a, texto_c)
    print(f"Jaccard (A vs C): {sim_jac_2:.4f} (A: 'When he came near...' | C: 'When the Sabbath was over...')")
    sim_jac_3 = jaccard_similarity(texto_b, texto_c)
    print(f"Jaccard (B vs C): {sim_jac_3:.4f} (B: 'The next day the great crowd...' | C: 'When the Sabbath was over...')")