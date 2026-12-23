# Comparaison des configurations et résultats

Recherche évaluée à top-5, questions hors corpus exclues (19 questions dev, 14 test).

## Recherche (retrieval)

| Configuration | Split | hit@5 | recall@5 | MRR |
|---|---|---|---|---|
| Voyage Code 4 | dev | 0.947 | 0.868 | 0.745 |
| Gemini Embedding | dev | 1.000 | 0.904 | 0.688 |
| Hybride RRF | dev | 0.947 | 0.886 | 0.765 |
| Voyage Code 4 | test | 1.000 | 0.917 | 0.824 |
| Gemini Embedding | test | 0.714 | 0.637 | 0.548 |
| Hybride RRF | test | 0.929 | 0.815 | 0.839 |

Avec le reranker bge (dev) : hit@5 0.842, recall@5 0.72 à 0.75, MRR 0.55 à 0.56.

## Voyage et Gemini par type de question (recall@5 / MRR)

| Type | Voyage dev | Gemini dev | Voyage test | Gemini test |
|---|---|---|---|---|
| Architecture | 0.750 / 0.550 | 1.000 / 0.396 | 1.000 / 0.833 | 0.333 / 0.333 |
| Code | 1.000 / 0.770 | 1.000 / 0.845 | 1.000 / 0.886 | 0.857 / 0.619 |
| Multi-fichiers | 0.700 / 0.850 | 0.633 / 0.607 | 0.708 / 0.708 | 0.479 / 0.583 |

## Génération (RAGAS, Mistral 7B)

| Métrique | Dev | Test |
|---|---|---|
| Faithfulness | 0.832 | 0.760 |
| Answer relevancy | 0.833 | 0.749 |
| Context precision | 0.647 | 0.717 |
| Context recall | 0.860 | 0.881 |

## Conclusion

Configuration retenue : **Voyage Code 4, sans reranker, top-5**. Gemini est meilleur en hit@5 et recall@5 sur dev mais nettement moins stable sur test.

Limite : avec 14 à 19 questions par split, un écart de quelques points n'est pas significatif.

## Sources

- Voyage et Gemini : fichiers `rag_pipeline/evaluation/runs/summary_{voyage,gemini}_{dev,test}.md`.
- Hybride, reranker et RAGAS : tableaux du `README.md`.
