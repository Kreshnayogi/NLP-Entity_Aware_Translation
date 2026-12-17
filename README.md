# Entity-Aware Machine Translation (English → German)

A modular NLP pipeline built for the **SemEval 2025 Task 2 (Entity-Aware Machine Translation)** that separates sentence-structure translation from named-entity localization. While the official SemEval task spans multiple target languages, our team focused specifically on the **English → German** track. Instead of fine-tuning an end-to-end model, the system masks entities with **Flair NER**, translates sentence skeletons zero-shot with **Meta NLLB-200-distilled-600M**, and localizes entities using **Google Gemini Pro** via category-conditioned, one-shot JSON batching.

This repository hosts my core contribution—the **LLM Entity Translation Module** ([`Entity_Translator/`](Entity_Translator/))—alongside the team's earlier **Seq2Seq LSTM baseline** ([`model.py`](model.py), [`train.py`](train.py), [`data.py`](data.py), [`val.py`](val.py), [`metrics.py`](metrics.py)).

## My Contribution

- **Category-Conditioned Entity Localization ([`entity_translator.py`](Entity_Translator/entity_translator.py)):** Built the English-to-German entity translation pipeline using `google-generativeai` (`gemini-2.5-pro`, `temperature=0.3`, `response_mime_type="application/json"`), prompting the model as a German localization linguist that uses Wikidata category context to retrieve official German media titles, exonyms, or retain original English names—even recovering from noisy upstream NER labels (e.g., translating `North Korea` → `Nordkorea` despite a `TV series` tag).
- **Deduplication & One-Shot Batching:** Deduplicated `(entity_src, entity_category)` pairs with Pandas, compressing the validation mapping from **851 entity mentions to 371 unique pairs** (**56.4% reduction**), and serialized batches of up to 500 items into a single JSON request to work within Pro-tier API rate limits (2 RPM).
- **Fault Tolerance:** Added a 3-attempt retry loop with a 60-second backoff and graceful fallback to the original source string so transient API errors never abort the pipeline.

## 3-Stage Ensemble Architecture

Standard NMT models often translate proper nouns literally or hallucinate rare cultural references. Decoupling syntax from entity knowledge lets each model handle what it does best:

```mermaid
flowchart LR
    A["English Input"] --> B["Stage 1: Flair NER Masking"]
    B -->|Masked sentence| C["Stage 2A: NLLB-200-600M (Zero-Shot)"]
    B -->|Extracted entities| D["Stage 2B: Gemini Pro (My Module)"]
    C --> E["Stage 3: Entity Re-injection"]
    D --> E
    E --> F["German Output"]
```

**Worked example:**
```text
Input:      "Who played the lead role in The Mole – Undercover in North Korea?"
Masked:     "Who played the lead role in <entity1> in <entity2>?"
Stage 2A:   "Wer spielte die Hauptrolle in <entity1> in <entity2>?"
Stage 2B:   <entity1> -> "Der Maulwurf: Undercover",  <entity2> -> "Nordkorea"
Output:     "Wer spielte die Hauptrolle in Der Maulwurf: Undercover in Nordkorea?"
```

## Sample Entity Localizations

Verified outputs from [`Entity_Translator/translated_entity.csv`](Entity_Translator/translated_entity.csv) (**851/851** validation mentions localized, 0 missing):

| Source Entity | Category Context | German Output | Localization Behavior |
| :--- | :--- | :--- | :--- |
| `A Hatful of Rain` | Movie | **Giftiger Schnee** | Official German film title (non-literal) |
| `Time of Contempt` | Artwork, Book | **Die Zeit der Verachtung** | Official German publication title |
| `Monument to the Battle of the Nations` | Landmark, Artwork | **Völkerschlachtdenkmal** | Historical German exonym |
| `The Mole – Undercover` | TV series | **Der Maulwurf: Undercover** | Localized broadcast title |
| `Quba Mosque` | Place of worship | **Qubā'-Moschee** | Localized transliteration |
| `The Lesson` | TV series | **The Lesson** | Kept in English per German release convention |

## Results

- **Baseline progression:** Our initial single-layer **Seq2Seq LSTM** trained from scratch (`model.py`) scored 0 on validation due to the small training set and lack of attention, motivating the shift to the pretrained **Flair + NLLB-200 + Gemini Pro** ensemble.
- **Final ensemble validation results** (English → German, SemEval 2025 Task 2 report):

| Metric | Score | What It Measures |
| :--- | :---: | :--- |
| **COMET** (`wmt22-comet-da`) | **0.603** | Overall translation fluency and semantic adequacy |
| **M-ETA** | **1.50** | Named-entity translation accuracy |
| **Harmonic Mean** | **0.860** | Balanced composite score across COMET and M-ETA |

**Key takeaway:** Isolating entity translation into a prompted LLM module improved entity fidelity without the compute cost of fine-tuning NLLB-200. Remaining translation errors were primarily caused by upstream NER span/category misclassifications or inherently ambiguous entities.

## Tech Stack

`Python 3` · `Google Generative AI (Gemini Pro)` · `TensorFlow / Keras` · `SentencePiece` · `Pandas` · `NumPy` · `COMET (unbabel-comet)` · `tqdm`

## Quick Start

```bash
pip install -r requirements.txt
pip install google-generativeai tqdm unbabel-comet
```

- **Run the Entity Translation Module:** Set `GOOGLE_API_KEY` in [`Entity_Translator/entity_translator.py`](Entity_Translator/entity_translator.py), then run:
  ```bash
  cd Entity_Translator
  python entity_translator.py
  ```
  Reads `de_DE_entity_mapping.csv`, deduplicates and translates unique pairs via Gemini, and writes `translated_entity.csv`.
- **Run the Seq2Seq LSTM baseline (`train.py`):** Update the local dataset/checkpoint paths in `main()` of [`train.py`](train.py), then run `python train.py` to evaluate the saved checkpoints in [`checkpoints/seq2seq/`](checkpoints/seq2seq/) (or uncomment `train_model(...)` to retrain).

---

**Team:** Daan Andries Jacob Eeltink, Adam Maulana Haq, Kreshnayogi Dava Berliansyach (Universitas Gadjah Mada)
