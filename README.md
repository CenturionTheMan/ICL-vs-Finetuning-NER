# Introduction

The In-Context Learning vs Fine-Tuning in NER Tasks project is a research project
comparing two approaches to Named Entity Recognition (NER):

- **In-Context Learning (ICL)** - a large language model (DeepSeek, `deepseek/deepseek-v4-flash`)
  accessed via the [OpenRouter](https://openrouter.ai/) API, which receives the task description
  and a few labelled examples directly in the prompt, without any additional training
- **Fine-tuning** - a `bert-base-cased` model trained for token classification
  using the [Hugging Face Transformers](https://github.com/huggingface/transformers) library

The project was created as part of a university course at Wrocław University of Science and Technology.
Its goal was to check whether a general-purpose language model guided only by a prompt
can match a model trained specifically for the task.

Both approaches assign one of the BIO labels to every token in a sentence.
The utilized entity classes are:

- PER - persons
- ORG - organizations
- LOC - locations
- MISC - miscellaneous

All experiments are performed on the English part of the
[CoNLL-2003](https://www.kaggle.com/datasets/alaakhaled/conll003-englishversion) dataset.
The experiments were designed to answer the following research questions:

1. How does the number of examples in the prompt affect ICL quality? (k ∈ {0, 1, 2, 4, 8})
2. How does the strategy of selecting examples affect ICL quality? (random, entity-rich, similar, diverse)
3. How does reducing the number of entity classes affect prediction quality,
   both by omitting a single class and by keeping only one class? (ICL and BERT)
4. Which configuration performs best overall?

A full description of the methods, the literature review and the results
can be found in the attached report (in Polish).

# Project structure

```
In-Context-Learning-vs-Fine-Tuning-in-NER-Tasks/
├── data/                                 # CoNLL-2003 dataset (train / valid / test)
├── bert_ner_training_evaluation.ipynb    # BERT fine-tuning and evaluation
├── llm_icl_ner.ipynb                     # In-context learning experiments with DeepSeek
├── analysis.ipynb                        # Joint analysis and comparison of both approaches
├── llm_api.py                            # Small OpenRouter API client with retry handling
├── hy3_results.jsonl                     # Sample ICL predictions (Tencent Hy3 model)
├── requirements_cpu.txt                  # Python dependencies
└── Report in polish.pdf                  # Project report
```

# User guide

### Requirements

To run the project, the user needs:

- Python 3.12
- a CUDA-capable GPU (recommended for BERT training)
- an [OpenRouter](https://openrouter.ai/) API key (for the ICL experiments)

The dependencies can be installed with:

```bash
git clone https://github.com/CenturionTheMan/In-Context-Learning-vs-Fine-Tuning-in-NER-Tasks.git
cd In-Context-Learning-vs-Fine-Tuning-in-NER-Tasks
python -m venv .venv
source .venv/bin/activate
pip install -r requirements_cpu.txt
pip install matplotlib seaborn requests jupyter
```

### API key

The ICL notebook reads the API key from a `.env` file placed in the root of the project:

```
OPEN_ROUTER_KEY=your_key_here
```

### Running the experiments

The notebooks should be run in the following order:

1. **`bert_ner_training_evaluation.ipynb`** - downloads the dataset, fine-tunes BERT
   on the full training set and on the reduced label sets (`no_X`, `only_X`),
   evaluates every model on the full test set (3453 sentences)
   and saves the predictions to `bert_*_predictions.json` files.
2. **`llm_icl_ner.ipynb`** - sends the test sentences to the language model and saves
   the answers to `.jsonl` files in the `q1_results`, `q2_icl_results` and `q3_icl_results` directories.
   The ICL experiments use a subset of 200 test sentences. Already processed sentences
   are skipped, so the notebook can be safely restarted after an interruption.
3. **`analysis.ipynb`** - loads the results of both notebooks, compares ICL with BERT
   and produces the final ranking of all configurations.

The most important parameters (learning rate, number of epochs, model name, temperature,
size of the test subset) are defined in the `Params` section at the top of each notebook.

# Results

The best configurations of each approach (micro F1):

| Configuration                       | Micro F1 |
|-------------------------------------|----------|
| ICL, k=4, similar examples          | 0.9480   |
| ICL, k=4, diverse examples          | 0.9426   |
| ICL, k=8, random examples           | 0.9158   |
| BERT fine-tuning (all classes)      | 0.9105   |

The main conclusions are:

- In ICL, the way examples are selected matters more than their number.
  Adding random examples gave unstable results, while examples similar to the analysed sentence
  gave the best score of all configurations.
- BERT fine-tuning turned out to be more stable and predictable. Removing one class
  mainly affected that class, while in ICL it could also change predictions for the remaining classes.
- The language model did not always follow the restricted list of labels
  and sometimes produced classes that were excluded from the prompt.

# Authors

- Joachim Szewior
- Michał Dziedziak
- Jakub Klimek
