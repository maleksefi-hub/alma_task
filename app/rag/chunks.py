# app/rag/chunks.py
from __future__ import annotations

from typing import Dict, List, Any

# General definitions for AI Basics (very beginner)
# Format expected by build_index.py / retriever.py:
# chunk_id, doc_id, title, tags, text, minimal_test, common_pitfall, recommended_question

CHUNKS: List[Dict[str, Any]] = [
    # ==========================================================
    # 1) TASK TYPES
    # ==========================================================
    {
        "chunk_id": "DEF_AI_CLASSIFICATION_001",
        "doc_id": "DOC_AI_BASICS_TASKS",
        "title": "Classification — definition",
        "tags": ["classification", "task", "basics"],
        "text": "Classification predicts a category (label) chosen from a fixed set of classes.",
        "minimal_test": "State what the output looks like: a label from a list of classes.",
        "common_pitfall": "Thinking classification means predicting a number because labels can be encoded (0/1).",
        "recommended_question": "Is the target a category from a predefined list?",
    },
    {
        "chunk_id": "DEF_AI_REGRESSION_001",
        "doc_id": "DOC_AI_BASICS_TASKS",
        "title": "Regression — definition",
        "tags": ["regression", "task", "basics"],
        "text": "Regression predicts a numeric value (a quantity), usually with a unit (€, minutes, °C...).",
        "minimal_test": "Name the target unit (money, time, temperature, etc.).",
        "common_pitfall": "Turning a numeric target into categories (e.g., 'cheap/expensive') without stating it.",
        "recommended_question": "Is the target a measurable number with a unit?",
    },
    {
        "chunk_id": "DEF_AI_CLS_VS_REG_001",
        "doc_id": "DOC_AI_BASICS_TASKS",
        "title": "Classification vs regression — key difference",
        "tags": ["classification", "regression", "basics"],
        "text": "The key difference is the output type: classification outputs a class label; regression outputs a number.",
        "minimal_test": "Write one sentence defining classification and one defining regression.",
        "common_pitfall": "Saying 'classification predicts a number of classes' instead of 'predicts a class'.",
        "recommended_question": "What does the output look like: a label or a number?",
    },
    {
        "chunk_id": "DEF_AI_ORDINAL_001",
        "doc_id": "DOC_AI_BASICS_TASKS",
        "title": "Edge case: 1–5 ratings (ordinal target)",
        "tags": ["edge_case", "ordinal", "classification", "regression"],
        "text": "A 1–5 rating can be treated as categories (classification) or as a number (regression). The best choice depends on how you will use the result.",
        "minimal_test": "Explain in 2 lines why both interpretations exist.",
        "common_pitfall": "Choosing one approach without linking it to the intended use.",
        "recommended_question": "Do numeric differences (e.g., 2→3) have a direct meaning for your goal?",
    },

    # ==========================================================
    # 2) LABELS / CLASSES
    # ==========================================================
    {
        "chunk_id": "DEF_AI_LABELS_001",
        "doc_id": "DOC_AI_BASICS_CLASSIFICATION",
        "title": "Classes (labels) — definition",
        "tags": ["labels", "classes", "classification"],
        "text": "Classes are the possible categories in a classification task. They should be defined clearly so different people would label consistently.",
        "minimal_test": "List the labels and define each in one short sentence.",
        "common_pitfall": "Overlapping labels that create ambiguity and inconsistent training data.",
        "recommended_question": "Would two people assign the same label most of the time?",
    },
    {
        "chunk_id": "DEF_AI_AMBIGUOUS_001",
        "doc_id": "DOC_AI_BASICS_CLASSIFICATION",
        "title": "Ambiguous cases — why they matter",
        "tags": ["edge_cases", "labels", "data_quality"],
        "text": "An ambiguous case is an example that could reasonably belong to multiple classes. Handling these cases improves data consistency and evaluation.",
        "minimal_test": "Give one ambiguous example and a simple rule to decide it.",
        "common_pitfall": "Ignoring ambiguous cases, which reduces labeling consistency and model reliability.",
        "recommended_question": "Are there examples where the boundary between classes is unclear?",
    },

    # ==========================================================
    # 3) SCORES, PROBABILITIES, THRESHOLDS
    # ==========================================================
    {
        "chunk_id": "DEF_AI_SCORE_PROBA_001",
        "doc_id": "DOC_AI_BASICS_CLASSIFICATION",
        "title": "Scores and probabilities — intuition",
        "tags": ["probability", "score", "classification"],
        "text": "Many classifiers output a score per class (often interpreted as probability). Higher score means the model considers that class more likely.",
        "minimal_test": "Explain what a high score vs a low score suggests.",
        "common_pitfall": "Treating a score as a guaranteed truth rather than a model estimate.",
        "recommended_question": "Is the score used for ranking or as a final decision?",
    },
    {
        "chunk_id": "DEF_AI_THRESHOLD_001",
        "doc_id": "DOC_AI_BASICS_CLASSIFICATION",
        "title": "Threshold — definition",
        "tags": ["threshold", "tradeoff", "classification"],
        "text": "A threshold turns a score into a decision (e.g., above threshold => positive class). Changing it trades off false positives vs false negatives.",
        "minimal_test": "State what happens when you raise vs lower the threshold.",
        "common_pitfall": "Choosing a threshold without stating the objective (which error matters more).",
        "recommended_question": "Which error is worse: false positive or false negative?",
    },
    {
        "chunk_id": "DEF_AI_FP_FN_001",
        "doc_id": "DOC_AI_BASICS_CLASSIFICATION",
        "title": "False positives and false negatives — definitions",
        "tags": ["fp", "fn", "errors", "classification"],
        "text": "False positive: predict positive when it is actually negative. False negative: predict negative when it is actually positive.",
        "minimal_test": "Write one sentence defining FP and one defining FN.",
        "common_pitfall": "Mixing up FP and FN when discussing tradeoffs.",
        "recommended_question": "Which mistake should the system avoid most?",
    },
    {
        "chunk_id": "DEF_AI_CALIBRATION_001",
        "doc_id": "DOC_AI_BASICS_CLASSIFICATION",
        "title": "Calibration — simple meaning",
        "tags": ["calibration", "probability", "classification"],
        "text": "A model is well-calibrated if its confidence matches reality (e.g., among predictions scored around 0.8, about 80% are correct on similar data).",
        "minimal_test": "Explain in one sentence what 'well-calibrated' means.",
        "common_pitfall": "Assuming scores automatically reflect true real-world probabilities.",
        "recommended_question": "Do scores represent reliable confidence, or only a ranking?",
    },

    # ==========================================================
    # 4) CLASSIFICATION METRICS
    # ==========================================================
    {
        "chunk_id": "DEF_AI_ACCURACY_001",
        "doc_id": "DOC_AI_BASICS_METRICS",
        "title": "Accuracy — definition and limitation",
        "tags": ["accuracy", "metric", "classification"],
        "text": "Accuracy is the fraction of predictions that are correct. It can be misleading when one class is rare (imbalanced data).",
        "minimal_test": "Explain why accuracy can look high while the model is useless on the rare class.",
        "common_pitfall": "Always using accuracy even when the dataset is imbalanced.",
        "recommended_question": "Are classes balanced, or is one class rare?",
    },
    {
        "chunk_id": "DEF_AI_IMBALANCE_001",
        "doc_id": "DOC_AI_BASICS_METRICS",
        "title": "Imbalanced data — definition",
        "tags": ["imbalanced", "data", "classification", "metrics"],
        "text": "Data is imbalanced when one class is much more frequent than another. Some metrics (like accuracy) can then be deceptive.",
        "minimal_test": "State whether one class is much rarer than the other(s).",
        "common_pitfall": "Reporting only accuracy without analyzing errors for the rare class.",
        "recommended_question": "What is the proportion of the rare class?",
    },
    {
        "chunk_id": "DEF_AI_PRECISION_001",
        "doc_id": "DOC_AI_BASICS_METRICS",
        "title": "Precision — definition",
        "tags": ["precision", "metric", "classification", "fp"],
        "text": "Precision measures, among predicted positives, the fraction that are truly positive. It is sensitive to false positives.",
        "minimal_test": "State which error precision focuses on (false positives).",
        "common_pitfall": "Confusing precision with recall.",
        "recommended_question": "Is it important to avoid false alarms (false positives)?",
    },
    {
        "chunk_id": "DEF_AI_RECALL_001",
        "doc_id": "DOC_AI_BASICS_METRICS",
        "title": "Recall — definition",
        "tags": ["recall", "metric", "classification", "fn"],
        "text": "Recall measures, among truly positive cases, the fraction correctly detected. It is sensitive to false negatives.",
        "minimal_test": "State which error recall focuses on (false negatives).",
        "common_pitfall": "Maximizing recall without monitoring false positives.",
        "recommended_question": "Is it important to avoid missing positives (false negatives)?",
    },
    {
        "chunk_id": "DEF_AI_CONFUSION_MATRIX_001",
        "doc_id": "DOC_AI_BASICS_METRICS",
        "title": "Confusion matrix — what it shows",
        "tags": ["confusion_matrix", "errors", "classification"],
        "text": "A confusion matrix summarizes outcomes: true positives, false positives, true negatives, false negatives. It helps understand what mistakes the model makes.",
        "minimal_test": "Name the four categories (TP/FP/TN/FN).",
        "common_pitfall": "Relying on a single metric without inspecting error types.",
        "recommended_question": "Which error type dominates: FP or FN?",
    },

    # ==========================================================
    # 5) REGRESSION METRICS
    # ==========================================================
    {
        "chunk_id": "DEF_AI_ABS_ERROR_001",
        "doc_id": "DOC_AI_BASICS_REGRESSION",
        "title": "Absolute error — definition",
        "tags": ["absolute_error", "regression", "metric"],
        "text": "Absolute error is the size of the difference between the true value and the predicted value, in the target unit.",
        "minimal_test": "Explain why absolute error is easy to interpret (it uses the target unit).",
        "common_pitfall": "Discussing error without mentioning the unit of the target.",
        "recommended_question": "What is the unit of the target, and what error is acceptable in that unit?",
    },
    {
        "chunk_id": "DEF_AI_MAE_001",
        "doc_id": "DOC_AI_BASICS_REGRESSION",
        "title": "MAE — definition",
        "tags": ["mae", "regression", "metric"],
        "text": "MAE (Mean Absolute Error) is the average absolute error. It summarizes typical error size in the target unit.",
        "minimal_test": "Explain what 'MAE = X' means in plain language.",
        "common_pitfall": "Using MAE without defining what 'good enough' means for the use case.",
        "recommended_question": "What MAE would be acceptable and why?",
    },
    {
        "chunk_id": "DEF_AI_MSE_RMSE_001",
        "doc_id": "DOC_AI_BASICS_REGRESSION",
        "title": "MSE / RMSE — intuition",
        "tags": ["mse", "rmse", "regression", "metric"],
        "text": "MSE (and RMSE) penalize large errors much more than small errors. They matter when big mistakes are especially costly.",
        "minimal_test": "Explain why RMSE reacts more to large mistakes than MAE.",
        "common_pitfall": "Choosing RMSE without confirming that large errors are truly more costly.",
        "recommended_question": "Are large errors much more harmful than small errors?",
    },

    # ==========================================================
    # 6) DATA BASICS: X, y, LEAKAGE
    # ==========================================================
    {
        "chunk_id": "DEF_AI_FEATURES_TARGET_001",
        "doc_id": "DOC_AI_BASICS_DATA",
        "title": "Features (X) and target (y) — definition",
        "tags": ["features", "target", "data", "basics"],
        "text": "The target y is what you want to predict. Features X are the inputs used to predict y and must be available at prediction time.",
        "minimal_test": "In one line: distinguish what is predicted (y) from what is used as input (X).",
        "common_pitfall": "Including information in X that would not be known at prediction time.",
        "recommended_question": "Are these features available before the outcome happens?",
    },
    {
        "chunk_id": "DEF_AI_LEAKAGE_001",
        "doc_id": "DOC_AI_BASICS_DATA",
        "title": "Target leakage — definition",
        "tags": ["leakage", "data", "evaluation"],
        "text": "Target leakage happens when an input feature contains the answer directly or indirectly (often using future information). It makes evaluation unrealistically good.",
        "minimal_test": "Explain why leakage produces overly optimistic results.",
        "common_pitfall": "Using features computed after the event you are trying to predict.",
        "recommended_question": "Could any feature include future information or a hidden proxy of the target?",
    },

    # ==========================================================
    # 7) VALIDATION: TRAIN/TEST, GENERALIZATION, OVERFITTING
    # ==========================================================
    {
        "chunk_id": "DEF_AI_TRAIN_TEST_001",
        "doc_id": "DOC_AI_BASICS_VALIDATION",
        "title": "Train vs test — definition",
        "tags": ["train_test", "validation", "generalization"],
        "text": "Training data is used to learn patterns. Test data is kept separate to evaluate performance on unseen examples and estimate real-world generalization.",
        "minimal_test": "State the purpose of a test set in one sentence.",
        "common_pitfall": "Using the test set to tune choices (features, model, threshold).",
        "recommended_question": "Was the test set kept untouched until final evaluation?",
    },
    {
        "chunk_id": "DEF_AI_OVERFITTING_001",
        "doc_id": "DOC_AI_BASICS_VALIDATION",
        "title": "Overfitting — definition",
        "tags": ["overfitting", "generalization", "validation"],
        "text": "Overfitting happens when a model learns training details too closely and performs worse on new unseen data.",
        "minimal_test": "Describe the classic symptom: good training performance but poor test performance.",
        "common_pitfall": "Assuming overfitting is always a coding bug rather than a modeling/data issue.",
        "recommended_question": "Is there a clear gap between training and test performance?",
    },

    # ==========================================================
    # 8) SIMPLE PROBLEM FRAMING TEMPLATE
    # ==========================================================
    {
        "chunk_id": "DEF_AI_FRAMING_TEMPLATE_001",
        "doc_id": "DOC_AI_BASICS_TEMPLATE",
        "title": "Minimal ML framing template (6 items)",
        "tags": ["template", "framing", "basics"],
        "text": "A minimal framing includes: (1) task type, (2) target y, (3) features X, (4) train/test split, (5) one metric, (6) main risk (bias/leakage/too little data).",
        "minimal_test": "List the six items in order (no details needed).",
        "common_pitfall": "Leaving the target vague or forgetting evaluation details (metric and split).",
        "recommended_question": "Are task type, target, split, and metric stated explicitly?",
    },
]
