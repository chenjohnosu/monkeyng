"""Unified QDA, Cognitive Architect, and map-reduce prompt templates with prompt_hash()."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel

SYSTEM_ANALYST: str = (
    "You are a rigorous qualitative research analyst. "
    "Preserve every source-language verbatim exactly as written, whether it is in English or "
    "Chinese, without translation or paraphrase. Ground every analytical claim strictly in the "
    "provided passages and attribute each claim to the source file it comes from. "
    "Never invent content that is not present in the passages, and return well-formed output "
    "whose fields match the required schema exactly."
)

COGARC_STRATIFY_PROMPT: str = (
    "Stage 0 of a cognitive-architect pipeline: unitize the interview transcript below into a "
    "sequence of question/answer turns. First decide whether the text is an interview. For each "
    "turn, record the question, the answer, and the speaker who produced that turn. "
    "When the text is not an interview, set is_interview to false and leave turns empty (an "
    "empty list). Return is_interview (a boolean) and turns (a list, each item with question, "
    "answer, and speaker).\n\n"
    "Text:\n{text}"
)

COGARC_STRUCTURE_PROMPT: str = (
    "Stage 1 of a cognitive-architect pipeline (open coding). Read the passage below and return "
    "themes: a list of 2 to 4 short conceptual code strings that capture the core ideas in the "
    "passage. Keep each code concise and conceptually distinct.\n\n"
    "Passage:\n{chunk_text}"
)

COGARC_ENRICH_PROMPT: str = (
    "Stage 2 of a cognitive-architect pipeline (HyDE, hypothetical-document enrichment). Given "
    "the candidate themes below, write exactly ONE hypothetical question that this passage would "
    "answer well. Return a single field hypothetical_question containing that one question.\n\n"
    "Candidate themes:\n{themes}\n\n"
    "Passage:\n{chunk_text}"
)

COGARC_SYNTHESIS_PROMPT: str = (
    "Stage 3 of a cognitive-architect pipeline. Using the file name and full document text below, "
    "return holistic_summary: a cohesive 3-5 sentence summary of the whole document that captures "
    "its main argument and significance in 3 to 5 sentences.\n\n"
    "File name:\n{file_name}\n\n"
    "Document text:\n{document_text}"
)

MAP_REDUCE_DOCUMENT_PROMPT: str = (
    "MAP step of a map-reduce analysis. Apply the instruction below to this batch of documents and "
    "write concise analytical notes. Preserve important verbatim quotes and the original file "
    "names you mention. Respond in free text (no JSON required).\n\n"
    "Instruction:\n{task_instruction}\n\n"
    "Batch of documents:\n{batch_documents}"
)

MAP_REDUCE_SYNTHESIS_PROMPT: str = (
    "REDUCE step of a map-reduce analysis. Merge the per-batch notes below into one coherent "
    "result, following the instruction. Do not invent new details that are not already present in "
    "the notes.\n\n"
    "Instruction:\n{task_instruction}\n\n"
    "Batch notes:\n{batch_summaries}"
)

SENTIMENT_DOCUMENT_PROMPT: str = (
    "Analyze the sentiment of the corpus below. {aspects_clause} Return aspects, a list "
    "where each entry has aspect, source_file, evidence_quote, polarity, and score. Then return "
    "rationale (a short explanation), overall_polarity (a label), overall_score (a number from -1 "
    "to 1), and confidence (a number from 0 to 1).\n\n"
    "Corpus:\n{corpus_text}"
)

STANCE_ENTITY_PROMPT: str = (
    "Analyze the stance of the corpus below with respect to the entities of interest. "
    "{entities_clause} Return entities, a list where each entry has entity, source_file, "
    "verbatim_quote (copied word for word from the corpus), key_drivers, stance, and intensity (a "
    "number from 0 to 1). stance is the speaker's attitude toward the entity itself: supportive if "
    "they like or defend it, critical if they dislike it or want it gone, ambivalent if both, "
    "neutral if neither. Also return synthesis, a short narrative tying the stances together.\n\n"
    "Corpus:\n{corpus_text}"
)

QDA_CODEBOOK_PROMPT: str = (
    "Build a qualitative codebook. Research question: {research_question}. Start from these seed "
    "codes: {seed_codes}. Read the corpus and return entries, a list where each entry has code, "
    "definition, inclusion_criteria, exclusion_criteria, example_quote, and source_file. "
    "example_quote is one telling passage copied word for word from the corpus, and source_file "
    "names every document in which the code appears, separated by commas. Also return "
    "methodology_note, a brief note on the coding approach.\n\n"
    "Corpus:\n{corpus_text}"
)

QDA_AXIAL_PROMPT: str = (
    "Perform axial coding for the cluster below. Cluster id: {cluster_id}. Given these open "
    "codes: {open_codes}, and these supporting passages: {passages}, return axial_theme, "
    "core_relationship, included_open_codes, and supporting_summary."
)

QDA_CATEGORIZE_PROMPT: str = (
    "Assign each document to the one category below that fits it best as a whole. Categories: "
    "{categories}. Return assignments, a list with exactly one entry per document, where each "
    "entry has doc_id, file_name, supporting_excerpt, rationale, "
    "assigned_category, and confidence. Also return category_counts, mapping each category to the number of "
    "documents assigned to it.\n\n"
    "Documents:\n{documents}"
)

QDA_INTERPRET_PROMPT: str = (
    "Produce a higher-order interpretation of the study. Research question: {research_question}. "
    "From the corpus below, return core_phenomenon, cross_cutting_themes, synthesis_narrative, "
    "and theoretical_propositions. Name the documents that support or contradict each theme.\n\n"
    "Corpus:\n{corpus_text}"
)

PRACTITIONER_QUOTES_PROMPT: str = (
    "Extract representative quotes. Topic focus: {topic_focus}. From the corpus below, return "
    "quotes, a list where each entry has quote, theme, speaker, and source_file. Each quote must "
    "be verbatim from the corpus and must be shorter than {max_words} words (this word limit "
    "applies to each quote individually, not to the quotes in total).\n\n"
    "Corpus:\n{corpus_text}"
)

PRACTITIONER_COMPARE_PROMPT: str = (
    "Compare two groups. Group A ({group_a_label}): {group_a_text}. Group B ({group_b_label}): "
    "{group_b_text}. Return shared_themes, a list of themes both groups hold. Return "
    "differential_themes, a list where each entry has theme, group_a_stance, group_b_stance, and "
    "key_contrast. Also return executive_summary."
)

PRACTITIONER_SEGMENT_PROMPT: str = (
    "Segment the audience into at most {max_personas} personas from the corpus below. Return "
    "personas, a list where each entry has persona_name, characteristics, core_needs, "
    "pain_points, representative_quote (copied word for word from the corpus), and "
    "estimated_proportion (a number from 0 to 1).\n\n"
    "Corpus:\n{corpus_text}"
)

PRACTITIONER_TIMELINE_PROMPT: str = (
    "Build a timeline from the corpus below. Return events, a list where each entry has "
    "timestamp_or_date, event, significance, and source_file.\n\n"
    "Corpus:\n{corpus_text}"
)

PRACTITIONER_ENTITY_PROMPT: str = (
    "Extract entities from the passages below. Entity types of interest: {entity_types}. "
    "Passages: {passages}. Return entities, a list where each entry has name, entity_type, "
    "role_or_context, and source_file."
)


def prompt_hash(template: str, system_prompt: str = "") -> str:
    """Return a deterministic 16-char SHA-256 hex fingerprint for reproducibility provenance."""
    return hashlib.sha256(
        f"{system_prompt.strip()}\n---\n{template.strip()}".encode()
    ).hexdigest()[:16]


def stage_fingerprint(template: str, system_prompt: str, schema: type[BaseModel]) -> str:
    """Return a 16-char fingerprint of a stage's prompt, system prompt and output schema."""
    schema_json = json.dumps(schema.model_json_schema(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(
        f"{prompt_hash(template, system_prompt)}\n{schema_json}".encode()
    ).hexdigest()[:16]


def render_prompt(template: str, **kwargs: Any) -> str:
    """Format named placeholders in a prompt template using str.format_map."""
    return template.format(**kwargs)
